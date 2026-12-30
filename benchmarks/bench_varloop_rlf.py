#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
4-Way Variable-Loop RLF Benchmark (`p3_base` vs `p4_fixed` vs `p5_fixed` vs `rlf_adaptive`)
=============================================================================================
Evaluates on strictly unseen problems:
  - 20 hard Python `code_trace` (`seed=202612`)
  - 10 unseen GSM8K `test` word problems
  - 10 WikiText-2 `validation` PPL passages
Tracks accuracy, WikiText-2 PPL, mean loop depth, exit histogram `{3, 4, 5}`, and `tok/s`.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import sys
import time
from typing import Dict, List

from datasets import Dataset
import torch
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from prime_quant import load_prime_safetensors
from chat_inkling2_p2 import Inkling2GraphEngine, install_inkling2_fast_ops, parse_inkling_output
from inkling_smart_engine import extract_numeric_answer
from inkling_varloop_gate import load_varloop_gate
from train_inkling_varloop_gate import evaluate_varloop_wikitext
from train_varloop_rlf_grpo import OUT_LOG_V2, evaluate_v2_wikitext_and_calibrate
from verifiable_rl_tasks import _gen_trace_tasks

MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"
CKPT_PATH = "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors"
DEFAULT_GATE = "/data/prime_quant_models/inkling2_varloop_rlf_gate.pt"
DEFAULT_GATE_V2 = "/data/prime_quant_models/inkling2_varloop_rlf_v2.pt"
WIKITEXT_VAL_ARROW = "/data/huggingface_cache/datasets/Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-validation.arrow"
DEFAULT_OUT = os.path.join(REPO_ROOT, "benchmarks", "varloop_rlf_results.json")
DEFAULT_OUT_V2 = os.path.join(REPO_ROOT, "benchmarks", "varloop_rlf_v2_results.json")


def load_suite(n_trace: int = 20, n_gsm: int = 10):
    trace_tasks = _gen_trace_tasks(random.Random(202612), n_trace, "eval_trace")
    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*test.arrow", recursive=True))[0]
    gsm_ds = Dataset.from_file(gsm_arrow)
    stride = max(1, len(gsm_ds) // 40)
    gsm_items = []
    for i in range(n_gsm):
        row = gsm_ds[(i * stride) % len(gsm_ds)]
        gsm_items.append({"idx": i, "question": row["question"], "target": extract_numeric_answer(row["answer"])})
    wt_ds = Dataset.from_file(WIKITEXT_VAL_ARROW)
    wt_texts = [r["text"].strip() for r in wt_ds if len(r["text"].strip()) >= 220][:10]
    return trace_tasks, gsm_items, wt_texts


def main():
    ap = argparse.ArgumentParser(description="Benchmark Variable-Loop RLF (Fast Graph/Triton Ops)")
    ap.add_argument("--v2", action="store_true", help="Benchmark v2 4-mode gate: p3_base, p2_exit, p4_grpo, rlf_adaptive_234")
    ap.add_argument("--gate-path", type=str, default=None)
    ap.add_argument("--halt-threshold", type=float, default=None)
    ap.add_argument("--tau-p2", type=float, default=None)
    ap.add_argument("--n-trace", type=int, default=20)
    ap.add_argument("--n-gsm", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--max-thinking-tokens", type=int, default=320)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.gate_path is None:
        args.gate_path = DEFAULT_GATE_V2 if args.v2 else DEFAULT_GATE
    if args.out is None:
        args.out = DEFAULT_OUT_V2 if args.v2 else DEFAULT_OUT

    tau_p2 = args.tau_p2
    halt_thr = args.halt_threshold
    if args.v2 and os.path.exists(OUT_LOG_V2):
        with open(OUT_LOG_V2) as f:
            cal = json.load(f).get("final_wt_cal", {})
        if tau_p2 is None:
            tau_p2 = float(cal.get("suggested_tau_p2", 0.85))
        if halt_thr is None:
            halt_thr = float(cal.get("suggested_halt_threshold", 0.504))
    if tau_p2 is None:
        tau_p2 = 0.85
    if halt_thr is None:
        halt_thr = 0.504

    install_inkling2_fast_ops()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    torch.cuda.synchronize()

    gate, _ = load_varloop_gate(args.gate_path, device="cuda", dtype=torch.bfloat16)
    gate.eval()
    trace_tasks, gsm_items, wt_texts = load_suite(args.n_trace, args.n_gsm)

    lm = model.model.language_model
    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)
    if args.v2:
        wt_metrics = evaluate_v2_wikitext_and_calibrate(model, gate, tokenizer, wt_texts)
        modes = [
            ("p3_base", "p3", wt_metrics["ppl_p3"]),
            ("p2_exit", "p2_exit", wt_metrics["ppl_p2"]),
            ("p4_grpo", "p4", wt_metrics["ppl_p4"]),
            ("rlf_adaptive_234", "adaptive_234", wt_metrics["ppl_p4"]),
        ]
    else:
        wt_metrics = evaluate_varloop_wikitext(model, gate, tokenizer, wt_texts)
        modes = [
            ("p3_base", "p3", wt_metrics["ppl_p3"]),
            ("p4_fixed", "p4", wt_metrics["ppl_p4"]),
            ("p5_fixed", "p5", wt_metrics["ppl_p5"]),
            ("rlf_adaptive", "adaptive", wt_metrics["ppl_p5"]),
        ]
    print(f"[WikiText-2 PPL] {wt_metrics}", flush=True)
    print(f"[Thresholds] tau_p2={tau_p2:.4f} halt_threshold={halt_thr:.4f}", flush=True)

    # 1-prompt sanity & speed check across all 4 modes
    sanity_q = "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the remainder at $2 each. How much does she make per day? Put final answer after ####."
    for label, mode_arg, _ in modes:
        lm._active_varloop_gate = None if mode_arg == "p3" else gate
        lm._varloop_mode = mode_arg
        lm._varloop_halt_threshold = float(halt_thr)
        lm._varloop_p2_threshold = float(tau_p2)
        lm._varloop_stats = {}
        raw_s, n_s, ts_s, _ = engine.generate(
            sanity_q, reasoning_effort="medium", temperature=0.0,
            max_new_tokens=320, max_thinking_tokens=160, seed=42,
        )
        _, ans_s = parse_inkling_output(raw_s)
        pred_s = extract_numeric_answer(ans_s or raw_s)
        print(f"[SANITY {label:16s}] ans={pred_s} tok_s={ts_s:.2f} n_tok={n_s} stats={lm._varloop_stats}", flush=True)
        if mode_arg == "p2_exit":
            if pred_s != "18":
                print(f"[SANITY WARN {label}] expected 18, got {pred_s!r}", flush=True)
        else:
            assert pred_s == "18", (label, pred_s, raw_s)

    results: Dict[str, object] = {}
    for label, mode_arg, ppl_v in modes:
        lm._active_varloop_gate = None if mode_arg == "p3" else gate
        lm._varloop_mode = mode_arg
        lm._varloop_halt_threshold = float(halt_thr)
        lm._varloop_p2_threshold = float(tau_p2)
        t0 = time.time()
        tr_ok, gsm_ok = 0, 0
        speeds: List[float] = []
        hist_tot = {2: 0, 3: 0, 4: 0} if args.v2 else {3: 0, 4: 0, 5: 0}

        def _accum_hist(n_dec: int):
            if mode_arg == "p2_exit":
                hist_tot[2] += n_dec
            elif mode_arg == "p3":
                hist_tot[3] += n_dec
            elif mode_arg == "p4":
                hist_tot[4] += n_dec
            elif mode_arg == "p5":
                hist_tot[5] += n_dec
            else:
                for k_s, v_s in lm._varloop_stats.items():
                    hist_tot[int(k_s)] = hist_tot.get(int(k_s), 0) + int(v_s)

        for t in trace_tasks:
            lm._varloop_stats = {}
            raw, n_tok, tok_s, _ = engine.generate(
                t.prompt, reasoning_effort="medium", temperature=0.0,
                max_new_tokens=args.max_new_tokens, max_thinking_tokens=args.max_thinking_tokens, seed=42,
            )
            _, ans = parse_inkling_output(raw)
            if t.verify(ans if ans else raw):
                tr_ok += 1
            speeds.append(float(tok_s))
            _accum_hist(max(1, int(n_tok) - 1))

        for g in gsm_items:
            lm._varloop_stats = {}
            prompt = g["question"] + "\nSolve step by step carefully and put your final number after ####."
            raw, n_tok, tok_s, _ = engine.generate(
                prompt, reasoning_effort="medium", temperature=0.0,
                max_new_tokens=args.max_new_tokens, max_thinking_tokens=args.max_thinking_tokens, seed=42,
            )
            _, ans = parse_inkling_output(raw)
            pred = extract_numeric_answer(ans if ans else raw)
            if pred is not None and pred == g["target"]:
                gsm_ok += 1
            speeds.append(float(tok_s))
            _accum_hist(max(1, int(n_tok) - 1))

        tot_n = len(trace_tasks) + len(gsm_items)
        tot_steps = max(1, sum(hist_tot.values()))
        exit_pct = {str(k): round(v / tot_steps, 4) for k, v in hist_tot.items()}
        mean_loops = sum(k * v for k, v in hist_tot.items()) / float(tot_steps)
        rec = {
            "mode": label,
            "code_trace": f"{tr_ok}/{len(trace_tasks)}",
            "gsm8k": f"{gsm_ok}/{len(gsm_items)}",
            "total": f"{tr_ok + gsm_ok}/{tot_n}",
            "total_acc": round((tr_ok + gsm_ok) / max(1, tot_n), 4),
            "wikitext2_ppl": ppl_v,
            "mean_loops": round(mean_loops, 3),
            "exit_hist": hist_tot,
            "exit_pct": exit_pct,
            "avg_tok_s": round(sum(speeds) / max(1, len(speeds)), 2),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        results[label] = rec
        print(f"[{label:12s}] {rec}", flush=True)

    lm._active_varloop_gate = None
    out = {
        "model": CKPT_PATH,
        "gate_path": args.gate_path,
        "thresholds": {"tau_p2": tau_p2, "halt_threshold": halt_thr},
        "wt_metrics": wt_metrics,
        "runs": results,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
