#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Head-to-Head Unseen Benchmark: Native P=3 vs ExternalLoopRLF (Loops 1 -> 2 -> 3 -> Coda)
========================================================================================
Compares `base_p3`, `loop_rlf_s1`, and `loop_rlf_best` (when Stage 2 kept) on:
  - Suite A (30 unseen tasks): 20 `code_trace` (`seed=202612`) + 10 `GSM8K test`
  - Suite B (32 unseen tasks): `build_split("eval")` across `math_mod`, `logic_trap`, `code_trace`, `code_write`
  - 10 WikiText-2 `validation` PPL passages
Plus 1-prompt HIP-graph sanity & `scale=0.0` exact identity check against `base_p3`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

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
from inkling_loop_rlf import ExternalLoopRLF, load_loop_rlf
from inkling_smart_engine import extract_numeric_answer
from train_inkling_loop_rlf import (
    CKPT_PATH,
    MODEL_DIR,
    OUT_BEST,
    OUT_LOG,
    OUT_S1,
    WIKITEXT_VAL_ARROW,
    evaluate_wikitext_ppl,
)
from verifiable_rl_tasks import _gen_trace_tasks, build_split

OUT_RESULTS = os.path.join(REPO_ROOT, "benchmarks", "loop_rlf_results.json")


def load_suite_a(n_trace: int = 20, n_gsm: int = 10):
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
    ap = argparse.ArgumentParser(description="Benchmark Native P=3 vs ExternalLoopRLF")
    ap.add_argument("--s1-path", type=str, default=OUT_S1)
    ap.add_argument("--best-path", type=str, default=OUT_BEST)
    ap.add_argument("--include-s1", action="store_true", help="Also benchmark Stage 1 checkpoint")
    ap.add_argument("--out", type=str, default=OUT_RESULTS)
    args = ap.parse_args()

    install_inkling2_fast_ops()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    model.eval()
    torch.cuda.synchronize()
    lm = model.model.language_model

    trace_tasks, gsm_items, wt_texts = load_suite_a()
    suite_b = build_split("eval")

    rlf_best, meta_best = load_loop_rlf(args.best_path, device="cuda", dtype=torch.bfloat16)
    rlf_best.eval()
    best_scale = float(meta_best.get("best_scale", 1.0))

    kept_stage = str(meta_best.get("stage", "grpo_only"))
    if os.path.exists(OUT_LOG):
        with open(OUT_LOG) as f:
            log_d = json.load(f)
            kept_stage = str(log_d.get("kept_stage", kept_stage))
            if "best_scale" in log_d:
                best_scale = float(log_d["best_scale"])

    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)

    # Sanity + zero-scale identity verification inside live HIP graph
    sanity_q = "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the remainder at $2 each. How much does she make per day? Put final answer after ####."
    lm._active_loop_rlf = None
    raw_base, _, ts_base, _ = engine.generate(sanity_q, reasoning_effort="medium", temperature=0.0, max_new_tokens=320, max_thinking_tokens=160, seed=42)
    rlf_best.set_live_scale(0.0)
    lm._active_loop_rlf = rlf_best
    raw_z0, _, _, _ = engine.generate(sanity_q, reasoning_effort="medium", temperature=0.0, max_new_tokens=320, max_thinking_tokens=160, seed=42)
    rlf_best.set_live_scale(best_scale)
    _, a_base = parse_inkling_output(raw_base)
    _, a_z0 = parse_inkling_output(raw_z0)
    assert extract_numeric_answer(a_base or raw_base) == "18", raw_base
    assert extract_numeric_answer(a_z0 or raw_z0) == "18", raw_z0
    print(f"[Sanity Identity] base==18 & rlf(scale=0)==18 | exact_str_match={raw_base == raw_z0} | base_tok_s={ts_base:.2f} | best_scale={best_scale}", flush=True)

    candidates: List[Tuple[str, Optional[ExternalLoopRLF], float]] = [
        ("base_p3", None, 1.0),
        ("loop_rlf_grpo", rlf_best, best_scale),
    ]
    if abs(best_scale - 1.0) > 1e-6:
        candidates.append(("loop_rlf_grpo_s10", rlf_best, 1.0))
    if args.include_s1 and os.path.exists(args.s1_path):
        rlf_s1, _ = load_loop_rlf(args.s1_path, device="cuda", dtype=torch.bfloat16)
        rlf_s1.eval()
        candidates.append(("loop_rlf_s1", rlf_s1, 1.0))

    runs: Dict[str, object] = {}
    for label, rlf_mod, scale_val in candidates:
        t0 = time.time()
        if rlf_mod is not None:
            rlf_mod.set_live_scale(scale_val)
        ppl_v = evaluate_wikitext_ppl(model, rlf_mod, tokenizer, wt_texts)
        lm._active_loop_rlf = rlf_mod

        # 1-prompt active sanity
        raw_act, n_act, ts_act, _ = engine.generate(
            sanity_q, reasoning_effort="medium", temperature=0.0, max_new_tokens=320, max_thinking_tokens=160, seed=42
        )
        _, a_act = parse_inkling_output(raw_act)
        print(f"[SANITY {label:17s}] scale={scale_val} ans={extract_numeric_answer(a_act or raw_act)} tok_s={ts_act:.2f} n_tok={n_act} wt2_ppl={ppl_v:.4f}", flush=True)

        # Suite A: 20 unseen code_trace + 10 unseen GSM8K test
        tr_ok, gsm_ok = 0, 0
        speeds_a: List[float] = []
        for t in trace_tasks:
            raw, _, ts, _ = engine.generate(t.prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=640, max_thinking_tokens=320, seed=42)
            _, ans = parse_inkling_output(raw)
            if t.verify(ans if ans else raw):
                tr_ok += 1
            speeds_a.append(float(ts))
        for g in gsm_items:
            prompt = g["question"] + "\nSolve step by step carefully and put your final number after ####."
            raw, _, ts, _ = engine.generate(prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=640, max_thinking_tokens=320, seed=42)
            _, ans = parse_inkling_output(raw)
            if extract_numeric_answer(ans if ans else raw) == g["target"]:
                gsm_ok += 1
            speeds_a.append(float(ts))

        # Suite B: build_split("eval") 32 tasks across 4 categories
        sb_ok = 0
        by_cat: Dict[str, List[int]] = {}
        speeds_b: List[float] = []
        for t in suite_b:
            raw, _, ts, _ = engine.generate(t.prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=512, max_thinking_tokens=256, seed=42)
            _, ans = parse_inkling_output(raw)
            ok = bool(t.verify(ans if ans else raw))
            sb_ok += int(ok)
            by_cat.setdefault(t.category, []).append(int(ok))
            speeds_b.append(float(ts))

        rec = {
            "mode": label,
            "wt2_ppl": round(ppl_v, 4),
            "suite_a": {
                "code_trace": f"{tr_ok}/{len(trace_tasks)}",
                "gsm8k": f"{gsm_ok}/{len(gsm_items)}",
                "total": f"{tr_ok + gsm_ok}/{len(trace_tasks) + len(gsm_items)}",
                "total_acc": round((tr_ok + gsm_ok) / (len(trace_tasks) + len(gsm_items)), 4),
                "avg_tok_s": round(sum(speeds_a) / max(1, len(speeds_a)), 2),
            },
            "suite_b_eval32": {
                "correct": sb_ok,
                "total": len(suite_b),
                "acc": round(sb_ok / max(1, len(suite_b)), 4),
                "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
                "avg_tok_s": round(sum(speeds_b) / max(1, len(speeds_b)), 2),
            },
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        runs[label] = rec
        print(f"[{label:13s}] {json.dumps(rec)}", flush=True)

    lm._active_loop_rlf = None
    out_obj = {"model": CKPT_PATH, "s1_path": args.s1_path, "best_path": args.best_path, "kept_stage": kept_stage, "runs": runs}
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
