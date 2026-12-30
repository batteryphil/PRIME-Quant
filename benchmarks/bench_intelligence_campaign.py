#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Unified 62-Task Strictly Unseen Intelligence Campaign Benchmark
================================================================
Compares head-to-head on identical unseen suites (`Suite A 30` + `Suite B 32` + `10 WT2 val`):
  1. `base_p3`               — Native P=3 Inkling-2-Mini (87 tok/s HIP graph)
  2. `track_a_steermoe_als`  — SteerMoE + ALS contrastive steering (87 tok/s HIP graph)
  3. `track_b_router_msg`    — Goldilocks Native Router + Message-Input GRPO (87 tok/s HIP graph)
  4. `track_c_tir`           — Mid-Thought Tool-Integrated Python Reasoning (base_p3 + sandbox)
  5. `combined_winner`       — Best native Track A/B + Mid-Thought TIR (plus `track_ab_native` if synergistic)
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
from inkling_grad_utils import native_autograd_ops, run_text_model_with_grafts
from inkling_smart_engine import extract_numeric_answer
from inkling_steermoe_als import OUT_PROFILE_JSON, OUT_PROFILE_PT, apply_steermoe, restore_steermoe
from inkling_tir import InterleavedTIRRunner
from train_inkling_varloop_gate import CKPT_PATH, MODEL_DIR, WIKITEXT_VAL_ARROW
from train_router_msg_grpo import OUT_DELTA, apply_router_msg_delta, restore_router_msg_params
from verifiable_rl_tasks import _gen_trace_tasks, build_split

OUT_RESULTS = os.path.join(REPO_ROOT, "benchmarks", "intelligence_campaign_results.json")


def load_suites():
    trace_tasks = _gen_trace_tasks(random.Random(202612), 20, "eval_trace")
    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*test.arrow", recursive=True))[0]
    gsm_ds = Dataset.from_file(gsm_arrow)
    stride = max(1, len(gsm_ds) // 40)
    gsm_items = []
    for i in range(10):
        row = gsm_ds[(i * stride) % len(gsm_ds)]
        gsm_items.append({"idx": i, "question": row["question"], "target": extract_numeric_answer(row["answer"])})
    wt_ds = Dataset.from_file(WIKITEXT_VAL_ARROW)
    wt_texts = [r["text"].strip() for r in wt_ds if len(r["text"].strip()) >= 220][:10]
    suite_b = build_split("eval")
    return trace_tasks, gsm_items, wt_texts, suite_b


@torch.no_grad()
def _measure_wt2_ppl(model, tokenizer, wt_texts: List[str]) -> float:
    lm = model.model.language_model
    als_t = getattr(lm, "_active_als_vec", None)
    nlls = []
    with native_autograd_ops():
        for txt in wt_texts:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
            if ids.shape[1] < 24:
                continue
            out_w, _ = run_text_model_with_grafts(lm, input_ids=ids, checkpoint_layers=False, als_vec=als_t)
            h_w = out_w.last_hidden_state[:, :-1, :]
            lg_w = model.logit_softcap(model.lm_head(h_w).float())
            nll = -torch.nn.functional.log_softmax(lg_w, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            nlls.append(nll.flatten().cpu())
    return float(torch.exp(torch.cat(nlls).mean()).item())


def _run_suite_eval(runner, is_tir: bool, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b, ppl_cached: Optional[float] = None) -> Dict[str, object]:
    t0 = time.time()
    ppl_v = ppl_cached if ppl_cached is not None else _measure_wt2_ppl(model, tokenizer, wt_texts)

    tr_ok, gsm_ok = 0, 0
    speeds_a: List[float] = []
    tool_calls_a = 0
    for t in trace_tasks:
        raw, _, ts, _ = runner.generate(t.prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=640, max_thinking_tokens=320, seed=42)
        ans = raw if is_tir else (parse_inkling_output(raw)[1] or raw)
        if t.verify(ans):
            tr_ok += 1
        speeds_a.append(float(ts))
        if is_tir:
            tool_calls_a += len(runner.last_trace.get("tool_calls", []))

    for g in gsm_items:
        prompt = g["question"] + "\nSolve step by step carefully and put your final number after ####."
        raw, _, ts, _ = runner.generate(prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=640, max_thinking_tokens=320, seed=42)
        ans = raw if is_tir else (parse_inkling_output(raw)[1] or raw)
        if extract_numeric_answer(ans) == g["target"]:
            gsm_ok += 1
        speeds_a.append(float(ts))
        if is_tir:
            tool_calls_a += len(runner.last_trace.get("tool_calls", []))

    sb_ok = 0
    by_cat: Dict[str, List[int]] = {}
    speeds_b: List[float] = []
    tool_calls_b = 0
    for t in suite_b:
        raw, _, ts, _ = runner.generate(t.prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=512, max_thinking_tokens=256, seed=42)
        ans = raw if is_tir else (parse_inkling_output(raw)[1] or raw)
        ok = bool(t.verify(ans))
        sb_ok += int(ok)
        by_cat.setdefault(t.category, []).append(int(ok))
        speeds_b.append(float(ts))
        if is_tir:
            tool_calls_b += len(runner.last_trace.get("tool_calls", []))

    comb_ok = tr_ok + gsm_ok + sb_ok
    comb_tot = len(trace_tasks) + len(gsm_items) + len(suite_b)
    return {
        "wt2_ppl": round(ppl_v, 4),
        "combined_62": f"{comb_ok}/{comb_tot}",
        "combined_acc": round(comb_ok / max(1, comb_tot), 4),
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
        "tool_calls": (tool_calls_a + tool_calls_b) if is_tir else 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Unified 62-Task Unseen Intelligence Campaign Benchmark")
    ap.add_argument("--profile-pt", type=str, default=OUT_PROFILE_PT)
    ap.add_argument("--router-pt", type=str, default=OUT_DELTA)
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

    trace_tasks, gsm_items, wt_texts, suite_b = load_suites()
    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)
    tir_runner = InterleavedTIRRunner(engine, max_tool_turns=2, sandbox_timeout=2.0)

    # Load Track A config (pick best dev config; if (0,0), pick best non-zero candidate from sweep so steering is actively tested)
    prof_ckpt = torch.load(args.profile_pt, map_location="cpu", weights_only=True)
    best_a = dict(prof_ckpt.get("best_cfg", {"alpha_moe": 0.18, "alpha_als": 0.0}))
    if abs(float(best_a.get("alpha_moe", 0.0))) < 1e-6 and abs(float(best_a.get("alpha_als", 0.0))) < 1e-6:
        if os.path.exists(OUT_PROFILE_JSON):
            with open(OUT_PROFILE_JSON) as f:
                sw = [r for r in json.load(f).get("sweep", []) if (r["alpha_moe"] != 0.0 or r["alpha_als"] != 0.0)]
            if sw:
                sw.sort(key=lambda r: (-r["dev_ok"], r["wt2_ppl"]))
                best_a = {"alpha_moe": sw[0]["alpha_moe"], "alpha_als": sw[0]["alpha_als"]}
                print(f"[Track A Note] Dev picked (0,0); testing strongest non-zero candidate {best_a}", flush=True)

    runs: Dict[str, object] = {}

    # 1. Base P=3
    res_base = _run_suite_eval(engine, False, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b)
    runs["base_p3"] = res_base
    print(f"[base_p3            ] {json.dumps(res_base)}", flush=True)

    # 2. Track A: SteerMoE + ALS (native 87 tok/s)
    orig_b = apply_steermoe(
        model, prof_ckpt["z_expert"], alpha_moe=float(best_a["alpha_moe"]),
        top_k_experts=int(prof_ckpt.get("top_k_experts", 16)),
        als_vec=prof_ckpt["v_als"], alpha_als=float(best_a["alpha_als"]),
    )
    try:
        res_a = _run_suite_eval(engine, False, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b)
        res_a["config"] = best_a
    finally:
        restore_steermoe(model, orig_b)
    runs["track_a_steermoe_als"] = res_a
    print(f"[track_a_steermoe   ] {json.dumps(res_a)}", flush=True)

    # 3. Track B: Goldilocks Router + Message-Input GRPO (native 87 tok/s)
    res_b = None
    if os.path.exists(args.router_pt):
        snap_b = apply_router_msg_delta(model, args.router_pt, scale=1.0)
        try:
            res_b = _run_suite_eval(engine, False, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b)
        finally:
            restore_router_msg_params(model, snap_b)
        runs["track_b_router_msg"] = res_b
        print(f"[track_b_router_msg ] {json.dumps(res_b)}", flush=True)

    # 4. Track C: Mid-Thought TIR on Base P=3
    res_c = _run_suite_eval(tir_runner, True, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b, ppl_cached=res_base["wt2_ppl"])
    runs["track_c_tir"] = res_c
    print(f"[track_c_tir        ] {json.dumps(res_c)}", flush=True)

    # 5. Combined Winner: best native (Track A vs Track B, or A+B if both beat base) + Track C TIR
    a_beats = res_a["combined_acc"] > res_base["combined_acc"]
    b_beats = (res_b is not None) and (res_b["combined_acc"] > res_base["combined_acc"])
    if a_beats and b_beats:
        winner_native = "track_ab"
        orig_w = apply_steermoe(
            model, prof_ckpt["z_expert"], alpha_moe=float(best_a["alpha_moe"]),
            top_k_experts=int(prof_ckpt.get("top_k_experts", 16)),
            als_vec=prof_ckpt["v_als"], alpha_als=float(best_a["alpha_als"]),
        )
        snap_w = apply_router_msg_delta(model, args.router_pt, scale=1.0)
        try:
            res_ab = _run_suite_eval(engine, False, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b)
            runs["track_ab_native"] = res_ab
            print(f"[track_ab_native    ] {json.dumps(res_ab)}", flush=True)
            res_comb = _run_suite_eval(tir_runner, True, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b, ppl_cached=res_ab["wt2_ppl"])
        finally:
            restore_router_msg_params(model, snap_w)
            restore_steermoe(model, orig_w)
    elif (res_b is not None) and (res_b["combined_acc"] >= res_a["combined_acc"]):
        winner_native = "track_b_router_msg"
        snap_w = apply_router_msg_delta(model, args.router_pt, scale=1.0)
        try:
            res_comb = _run_suite_eval(tir_runner, True, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b, ppl_cached=res_b["wt2_ppl"])
        finally:
            restore_router_msg_params(model, snap_w)
    else:
        winner_native = "track_a_steermoe_als"
        orig_w = apply_steermoe(
            model, prof_ckpt["z_expert"], alpha_moe=float(best_a["alpha_moe"]),
            top_k_experts=int(prof_ckpt.get("top_k_experts", 16)),
            als_vec=prof_ckpt["v_als"], alpha_als=float(best_a["alpha_als"]),
        )
        try:
            res_comb = _run_suite_eval(tir_runner, True, model, tokenizer, trace_tasks, gsm_items, wt_texts, suite_b, ppl_cached=res_a["wt2_ppl"])
        finally:
            restore_steermoe(model, orig_w)

    res_comb["native_backbone"] = winner_native
    runs["combined_winner"] = res_comb
    print(f"[combined_winner    ] {json.dumps(res_comb)}", flush=True)

    out_obj = {"model": CKPT_PATH, "runs": runs}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[SAVED CAMPAIGN] {args.out}", flush=True)


if __name__ == "__main__":
    main()
