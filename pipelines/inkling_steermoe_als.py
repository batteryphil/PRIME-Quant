#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Track A: SteerMoE (Contrastive Router Bias Steering) + ALS (Amortized Latent Steering)
========================================================================================
Zero-FLOP-overhead test-time steering for Inkling-2-Mini (26.4B MoE, 5.4B active):
  1. Mines paired winning-vs-failing trajectories on the SAME prompts (zero topic bias).
  2. Contrasts per-layer expert frequencies across all 24 x 128 experts (`z_expert`) and
     mean normalized post-norm hidden states (`v_als`).
  3. Applies top-K expert bias shifts in-place on `e_score_correction_bias` + optional
     `lm._active_als_vec`, running 100% inside the native `~87 tok/s` HIP graph.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from train_inkling_loop_rlf import evaluate_wikitext_ppl
from train_inkling_varloop_gate import CKPT_PATH, MODEL_DIR, WIKITEXT_VAL_ARROW, _encode_chat_prompt
from verifiable_rl_tasks import (
    VerifiableTask,
    _gen_logic_tasks,
    _gen_math_tasks,
    _gen_trace_tasks,
    _verify_int,
    _verify_py_literal,
    build_split,
)

OUT_PROFILE_PT = "/data/prime_quant_models/inkling2_steermoe_als.pt"
OUT_PROFILE_JSON = os.path.join(REPO_ROOT, "benchmarks", "steermoe_als_profile.json")


def build_medium_code_traces(rng: random.Random, n: int = 16, prefix: str = "med_trace") -> List[VerifiableTask]:
    """Generates medium-difficulty (3–5 line) stateful Python traces ideal for paired win/fail mining."""
    tasks: List[VerifiableTask] = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            nums = [rng.randint(1, 9) for _ in range(4)]
            code = (
                f"a = {nums}\n"
                f"res = []\n"
                f"for x in a:\n"
                f"    res.append(x * 2 if x % 2 == 0 else x + 3)\n"
                f"ans = sum(res)\n"
            )
            env: Dict[str, object] = {}
            exec(code, env)
            ans = int(env["ans"])
            prompt = f"Trace this Python code step by step:\n```python\n{code}```\nWhat is the exact integer value of `ans`?"
            verify = _verify_int(ans)
        elif kind == 1:
            x0, k = rng.randint(2, 9), rng.randint(3, 4)
            step = rng.randint(2, 5)
            code = (
                f"x = {x0}\n"
                f"s = 0\n"
                f"for i in range(1, {k + 1}):\n"
                f"    x = (x + i * {step}) % 17\n"
                f"    s += x\n"
            )
            env = {}
            exec(code, env)
            ans = int(env["s"])
            prompt = f"Trace this Python code step by step:\n```python\n{code}```\nWhat is the exact integer value of `s`?"
            verify = _verify_int(ans)
        else:
            vals = [rng.randint(1, 8) for _ in range(4)]
            code = (
                f"xs = {vals}\n"
                f"out = [xs[0]]\n"
                f"for v in xs[1:]:\n"
                f"    out.append(out[-1] + v if v > out[-1] else out[-1] - 1)\n"
            )
            env = {}
            exec(code, env)
            ans = env["out"]
            prompt = f"Trace this Python code step by step:\n```python\n{code}```\nWhat is `out`? Output the Python list `[...]`."
            verify = _verify_py_literal(ans)
        tasks.append(VerifiableTask(f"{prefix}_{i}", "code_trace", prompt, str(ans), verify))
    return tasks


def mask_topk_expert_delta(z_expert: torch.Tensor, top_k_experts: int = 16) -> torch.Tensor:
    """Keeps only the `top_k_experts` largest-magnitude shifts per layer cleanly."""
    if top_k_experts <= 0 or top_k_experts >= z_expert.shape[-1]:
        return z_expert.clone()
    out = torch.zeros_like(z_expert)
    idx = torch.topk(z_expert.abs(), int(top_k_experts), dim=-1).indices
    out.scatter_(-1, idx, z_expert.gather(-1, idx))
    return out


def apply_steermoe(
    model,
    z_expert: Optional[torch.Tensor],
    alpha_moe: float,
    top_k_experts: int = 16,
    als_vec: Optional[torch.Tensor] = None,
    alpha_als: float = 0.0,
) -> Dict[int, torch.Tensor]:
    """
    Applies sparse per-layer `e_score_correction_bias` deltas and optional `lm._active_als_vec`
    with exact O(1) snapshot restoration via `restore_steermoe()`.
    """
    lm = model.model.language_model
    orig_biases: Dict[int, torch.Tensor] = {}
    for l_idx, layer in enumerate(lm.layers):
        bias = layer.mlp.gate.e_score_correction_bias
        orig_biases[l_idx] = bias.detach().clone()

    if z_expert is not None and abs(float(alpha_moe)) > 1e-12:
        masked = mask_topk_expert_delta(z_expert.float(), top_k_experts=top_k_experts)
        with torch.no_grad():
            for l_idx, layer in enumerate(lm.layers):
                bias = layer.mlp.gate.e_score_correction_bias
                delta = (float(alpha_moe) * masked[l_idx]).to(device=bias.device, dtype=bias.dtype)
                bias.add_(delta)

    if als_vec is not None and abs(float(alpha_als)) > 1e-12:
        dev = orig_biases[0].device
        lm._active_als_vec = (float(alpha_als) * als_vec).to(device=dev, dtype=torch.bfloat16)
    else:
        lm._active_als_vec = None
    return orig_biases


def restore_steermoe(model, orig_biases: Dict[int, torch.Tensor]) -> None:
    lm = model.model.language_model
    with torch.no_grad():
        for l_idx, saved in orig_biases.items():
            lm.layers[l_idx].mlp.gate.e_score_correction_bias.copy_(saved)
    lm._active_als_vec = None


def build_disjoint_profile_pool() -> List[VerifiableTask]:
    tr_split = build_split("train")
    tr_math = [t for t in tr_split if t.category == "math_mod"][:6]
    tr_logic = [t for t in tr_split if t.category == "logic_trap"][:6]
    med_trace = build_medium_code_traces(random.Random(77777), 16, prefix="prof_med")
    hard_trace = _gen_trace_tasks(random.Random(88888), 8, prefix="prof_hard")

    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*train.arrow", recursive=True))[0]
    gsm_tr = Dataset.from_file(gsm_arrow)
    tr_gsm: List[VerifiableTask] = []
    for i in range(1500, 1550):
        row = gsm_tr[i]
        if len(row["answer"].splitlines()) < 4:
            continue
        tgt = extract_numeric_answer(row["answer"])
        if tgt is None:
            continue
        prompt = row["question"] + "\nSolve step by step carefully and put your final number after ####."
        tr_gsm.append(VerifiableTask(f"prof_gsm_{i}", "math_gsm", prompt, tgt, lambda a, _t=tgt: extract_numeric_answer(a) == _t))
        if len(tr_gsm) >= 8:
            break

    pool: List[VerifiableTask] = []
    for k in range(16):
        for b in (med_trace, tr_math, tr_logic, tr_gsm, hard_trace):
            if k < len(b):
                pool.append(b[k])
    return pool


def _build_dev_tasks() -> List[VerifiableTask]:
    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*train.arrow", recursive=True))[0]
    gsm_tr = Dataset.from_file(gsm_arrow)
    rng_dev = random.Random(71717)
    dev_tasks = (
        _gen_trace_tasks(random.Random(61616), 8, "dev_trace")
        + _gen_math_tasks(rng_dev, 3, "dev_math")
        + _gen_logic_tasks(rng_dev, 3, "dev_logic")
    )
    for i in range(2200, 2240):
        row = gsm_tr[i]
        tgt = extract_numeric_answer(row["answer"])
        if tgt is None:
            continue
        prompt = row["question"] + "\nSolve step by step carefully and put your final number after ####."
        dev_tasks.append(VerifiableTask(f"dev_gsm_{i}", "math_gsm", prompt, tgt, lambda a, _t=tgt: extract_numeric_answer(a) == _t))
        if len(dev_tasks) >= 18:
            break
    return dev_tasks[:18]


@torch.no_grad()
def _collect_trajectory_stats(
    model,
    seq_ids: torch.LongTensor,
    p_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Runs one clean eager forward over `seq_ids [1, T]` and returns:
      - `freq`: `[24, 128]` normalized per-expert selection frequency over response tokens `[p_len-1 : T-1]`
      - `h_mean`: `[H]` mean normalized hidden state over response tokens
    """
    lm = model.model.language_model
    L = len(lm.layers)
    E = int(lm.layers[0].mlp.gate.num_experts)
    T = int(seq_ids.shape[1])
    s0 = max(0, p_len - 1)
    s1 = T - 1

    counts = torch.zeros((L, E), dtype=torch.float32)
    pass_hits = [0] * L
    handles = []

    def _make_hook(li: int):
        def _hk(_mod, _inp, out):
            # Inkling2LoopTopKRouter returns (logits, weights, indices)
            indices = out[2]
            if indices.shape[0] == T and s1 > s0:
                resp_idx = indices[s0:s1].reshape(-1).detach().cpu()
                bc = torch.bincount(resp_idx, minlength=E).float()
                counts[li] += bc
                pass_hits[li] += 1
        return _hk

    for li, layer in enumerate(lm.layers):
        handles.append(layer.mlp.gate.register_forward_hook(_make_hook(li)))

    try:
        with native_autograd_ops():
            out, _ = run_text_model_with_grafts(lm, input_ids=seq_ids.to("cuda"), checkpoint_layers=False)
    finally:
        for h in handles:
            h.remove()

    n_tok = max(1, s1 - s0)
    top_k = float(lm.layers[0].mlp.gate.top_k)
    for li in range(L):
        denom = float(max(1, pass_hits[li]) * n_tok) * top_k
        counts[li] /= denom

    h_mean = out.last_hidden_state[0, s0:s1, :].float().mean(dim=0).cpu()
    return counts, h_mean


def profile_steermoe_als(
    model,
    tokenizer,
    engine: Inkling2GraphEngine,
    pool: List[VerifiableTask],
    max_profile_min: float = 4.5,
) -> Dict[str, object]:
    win_seqs: List[Tuple[torch.LongTensor, int]] = []
    fail_seqs: List[Tuple[torch.LongTensor, int]] = []
    paired_tasks = 0
    cat_paired: Counter = Counter()

    t0 = time.time()
    for idx, t in enumerate(pool):
        if (time.time() - t0) / 60.0 >= max_profile_min:
            break
        p_ids = _encode_chat_prompt(tokenizer, t.prompt, effort="medium")
        if len(p_ids) > 220:
            continue
        w_list, f_list = [], []
        for k in range(4):
            raw, _, _, _ = engine.generate(
                t.prompt, reasoning_effort="medium", temperature=0.75, top_p=0.95,
                max_new_tokens=384, max_thinking_tokens=192, seed=5100 + idx * 10 + k,
            )
            g_ids = list(engine._last_gen_ids)
            _, ans = parse_inkling_output(raw)
            ok = t.verify(ans if ans else raw)
            seq = torch.tensor(p_ids + g_ids, dtype=torch.long).unsqueeze(0)
            if seq.shape[1] - len(p_ids) >= 6:
                (w_list if ok else f_list).append((seq, len(p_ids)))
        if w_list and f_list:
            paired_tasks += 1
            cat_paired[t.category] += 1
            win_seqs.extend(w_list[:2])
            fail_seqs.extend(f_list[:2])
        if paired_tasks >= 14:
            break

    print(f"[Profile Mining] paired_tasks={paired_tasks} ({dict(cat_paired)}) | wins={len(win_seqs)} fails={len(fail_seqs)}", flush=True)
    if not win_seqs or not fail_seqs:
        lm = model.model.language_model
        L, E = len(lm.layers), int(lm.layers[0].mlp.gate.num_experts)
        H = int(lm.config.hidden_size)
        return {
            "z_expert": torch.zeros((L, E), dtype=torch.float32),
            "v_als": torch.zeros(H, dtype=torch.float32),
            "paired_tasks": 0,
            "wins": 0,
            "fails": 0,
            "cat_paired": {},
        }

    w_freqs, w_hs = [], []
    for seq, pl in win_seqs:
        fr, hm = _collect_trajectory_stats(model, seq, pl)
        w_freqs.append(fr)
        w_hs.append(hm)
    f_freqs, f_hs = [], []
    for seq, pl in fail_seqs:
        fr, hm = _collect_trajectory_stats(model, seq, pl)
        f_freqs.append(fr)
        f_hs.append(hm)

    wf = torch.stack(w_freqs, dim=0)
    ff = torch.stack(f_freqs, dim=0)
    diff = wf.mean(dim=0) - ff.mean(dim=0)
    pooled_std = torch.sqrt(0.5 * (wf.var(dim=0, unbiased=False) + ff.var(dim=0, unbiased=False)) + 1e-8)
    z_expert = (diff / (pooled_std + 1e-4)).clamp(-2.5, 2.5)

    v_als = torch.stack(w_hs, dim=0).mean(dim=0) - torch.stack(f_hs, dim=0).mean(dim=0)
    v_als = v_als / (v_als.norm() + 1e-6)

    return {
        "z_expert": z_expert,
        "v_als": v_als,
        "paired_tasks": paired_tasks,
        "wins": len(win_seqs),
        "fails": len(fail_seqs),
        "cat_paired": dict(cat_paired),
    }


@torch.no_grad()
def _eval_dev_suite(engine: Inkling2GraphEngine, tasks: List[VerifiableTask]) -> int:
    ok = 0
    for t in tasks:
        raw, _, _, _ = engine.generate(
            t.prompt, reasoning_effort="medium", temperature=0.0,
            max_new_tokens=512, max_thinking_tokens=256, seed=42,
        )
        _, ans = parse_inkling_output(raw)
        if t.verify(ans if ans else raw):
            ok += 1
    return ok


def main():
    ap = argparse.ArgumentParser(description="Track A: Profile & Dev-Calibrate SteerMoE + ALS on Inkling-2-Mini")
    ap.add_argument("--top-k-experts", type=int, default=16)
    ap.add_argument("--max-profile-min", type=float, default=4.5)
    ap.add_argument("--out-pt", type=str, default=OUT_PROFILE_PT)
    ap.add_argument("--out-json", type=str, default=OUT_PROFILE_JSON)
    args = ap.parse_args()

    t0 = time.time()
    install_inkling2_fast_ops()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    model.eval()
    torch.cuda.synchronize()

    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)
    pool = build_disjoint_profile_pool()
    prof = profile_steermoe_als(model, tokenizer, engine, pool, max_profile_min=args.max_profile_min)

    wt_val = [r["text"].strip() for r in Dataset.from_file(WIKITEXT_VAL_ARROW) if len(r["text"].strip()) >= 220][:10]
    dev_tasks = _build_dev_tasks()

    grid = [
        (0.0, 0.0),
        (0.08, 0.0),
        (0.18, 0.0),
        (0.35, 0.0),
        (0.0, 0.25),
        (0.18, 0.25),
        (0.18, 0.45),
    ]
    sweep_rows = []
    best_cfg = {"alpha_moe": 0.0, "alpha_als": 0.0, "dev_ok": -1, "wt2_ppl": 1e9}

    for a_moe, a_als in grid:
        orig = apply_steermoe(
            model,
            prof["z_expert"],
            alpha_moe=a_moe,
            top_k_experts=args.top_k_experts,
            als_vec=prof["v_als"],
            alpha_als=a_als,
        )
        try:
            dev_ok = _eval_dev_suite(engine, dev_tasks)
            # Check WT2 PPL via ALS hook inside evaluate_wikitext_ppl? Let's pass lm._active_als_vec through run_text_model_with_grafts
            # Note: evaluate_wikitext_ppl evaluates with rlf=None using _forward_rlf_hidden, so compute WT2 directly with run_text_model_with_grafts!
            nlls = []
            lm = model.model.language_model
            als_t = getattr(lm, "_active_als_vec", None)
            with native_autograd_ops():
                for txt in wt_val:
                    ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
                    if ids.shape[1] < 24:
                        continue
                    out_w, _ = run_text_model_with_grafts(lm, input_ids=ids, checkpoint_layers=False, als_vec=als_t)
                    h_w = out_w.last_hidden_state[:, :-1, :]
                    lg_w = model.logit_softcap(model.lm_head(h_w).float())
                    nll = -torch.nn.functional.log_softmax(lg_w, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
                    nlls.append(nll.flatten().cpu())
            ppl = float(torch.exp(torch.cat(nlls).mean()).item())
        finally:
            restore_steermoe(model, orig)

        row = {"alpha_moe": a_moe, "alpha_als": a_als, "dev_ok": dev_ok, "dev_tot": len(dev_tasks), "wt2_ppl": round(ppl, 4)}
        sweep_rows.append(row)
        print(f"[SteerMoE+ALS Sweep] {row}", flush=True)
        if (dev_ok > best_cfg["dev_ok"]) or (dev_ok == best_cfg["dev_ok"] and ppl < best_cfg["wt2_ppl"]):
            best_cfg = {"alpha_moe": a_moe, "alpha_als": a_als, "dev_ok": dev_ok, "wt2_ppl": round(ppl, 4)}

    torch.save(
        {
            "z_expert": prof["z_expert"],
            "v_als": prof["v_als"],
            "top_k_experts": args.top_k_experts,
            "best_cfg": best_cfg,
            "paired_tasks": prof["paired_tasks"],
            "wins": prof["wins"],
            "fails": prof["fails"],
            "cat_paired": prof["cat_paired"],
        },
        args.out_pt,
    )
    out_summary = {
        "profile_path": args.out_pt,
        "paired_tasks": prof["paired_tasks"],
        "wins": prof["wins"],
        "fails": prof["fails"],
        "cat_paired": prof["cat_paired"],
        "top_k_experts": args.top_k_experts,
        "best_cfg": best_cfg,
        "sweep": sweep_rows,
        "wall_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"[DONE] best={best_cfg} saved={args.out_pt} json={args.out_json} wall={out_summary['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
