#!/usr/bin/env python3
"""
Head-to-head production verification:
`Inkling-2-Mini v2 (P2_V4 + Hessian + Block-Schur-GPTQ)` vs `v1 (P2_G32)`.

Evaluates:
  1. Code PPL, MMLU-57, GSM8K-20, HumanEval-16 (`speculative=False` -> raw T=1 decode tok/s + quality)
  2. Production config (`speculative=True` T=5 verify + VAULT-8 12288 + FastKAN Recurrence Bridge alpha=0.75)
     on BOTH v2 and v1 for HumanEval-16 + long coding/reasoning throughput & accept rate.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from typing import Any, Dict

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES = os.path.join(ROOT, "pipelines")
BENCHMARKS = os.path.join(ROOT, "benchmarks")
for p in (ROOT, PIPELINES, BENCHMARKS):
    if p not in sys.path:
        sys.path.insert(0, p)

from bench_inkling2_abliteration_suite import (
    eval_mmlu,
    extract_gsm8k_num,
    extract_py_code,
    load_stratified_mmlu,
    run_humaneval_test,
)
from chat_inkling2_p2 import Inkling2GraphEngine, install_inkling2_fast_ops, parse_inkling_output
from exp_prime_v2_lab import EVAL_CODE_TEXT
from inkling_kan_bridge import InklingKANRecurrenceBridge
from prime_quant import load_prime_safetensors

MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"
CKPT_V2 = "/data/prime_quant_models/inkling2_mini_p2_v4_maxcomp.safetensors"
CKPT_V1 = "/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors"
KAN_PATH = "/data/prime_quant_models/inkling2_kan_bridge_reasoning.pt"
OUT_JSON = os.path.join(BENCHMARKS, "inkling2_v2_vs_v1_results.json")


def _load_ckpt(ckpt_path: str, cfg, attach_kan: bool = False):
    with torch.device("meta"):
        m = Inkling2LoopForConditionalGeneration(cfg)
    load_stats = load_prime_safetensors(m, ckpt_path, device="cuda", compute_dtype=torch.bfloat16)
    if attach_kan and os.path.exists(KAN_PATH):
        kb = InklingKANRecurrenceBridge(
            hidden_size=cfg.text_config.hidden_size,
            bottleneck_rank=256,
            grid_size=8,
            num_loop_passes=3,
            dtype=torch.bfloat16,
        )
        kb.load_state_dict(torch.load(KAN_PATH, map_location="cuda", weights_only=True))
        kb = kb.to(device="cuda", dtype=torch.bfloat16).eval()
        kb.runtime_scale = 0.75
        m.model.language_model._active_kan_bridge = kb
    return m, load_stats


def _bench_prod_spec_kan(name: str, ckpt_path: str, cfg, tok, he_16) -> Dict[str, Any]:
    m, stats = _load_ckpt(ckpt_path, cfg, attach_kan=True)
    eng = Inkling2GraphEngine(
        m, tok, max_cache_len=8192, vault_mode="auto", vault_budget=12288,
        kv_quant="int8", speculative=True, hip_kernels=True,
    )
    can_spec = eng._can_use_speculative()

    # Warmup graph capture on short prompt
    _, _, _, _ = eng.generate(
        [{"role": "user", "content": "Write a 3-line Python quicksort."}],
        max_new_tokens=96, max_thinking_tokens=32, reasoning_effort="none", temperature=0.0, loop_guard=True,
    )

    h_ok = 0
    he_tps = []
    he_spec_toks = 0
    he_total_toks = 0
    for row in he_16:
        raw, nt, tps, _ = eng.generate(
            [{"role": "user", "content": "Complete the following Python function. Return the complete, working function inside a single ```python code block.\n\n" f"```python\n{row['prompt']}```"}],
            max_new_tokens=360, max_thinking_tokens=64, min_answer_tokens=160,
            reasoning_effort="none", temperature=0.0, loop_guard=True,
        )
        he_total_toks += nt
        if tps > 0:
            he_tps.append(tps)
        spec_st = (eng.last_stats or {}).get("speculative", {})
        he_spec_toks += int(spec_st.get("spec_tokens", 0))
        _, ans = parse_inkling_output(raw)
        if run_humaneval_test(row["prompt"], extract_py_code(ans), row["test"], row["entry_point"]):
            h_ok += 1

    # Structured coding + reasoning throughput sanity check (repetitive tokens -> high spec hits)
    sanity_prompts = [
        "Refactor a Python class `CacheManager` with `get`, `set`, `evict`, and `clear` methods and type annotations.",
        "If a train leaves at 09:15 traveling at 72 km/h and covers 180 km, at what time does it arrive? Show steps and put the final time in \\boxed{}.",
    ]
    sanity_res = []
    for sp in sanity_prompts:
        raw, nt, tps, pms = eng.generate(
            [{"role": "user", "content": sp}],
            max_new_tokens=320, max_thinking_tokens=140, reasoning_effort="low", temperature=0.0, loop_guard=True,
        )
        thk, ans = parse_inkling_output(raw)
        sp_st = (eng.last_stats or {}).get("speculative", {})
        sanity_res.append({
            "tokens": nt,
            "tok_s": round(tps, 2),
            "prefill_ms": round(pms, 1),
            "spec_tokens": int(sp_st.get("spec_tokens", 0)),
            "ans_preview": ans[:220],
        })

    out = {
        "resident_vram_mb": stats.get("resident_vram_mb"),
        "file_mb": stats.get("file_mb"),
        "can_speculative": can_spec,
        "he16_spec_kan": f"{h_ok}/16",
        "he16_spec_tok_s": round(sum(he_tps) / max(len(he_tps), 1), 2),
        "he16_spec_tokens": he_spec_toks,
        "he16_total_tokens": he_total_toks,
        "sanity": sanity_res,
    }
    print(
        f"  [{name} PROD SPEC+KAN] can_spec={can_spec} | HE-16={out['he16_spec_kan']} | "
        f"HE tok/s={out['he16_spec_tok_s']:.2f} (spec={he_spec_toks}/{he_total_toks}) | "
        f"sanity tok/s={[s['tok_s'] for s in sanity_res]}",
        flush=True,
    )
    del eng, m
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    install_inkling2_fast_ops()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)

    mmlu_57 = load_stratified_mmlu(per_subject=1)
    gsm_20 = list(load_dataset("openai/gsm8k", "main", split="test"))[:20]
    he_16 = list(load_dataset("openai/openai_humaneval", split="test"))[:16]
    ppl_ids = tok(EVAL_CODE_TEXT, return_tensors="pt")["input_ids"].cuda()

    print("[1/3] Evaluating v2 (P2_V4 + Block-Schur-GPTQ) full quality + raw T=1 speed...", flush=True)
    m_v2, st_v2 = _load_ckpt(CKPT_V2, cfg, attach_kan=False)
    with torch.no_grad():
        o = m_v2(input_ids=ppl_ids[:, :-1], use_cache=False)
        loss_v2 = float(F.cross_entropy(o.logits[0].float(), ppl_ids[0, 1:].long()).item())
        ppl_v2 = math.exp(loss_v2)
    print(f"  [v2] Code PPL={ppl_v2:.4f} (loss={loss_v2:.4f}) | VRAM={st_v2['resident_vram_mb']} MB", flush=True)

    mmlu_acc, _, t_mmlu = eval_mmlu(m_v2, tok, mmlu_57)
    print(f"  [v2] MMLU-57={100.0 * mmlu_acc:.2f}% ({t_mmlu:.1f}s)", flush=True)

    eng_t1 = Inkling2GraphEngine(m_v2, tok, max_cache_len=1024, vault_mode="off", speculative=False, hip_kernels=True)
    g_ok, g_tps = 0, []
    for row in gsm_20:
        gt = extract_gsm8k_num(row["answer"])
        raw, nt, tps, _ = eng_t1.generate(
            [{"role": "user", "content": row["question"].strip() + "\nSolve step by step and put the final numerical answer inside \\boxed{}."}],
            max_new_tokens=512, max_thinking_tokens=220, min_answer_tokens=160,
            reasoning_effort="low", temperature=0.0, loop_guard=True,
        )
        if tps > 0:
            g_tps.append(tps)
        _, ans = parse_inkling_output(raw)
        if extract_gsm8k_num(ans) == gt:
            g_ok += 1
    avg_g_tps = sum(g_tps) / max(len(g_tps), 1)
    print(f"  [v2] GSM8K-20={g_ok}/20 ({avg_g_tps:.2f} tok/s)", flush=True)

    h_ok, h_tps = 0, []
    for row in he_16:
        raw, nt, tps, _ = eng_t1.generate(
            [{"role": "user", "content": "Complete the following Python function. Return the complete, working function inside a single ```python code block.\n\n" f"```python\n{row['prompt']}```"}],
            max_new_tokens=360, max_thinking_tokens=64, min_answer_tokens=160,
            reasoning_effort="none", temperature=0.0, loop_guard=True,
        )
        if tps > 0:
            h_tps.append(tps)
        _, ans = parse_inkling_output(raw)
        if run_humaneval_test(row["prompt"], extract_py_code(ans), row["test"], row["entry_point"]):
            h_ok += 1
    avg_h_tps = sum(h_tps) / max(len(h_tps), 1)
    print(f"  [v2] HumanEval-16={h_ok}/16 ({avg_h_tps:.2f} tok/s)", flush=True)
    del eng_t1, m_v2
    gc.collect()
    torch.cuda.empty_cache()

    print("[2/3] Benchmarking v2 Production (speculative=True + VAULT-8 + KAN bridge)...", flush=True)
    prod_v2 = _bench_prod_spec_kan("v2_p2_v4", CKPT_V2, cfg, tok, he_16)

    print("[3/3] Benchmarking v1 Production (speculative=True + VAULT-8 + KAN bridge)...", flush=True)
    prod_v1 = _bench_prod_spec_kan("v1_p2_g32", CKPT_V1, cfg, tok, he_16)

    summary = {
        "v2_p2_v4_quality_t1": {
            "ckpt": CKPT_V2,
            "file_mb": st_v2["file_mb"],
            "resident_vram_mb": st_v2["resident_vram_mb"],
            "ppl": round(ppl_v2, 4),
            "loss": round(loss_v2, 4),
            "mmlu_57_pct": round(100.0 * mmlu_acc, 2),
            "gsm8k_20": f"{g_ok}/20",
            "gsm8k_20_pct": round(100.0 * g_ok / 20.0, 1),
            "humaneval_16": f"{h_ok}/16",
            "humaneval_16_pct": round(100.0 * h_ok / 16.0, 1),
            "gsm_tok_s": round(avg_g_tps, 2),
            "he_tok_s": round(avg_h_tps, 2),
        },
        "v2_prod_spec_kan": prod_v2,
        "v1_prod_spec_kan": prod_v1,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved comparison JSON to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
