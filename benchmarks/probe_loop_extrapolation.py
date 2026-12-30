#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Zero-Shot Loop Extrapolation & Early-Exit Probe (Passes 1..6) on Inkling-2-Mini (`p3_loop12`)
=============================================================================================
Measures:
  Part A (`P = 1..6` on 10 WikiText-2 val passages, 192 tok):
    - WikiText-2 validation PPL
    - Mean next-token predictive entropy
    - Top-1 agreement vs native `P=3`
    - Loop-exit hidden-state L2 norm `||h_p||`, `cos(h_p, h_{p-1})`, relative delta `||h_p - h_{p-1}|| / ||h_{p-1}||`
  Part B (`P in {2, 3, 4, 5}` where PPL <= 50, on 12 unseen tasks: 6 code_trace + 6 GSM8K test):
    - Actual greedy generation accuracy & decode tok/s with `speculative=False`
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
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration
import transformers.models.inkling2_loop.modeling_inkling2_loop as mik

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from prime_quant import load_prime_safetensors
from chat_inkling2_p2 import Inkling2GraphEngine, install_inkling2_fast_ops, parse_inkling_output
from inkling_grad_utils import capture_original_inkling_ops, native_autograd_ops
from inkling_native_tune import chunked_lm_head_forward
from inkling_smart_engine import extract_numeric_answer
from verifiable_rl_tasks import _gen_trace_tasks

MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"
CKPT_PATH = "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors"
WIKITEXT_VAL_ARROW = "/data/huggingface_cache/datasets/Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-validation.arrow"
OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "loop_extrapolation_probe.json")


def _run_coda_logits(model, h_in: torch.Tensor, bs_in: torch.Tensor, causal_mask_mapping, relative_distance_mapping, position_ids, dtype):
    lm = model.model.language_model
    loop_end = int(lm.config.loop_layer_index_end)
    h, bs = h_in, bs_in
    for dl in lm.layers[loop_end:]:
        nh = dl(
            h, bs,
            attention_mask=causal_mask_mapping[dl.attention_type],
            relative_distance=relative_distance_mapping[dl.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=None, position_ids=position_ids,
        )
        if dl.is_block_boundary:
            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
        h = nh
    h_final = lm.final_input(bs, h)[0]
    h_final = lm.norm(h_final).to(dtype)
    lg = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_final[:, :-1, :], vocab_chunk=32768).float())
    return lg


@torch.no_grad()
def probe_part_a(model, tokenizer, wt_texts: List[str], max_loops: int = 6) -> Dict[int, Dict[str, float]]:
    capture_original_inkling_ops()
    lm = model.model.language_model
    loop_start = int(lm.config.loop_layer_index_start)
    loop_end = int(lm.config.loop_layer_index_end)

    stats: Dict[int, Dict[str, List[float]]] = {
        p: {"nll": [], "ent": [], "norm": [], "cos": [], "delta": []} for p in range(1, max_loops + 1)
    }
    agree_hits: Dict[int, int] = {p: 0 for p in range(1, max_loops + 1)}
    agree_tot = 0

    with native_autograd_ops():
        for txt in wt_texts:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
            if ids.shape[1] < 24:
                continue
            inputs_embeds = lm.embed_tokens(ids)
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            mask_kwargs = {
                "config": lm.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": None,
                "cache": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": mik.create_causal_mask(**mask_kwargs),
                "sliding_attention": mik.create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": mik.create_recurrent_attention_mask(**mask_kwargs),
            }
            relative_distance_mapping = {
                "full_attention": mik.get_relative_distance(inputs_embeds, None, is_sliding=False),
                "sliding_attention": mik.get_relative_distance(inputs_embeds, None, is_sliding=True),
            }

            # L0..L5 pre-loop
            h = inputs_embeds
            bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
            for dl in lm.layers[:loop_start]:
                nh = dl(
                    h, bs,
                    attention_mask=causal_mask_mapping[dl.attention_type],
                    relative_distance=relative_distance_mapping[dl.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None, position_ids=position_ids,
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

            pre_h, pre_bs = h, bs
            num_pre = pre_bs.shape[-2]
            targs = ids[:, 1:]

            prev_pass_h = None
            top1_by_p: Dict[int, torch.Tensor] = {}

            for p in range(1, max_loops + 1):
                if p == 1:
                    h_cur, bs_cur = pre_h, pre_bs
                    for dl in lm.layers[loop_start:loop_end]:
                        nh = dl(
                            h_cur, bs_cur,
                            attention_mask=causal_mask_mapping[dl.attention_type],
                            relative_distance=relative_distance_mapping[dl.attention_type],
                            conv_mask=causal_mask_mapping["linear_attention"],
                            cache=None, position_ids=position_ids,
                        )
                        if dl.is_block_boundary:
                            bs_cur = torch.cat([bs_cur, h_cur.unsqueeze(-2)], dim=-2)
                        h_cur = nh
                else:
                    prev_bs = bs_cur[..., num_pre + 1 :, :]
                    prev_h = h_cur
                    h_cur, bs_cur = pre_h, pre_bs
                    for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
                        messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
                        nh = dl(
                            h_cur, bs_cur, messages,
                            attention_mask=causal_mask_mapping[dl.attention_type],
                            relative_distance=relative_distance_mapping[dl.attention_type],
                            conv_mask=causal_mask_mapping["linear_attention"],
                            cache=None, position_ids=position_ids,
                        )
                        if dl.is_block_boundary:
                            bs_cur = torch.cat([bs_cur, h_cur.unsqueeze(-2)], dim=-2)
                        h_cur = nh

                # Hidden convergence metrics at loop exit
                hf = h_cur.float()
                stats[p]["norm"].append(float(hf.norm(dim=-1).mean().item()))
                if prev_pass_h is not None:
                    pf = prev_pass_h.float()
                    cos_v = F.cosine_similarity(hf.reshape(-1, hf.shape[-1]), pf.reshape(-1, pf.shape[-1]), dim=-1).mean()
                    rel_d = ((hf - pf).norm(dim=-1) / pf.norm(dim=-1).clamp_min(1e-6)).mean()
                    stats[p]["cos"].append(float(cos_v.item()))
                    stats[p]["delta"].append(float(rel_d.item()))
                prev_pass_h = h_cur.detach().clone()

                # Post-loop coda logits
                lg = _run_coda_logits(
                    model, h_cur, bs_cur, causal_mask_mapping, relative_distance_mapping, position_ids, inputs_embeds.dtype
                )
                lsm = F.log_softmax(lg, dim=-1)
                probs = lsm.exp()
                ent = -(probs * lsm).sum(dim=-1).mean()
                nll = F.nll_loss(lsm.reshape(-1, lsm.shape[-1]), targs.reshape(-1), reduction="mean")
                stats[p]["nll"].append(float(nll.item()))
                stats[p]["ent"].append(float(ent.item()))
                top1_by_p[p] = lg.argmax(dim=-1).detach().cpu()
                del lg, lsm, probs, ent, nll

            ref_top1 = top1_by_p[3]
            agree_tot += int(ref_top1.numel())
            for p in range(1, max_loops + 1):
                agree_hits[p] += int((top1_by_p[p] == ref_top1).sum().item())

    out: Dict[int, Dict[str, float]] = {}
    for p in range(1, max_loops + 1):
        s = stats[p]
        out[p] = {
            "wikitext2_ppl": round(math.exp(sum(s["nll"]) / len(s["nll"])), 4),
            "mean_entropy": round(sum(s["ent"]) / len(s["ent"]), 4),
            "h_norm": round(sum(s["norm"]) / len(s["norm"]), 2),
            "cos_prev": round(sum(s["cos"]) / len(s["cos"]), 5) if s["cos"] else None,
            "rel_delta": round(sum(s["delta"]) / len(s["delta"]), 5) if s["delta"] else None,
            "top1_agree_vs_p3": round(agree_hits[p] / max(1, agree_tot), 4),
        }
        print(f"[Part A P={p}] {out[p]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Zero-Shot Loop Extrapolation & Convergence Probe")
    ap.add_argument("--part-b-only", action="store_true", help="Skip Part A and merge Part B pass results into existing JSON.")
    ap.add_argument("--passes", type=str, default="2,3,4,5", help="Comma-separated pass counts for Part B.")
    args = ap.parse_args()
    pass_list = [int(x.strip()) for x in args.passes.split(",") if x.strip()]

    install_inkling2_fast_ops()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    torch.cuda.synchronize()

    existing = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            existing = json.load(f)

    if args.part_b_only and "part_a_passes_1_to_6" in existing:
        part_a = {int(k): v for k, v in existing["part_a_passes_1_to_6"].items()}
        part_b = {int(k): v for k, v in existing.get("part_b_generation", {}).items()}
    else:
        wt_ds = Dataset.from_file(WIKITEXT_VAL_ARROW)
        wt_texts = [r["text"].strip() for r in wt_ds if len(r["text"].strip()) >= 220][:10]
        part_a = probe_part_a(model, tokenizer, wt_texts, max_loops=max(6, max(pass_list)))
        part_b = {}
        gc.collect()
        torch.cuda.empty_cache()

    # Load 12 unseen generation tasks (6 code_trace seed=202612 + 6 GSM8K test)
    trace_tasks = _gen_trace_tasks(random.Random(202612), 6, "eval_trace")
    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*test.arrow", recursive=True))[0]
    gsm_ds = Dataset.from_file(gsm_arrow)
    stride = max(1, len(gsm_ds) // 40)
    gsm_items = []
    for i in range(6):
        row = gsm_ds[(i * stride) % len(gsm_ds)]
        gsm_items.append({"idx": i, "question": row["question"], "target": extract_numeric_answer(row["answer"])})

    for p in pass_list:
        ppl = float(part_a[p]["wikitext2_ppl"])
        if ppl > 50.0:
            print(f"[Part B P={p}] SKIPPED (WikiText-2 PPL={ppl} > 50.0 -> collapsed)", flush=True)
            part_b[p] = {"skipped": True, "reason": f"PPL={ppl} > 50.0"}
            continue

        model.model.language_model.config.loop_num_passes = p
        if hasattr(model.config, "text_config"):
            model.config.text_config.loop_num_passes = p

        engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)
        speeds: List[float] = []
        tr_ok, gsm_ok = 0, 0
        for t in trace_tasks:
            raw, _, tok_s, _ = engine.generate(
                t.prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=640, max_thinking_tokens=320, seed=42
            )
            speeds.append(float(tok_s))
            _, ans = parse_inkling_output(raw)
            if t.verify(ans if ans else raw):
                tr_ok += 1
        for g in gsm_items:
            prompt = g["question"] + "\nSolve step by step carefully and put your final number after ####."
            raw, _, tok_s, _ = engine.generate(
                prompt, reasoning_effort="medium", temperature=0.0, max_new_tokens=640, max_thinking_tokens=320, seed=42
            )
            speeds.append(float(tok_s))
            _, ans = parse_inkling_output(raw)
            pred = extract_numeric_answer(ans if ans else raw)
            if pred is not None and pred == g["target"]:
                gsm_ok += 1

        part_b[p] = {
            "skipped": False,
            "code_trace_6": f"{tr_ok}/6",
            "gsm8k_6": f"{gsm_ok}/6",
            "total_12": f"{tr_ok + gsm_ok}/12",
            "total_acc": round((tr_ok + gsm_ok) / 12.0, 4),
            "avg_tok_s": round(sum(speeds) / max(1, len(speeds)), 2),
        }
        print(f"[Part B P={p}] {part_b[p]}", flush=True)
        del engine
        gc.collect()
        torch.cuda.empty_cache()

    res = {"model": CKPT_PATH, "part_a_passes_1_to_6": part_a, "part_b_generation": part_b}
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
