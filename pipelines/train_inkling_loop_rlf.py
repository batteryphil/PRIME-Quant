#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Two-Stage Trainer for `ExternalLoopRLF` (Loops 1 -> 2 -> 3 -> Coda)
====================================================================
Stage 1: Focal Hard-Token Refinement + Schulman KL Retention on `inkling2_rft_traces.jsonl` + WikiText-2
Stage 2: Outcome-Verified GRPO across interleaved disjoint `gsm8k` / `math_mod` / `logic_trap` / `code_trace`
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
from typing import Dict, List, Optional, Tuple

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
from inkling_grad_utils import _call_layer_maybe_ckpt, capture_original_inkling_ops, native_autograd_ops
from inkling_loop_rlf import ExternalLoopRLF, load_loop_rlf, save_loop_rlf
from inkling_native_tune import chunked_lm_head_forward
from inkling_smart_engine import extract_numeric_answer
from train_inkling_varloop_gate import (
    CKPT_PATH,
    MODEL_DIR,
    TRACES_PATH,
    WIKITEXT_TR_ARROW,
    WIKITEXT_VAL_ARROW,
    _encode_chat_prompt,
)
from verifiable_rl_tasks import VerifiableTask, _gen_logic_tasks, _gen_math_tasks, _gen_trace_tasks, build_split

OUT_S1 = "/data/prime_quant_models/inkling2_loop_rlf_s1.pt"
OUT_BEST = "/data/prime_quant_models/inkling2_loop_rlf_best.pt"
OUT_LOG = os.path.join(REPO_ROOT, "benchmarks", "loop_rlf_train_log.json")


def _forward_rlf_hidden(
    model: Inkling2LoopForConditionalGeneration,
    rlf: Optional[ExternalLoopRLF],
    input_ids: torch.LongTensor,
    checkpoint_layers: bool = True,
    logits_slice: Optional[slice] = None,
) -> torch.Tensor:
    """
    Runs `L0..L5` + `Pass 1` inside `torch.no_grad()`, then runs Passes `2 & 3` + `L18..L23` coda
    with `rlf` between Loops `1->2`, `2->3`, `3->Coda` (returning `[1, C, H]` before `lm_head`).
    """
    capture_original_inkling_ops()
    lm = model.model.language_model
    inputs_embeds = lm.embed_tokens(input_ids).detach()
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

    loop_start = int(lm.config.loop_layer_index_start)
    loop_end = int(lm.config.loop_layer_index_end)
    native_passes = int(getattr(lm.config, "loop_num_passes", 3))

    with torch.no_grad():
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

        for dl in lm.layers[loop_start:loop_end]:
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

    pre_h = pre_h.detach()
    pre_bs = pre_bs.detach()
    _rlf_prev_h = pre_h if rlf is not None else None
    _rlf_z = rlf.init_state(_rlf_prev_h) if rlf is not None else None
    prev_bs = bs[..., num_pre + 1 :, :].detach()
    prev_h = h.detach()

    for loop_idx in range(1, native_passes):
        if loop_idx > 1:
            prev_bs = bs[..., num_pre + 1 :, :]
            prev_h = h
        if rlf is not None:
            prev_h, _rlf_z = rlf.step(loop_idx - 1, prev_h, _rlf_prev_h, _rlf_z)
            _rlf_prev_h = prev_h
        h, bs = pre_h, pre_bs
        for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
            messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
            nh = _call_layer_maybe_ckpt(
                dl, h, bs, messages,
                causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
                checkpoint=checkpoint_layers, extra_kwargs={},
            )
            if dl.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = nh

    if rlf is not None:
        h, _rlf_z = rlf.step(native_passes - 1, h, _rlf_prev_h, _rlf_z)

    for dl in lm.layers[loop_end:]:
        nh = _call_layer_maybe_ckpt(
            dl, h, bs, None,
            causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
            checkpoint=checkpoint_layers, extra_kwargs={},
        )
        if dl.is_block_boundary:
            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
        h = nh

    h = lm.final_input(bs, h)[0]
    h = lm.norm(h).to(inputs_embeds.dtype)
    if logits_slice is not None:
        h = h[:, logits_slice, :]
    return h


def _stage1_step(
    model: Inkling2LoopForConditionalGeneration,
    rlf: ExternalLoopRLF,
    seq_ids: torch.LongTensor,
    prompt_len: int,
    is_wikitext: bool,
    chunk_tokens: int = 32,
) -> Dict[str, float]:
    T = int(seq_ids.shape[1])
    start_pos = 0 if is_wikitext else max(0, prompt_len - 1)
    C = T - 1 - start_pos
    if C <= 1:
        return {"ce": 0.0, "kl": 0.0}

    targets = seq_ids[:, start_pos + 1 :]
    resp_slice = slice(start_pos, T - 1)
    inv_c = 1.0 / float(C)

    with native_autograd_ops():
        with torch.no_grad():
            h_base = _forward_rlf_hidden(model, None, seq_ids, checkpoint_layers=False, logits_slice=resp_slice)
        h_rlf = _forward_rlf_hidden(model, rlf, seq_ids, checkpoint_layers=True, logits_slice=resp_slice)
        grad_h = torch.zeros_like(h_rlf)

        tot_ce, tot_kl = 0.0, 0.0
        for t0 in range(0, C, chunk_tokens):
            t1 = min(t0 + chunk_tokens, C)
            tc = targets[:, t0:t1]
            with torch.no_grad():
                lg_b = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_base[:, t0:t1, :], vocab_chunk=32768).float())
                lsm_b = F.log_softmax(lg_b, dim=-1)
                lp_b = lsm_b.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
                prob_b = lp_b.exp()
                del lg_b, lsm_b

            hc = h_rlf[:, t0:t1, :].detach().requires_grad_(True)
            lg_r = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc, vocab_chunk=32768).float())
            lsm_r = F.log_softmax(lg_r, dim=-1)
            lp_r = lsm_r.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
            diff = (lp_b - lp_r).clamp(-10.0, 10.0)
            kl_sum = (torch.exp(diff) - diff - 1.0).sum()
            if is_wikitext:
                ce_sum = -lp_r.sum()
                loss = (0.10 * ce_sum + 0.35 * kl_sum) * inv_c
            else:
                w_foc = (1.0 - prob_b.detach()).pow(1.5).clamp(0.15, 1.0)
                ce_sum = (w_foc * (-lp_r)).sum()
                loss = (ce_sum + 0.08 * kl_sum) * inv_c
            loss.backward()
            grad_h[:, t0:t1, :].copy_(hc.grad)
            tot_ce += float((-lp_r).sum().item())
            tot_kl += float(kl_sum.item())
            del lg_r, lsm_r, lp_r, diff, kl_sum, ce_sum, loss, hc, lp_b, prob_b

        torch.autograd.backward([h_rlf], [grad_h])
        del h_base, h_rlf, grad_h

    return {"ce": tot_ce * inv_c, "kl": tot_kl * inv_c}


def _grpo_step(
    model: Inkling2LoopForConditionalGeneration,
    rlf: ExternalLoopRLF,
    rollouts: List[Tuple[torch.LongTensor, int, float]],
    advs: List[float],
    kl_beta: float = 0.05,
    chunk_tokens: int = 32,
) -> Dict[str, float]:
    nz = [
        (seq_ids, p_len, adv)
        for (seq_ids, p_len, _), adv in zip(rollouts, advs)
        if abs(adv) > 1e-4 and int(seq_ids.shape[1]) <= 560
    ]
    if not nz:
        return {"pg_loss": 0.0, "kl": 0.0}
    inv_g = 1.0 / float(len(nz))
    tot_pg, tot_kl = 0.0, 0.0

    gc.collect()
    torch.cuda.empty_cache()

    with native_autograd_ops():
        for seq_cpu, p_len, adv in nz:
            seq_ids = seq_cpu.to("cuda")
            T = int(seq_ids.shape[1])
            start_pos = max(0, p_len - 1)
            C = T - 1 - start_pos
            if C <= 1:
                continue
            targets = seq_ids[:, start_pos + 1 :]
            resp_slice = slice(start_pos, T - 1)
            inv_c = 1.0 / float(C)

            # 1) Compute frozen base P=3 chunk log-probs and free h_base BEFORE h_rlf backward graph
            lp_b_chunks: List[torch.Tensor] = []
            with torch.no_grad():
                h_base = _forward_rlf_hidden(model, None, seq_ids, checkpoint_layers=False, logits_slice=resp_slice)
                for t0 in range(0, C, chunk_tokens):
                    t1 = min(t0 + chunk_tokens, C)
                    tc = targets[:, t0:t1]
                    lg_b = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_base[:, t0:t1, :], vocab_chunk=32768).float())
                    lsm_b = F.log_softmax(lg_b, dim=-1)
                    lp_b_chunks.append(lsm_b.gather(-1, tc.unsqueeze(-1)).squeeze(-1).detach())
                    del lg_b, lsm_b
                del h_base
            torch.cuda.empty_cache()

            # 2) Forward & backward through ExternalLoopRLF + checkpointed Passes 2..3 + Coda
            h_rlf = _forward_rlf_hidden(model, rlf, seq_ids, checkpoint_layers=True, logits_slice=resp_slice)
            grad_h = torch.zeros_like(h_rlf)

            for ci, t0 in enumerate(range(0, C, chunk_tokens)):
                t1 = min(t0 + chunk_tokens, C)
                tc = targets[:, t0:t1]
                lp_b = lp_b_chunks[ci]

                hc = h_rlf[:, t0:t1, :].detach().requires_grad_(True)
                lg_r = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc, vocab_chunk=32768).float())
                lsm_r = F.log_softmax(lg_r, dim=-1)
                lp_r = lsm_r.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
                diff = (lp_b - lp_r).clamp(-10.0, 10.0)
                kl_sum = (torch.exp(diff) - diff - 1.0).sum()
                pg_sum = -(float(adv) * lp_r).sum()
                loss = (pg_sum + kl_beta * kl_sum) * inv_c * inv_g
                loss.backward()
                grad_h[:, t0:t1, :].copy_(hc.grad)
                tot_pg += float(pg_sum.item()) * inv_c * inv_g
                tot_kl += float(kl_sum.item()) * inv_c * inv_g
                del lg_r, lsm_r, lp_r, diff, kl_sum, pg_sum, loss, hc, lp_b

            torch.cuda.empty_cache()
            torch.autograd.backward([h_rlf], [grad_h])
            del h_rlf, grad_h, lp_b_chunks, seq_ids, targets
            gc.collect()
            torch.cuda.empty_cache()

    return {"pg_loss": tot_pg, "kl": tot_kl}


@torch.no_grad()
def evaluate_wikitext_ppl(
    model: Inkling2LoopForConditionalGeneration,
    rlf: Optional[ExternalLoopRLF],
    tokenizer,
    wt_val: List[str],
) -> float:
    nlls: List[torch.Tensor] = []
    if rlf is not None:
        rlf.eval()
    with native_autograd_ops():
        for txt in wt_val:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
            if ids.shape[1] < 24:
                continue
            targs = ids[:, 1:]
            h = _forward_rlf_hidden(model, rlf, ids, checkpoint_layers=False, logits_slice=slice(0, -1))
            C = int(targs.shape[1])
            for t0 in range(0, C, 32):
                t1 = min(t0 + 32, C)
                lg = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h[:, t0:t1, :], vocab_chunk=32768).float())
                lsm = F.log_softmax(lg, dim=-1)
                nll = -lsm.gather(-1, targs[:, t0:t1].unsqueeze(-1)).squeeze(-1)
                nlls.append(nll.flatten().cpu())
    return float(torch.exp(torch.cat(nlls).mean()).item())


def _load_stage1_traces(max_seq_len: int = 448) -> List[Dict[str, object]]:
    traces: List[Dict[str, object]] = []
    if os.path.exists(TRACES_PATH):
        with open(TRACES_PATH) as f:
            for ln in f:
                if not ln.strip():
                    continue
                tr = json.loads(ln)
                ids = tr.get("ids", [])
                p_len = int(tr.get("p_len", 0))
                if 16 <= len(ids) <= max_seq_len and len(ids) - p_len >= 6:
                    traces.append(tr)
    return traces


def _build_grpo_and_dev_tasks() -> Tuple[List[VerifiableTask], List[VerifiableTask]]:
    # Interleaved disjoint train tasks across all 4 reasoning categories
    tr_split = [t for t in build_split("train") if t.category != "code_write"]
    by_cat: Dict[str, List[VerifiableTask]] = {"math_mod": [], "logic_trap": [], "code_trace": [], "math_gsm": []}
    for t in tr_split:
        by_cat[t.category].append(t)

    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*train.arrow", recursive=True))[0]
    gsm_tr = Dataset.from_file(gsm_arrow)
    for i in range(1500, 1580):
        row = gsm_tr[i]
        if len(row["answer"].splitlines()) < 4:
            continue
        tgt = extract_numeric_answer(row["answer"])
        if tgt is None:
            continue
        prompt = row["question"] + "\nSolve step by step carefully and put your final number after ####."
        by_cat["math_gsm"].append(VerifiableTask(f"rlf_gsm_{i}", "math_gsm", prompt, tgt, lambda a, _t=tgt: extract_numeric_answer(a) == _t))
        if len(by_cat["math_gsm"]) >= 16:
            break

    grpo_tasks: List[VerifiableTask] = []
    for k in range(16):
        for cat in ("math_gsm", "math_mod", "logic_trap", "code_trace"):
            if k < len(by_cat[cat]):
                grpo_tasks.append(by_cat[cat][k])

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
    return grpo_tasks, dev_tasks[:18]


@torch.no_grad()
def _eval_dev(engine: Inkling2GraphEngine, lm, rlf: Optional[ExternalLoopRLF], tasks: List[VerifiableTask]) -> Tuple[int, int]:
    if rlf is not None:
        rlf.eval()
    lm._active_loop_rlf = rlf
    ok = 0
    for t in tasks:
        raw, _, _, _ = engine.generate(
            t.prompt, reasoning_effort="medium", temperature=0.0,
            max_new_tokens=512, max_thinking_tokens=256, seed=42,
        )
        _, ans = parse_inkling_output(raw)
        if t.verify(ans if ans else raw):
            ok += 1
    lm._active_loop_rlf = None
    return ok, len(tasks)


def main():
    ap = argparse.ArgumentParser(description="Train ExternalLoopRLF (Stage 1 Focal RFT + Stage 2 Outcome GRPO)")
    ap.add_argument("--resume-s1", type=str, default=None)
    ap.add_argument("--grpo-only", action="store_true", help="Skip Stage 1 and run pure on-policy GRPO from zero-init")
    ap.add_argument("--s1-epochs", type=int, default=3)
    ap.add_argument("--grpo-g", type=int, default=6)
    ap.add_argument("--grpo-lr", type=float, default=2.0e-4)
    ap.add_argument("--max-grpo-min", type=float, default=7.5)
    ap.add_argument("--out-s1", type=str, default=OUT_S1)
    ap.add_argument("--out-best", type=str, default=OUT_BEST)
    ap.add_argument("--out-log", type=str, default=OUT_LOG)
    args = ap.parse_args()

    t0 = time.time()
    install_inkling2_fast_ops()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.synchronize()
    lm = model.model.language_model

    wt_val = [r["text"].strip() for r in Dataset.from_file(WIKITEXT_VAL_ARROW) if len(r["text"].strip()) >= 220][:10]
    ppl_base = evaluate_wikitext_ppl(model, None, tokenizer, wt_val)
    print(f"[Baseline WT2 PPL] {ppl_base:.4f}", flush=True)

    s1_history = []
    if args.grpo_only:
        print("[GRPO-Only] Initializing fresh zero-init ExternalLoopRLF (exact base parity at step 0)", flush=True)
        rlf = ExternalLoopRLF(
            hidden_size=int(model.config.text_config.hidden_size),
            d_rlf=256,
            grid_size=8,
            num_passes=int(model.config.text_config.loop_num_passes),
        ).to(device="cuda", dtype=torch.float32)
        ppl_s1 = ppl_base
    elif args.resume_s1:
        print(f"[Resume S1] {args.resume_s1}", flush=True)
        rlf, _ = load_loop_rlf(args.resume_s1, device="cuda", dtype=torch.float32)
        ppl_s1 = evaluate_wikitext_ppl(model, rlf, tokenizer, wt_val)
    else:
        rlf = ExternalLoopRLF(
            hidden_size=int(model.config.text_config.hidden_size),
            d_rlf=256,
            grid_size=8,
            num_passes=int(model.config.text_config.loop_num_passes),
        ).to(device="cuda", dtype=torch.float32)

        traces = _load_stage1_traces(max_seq_len=448)
        wt_tr = [r["text"].strip() for r in Dataset.from_file(WIKITEXT_TR_ARROW) if len(r["text"].strip()) >= 220][:12]
        train_items: List[Tuple[torch.LongTensor, int, bool]] = []
        for tr in traces:
            train_items.append((torch.tensor(tr["ids"], dtype=torch.long).unsqueeze(0), int(tr["p_len"]), False))
        for txt in wt_tr:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192]
            if ids.shape[1] >= 24:
                train_items.append((ids, 0, True))
        print(f"[Stage 1 Corpus] {len(traces)} traces + {len(wt_tr)} WT2 = {len(train_items)} sequences", flush=True)

        opt = torch.optim.AdamW(rlf.parameters(), lr=4.0e-4, weight_decay=0.01)
        rng = random.Random(2026)
        rlf.train()
        for ep in range(1, args.s1_epochs + 1):
            rng.shuffle(train_items)
            ce_sum, kl_sum, n_st = 0.0, 0.0, 0
            for seq_cpu, p_len, is_wt in train_items:
                opt.zero_grad(set_to_none=True)
                st = _stage1_step(model, rlf, seq_cpu.to("cuda"), p_len, is_wt)
                torch.nn.utils.clip_grad_norm_(rlf.parameters(), 1.0)
                opt.step()
                ce_sum += st["ce"]
                kl_sum += st["kl"]
                n_st += 1
            up_norms = [round(float(rlf.up_projs[k].weight.norm().item()), 4) for k in range(3)]
            row = {
                "epoch": ep,
                "ce": round(ce_sum / max(1, n_st), 4),
                "kl": round(kl_sum / max(1, n_st), 4),
                "up_norms": up_norms,
            }
            s1_history.append(row)
            print(f"[Stage 1 Ep {ep}] {row}", flush=True)

        ppl_s1 = evaluate_wikitext_ppl(model, rlf, tokenizer, wt_val)
        save_loop_rlf(args.out_s1, rlf, meta={"stage": "stage1", "wt2_ppl": ppl_s1, "s1_history": s1_history})
        print(f"[Stage 1 Saved] {args.out_s1} | WT2 PPL={ppl_s1:.4f} (base={ppl_base:.4f})", flush=True)

    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)
    grpo_tasks, dev_tasks = _build_grpo_and_dev_tasks()

    dev_base, dev_tot = _eval_dev(engine, lm, None, dev_tasks)
    if args.grpo_only:
        dev_s1 = dev_base
        best_dev = dev_base
        best_ppl = ppl_base
        kept_stage = "grpo_only"
        print(f"[Dev Initial] base={dev_base}/{dev_tot}  ppl_base={ppl_base:.4f}", flush=True)
    else:
        dev_s1, _ = _eval_dev(engine, lm, rlf, dev_tasks)
        print(f"[Dev Stage 1] base={dev_base}/{dev_tot}  rlf_s1={dev_s1}/{dev_tot}  ppl_s1={ppl_s1:.4f}", flush=True)
        best_dev = dev_s1
        best_ppl = ppl_s1
        kept_stage = "stage1"
        save_loop_rlf(args.out_best, rlf, meta={"stage": "stage1", "dev_ok": dev_s1, "dev_tot": dev_tot, "wt2_ppl": ppl_s1, "best_scale": 1.0})

    # ---------------- STAGE 2: OUTCOME GRPO ACROSS ALL CATEGORIES ----------------
    for p in rlf.parameters():
        p.requires_grad_(True)
    grpo_opt = torch.optim.AdamW(rlf.parameters(), lr=args.grpo_lr, weight_decay=0.01)

    t_grpo = time.time()
    grpo_logs = []
    updates = 0
    mixed_batches = 0
    for idx, t in enumerate(grpo_tasks[:36]):
        if (time.time() - t_grpo) / 60.0 >= args.max_grpo_min:
            break
        p_ids = _encode_chat_prompt(tokenizer, t.prompt, effort="medium")
        if len(p_ids) > 220:
            continue

        rlf.eval()
        lm._active_loop_rlf = rlf
        rollouts: List[Tuple[torch.LongTensor, int, float]] = []
        for k in range(args.grpo_g):
            raw, _, _, _ = engine.generate(
                t.prompt, reasoning_effort="medium", temperature=0.80, top_p=0.95,
                max_new_tokens=384, max_thinking_tokens=192, seed=7000 + idx * 20 + k,
            )
            g_ids = list(engine._last_gen_ids)
            _, ans = parse_inkling_output(raw)
            rew = 1.0 if t.verify(ans if ans else raw) else 0.0
            seq = torch.tensor(p_ids + g_ids, dtype=torch.long).unsqueeze(0)
            if 6 <= (seq.shape[1] - len(p_ids)) and seq.shape[1] <= 560:
                rollouts.append((seq, len(p_ids), rew))
        lm._active_loop_rlf = None

        if len(rollouts) < 2:
            continue
        rews = [r for _, _, r in rollouts]
        n_ok = int(sum(rews))
        if n_ok == 0 or n_ok == len(rews):
            grpo_logs.append({"task": t.task_id, "cat": t.category, "ok": n_ok, "G": len(rews), "skipped": True})
            continue

        mixed_batches += 1
        mean_r = sum(rews) / len(rews)
        var_r = sum((r - mean_r) ** 2 for r in rews) / len(rews)
        std_r = math.sqrt(var_r) + 1e-6
        advs = [(r - mean_r) / std_r for r in rews]

        rlf.train()
        grpo_opt.zero_grad(set_to_none=True)
        pg_st = _grpo_step(model, rlf, rollouts, advs, kl_beta=0.05)
        torch.nn.utils.clip_grad_norm_(rlf.parameters(), 1.0)
        grpo_opt.step()
        updates += 1
        log_row = {
            "upd": updates,
            "task": t.task_id,
            "cat": t.category,
            "ok": n_ok,
            "G": len(rews),
            "pg_loss": round(pg_st["pg_loss"], 4),
            "kl": round(pg_st["kl"], 4),
            "up_norms": [round(float(rlf.up_projs[j].weight.norm().item()), 4) for j in range(3)],
        }
        grpo_logs.append(log_row)
        print(f"[GRPO upd {updates}] {log_row}", flush=True)

    # Evaluate Stage 2 / GRPO-only at BOTH scale=1.0 and scale=0.5 on dev + WT2
    rlf.set_live_scale(1.0)
    ppl_s2_10 = evaluate_wikitext_ppl(model, rlf, tokenizer, wt_val)
    dev_s2_10, _ = _eval_dev(engine, lm, rlf, dev_tasks)
    rlf.set_live_scale(0.5)
    ppl_s2_05 = evaluate_wikitext_ppl(model, rlf, tokenizer, wt_val)
    dev_s2_05, _ = _eval_dev(engine, lm, rlf, dev_tasks)

    best_scale = 1.0
    dev_s2, ppl_s2 = dev_s2_10, ppl_s2_10
    if (dev_s2_05 > dev_s2_10) or (dev_s2_05 == dev_s2_10 and ppl_s2_05 < ppl_s2_10):
        best_scale = 0.5
        dev_s2, ppl_s2 = dev_s2_05, ppl_s2_05
    rlf.set_live_scale(best_scale)
    print(
        f"[Dev Final] base={dev_base}/{dev_tot}  s1={dev_s1}/{dev_tot}  "
        f"grpo@1.0={dev_s2_10}/{dev_tot} (ppl={ppl_s2_10:.4f})  "
        f"grpo@0.5={dev_s2_05}/{dev_tot} (ppl={ppl_s2_05:.4f})  best_scale={best_scale}",
        flush=True,
    )

    if args.grpo_only:
        kept_stage = "grpo_only"
        save_loop_rlf(
            args.out_best,
            rlf,
            meta={
                "stage": "grpo_only",
                "dev_ok": dev_s2,
                "dev_tot": dev_tot,
                "wt2_ppl": ppl_s2,
                "best_scale": best_scale,
            },
        )
    elif (dev_s2 > best_dev) or (dev_s2 == best_dev and ppl_s2 <= best_ppl + 0.02 and updates > 0):
        kept_stage = "stage2"
        save_loop_rlf(
            args.out_best,
            rlf,
            meta={
                "stage": "stage2",
                "dev_ok": dev_s2,
                "dev_tot": dev_tot,
                "wt2_ppl": ppl_s2,
                "best_scale": best_scale,
            },
        )

    summary = {
        "kept_stage": kept_stage,
        "best_scale": best_scale,
        "wt2_ppl": {"base": ppl_base, "stage1": ppl_s1, "grpo_s10": ppl_s2_10, "grpo_s05": ppl_s2_05, "final": ppl_s2},
        "stage1_history": s1_history,
        "dev": {"total": dev_tot, "base": dev_base, "stage1": dev_s1, "grpo_s10": dev_s2_10, "grpo_s05": dev_s2_05, "final": dev_s2},
        "grpo": {"updates": updates, "mixed_batches": mixed_batches, "logs": grpo_logs},
        "out_s1": args.out_s1,
        "out_best": args.out_best,
        "wall_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out_log), exist_ok=True)
    with open(args.out_log, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] kept={kept_stage} best={args.out_best} wall={summary['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
