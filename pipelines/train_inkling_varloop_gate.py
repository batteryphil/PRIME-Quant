#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
On-Policy Trainer for RLF Variable-Loop Refiner & Dynamic Exit Gate (`RLFVarLoopGate`)
======================================================================================
Trains `RLFVarLoopGate` (~2.5M FP32 params on top of frozen untouched `p3_loop12`):
  1. Uses strictly ON-POLICY traces (`greedy`, `pass4_rescue`, `greedy_aug`, `pass4_aug`)
     plus fresh Pass@4 harvested `code_trace` + `math_gsm` traces and WikiText-2 retention.
  2. Trains Passes 4 & 5 to act as damped KL-anchored refinement passes over frozen `P=3`.
  3. Trains `halt_head` with per-token improvement + entropy calibration (`p_halt(P=3)` and
     `p_halt(P=4)`) so easy/confident tokens exit at `P=3` and uncertain tokens loop to `P=4..5`.

Saves `/data/prime_quant_models/inkling2_varloop_rlf_gate.pt`.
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
from typing import Dict, List, Tuple

from datasets import Dataset
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from prime_quant import load_prime_safetensors
from chat_inkling2_p2 import Inkling2GraphEngine, install_inkling2_fast_ops, parse_inkling_output
from inkling_grad_utils import native_autograd_ops
from inkling_native_tune import chunked_lm_head_forward
from inkling_smart_engine import extract_numeric_answer
from inkling_varloop_gate import RLFVarLoopGate, forward_varloop_training, save_varloop_gate
from verifiable_rl_tasks import VerifiableTask, _gen_trace_tasks

MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"
CKPT_PATH = "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors"
TRACES_PATH = "/data/prime_quant_models/inkling2_rft_traces.jsonl"
OUT_GATE = "/data/prime_quant_models/inkling2_varloop_rlf_gate.pt"
OUT_LOG = os.path.join(REPO_ROOT, "benchmarks", "varloop_train_log.json")
WIKITEXT_TR_ARROW = "/data/huggingface_cache/datasets/Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-train.arrow"
WIKITEXT_VAL_ARROW = "/data/huggingface_cache/datasets/Salesforce___wikitext/wikitext-2-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-validation.arrow"

ON_POLICY_SOURCES = {"greedy", "pass4_rescue", "greedy_aug", "pass4_aug"}


def _encode_chat_prompt(tokenizer, prompt: str, effort: str = "medium") -> List[int]:
    inp = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, reasoning_effort=effort, return_dict=True,
    )
    p_ids = inp["input_ids"]
    if p_ids and isinstance(p_ids[0], list):
        p_ids = p_ids[0]
    return [int(x) for x in p_ids]


def collect_on_policy_traces(model, tokenizer, max_harvest_min: float = 3.0, max_seq_len: int = 384) -> Tuple[List[Dict[str, object]], List[str], List[str]]:
    traces: List[Dict[str, object]] = []
    seen_ids = set()
    if os.path.exists(TRACES_PATH):
        with open(TRACES_PATH) as f:
            for ln in f:
                if not ln.strip():
                    continue
                tr = json.loads(ln)
                if tr.get("source") in ON_POLICY_SOURCES and 16 <= len(tr.get("ids", [])) <= max_seq_len:
                    if len(tr["ids"]) - int(tr["p_len"]) >= 6:
                        traces.append(tr)
                        seen_ids.add(str(tr["task_id"]))

    # Build interleaved fresh disjoint gsm + trace candidates for quick on-policy Pass@4 harvest
    tr_cands = [t for t in _gen_trace_tasks(random.Random(7777), 30, "tr") if t.task_id not in seen_ids]
    gsm_cands: List[VerifiableTask] = []
    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*train.arrow", recursive=True))[0]
    gsm_tr = Dataset.from_file(gsm_arrow)
    for i in range(1000, 1400):
        tid = f"tr_gsm_var_{i}"
        if tid in seen_ids or len(gsm_tr[i]["answer"].splitlines()) < 4:
            continue
        tgt = extract_numeric_answer(gsm_tr[i]["answer"])
        if tgt is None:
            continue
        prompt = gsm_tr[i]["question"] + "\nSolve step by step carefully and put your final number after ####."
        gsm_cands.append(VerifiableTask(tid, "math_gsm", prompt, tgt, lambda a, _t=tgt: extract_numeric_answer(a) == _t))
        if len(gsm_cands) >= 24:
            break

    cands: List[VerifiableTask] = []
    for i in range(max(len(tr_cands), len(gsm_cands))):
        if i < len(gsm_cands):
            cands.append(gsm_cands[i])
        if i < len(tr_cands):
            cands.append(tr_cands[i])

    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=True)
    added = 0
    t0 = time.time()
    for idx, t in enumerate(cands):
        if added >= 24 or (time.time() - t0) / 60.0 >= max_harvest_min:
            break
        p_ids = _encode_chat_prompt(tokenizer, t.prompt, effort="medium")
        if len(p_ids) >= max_seq_len - 80:
            continue
        tok_room = max_seq_len - len(p_ids)
        raw0, _, _, _ = engine.generate(
            t.prompt, reasoning_effort="medium", temperature=0.0, top_p=1.0,
            max_new_tokens=tok_room, max_thinking_tokens=min(160, tok_room // 2), seed=4200 + idx * 10,
        )
        g0 = list(engine._last_gen_ids)
        _, ans0 = parse_inkling_output(raw0)
        if t.verify(ans0 if ans0 else raw0) and 6 <= len(g0) and len(p_ids) + len(g0) <= max_seq_len:
            traces.append({"task_id": t.task_id, "category": t.category, "source": "greedy", "p_len": len(p_ids), "ids": p_ids + g0})
            added += 1
            continue
        for k in range(1, 3):
            raw, _, _, _ = engine.generate(
                t.prompt, reasoning_effort="medium", temperature=0.75, top_p=0.95,
                max_new_tokens=tok_room, max_thinking_tokens=min(160, tok_room // 2), seed=4200 + idx * 10 + k,
            )
            g_ids = list(engine._last_gen_ids)
            _, ans = parse_inkling_output(raw)
            if t.verify(ans if ans else raw) and 6 <= len(g_ids) and len(p_ids) + len(g_ids) <= max_seq_len:
                traces.append({"task_id": t.task_id, "category": t.category, "source": "pass4_rescue", "p_len": len(p_ids), "ids": p_ids + g_ids})
                added += 1
                break

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    wt_tr = [r["text"].strip() for r in Dataset.from_file(WIKITEXT_TR_ARROW) if len(r["text"].strip()) >= 220][:12]
    wt_val = [r["text"].strip() for r in Dataset.from_file(WIKITEXT_VAL_ARROW) if len(r["text"].strip()) >= 220][:10]
    print(f"[On-policy traces] kept={len(traces)} (fresh_added={added}) | wt_tr={len(wt_tr)} wt_val={len(wt_val)}", flush=True)
    return traces, wt_tr, wt_val


def _varloop_step_and_backward(
    model,
    gate: RLFVarLoopGate,
    seq_gpu: torch.LongTensor,
    logits_slice: slice,
    targets: torch.LongTensor,
    kl_beta: float = 0.08,
    loss_scale: float = 1.0,
    chunk_tokens: int = 32,
    is_wikitext: bool = False,
) -> Dict[str, float]:
    with native_autograd_ops():
        h_p3, extra_finals, halt_logits = forward_varloop_training(
            model, gate, seq_gpu, checkpoint_extra=True, logits_slice=logits_slice
        )
        h_p4, h_p5 = extra_finals[0], extra_finals[1]
        C = int(targets.shape[1])
        if C <= 0:
            return {"ce4": 0.0, "ce5": 0.0, "kl4": 0.0, "kl5": 0.0, "loss_halt": 0.0}

        inv_c = 1.0 / float(C)
        grad_h4 = torch.zeros_like(h_p4)
        grad_h5 = torch.zeros_like(h_p5)

        nll3_chunks, ent3_chunks, nll4_chunks, nll5_chunks = [], [], [], []
        tot_ce4, tot_ce5, tot_kl4, tot_kl5 = 0.0, 0.0, 0.0, 0.0

        for t0 in range(0, C, chunk_tokens):
            t1 = min(t0 + chunk_tokens, C)
            t_c = targets[:, t0:t1]
            with torch.no_grad():
                lg3 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_p3[:, t0:t1, :], vocab_chunk=32768).float())
                lsm3 = F.log_softmax(lg3, dim=-1)
                lp3 = lsm3.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                ent3 = -(lsm3.exp() * lsm3).sum(dim=-1)
                nll3_chunks.append((-lp3).detach())
                ent3_chunks.append(ent3.detach())
                del lg3, lsm3, ent3

            hc4 = h_p4[:, t0:t1, :].detach().requires_grad_(True)
            lg4 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc4, vocab_chunk=32768).float())
            lsm4 = F.log_softmax(lg4, dim=-1)
            lp4 = lsm4.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
            ce4_sum = -lp4.sum()
            diff4 = (lp3 - lp4).clamp(-10.0, 10.0)
            kl4_sum = (torch.exp(diff4) - diff4 - 1.0).sum()
            loss4 = ((0.15 * ce4_sum if is_wikitext else ce4_sum) + (kl_beta * (3.0 if is_wikitext else 1.0)) * kl4_sum) * inv_c * loss_scale
            loss4.backward()
            grad_h4[:, t0:t1, :].copy_(hc4.grad)
            nll4_chunks.append((-lp4).detach())
            tot_ce4 += float(ce4_sum.item())
            tot_kl4 += float(kl4_sum.item())
            del lg4, lsm4, lp4, ce4_sum, diff4, kl4_sum, loss4, hc4

            hc5 = h_p5[:, t0:t1, :].detach().requires_grad_(True)
            lg5 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc5, vocab_chunk=32768).float())
            lsm5 = F.log_softmax(lg5, dim=-1)
            lp5 = lsm5.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
            ce5_sum = -lp5.sum()
            diff5 = (lp3 - lp5).clamp(-10.0, 10.0)
            kl5_sum = (torch.exp(diff5) - diff5 - 1.0).sum()
            loss5 = ((0.15 * ce5_sum if is_wikitext else ce5_sum) + (kl_beta * (3.0 if is_wikitext else 1.0)) * kl5_sum) * inv_c * loss_scale
            loss5.backward()
            grad_h5[:, t0:t1, :].copy_(hc5.grad)
            nll5_chunks.append((-lp5).detach())
            tot_ce5 += float(ce5_sum.item())
            tot_kl5 += float(kl5_sum.item())
            del lg5, lsm5, lp5, ce5_sum, diff5, kl5_sum, loss5, hc5, lp3

        nll3 = torch.cat(nll3_chunks, dim=1)
        ent3 = torch.cat(ent3_chunks, dim=1)
        nll4 = torch.cat(nll4_chunks, dim=1)
        nll5 = torch.cat(nll5_chunks, dim=1)

        cont3 = ((nll4 < nll3 - 0.03) | (nll5 < nll3 - 0.03) | (ent3 > 1.5)).float()
        cont4 = ((nll5 < nll4 - 0.03) | (ent3 > 2.2)).float()
        tgt_h3 = 1.0 - cont3
        tgt_h4 = 1.0 - cont4

        hl3 = halt_logits[0].squeeze(-1)
        hl4 = halt_logits[1].squeeze(-1)
        p_h3 = torch.sigmoid(hl3)
        loss_halt = (
            F.binary_cross_entropy_with_logits(hl3, tgt_h3)
            + F.binary_cross_entropy_with_logits(hl4, tgt_h4)
            + 0.05 * (1.0 - p_h3).mean()
        )
        (0.25 * loss_halt * loss_scale).backward()
        torch.autograd.backward([h_p4, h_p5], [grad_h4, grad_h5])
        hl_val = float(loss_halt.item())
        del h_p3, extra_finals, halt_logits, h_p4, h_p5, grad_h4, grad_h5, nll3, ent3, nll4, nll5

    return {
        "ce4": tot_ce4 * inv_c,
        "ce5": tot_ce5 * inv_c,
        "kl4": tot_kl4 * inv_c,
        "kl5": tot_kl5 * inv_c,
        "loss_halt": hl_val,
    }


@torch.no_grad()
def evaluate_varloop_wikitext(model, gate: RLFVarLoopGate, tokenizer, wt_val: List[str]) -> Dict[str, float]:
    nll3_l, nll4_l, nll5_l = [], [], []
    low_ent_halt, high_ent_halt = [], []
    for txt in wt_val:
        ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
        if ids.shape[1] < 24:
            continue
        targs = ids[:, 1:]
        h_p3, extra_h, halt_logits = forward_varloop_training(model, gate, ids, checkpoint_extra=False, logits_slice=slice(0, -1))
        for t0 in range(0, int(targs.shape[1]), 64):
            t1 = min(t0 + 64, int(targs.shape[1]))
            tc = targs[:, t0:t1]
            lg3 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_p3[:, t0:t1, :], vocab_chunk=32768).float())
            lsm3 = F.log_softmax(lg3, dim=-1)
            ent3 = -(lsm3.exp() * lsm3).sum(dim=-1)
            nll3_l.append(float(-lsm3.gather(-1, tc.unsqueeze(-1)).mean().item()))

            ph3 = torch.sigmoid(halt_logits[0][:, t0:t1, 0])
            m_low = ent3 < 1.2
            m_hi = ent3 > 2.2
            if m_low.any():
                low_ent_halt.append(float(ph3[m_low].mean().item()))
            if m_hi.any():
                high_ent_halt.append(float(ph3[m_hi].mean().item()))

            lg4 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, extra_h[0][:, t0:t1, :], vocab_chunk=32768).float())
            nll4_l.append(float(-F.log_softmax(lg4, dim=-1).gather(-1, tc.unsqueeze(-1)).mean().item()))
            lg5 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, extra_h[1][:, t0:t1, :], vocab_chunk=32768).float())
            nll5_l.append(float(-F.log_softmax(lg5, dim=-1).gather(-1, tc.unsqueeze(-1)).mean().item()))
            del lg3, lsm3, lg4, lg5
    return {
        "ppl_p3": round(math.exp(sum(nll3_l) / len(nll3_l)), 4),
        "ppl_p4": round(math.exp(sum(nll4_l) / len(nll4_l)), 4),
        "ppl_p5": round(math.exp(sum(nll5_l) / len(nll5_l)), 4),
        "mean_p_halt_low_ent": round(sum(low_ent_halt) / max(1, len(low_ent_halt)), 4),
        "mean_p_halt_high_ent": round(sum(high_ent_halt) / max(1, len(high_ent_halt)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Train RLFVarLoopGate on Inkling-2-Mini p3_loop12")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--kl-beta", type=float, default=0.08)
    ap.add_argument("--harvest-min", type=float, default=3.0)
    args = ap.parse_args()

    install_inkling2_fast_ops()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    for p in model.parameters():
        p.requires_grad_(False)

    traces, wt_tr, wt_val = collect_on_policy_traces(model, tokenizer, max_harvest_min=args.harvest_min)
    wt_tr_ids = [tokenizer(txt, return_tensors="pt")["input_ids"][:, :192] for txt in wt_tr]
    wt_tr_ids = [x for x in wt_tr_ids if int(x.shape[1]) >= 24]

    gate = RLFVarLoopGate(hidden_size=2304, bottleneck=256, extra_passes=2).to(device="cuda", dtype=torch.float32)
    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=1e-2)

    base_ev = evaluate_varloop_wikitext(model, gate, tokenizer, wt_val)
    print(f"[Init eval] {base_ev} | trainable_params={sum(p.numel() for p in gate.parameters())}", flush=True)

    rng = random.Random(42)
    total_steps = max(1, (len(traces) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    step_cnt, micro = 0, 0
    t0 = time.time()
    opt.zero_grad()
    acc = {"ce4": 0.0, "ce5": 0.0, "kl4": 0.0, "kl5": 0.0, "loss_halt": 0.0}

    for ep in range(args.epochs):
        order = list(range(len(traces)))
        rng.shuffle(order)
        for idx_i, r_idx in enumerate(order):
            tr = traces[r_idx]
            seq_gpu = torch.tensor([tr["ids"]], device="cuda", dtype=torch.long)
            p_len = int(tr["p_len"])
            res_s = _varloop_step_and_backward(
                model, gate, seq_gpu, logits_slice=slice(p_len - 1, -1), targets=seq_gpu[:, p_len:],
                kl_beta=args.kl_beta, loss_scale=1.0 / float(args.grad_accum), chunk_tokens=32, is_wikitext=False,
            )
            for k in acc:
                acc[k] += res_s[k]
            micro += 1

            if micro >= args.grad_accum or (idx_i + 1 == len(order) and ep + 1 == args.epochs):
                if step_cnt % 4 == 0 and wt_tr_ids:
                    w_gpu = wt_tr_ids[(step_cnt // 4) % len(wt_tr_ids)].to("cuda")
                    _varloop_step_and_backward(
                        model, gate, w_gpu, logits_slice=slice(0, -1), targets=w_gpu[:, 1:],
                        kl_beta=args.kl_beta, loss_scale=0.35, chunk_tokens=32, is_wikitext=True,
                    )
                gn = float(torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0).item())
                cos_lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step_cnt / max(total_steps, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = cos_lr
                if math.isfinite(gn):
                    opt.step()
                opt.zero_grad()
                step_cnt += 1
                if step_cnt % 5 == 0 or step_cnt == total_steps:
                    print(
                        f"[VarLoop opt {step_cnt:3d}/{total_steps}] ce4={acc['ce4']/micro:.3f} ce5={acc['ce5']/micro:.3f} "
                        f"kl4={acc['kl4']/micro:.4f} kl5={acc['kl5']/micro:.4f} halt={acc['loss_halt']/micro:.3f} "
                        f"gn={gn:.3f} a=({float(torch.tanh(gate.alphas[0])):.3f},{float(torch.tanh(gate.alphas[1])):.3f}) ({(time.time()-t0)/60:.1f}m)",
                        flush=True,
                    )
                acc = {k: 0.0 for k in acc}
                micro = 0

    final_ev = evaluate_varloop_wikitext(model, gate, tokenizer, wt_val)
    print(f"[Final eval] {final_ev}", flush=True)
    save_varloop_gate(OUT_GATE, gate, meta={"init_eval": base_ev, "final_eval": final_ev, "n_traces": len(traces)})
    with open(OUT_LOG, "w") as f:
        json.dump({"init_eval": base_ev, "final_eval": final_ev, "n_traces": len(traces), "gate_path": OUT_GATE}, f, indent=2)
    print(f"SAVED -> {OUT_GATE} | log -> {OUT_LOG}", flush=True)


if __name__ == "__main__":
    main()
