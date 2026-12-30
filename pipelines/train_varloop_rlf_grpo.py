#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Two-Stage RLFVarLoopGate v2 Trainer:
  Stage 1: Focal Hard-Token Refinement on P=4 (with msg_proj) + Distilled P=2 Early-Exit Adapter + Dual Halt Calibrator
  Stage 2: Hard-Only Outcome GRPO Directly on P=4 (targeting problems where native P=3 fails)
"""

from __future__ import annotations

import argparse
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
from inkling_varloop_gate import RLFVarLoopGate, forward_varloop_training, load_varloop_gate, save_varloop_gate
from train_inkling_varloop_gate import (
    CKPT_PATH,
    MODEL_DIR,
    WIKITEXT_TR_ARROW,
    WIKITEXT_VAL_ARROW,
    _encode_chat_prompt,
    collect_on_policy_traces,
)
from verifiable_rl_tasks import (
    VerifiableTask,
    _gen_logic_tasks,
    _gen_math_tasks,
    _gen_trace_tasks,
)

OUT_GATE_V2 = "/data/prime_quant_models/inkling2_varloop_rlf_v2.pt"
OUT_LOG_V2 = os.path.join(REPO_ROOT, "benchmarks", "varloop_rlf_v2_train_log.json")


def _stage1_step_and_backward(
    model: Inkling2LoopForConditionalGeneration,
    gate: RLFVarLoopGate,
    seq_ids: torch.LongTensor,
    prompt_len: int,
    is_wikitext: bool,
    loss_scale: float = 1.0,
    chunk_tokens: int = 16,
) -> Dict[str, float]:
    T = int(seq_ids.shape[1])
    start_pos = 0 if is_wikitext else max(0, prompt_len - 1)
    C = T - 1 - start_pos
    if C <= 1:
        return {"ce4": 0.0, "kl2": 0.0, "loss_halt": 0.0}

    targets = seq_ids[:, start_pos + 1 :]
    resp_slice = slice(start_pos, T - 1)
    inv_c = 1.0 / float(C)

    with native_autograd_ops():
        h_p2, h_p3, extra_h, p2_hl, halt_logits = forward_varloop_training(
            model, gate, seq_ids, checkpoint_extra=True, logits_slice=resp_slice, return_p2=True
        )
        h_p4 = extra_h[0]
        hl3 = halt_logits[0]

        grad_h2 = torch.zeros_like(h_p2)
        grad_h4 = torch.zeros_like(h_p4)

        nll2_chunks: List[torch.Tensor] = []
        nll3_chunks: List[torch.Tensor] = []
        nll4_chunks: List[torch.Tensor] = []
        ent3_chunks: List[torch.Tensor] = []

        tot_ce4, tot_kl2 = 0.0, 0.0

        for t0 in range(0, C, chunk_tokens):
            t1 = min(t0 + chunk_tokens, C)
            t_c = targets[:, t0:t1]
            with torch.no_grad():
                lg3 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_p3[:, t0:t1, :], vocab_chunk=32768).float())
                lsm3 = F.log_softmax(lg3, dim=-1)
                prob3_full = lsm3.exp()
                lp3 = lsm3.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                prob3 = lp3.exp()
                ent3 = -(prob3_full * lsm3).sum(dim=-1)
                nll3_chunks.append((-lp3).detach())
                ent3_chunks.append(ent3.detach())
                del lg3, ent3

            # P=4 focal hard-token refinement + KL anchor
            hc4 = h_p4[:, t0:t1, :].detach().requires_grad_(True)
            lg4 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc4, vocab_chunk=32768).float())
            lsm4 = F.log_softmax(lg4, dim=-1)
            lp4 = lsm4.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
            diff4 = (lp3 - lp4).clamp(-10.0, 10.0)
            kl4_sum = (torch.exp(diff4) - diff4 - 1.0).sum()
            if is_wikitext:
                ce4_sum = -lp4.sum()
                loss4 = (0.15 * ce4_sum + 0.25 * kl4_sum) * inv_c * loss_scale
            else:
                w_focal = (1.0 - prob3.detach()).pow(1.5).clamp(0.15, 1.0)
                ce4_sum = (w_focal * (-lp4)).sum()
                loss4 = (ce4_sum + 0.08 * kl4_sum) * inv_c * loss_scale
            loss4.backward()
            grad_h4[:, t0:t1, :].copy_(hc4.grad)
            nll4_chunks.append((-lp4).detach())
            tot_ce4 += float(ce4_sum.item())
            del lg4, lsm4, lp4, ce4_sum, diff4, kl4_sum, loss4, hc4

            # P=2 distilled early-exit full-vocab KL(P3 || P2)
            hc2 = h_p2[:, t0:t1, :].detach().requires_grad_(True)
            lg2 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc2, vocab_chunk=32768).float())
            lsm2 = F.log_softmax(lg2, dim=-1)
            lp2 = lsm2.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
            kl_full2 = (prob3_full.detach() * (lsm3.detach() - lsm2)).sum()
            ce2_sum = -lp2.sum()
            loss2 = (kl_full2 + (0.05 * ce2_sum if is_wikitext else 0.20 * ce2_sum)) * inv_c * loss_scale
            loss2.backward()
            grad_h2[:, t0:t1, :].copy_(hc2.grad)
            nll2_chunks.append((-lp2).detach())
            tot_kl2 += float(kl_full2.item())
            del lg2, lsm2, lp2, ce2_sum, kl_full2, loss2, hc2, lsm3, prob3_full, lp3, prob3

        nll2 = torch.cat(nll2_chunks, dim=1)
        nll3 = torch.cat(nll3_chunks, dim=1)
        nll4 = torch.cat(nll4_chunks, dim=1)
        ent3 = torch.cat(ent3_chunks, dim=1)

        # Dual halt calibrators:
        #   - p2_halt: exit at P=2 when entropy is low AND P=2 NLL is within 0.08 of P=3
        #   - p3_halt: exit at P=3 when P=4 doesn't beat P=3 by >=0.02 AND entropy <= 1.35
        cont2 = ((ent3 > 1.25) | (nll2 > nll3 + 0.08)).float()
        tgt_h2 = 1.0 - cont2
        cont3 = ((nll4 < nll3 - 0.02) | (ent3 > 1.35)).float()
        tgt_h3 = 1.0 - cont3

        hl2 = p2_hl.squeeze(-1)
        hl3_s = hl3.squeeze(-1)
        loss_halt = (
            F.binary_cross_entropy_with_logits(hl2, tgt_h2)
            + F.binary_cross_entropy_with_logits(hl3_s, tgt_h3)
            + 0.04 * (1.0 - torch.sigmoid(hl3_s)).mean()
        )
        (0.25 * loss_halt * loss_scale).backward()
        torch.autograd.backward([h_p2, h_p4], [grad_h2, grad_h4])
        hl_val = float(loss_halt.item())
        del h_p2, h_p3, extra_h, p2_hl, halt_logits, h_p4, grad_h2, grad_h4, nll2, nll3, nll4, ent3

    return {"ce4": tot_ce4 * inv_c, "kl2": tot_kl2 * inv_c, "loss_halt": hl_val}


def _grpo_p4_step(
    model: Inkling2LoopForConditionalGeneration,
    gate: RLFVarLoopGate,
    rollouts: List[Tuple[torch.LongTensor, int, float]],
    advs: List[float],
    kl_beta: float = 0.06,
    chunk_tokens: int = 16,
) -> Dict[str, float]:
    nz = [(seq_ids, p_len, adv) for (seq_ids, p_len, _), adv in zip(rollouts, advs) if abs(adv) > 1e-4]
    if not nz:
        return {"pg_loss": 0.0, "kl4": 0.0}
    inv_g = 1.0 / float(len(nz))
    tot_pg, tot_kl = 0.0, 0.0

    with native_autograd_ops():
        for seq_ids, p_len, adv in nz:
            T = int(seq_ids.shape[1])
            start_pos = max(0, p_len - 1)
            C = T - 1 - start_pos
            if C <= 1:
                continue
            targets = seq_ids[:, start_pos + 1 :]
            resp_slice = slice(start_pos, T - 1)
            inv_c = 1.0 / float(C)

            h_p3, extra_h, _ = forward_varloop_training(
                model, gate, seq_ids, checkpoint_extra=True, logits_slice=resp_slice, return_p2=False
            )
            h_p4 = extra_h[0]
            grad_h4 = torch.zeros_like(h_p4)

            for t0 in range(0, C, chunk_tokens):
                t1 = min(t0 + chunk_tokens, C)
                t_c = targets[:, t0:t1]
                with torch.no_grad():
                    lg3 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_p3[:, t0:t1, :], vocab_chunk=32768).float())
                    lsm3 = F.log_softmax(lg3, dim=-1)
                    lp3 = lsm3.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                    del lg3, lsm3

                hc4 = h_p4[:, t0:t1, :].detach().requires_grad_(True)
                lg4 = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc4, vocab_chunk=32768).float())
                lsm4 = F.log_softmax(lg4, dim=-1)
                lp4 = lsm4.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                diff4 = (lp3 - lp4).clamp(-10.0, 10.0)
                kl4_sum = (torch.exp(diff4) - diff4 - 1.0).sum()
                pg_sum = -(float(adv) * lp4).sum()
                loss4 = (pg_sum + kl_beta * kl4_sum) * inv_c * inv_g
                loss4.backward()
                grad_h4[:, t0:t1, :].copy_(hc4.grad)
                tot_pg += float(pg_sum.item()) * inv_c * inv_g
                tot_kl += float(kl4_sum.item()) * inv_c * inv_g
                del lg4, lsm4, lp4, diff4, kl4_sum, pg_sum, loss4, hc4, lp3

            torch.autograd.backward([h_p4], [grad_h4])
            del h_p3, extra_h, h_p4, grad_h4

    return {"pg_loss": tot_pg, "kl4": tot_kl}


@torch.no_grad()
def evaluate_v2_wikitext_and_calibrate(
    model: Inkling2LoopForConditionalGeneration,
    gate: RLFVarLoopGate,
    tokenizer,
    wt_val: List[str],
) -> Dict[str, object]:
    gate.eval()
    nll2_l, nll3_l, nll4_l = [], [], []
    p2_low_ent, p2_high_ent = [], []
    p3_low_ent, p3_high_ent = [], []
    p2_all, p3_all = [], []

    with native_autograd_ops():
        for txt in wt_val:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
            if ids.shape[1] < 24:
                continue
            targs = ids[:, 1:]
            h_p2, h_p3, extra_h, p2_hl, halt_logits = forward_varloop_training(
                model, gate, ids, checkpoint_extra=False, logits_slice=slice(0, -1), return_p2=True
            )
            h_p4 = extra_h[0]
            ph2 = torch.sigmoid(p2_hl.squeeze(-1)).float()
            ph3 = torch.sigmoid(halt_logits[0].squeeze(-1)).float()

            C = int(targs.shape[1])
            for t0 in range(0, C, 32):
                t1 = min(t0 + 32, C)
                tc = targs[:, t0:t1]
                for idx, h_in in enumerate((h_p2[:, t0:t1, :], h_p3[:, t0:t1, :], h_p4[:, t0:t1, :])):
                    lg = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_in, vocab_chunk=32768).float())
                    lsm = F.log_softmax(lg, dim=-1)
                    nll = -lsm.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
                    if idx == 0:
                        nll2_l.append(nll.flatten().cpu())
                    elif idx == 1:
                        nll3_l.append(nll.flatten().cpu())
                        ent = -(lsm.exp() * lsm).sum(dim=-1)
                        low_m = ent < 1.25
                        high_m = ent > 2.0
                        if low_m.any():
                            p2_low_ent.append(ph2[:, t0:t1][low_m].cpu())
                            p3_low_ent.append(ph3[:, t0:t1][low_m].cpu())
                        if high_m.any():
                            p2_high_ent.append(ph2[:, t0:t1][high_m].cpu())
                            p3_high_ent.append(ph3[:, t0:t1][high_m].cpu())
                    else:
                        nll4_l.append(nll.flatten().cpu())
            p2_all.append(ph2.flatten().cpu())
            p3_all.append(ph3.flatten().cpu())

    p2_low = float(torch.cat(p2_low_ent).mean().item()) if p2_low_ent else 0.5
    p2_high = float(torch.cat(p2_high_ent).mean().item()) if p2_high_ent else 0.5
    p3_low = float(torch.cat(p3_low_ent).mean().item()) if p3_low_ent else 0.5
    p3_high = float(torch.cat(p3_high_ent).mean().item()) if p3_high_ent else 0.5

    tau_p2 = float(max(0.80, min(0.92, p2_low + 0.45)))
    tau_p3 = float(max(0.22, min(0.55, 0.5 * (p3_low + p3_high))))

    return {
        "ppl_p2": float(torch.exp(torch.cat(nll2_l).mean()).item()),
        "ppl_p3": float(torch.exp(torch.cat(nll3_l).mean()).item()),
        "ppl_p4": float(torch.exp(torch.cat(nll4_l).mean()).item()),
        "p2_halt_low_ent": p2_low,
        "p2_halt_high_ent": p2_high,
        "p3_halt_low_ent": p3_low,
        "p3_halt_high_ent": p3_high,
        "suggested_tau_p2": round(tau_p2, 4),
        "suggested_halt_threshold": round(tau_p3, 4),
    }


def _build_disjoint_train_and_dev(n_dev: int = 18) -> Tuple[List[VerifiableTask], List[VerifiableTask]]:
    # Strictly disjoint seeds from eval bench (202612) and build_split('eval') (9999)
    rng_tr = random.Random(51500)
    tr_trace = _gen_trace_tasks(random.Random(88888), 16, "grpo_trace")
    tr_math = _gen_math_tasks(rng_tr, 16, "grpo_math")
    tr_logic = _gen_logic_tasks(rng_tr, 16, "grpo_logic")
    tr_gsm: List[VerifiableTask] = []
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
        tr_gsm.append(VerifiableTask(f"grpo_gsm_{i}", "math_gsm", prompt, tgt, lambda a, _t=tgt: extract_numeric_answer(a) == _t))
        if len(tr_gsm) >= 16:
            break

    # Interleave gsm, math, logic, trace round-robin for balanced hard-task screening
    train_tasks: List[VerifiableTask] = []
    for k in range(max(len(tr_gsm), len(tr_math), len(tr_logic), len(tr_trace))):
        for bucket in (tr_gsm, tr_math, tr_logic, tr_trace):
            if k < len(bucket):
                train_tasks.append(bucket[k])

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
        if len(dev_tasks) >= n_dev:
            break
    return train_tasks, dev_tasks[:n_dev]


@torch.no_grad()
def _eval_tasks(
    engine: Inkling2GraphEngine,
    lm,
    gate: Optional[RLFVarLoopGate],
    mode: str,
    tasks: List[VerifiableTask],
    max_new: int = 384,
    max_think: int = 192,
) -> Tuple[int, int]:
    if gate is not None:
        gate.eval()
    lm._active_varloop_gate = None if mode == "p3" else gate
    lm._varloop_mode = mode
    ok = 0
    for t in tasks:
        raw, _, _, _ = engine.generate(
            t.prompt, reasoning_effort="medium", temperature=0.0,
            max_new_tokens=max_new, max_thinking_tokens=max_think, seed=42,
        )
        _, ans = parse_inkling_output(raw)
        if t.verify(ans if ans else raw):
            ok += 1
    return ok, len(tasks)


def main():
    ap = argparse.ArgumentParser(description="Train RLFVarLoopGate v2 (Stage 1 Focal+P2 Distill, Stage 2 P=4 Outcome GRPO)")
    ap.add_argument("--s1-epochs", type=int, default=3)
    ap.add_argument("--resume-s1", type=str, default=None, help="Load Stage 1 checkpoint and run Stage 2 GRPO directly")
    ap.add_argument("--max-harvest-min", type=float, default=0.5)
    ap.add_argument("--grpo-hard-tasks", type=int, default=14)
    ap.add_argument("--grpo-g", type=int, default=6)
    ap.add_argument("--max-grpo-min", type=float, default=5.0)
    ap.add_argument("--out-gate", type=str, default=OUT_GATE_V2)
    ap.add_argument("--out-log", type=str, default=OUT_LOG_V2)
    args = ap.parse_args()

    t_start = time.time()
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
    s1_history = []
    if args.resume_s1:
        print(f"[Resume S1] Loading Stage 1 checkpoint from {args.resume_s1}", flush=True)
        gate, _ = load_varloop_gate(args.resume_s1, device="cuda", dtype=torch.float32)
        wt_s1 = evaluate_v2_wikitext_and_calibrate(model, gate, tokenizer, wt_val)
        print(f"[Stage 1 WT2+Cal] {wt_s1}", flush=True)
    else:
        gate = RLFVarLoopGate(
            hidden_size=int(model.config.text_config.hidden_size),
            bottleneck=256,
            extra_passes=1,
            use_msg_proj=True,
            enable_p2_exit=True,
        ).to(device="cuda", dtype=torch.float32)

        alpha_params = [p for n, p in gate.named_parameters() if "alphas" in n]
        other_params = [p for n, p in gate.named_parameters() if "alphas" not in n]
        opt = torch.optim.AdamW(
            [
                {"params": alpha_params, "lr": 1.5e-3, "weight_decay": 0.0},
                {"params": other_params, "lr": 6.0e-4, "weight_decay": 0.01},
            ]
        )

        print("[Data] Harvesting on-policy traces + loading WikiText-2...", flush=True)
        traces, _, _ = collect_on_policy_traces(model, tokenizer, max_harvest_min=args.max_harvest_min, max_seq_len=384)
        wt_tr = [r["text"].strip() for r in Dataset.from_file(WIKITEXT_TR_ARROW) if len(r["text"].strip()) >= 220][:12]
        train_items: List[Tuple[torch.LongTensor, int, bool]] = []
        for tr in traces:
            train_items.append((torch.tensor(tr["ids"], dtype=torch.long).unsqueeze(0), int(tr["p_len"]), False))
        for txt in wt_tr:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192]
            if ids.shape[1] >= 24:
                train_items.append((ids, 0, True))
        print(f"[Data] Stage 1 corpus: {len(traces)} on-policy traces + {len(wt_tr)} WT2 = {len(train_items)} sequences", flush=True)

        # ---------------- STAGE 1 ----------------
        rng = random.Random(2026)
        gate.train()
        for ep in range(1, args.s1_epochs + 1):
            rng.shuffle(train_items)
            ce4_acc, kl2_acc, hl_acc, n_st = 0.0, 0.0, 0.0, 0
            for step_idx, (seq_cpu, p_len, is_wt) in enumerate(train_items, 1):
                opt.zero_grad(set_to_none=True)
                stats = _stage1_step_and_backward(model, gate, seq_cpu.to("cuda"), p_len, is_wt)
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
                opt.step()
                ce4_acc += stats["ce4"]
                kl2_acc += stats["kl2"]
                hl_acc += stats["loss_halt"]
                n_st += 1
            ep_msg = {
                "epoch": ep,
                "ce4": round(ce4_acc / max(1, n_st), 4),
                "kl2": round(kl2_acc / max(1, n_st), 4),
                "loss_halt": round(hl_acc / max(1, n_st), 4),
                "alpha0": round(float(gate.alphas[0].item()), 5),
            }
            s1_history.append(ep_msg)
            print(f"[Stage 1 Ep {ep}] {ep_msg}", flush=True)

        wt_s1 = evaluate_v2_wikitext_and_calibrate(model, gate, tokenizer, wt_val)
        print(f"[Stage 1 WT2+Cal] {wt_s1}", flush=True)
        save_varloop_gate(args.out_gate, gate, meta={"stage": "stage1_pre_dev", "wt": wt_s1})

    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)
    grpo_pool, dev_tasks = _build_disjoint_train_and_dev(n_dev=18)

    dev_p3_ok, dev_tot = _eval_tasks(engine, lm, None, "p3", dev_tasks)
    dev_p2_s1, _ = _eval_tasks(engine, lm, gate, "p2_exit", dev_tasks)
    dev_p4_s1, _ = _eval_tasks(engine, lm, gate, "p4", dev_tasks)
    print(f"[Dev After Stage 1] p3={dev_p3_ok}/{dev_tot}  p2_exit={dev_p2_s1}/{dev_tot}  p4={dev_p4_s1}/{dev_tot}", flush=True)

    best_dev_p4 = dev_p4_s1
    best_ppl_p4 = wt_s1["ppl_p4"]
    save_varloop_gate(args.out_gate, gate, meta={"stage": "stage1", "wt": wt_s1, "dev_p4": dev_p4_s1, "dev_p3": dev_p3_ok})

    # ---------------- STAGE 2: HARD-ONLY P=4 OUTCOME GRPO ----------------
    print(f"[Stage 2] Screening up to {len(grpo_pool)} disjoint train tasks for P=3 failures...", flush=True)
    hard_tasks: List[VerifiableTask] = []
    lm._active_varloop_gate = None
    lm._varloop_mode = "p3"
    for t in grpo_pool:
        raw, _, _, _ = engine.generate(
            t.prompt, reasoning_effort="medium", temperature=0.0,
            max_new_tokens=512, max_thinking_tokens=256, seed=42,
        )
        _, ans = parse_inkling_output(raw)
        if not t.verify(ans if ans else raw):
            hard_tasks.append(t)
        if len(hard_tasks) >= args.grpo_hard_tasks:
            break
    print(f"[Stage 2] Found {len(hard_tasks)} P=3-failing hard tasks ({[t.task_id for t in hard_tasks]}). Starting P=4 GRPO (G={args.grpo_g})...", flush=True)

    # Fine-tune P=4 adapter + msg_proj with outcome GRPO
    for p in gate.parameters():
        p.requires_grad_(True)
    alpha_params = [p for n, p in gate.named_parameters() if "alphas" in n]
    other_params = [p for n, p in gate.named_parameters() if "alphas" not in n]
    grpo_opt = torch.optim.AdamW(
        [
            {"params": alpha_params, "lr": 8.0e-4, "weight_decay": 0.0},
            {"params": other_params, "lr": 2.5e-4, "weight_decay": 0.01},
        ]
    )

    t_grpo = time.time()
    grpo_logs = []
    updates = 0
    rescued = 0
    for round_idx in range(2):
        for t_idx, t in enumerate(hard_tasks):
            if (time.time() - t_grpo) / 60.0 >= args.max_grpo_min:
                break
            p_ids = _encode_chat_prompt(tokenizer, t.prompt, effort="medium")
            if len(p_ids) > 260:
                continue

            gate.eval()
            lm._active_varloop_gate = gate
            lm._varloop_mode = "p4"
            rollouts: List[Tuple[torch.LongTensor, int, float]] = []
            for k in range(args.grpo_g):
                raw, _, _, _ = engine.generate(
                    t.prompt, reasoning_effort="medium", temperature=0.82, top_p=0.95,
                    max_new_tokens=512, max_thinking_tokens=256, seed=9000 + round_idx * 500 + t_idx * 20 + k,
                )
                g_ids = list(engine._last_gen_ids)
                _, ans = parse_inkling_output(raw)
                rew = 1.0 if t.verify(ans if ans else raw) else 0.0
                seq = torch.tensor(p_ids + g_ids, dtype=torch.long).unsqueeze(0).to("cuda")
                if seq.shape[1] - len(p_ids) >= 6:
                    rollouts.append((seq, len(p_ids), rew))

            if len(rollouts) < 2:
                continue
            rews = [r for _, _, r in rollouts]
            n_ok = int(sum(rews))
            if n_ok == 0 or n_ok == len(rews):
                grpo_logs.append({"round": round_idx, "task": t.task_id, "ok": n_ok, "G": len(rews), "skipped": True})
                continue

            rescued += 1
            mean_r = sum(rews) / len(rews)
            var_r = sum((r - mean_r) ** 2 for r in rews) / len(rews)
            std_r = math.sqrt(var_r) + 1e-6
            advs = [(r - mean_r) / std_r for r in rews]

            gate.train()
            grpo_opt.zero_grad(set_to_none=True)
            pg_stats = _grpo_p4_step(model, gate, rollouts, advs, kl_beta=0.06)
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            grpo_opt.step()
            updates += 1
            log_row = {
                "round": round_idx,
                "task": t.task_id,
                "ok": n_ok,
                "G": len(rews),
                "pg_loss": round(pg_stats["pg_loss"], 4),
                "kl4": round(pg_stats["kl4"], 4),
                "alpha0": round(float(gate.alphas[0].item()), 5),
            }
            grpo_logs.append(log_row)
            print(f"[GRPO upd {updates}] {log_row}", flush=True)
        if (time.time() - t_grpo) / 60.0 >= args.max_grpo_min:
            break

    wt_s2 = evaluate_v2_wikitext_and_calibrate(model, gate, tokenizer, wt_val)
    dev_p4_s2, _ = _eval_tasks(engine, lm, gate, "p4", dev_tasks)
    dev_p2_s2, _ = _eval_tasks(engine, lm, gate, "p2_exit", dev_tasks)
    print(f"[Dev After Stage 2] p3={dev_p3_ok}/{dev_tot}  p2_exit={dev_p2_s2}/{dev_tot}  p4={dev_p4_s2}/{dev_tot}  wt={wt_s2}", flush=True)

    # Best-of Stage 1 vs Stage 2 dev gate
    kept_stage = "stage1"
    if (dev_p4_s2 > best_dev_p4) or (dev_p4_s2 == best_dev_p4 and wt_s2["ppl_p4"] <= best_ppl_p4 + 0.02 and updates > 0):
        kept_stage = "stage2"
        save_varloop_gate(
            args.out_gate,
            gate,
            meta={"stage": "stage2", "wt": wt_s2, "dev_p4": dev_p4_s2, "dev_p2": dev_p2_s2, "dev_p3": dev_p3_ok},
        )
        final_wt = wt_s2
    else:
        final_wt = wt_s1

    summary = {
        "kept_stage": kept_stage,
        "alpha0": float(gate.alphas[0].item()),
        "stage1_history": s1_history,
        "stage1_wt_cal": wt_s1,
        "stage2_wt_cal": wt_s2,
        "final_wt_cal": final_wt,
        "dev": {
            "total": dev_tot,
            "p3": dev_p3_ok,
            "p2_s1": dev_p2_s1,
            "p4_s1": dev_p4_s1,
            "p2_s2": dev_p2_s2,
            "p4_s2": dev_p4_s2,
        },
        "grpo": {
            "hard_tasks_found": len(hard_tasks),
            "updates": updates,
            "mixed_rollout_batches": rescued,
            "logs": grpo_logs,
        },
        "total_wall_sec": round(time.time() - t_start, 2),
        "gate_path": args.out_gate,
    }
    os.makedirs(os.path.dirname(args.out_log), exist_ok=True)
    with open(args.out_log, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] kept={kept_stage} saved={args.out_gate} log={args.out_log} wall={summary['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
