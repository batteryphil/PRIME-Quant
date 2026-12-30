#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Track B: Goldilocks Native Router + Message-Input GRPO (`L6..L17` + `message_input` + `final_input`)
==================================================================================================
Updates `~3.57M` native parameters inside Inkling-2-Mini's 3-pass core with ZERO extra inference FLOPs:
  - `lm.layers[loop_start:loop_end].mlp.gate.weight` (`12 x 128 x 2304`, FP32 -> `_w_bf16` synced)
  - `lm.message_input.query` (`12 x 2304`)
  - `lm.final_input.query` (`2304`)

Mines Goldilocks mixed-outcome prompts (`0 < pass@6 < 6`) across medium/hard `code_trace`,
`math_mod`, `logic_trap`, and `gsm8k`, backpropagating outcome-verified GRPO + Schulman KL
directly through native Passes 2 & 3 at zero inference latency cost (`~87.5 tok/s`).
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
from inkling_native_tune import chunked_lm_head_forward
from inkling_smart_engine import extract_numeric_answer
from inkling_steermoe_als import build_medium_code_traces
from train_inkling_varloop_gate import CKPT_PATH, MODEL_DIR, WIKITEXT_VAL_ARROW, _encode_chat_prompt
from verifiable_rl_tasks import VerifiableTask, _gen_logic_tasks, _gen_math_tasks, _gen_trace_tasks, build_split

OUT_DELTA = "/data/prime_quant_models/inkling2_router_msg_grpo.pt"
OUT_LOG = os.path.join(REPO_ROOT, "benchmarks", "router_msg_grpo_log.json")


def sync_router_bf16(lm) -> None:
    """Keeps fast HIP-graph `_w_bf16` router buffers synchronized with FP32 `mlp.gate.weight`."""
    for layer in lm.layers:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_w_bf16"):
            gate._w_bf16.copy_(gate.weight.detach().to(torch.bfloat16))


def select_router_msg_params(model) -> List[Tuple[str, torch.nn.Parameter]]:
    """Marks ONLY `L_core.mlp.gate.weight`, `message_input.query`, and `final_input.query` trainable."""
    lm = model.model.language_model
    for p in model.parameters():
        p.requires_grad_(False)
    loop_start = int(lm.config.loop_layer_index_start)
    loop_end = int(lm.config.loop_layer_index_end)

    selected: List[Tuple[str, torch.nn.Parameter]] = []
    for l_idx in range(loop_start, loop_end):
        w = lm.layers[l_idx].mlp.gate.weight
        if w.dtype != torch.float32:
            w.data = w.data.float()
        w.requires_grad_(True)
        selected.append((f"layers.{l_idx}.mlp.gate.weight", w))

    for name, mod in (("message_input.query", lm.message_input), ("final_input.query", lm.final_input)):
        q = mod.query
        if q.dtype != torch.float32:
            q.data = q.data.float()
        q.requires_grad_(True)
        selected.append((name, q))
    return selected


def snapshot_selected_params(selected: List[Tuple[str, torch.nn.Parameter]]) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in selected}


@torch.no_grad()
def load_selected_snapshot(lm, selected: List[Tuple[str, torch.nn.Parameter]], snap: Dict[str, torch.Tensor]) -> None:
    for name, p in selected:
        p.data.copy_(snap[name].to(device=p.device, dtype=p.dtype))
    sync_router_bf16(lm)


def save_router_msg_delta(path: str, selected: List[Tuple[str, torch.nn.Parameter]], base_snap: Dict[str, torch.Tensor], meta: Optional[dict] = None) -> None:
    deltas = {name: (p.detach().cpu() - base_snap[name]).float() for name, p in selected}
    torch.save({"deltas": deltas, "meta": dict(meta or {})}, path)


@torch.no_grad()
def apply_router_msg_delta(model, path: str, scale: float = 1.0) -> Dict[str, torch.Tensor]:
    """Applies saved router + message_input deltas with O(1) snapshot restoration."""
    lm = model.model.language_model
    selected = select_router_msg_params(model)
    base_snap = snapshot_selected_params(selected)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    deltas = ckpt["deltas"]
    for name, p in selected:
        if name in deltas:
            p.data.add_((float(scale) * deltas[name]).to(device=p.device, dtype=p.dtype))
    sync_router_bf16(lm)
    return base_snap


@torch.no_grad()
def restore_router_msg_params(model, base_snap: Dict[str, torch.Tensor]) -> None:
    lm = model.model.language_model
    selected = select_router_msg_params(model)
    load_selected_snapshot(lm, selected, base_snap)


def forward_native_core_hidden(
    model: Inkling2LoopForConditionalGeneration,
    input_ids: torch.LongTensor,
    checkpoint_layers: bool = True,
    logits_slice: Optional[slice] = None,
) -> torch.Tensor:
    """
    Runs frozen `L0..L5` + `Pass 1` under `torch.no_grad()`, then gradient-checkpoints
    native Passes `2..3` + `L18..L23` coda (`message_input.query`, `mlp.gate.weight`, `final_input.query`).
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

    # Anchor gradient graph cleanly at Pass 2 entry
    pre_h = pre_h.detach().requires_grad_(torch.is_grad_enabled())
    pre_bs = pre_bs.detach()
    prev_bs = bs[..., num_pre + 1 :, :].detach()
    prev_h = h.detach().requires_grad_(torch.is_grad_enabled())

    for loop_idx in range(1, native_passes):
        if loop_idx > 1:
            prev_bs = bs[..., num_pre + 1 :, :]
            prev_h = h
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


def _grpo_native_step(
    model: Inkling2LoopForConditionalGeneration,
    selected: List[Tuple[str, torch.nn.Parameter]],
    base_snap: Dict[str, torch.Tensor],
    rollouts: List[Tuple[torch.LongTensor, int, float]],
    advs: List[float],
    kl_beta: float = 0.05,
    chunk_tokens: int = 32,
) -> Dict[str, float]:
    lm = model.model.language_model
    nz = [
        (seq_cpu, p_len, adv)
        for (seq_cpu, p_len, _), adv in zip(rollouts, advs)
        if abs(adv) > 1e-4 and int(seq_cpu.shape[1]) <= 560
    ]
    if not nz:
        return {"pg_loss": 0.0, "kl": 0.0}
    inv_g = 1.0 / float(len(nz))
    tot_pg, tot_kl = 0.0, 0.0

    train_snap = snapshot_selected_params(selected)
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

            # 1) Exact base reference log-probs (h_base freed before backward)
            load_selected_snapshot(lm, selected, base_snap)
            lp_b_chunks: List[torch.Tensor] = []
            with torch.no_grad():
                h_base = forward_native_core_hidden(model, seq_ids, checkpoint_layers=False, logits_slice=resp_slice)
                for t0 in range(0, C, chunk_tokens):
                    t1 = min(t0 + chunk_tokens, C)
                    tc = targets[:, t0:t1]
                    lg_b = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_base[:, t0:t1, :], vocab_chunk=32768).float())
                    lsm_b = F.log_softmax(lg_b, dim=-1)
                    lp_b_chunks.append(lsm_b.gather(-1, tc.unsqueeze(-1)).squeeze(-1).detach())
                    del lg_b, lsm_b
                del h_base
            torch.cuda.empty_cache()

            # 2) Restore current policy weights and backpropagate
            load_selected_snapshot(lm, selected, train_snap)
            h_cur = forward_native_core_hidden(model, seq_ids, checkpoint_layers=True, logits_slice=resp_slice)
            grad_h = torch.zeros_like(h_cur)

            for ci, t0 in enumerate(range(0, C, chunk_tokens)):
                t1 = min(t0 + chunk_tokens, C)
                tc = targets[:, t0:t1]
                lp_b = lp_b_chunks[ci]

                hc = h_cur[:, t0:t1, :].detach().requires_grad_(True)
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
            torch.autograd.backward([h_cur], [grad_h])
            del h_cur, grad_h, lp_b_chunks, seq_ids, targets
            gc.collect()
            torch.cuda.empty_cache()

    return {"pg_loss": tot_pg, "kl": tot_kl}


@torch.no_grad()
def _eval_wt2_native(model, tokenizer, wt_val: List[str]) -> float:
    nlls = []
    with native_autograd_ops():
        for txt in wt_val:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
            if ids.shape[1] < 24:
                continue
            h = forward_native_core_hidden(model, ids, checkpoint_layers=False, logits_slice=slice(0, -1))
            targs = ids[:, 1:]
            C = int(targs.shape[1])
            for t0 in range(0, C, 32):
                t1 = min(t0 + 32, C)
                lg = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h[:, t0:t1, :], vocab_chunk=32768).float())
                lsm = F.log_softmax(lg, dim=-1)
                nlls.append(-lsm.gather(-1, targs[:, t0:t1].unsqueeze(-1)).squeeze(-1).flatten().cpu())
    return float(torch.exp(torch.cat(nlls).mean()).item())


def _build_goldilocks_and_dev() -> Tuple[List[VerifiableTask], List[VerifiableTask]]:
    tr_split = [t for t in build_split("train") if t.category != "code_write"]
    by_cat: Dict[str, List[VerifiableTask]] = {"med_trace": [], "math_mod": [], "logic_trap": [], "math_gsm": [], "hard_trace": []}
    by_cat["med_trace"] = build_medium_code_traces(random.Random(91919), 24, prefix="gld_med")
    by_cat["hard_trace"] = _gen_trace_tasks(random.Random(88888), 12, prefix="gld_hard")
    for t in tr_split:
        if t.category in by_cat and t.category != "code_trace":
            by_cat[t.category].append(t)

    gsm_arrow = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/main/**/*train.arrow", recursive=True))[0]
    gsm_tr = Dataset.from_file(gsm_arrow)
    for i in range(1500, 1620):
        row = gsm_tr[i]
        if len(row["answer"].splitlines()) < 4:
            continue
        tgt = extract_numeric_answer(row["answer"])
        if tgt is None:
            continue
        prompt = row["question"] + "\nSolve step by step carefully and put your final number after ####."
        by_cat["math_gsm"].append(VerifiableTask(f"gld_gsm_{i}", "math_gsm", prompt, tgt, lambda a, _t=tgt: extract_numeric_answer(a) == _t))
        if len(by_cat["math_gsm"]) >= 16:
            break

    goldilocks_pool: List[VerifiableTask] = []
    for k in range(24):
        for b in ("med_trace", "math_gsm", "logic_trap", "math_mod", "hard_trace"):
            if k < len(by_cat[b]):
                goldilocks_pool.append(by_cat[b][k])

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
    return goldilocks_pool, dev_tasks[:18]


@torch.no_grad()
def _eval_dev(engine: Inkling2GraphEngine, tasks: List[VerifiableTask]) -> int:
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
    ap = argparse.ArgumentParser(description="Track B: Goldilocks Native Router + Message-Input GRPO")
    ap.add_argument("--grpo-g", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--max-grpo-min", type=float, default=8.0)
    ap.add_argument("--out-pt", type=str, default=OUT_DELTA)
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
    torch.cuda.synchronize()
    lm = model.model.language_model

    selected = select_router_msg_params(model)
    n_trainable = sum(p.numel() for _, p in selected)
    base_snap = snapshot_selected_params(selected)

    wt_val = [r["text"].strip() for r in Dataset.from_file(WIKITEXT_VAL_ARROW) if len(r["text"].strip()) >= 220][:10]
    ppl_base = _eval_wt2_native(model, tokenizer, wt_val)

    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=2048, vault_mode="off", speculative=False)
    grpo_pool, dev_tasks = _build_goldilocks_and_dev()
    dev_base = _eval_dev(engine, dev_tasks)
    print(f"[Track B Init] trainable={n_trainable:,} params | base_dev={dev_base}/{len(dev_tasks)} | base_wt2={ppl_base:.4f}", flush=True)

    opt = torch.optim.AdamW([p for _, p in selected], lr=args.lr, weight_decay=0.01)
    t_grpo = time.time()
    updates = 0
    mixed_batches = 0
    logs = []
    best_dev = dev_base
    best_ppl = ppl_base
    save_router_msg_delta(args.out_pt, selected, base_snap, meta={"stage": "init", "dev_ok": dev_base, "wt2_ppl": ppl_base})

    for idx, t in enumerate(grpo_pool):
        if (time.time() - t_grpo) / 60.0 >= args.max_grpo_min:
            break
        p_ids = _encode_chat_prompt(tokenizer, t.prompt, effort="medium")
        if len(p_ids) > 220:
            continue

        rollouts: List[Tuple[torch.LongTensor, int, float]] = []
        for k in range(args.grpo_g):
            raw, _, _, _ = engine.generate(
                t.prompt, reasoning_effort="medium", temperature=0.82, top_p=0.95,
                max_new_tokens=384, max_thinking_tokens=192, seed=8100 + idx * 20 + k,
            )
            g_ids = list(engine._last_gen_ids)
            _, ans = parse_inkling_output(raw)
            rew = 1.0 if t.verify(ans if ans else raw) else 0.0
            seq = torch.tensor(p_ids + g_ids, dtype=torch.long).unsqueeze(0)
            if 6 <= (seq.shape[1] - len(p_ids)) and seq.shape[1] <= 560:
                rollouts.append((seq, len(p_ids), rew))

        if len(rollouts) < 2:
            continue
        rews = [r for _, _, r in rollouts]
        n_ok = int(sum(rews))
        if n_ok == 0 or n_ok == len(rews):
            logs.append({"task": t.task_id, "cat": t.category, "ok": n_ok, "G": len(rews), "skipped": True})
            continue

        mixed_batches += 1
        mean_r = sum(rews) / len(rews)
        var_r = sum((r - mean_r) ** 2 for r in rews) / len(rews)
        std_r = math.sqrt(var_r) + 1e-6
        advs = [(r - mean_r) / std_r for r in rews]

        opt.zero_grad(set_to_none=True)
        pg_st = _grpo_native_step(model, selected, base_snap, rollouts, advs, kl_beta=args.kl_beta)
        torch.nn.utils.clip_grad_norm_([p for _, p in selected], 1.0)
        opt.step()
        sync_router_bf16(lm)
        updates += 1

        delta_norms = [round(float((p.detach().cpu() - base_snap[n]).norm().item()), 4) for n, p in selected]
        row = {
            "upd": updates,
            "task": t.task_id,
            "cat": t.category,
            "ok": n_ok,
            "G": len(rews),
            "pg_loss": round(pg_st["pg_loss"], 4),
            "kl": round(pg_st["kl"], 4),
            "mean_delta_norm": round(sum(delta_norms) / len(delta_norms), 4),
        }
        logs.append(row)
        print(f"[Router+Msg GRPO upd {updates}] {row}", flush=True)

    ppl_final = _eval_wt2_native(model, tokenizer, wt_val)
    dev_final = _eval_dev(engine, dev_tasks)
    kept = "grpo_trained" if updates > 0 else "init"
    if updates > 0:
        save_router_msg_delta(
            args.out_pt, selected, base_snap,
            meta={"stage": kept, "dev_ok": dev_final, "dev_base": dev_base, "wt2_ppl": ppl_final, "updates": updates},
        )
    print(f"[Track B Done] updates={updates} | dev={dev_final}/{len(dev_tasks)} (base={dev_base}) | wt2={ppl_final:.4f} (base={ppl_base:.4f})", flush=True)

    summary = {
        "n_trainable": n_trainable,
        "updates": updates,
        "mixed_batches": mixed_batches,
        "dev_tot": len(dev_tasks),
        "dev_base": dev_base,
        "dev_final": dev_final,
        "wt2_base": round(ppl_base, 4),
        "wt2_final": round(ppl_final, 4),
        "logs": logs,
        "out_pt": args.out_pt,
        "wall_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(args.out_log), exist_ok=True)
    with open(args.out_log, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
