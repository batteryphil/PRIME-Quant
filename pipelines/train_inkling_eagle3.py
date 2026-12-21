#!/usr/bin/env python3
"""
Train `InklingEagle3Drafter` (~20.8 MB BF16, ~10.4M params) using EAGLE-3
4-step unrolled TTT training over exact harvested `h_final` + `top8_probs`.

Loads ONLY frozen `embed_tokens` + sliced 32K `lm_head` (~150 MB BF16) +
trainable drafter (~21 MB) -> uses < 3 GiB VRAM (100% freeze-proof!).
Evaluates TRUE autoregressive K=4 acceptance rate & E[L] on held-out `val_shard.pt`.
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
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
import torch.nn.functional as F
from safetensors import safe_open

from inkling_eagle3 import InklingEagle3Drafter, save_eagle3_checkpoint
from prime_quant.live_runtime import _unpack_packed_2d_fast


def _load_frozen_embed_and_head32k(ckpt_path: str, d2t_ids: torch.Tensor, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load ONLY `embed_tokens` (201024x2304 BF16), `embed_norm`, and sliced 32K `lm_head` (32768x2304 BF16)."""
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        eq = f.get_tensor("model.language_model.embed_tokens.__q")
        ed = f.get_tensor("model.language_model.embed_tokens.__d")
        en = f.get_tensor("model.language_model.embed_tokens.embed_norm.weight").to(device=device, dtype=torch.bfloat16)
        lq = f.get_tensor("lm_head.__q").index_select(0, d2t_ids.cpu())
        ld = f.get_tensor("lm_head.__d").index_select(0, d2t_ids.cpu())

    # Dequantize 32K lm_head directly to BF16 on GPU (~150 MB)
    lm_w = _unpack_packed_2d_fast(
        lq.to(device), ld.to(device), "p4_0", int(d2t_ids.shape[0]), int(ld.shape[1]) * 32, 32, torch.bfloat16
    ).contiguous()
    # Keep packed embed_tokens on GPU (~246 MB!) and unpack per-batch on the fly
    return eq.to(device).contiguous(), ed.to(device).contiguous(), en, lm_w


def _lookup_embed(ids: torch.Tensor, eq: torch.Tensor, ed: torch.Tensor, en: torch.Tensor) -> torch.Tensor:
    flat = ids.reshape(-1).to(torch.long)
    w2 = _unpack_packed_2d_fast(
        eq.index_select(0, flat),
        ed.index_select(0, flat),
        "p4_0",
        int(flat.shape[0]),
        int(ed.shape[1]) * 32,
        32,
        torch.bfloat16,
    )
    xf = w2.float()
    w2 = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * en
    return w2.view(*ids.shape, -1)


def _kl_top8_loss(
    logits_32k: torch.Tensor,     # [N, K32] float32
    top8_ids: torch.Tensor,       # [N, 8] long (target vocab IDs)
    top8_probs: torch.Tensor,     # [N, 8] float32
    t2d_map: torch.Tensor,        # [201024] long (-1 if not in shortlist)
) -> torch.Tensor:
    log_p = F.log_softmax(logits_32k, dim=-1)
    mapped = t2d_map[top8_ids.clamp(0, t2d_map.shape[0] - 1)]  # [N, 8]
    valid = (mapped >= 0).float()
    safe_idx = mapped.clamp(min=0)
    gathered_lp = torch.gather(log_p, dim=-1, index=safe_idx)
    w = top8_probs * valid
    w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    w_norm = w / w_sum
    ce = -(w_norm * gathered_lp).sum(dim=-1)
    # Only average over positions where at least one top-8 token is in shortlist
    pos_mask = (valid.sum(dim=-1) > 0).float()
    return (ce * pos_mask).sum() / pos_mask.sum().clamp(min=1.0)


@torch.no_grad()
def _eval_autoregressive(
    drafter: InklingEagle3Drafter,
    val_seqs: List[Dict[str, Any]],
    eq: torch.Tensor,
    ed: torch.Tensor,
    en: torch.Tensor,
    lm_w: torch.Tensor,
    d2t_ids: torch.Tensor,
    device: str = "cuda",
    n_anchors_per_seq: int = 16,
) -> Dict[str, Any]:
    """TRUE autoregressive K=4 validation (feeds drafter's OWN argmax tokens, NOT teacher forcing!)."""
    drafter.eval()
    step_hits = [0, 0, 0, 0]
    total_anchors = 0
    full_accept_sum = 0.0

    for rec in val_seqs:
        inp = rec["input_ids"].to(device=device, dtype=torch.long)
        h_gt = rec["h_final"].to(device=device, dtype=torch.bfloat16)
        L = int(inp.shape[0])
        if L < 32:
            continue
        # Sample evenly spaced anchor positions t with room for t+1..t+4
        stride = max(1, (L - 20) // n_anchors_per_seq)
        anchors = list(range(12, L - 5, stride))[:n_anchors_per_seq]
        # Full causal base kv using true teacher history up to L-1
        e_all = _lookup_embed(inp[1:].unsqueeze(0), eq, ed, en)  # [1, L-1, H]
        h_all = h_gt[:-1].unsqueeze(0)                            # [1, L-1, H]
        # Pre-compute prefix state via step_decode once across sequence
        kv_k = torch.zeros((1, drafter.num_kv_heads, drafter.max_window, drafter.head_dim), device=device, dtype=torch.bfloat16)
        kv_v = torch.zeros((1, drafter.num_kv_heads, drafter.max_window, drafter.head_dim), device=device, dtype=torch.bfloat16)
        anchor_set = set(anchors)
        for t in range(L - 5):
            if t in anchor_set:
                # Roll out 4 autoregressive draft steps from anchor t using ground-truth (h[t], tok[t+1])
                backup = []
                h_cur = h_all[:, t : t + 1, :]
                tok_cur = int(inp[t + 1].item())
                chain_ok = True
                acc_len = 1  # bonus token at t+1 always guaranteed
                for k in range(4):
                    slot = (t + k) % drafter.max_window
                    backup.append((slot, kv_k[:, :, slot : slot + 1, :].clone(), kv_v[:, :, slot : slot + 1, :].clone()))
                    e_cur = _lookup_embed(torch.tensor([[tok_cur]], device=device), eq, ed, en)
                    h_next = drafter.step_decode(h_cur, e_cur, kv_k, kv_v, t + k)
                    logits_k = F.linear(h_next.reshape(1, -1), lm_w)[0]
                    pred_tok = int(d2t_ids[int(logits_k.argmax().item())].item())
                    gt_tok = int(inp[t + 2 + k].item())
                    if chain_ok and pred_tok == gt_tok:
                        step_hits[k] += 1
                        acc_len += 1
                    else:
                        chain_ok = False
                    h_cur = h_next
                    tok_cur = pred_tok
                full_accept_sum += acc_len
                total_anchors += 1
                for slot, ko, vo in reversed(backup):
                    kv_k[:, :, slot : slot + 1, :].copy_(ko)
                    kv_v[:, :, slot : slot + 1, :].copy_(vo)
            # Advance ground-truth KV cache by 1 real step
            _ = drafter.step_decode(h_all[:, t : t + 1, :], e_all[:, t : t + 1, :], kv_k, kv_v, t)

    rates = [round(100.0 * c / max(total_anchors, 1), 1) for c in step_hits]
    el = full_accept_sum / max(total_anchors, 1)
    # Using live derived HIP-Graph T5_verify ~25.8ms + ~1.8ms draft -> ~27.6ms cycle
    eff_tok_s = 1000.0 * el / 27.6
    return {
        "anchors": total_anchors,
        "step_exact_pct": rates,
        "E_L": round(el, 3),
        "est_eff_tok_s_at_27_6ms": round(eff_tok_s, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="/data/prime_quant_models/eagle3_cache")
    ap.add_argument("--checkpoint", default="/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors")
    ap.add_argument("--out-path", default="/data/prime_quant_models/inkling2_eagle3_drafter.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--batch-seqs", type=int, default=4)
    ap.add_argument("--vram-fraction", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction))

    cache_dir = Path(args.cache_dir)
    d2t_ids = torch.load(cache_dir / "d2t_ids.pt", map_location="cpu", weights_only=True).to(device="cuda", dtype=torch.long)
    t2d_map = torch.full((201024,), -1, device="cuda", dtype=torch.long)
    t2d_map[d2t_ids] = torch.arange(len(d2t_ids), device="cuda", dtype=torch.long)

    print("[train] Loading frozen packed embed_tokens + sliced 32K lm_head...", flush=True)
    eq, ed, en, lm_w = _load_frozen_embed_and_head32k(args.checkpoint, d2t_ids, device="cuda")

    val_seqs = torch.load(cache_dir / "val_shard.pt", map_location="cpu", weights_only=False)
    train_seqs: List[Dict[str, Any]] = []
    for sp in sorted(cache_dir.glob("shard_*.pt")):
        train_seqs.extend(torch.load(sp, map_location="cpu", weights_only=False))
    print(f"[train] Loaded {len(train_seqs)} train seqs + {len(val_seqs)} val seqs | VRAM={torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    drafter = InklingEagle3Drafter().to(device="cuda", dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in drafter.parameters())
    print(f"[train] InklingEagle3Drafter: {n_params/1e6:.2f}M params ({n_params*2/1e6:.1f} MB BF16)", flush=True)

    opt = torch.optim.AdamW(drafter.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps_per_ep = max(1, math.ceil(len(train_seqs) / args.batch_seqs))
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(10, int(0.06 * total_steps))
    step_weights = (1.0, 0.85, 0.70, 0.55)

    best_el = -1.0
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    global_step = 0
    t_all = time.time()

    for ep in range(1, args.epochs + 1):
        drafter.train()
        random.shuffle(train_seqs)
        ep_loss_sum = 0.0
        ep_kl0_sum = 0.0
        ep_batches = 0
        t_ep = time.time()

        for b0 in range(0, len(train_seqs), args.batch_seqs):
            batch = train_seqs[b0 : b0 + args.batch_seqs]
            # LR schedule (warmup + cosine)
            if global_step < warmup_steps:
                cur_lr = args.lr * (global_step + 1) / warmup_steps
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = args.lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            b_loss_val = 0.0
            b_kl0_val = 0.0
            valid_in_b = 0

            for rec in batch:
                inp = rec["input_ids"].to(device="cuda", dtype=torch.long)
                h_gt = rec["h_final"].to(device="cuda", dtype=torch.bfloat16)
                t8_id = rec["top8_ids"].to(device="cuda", dtype=torch.long)
                t8_pr = rec["top8_probs"].to(device="cuda", dtype=torch.float32)
                L = int(inp.shape[0])
                if L < 16:
                    continue
                valid_in_b += 1

                # Alignment:
                #   h_gt[t] predicts inp[t+1]
                #   EAGLE-3 step k=0 takes (h_gt[t], emb(inp[t+1])) -> predicts h_gt[t+1] / token inp[t+2]
                #   step k=1..3 feeds predicted h_{k-1} + emb(inp[t+1+k]) -> predicts h_gt[t+1+k] / token inp[t+2+k]
                M_len = L - 5
                h_cur = h_gt[:M_len].unsqueeze(0)  # [1, M_len, H]
                seq_loss = torch.zeros((), device="cuda", dtype=torch.float32)

                for k in range(4):
                    e_k = _lookup_embed(inp[1 + k : 1 + k + M_len].unsqueeze(0), eq, ed, en)
                    h_pred = drafter.forward_train(h_cur, e_k)
                    h_target = h_gt[1 + k : 1 + k + M_len].unsqueeze(0)
                    # Hidden alignment + KL distillation on 32K shortlist
                    feat_loss = F.smooth_l1_loss(h_pred.float(), h_target.float(), beta=1.0)
                    logits_k = F.linear(h_pred[0], lm_w).float()
                    kl_loss = _kl_top8_loss(
                        logits_k,
                        t8_id[1 + k : 1 + k + M_len],
                        t8_pr[1 + k : 1 + k + M_len],
                        t2d_map,
                    )
                    if k == 0:
                        b_kl0_val += float(kl_loss.item())
                    seq_loss = seq_loss + step_weights[k] * (kl_loss + 0.5 * feat_loss)
                    h_cur = h_pred

                (seq_loss / len(batch)).backward()
                b_loss_val += float(seq_loss.item())

            if valid_in_b > 0:
                torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
                opt.step()
                ep_loss_sum += b_loss_val / valid_in_b
                ep_kl0_sum += b_kl0_val / valid_in_b
                ep_batches += 1
            global_step += 1

        val_m = _eval_autoregressive(drafter, val_seqs, eq, ed, en, lm_w, d2t_ids, device="cuda")
        avg_loss = ep_loss_sum / max(ep_batches, 1)
        avg_kl0 = ep_kl0_sum / max(ep_batches, 1)
        rec_ep = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "kl0": round(avg_kl0, 4),
            "lr": round(cur_lr, 6),
            "ep_sec": round(time.time() - t_ep, 1),
            **val_m,
        }
        history.append(rec_ep)
        mark = ""
        if val_m["E_L"] > best_el:
            best_el = val_m["E_L"]
            best_metrics = dict(rec_ep)
            save_eagle3_checkpoint(args.out_path, drafter, d2t_ids, meta=best_metrics)
            mark = " *BEST*"
        print(
            f"[ep {ep:2d}/{args.epochs}] loss={avg_loss:.3f} kl0={avg_kl0:.3f} | "
            f"val step1-4={val_m['step_exact_pct']} | E[L]={val_m['E_L']:.3f} "
            f"(~{val_m['est_eff_tok_s_at_27_6ms']:.1f} tok/s) | {rec_ep['ep_sec']:.1f}s{mark}",
            flush=True,
        )

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    out_log = {
        "best": best_metrics,
        "peak_vram_mb": round(peak_mb, 1),
        "total_sec": round(time.time() - t_all, 1),
        "history": history,
    }
    Path(args.out_path).with_suffix(".train_log.json").write_text(json.dumps(out_log, indent=2), encoding="utf-8")
    print(f"\n[train] DONE in {out_log['total_sec']:.1f}s | peak_vram={peak_mb:.0f} MB | BEST={best_metrics}", flush=True)


if __name__ == "__main__":
    main()
