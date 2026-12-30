#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant `thinkingmachines/Inkling-2-Mini` (`26.4B` / `3.4B` Active Looped MoE) Quantizer
============================================================================================
Compresses the official `20.16 GB` mixed NVFP4/MXFP8 (`52.8 GB` BF16) `Inkling-2-Mini` model
into an in-VRAM `~8.83 GB` (Max-Compression `P2_G32`), `~9.17 GB` (Asymmetric `down_proj`
Looped-Core), or `~10.87 GB` (Top-8 Looped-Core Protected `P4_G32`) SafeTensors v2 checkpoint
that hydrates from `torch.device("meta")` in `~5.5s` and runs 100% natively in VRAM on a 16 GB
GPU via fused Triton kernels (`~46 tok/s` on AMD RX 9060 XT).

Upgrades from Empirical KLD Sensitivity Ablation:
  - `--calib-gptq`: Collects (and caches) exact BF16 Teacher activation Hessians `H_in` across
    all 48 logical passes on a diverse, disjoint code+math+prose calibration corpus, applying:
      * Full Schur-Metric Cholesky-GPTQ (`max_frob_ratio=1.35`) to `self_attn` (`q/k/v/o` +
        `o_proj.gate_proj`), `lm_head`, and all 24 MoE `gate_up_proj` banks (`[2304, 2304]`).
      * Per-expert empirical-Bayes diagonal-Hessian weighted multi-ratio Lloyd-Max across all
        3,072 MoE `down_proj` experts (`24 x 128`).
  - `--protect-layers` / `--protect-down-layers`: Targets Inkling-2-Mini's empirically most
    sensitive 3x looped-core layers (`L08..L16`, especially `L11, L16, L14, L09, L15, L12`,
    plus full-attention prelude `L05`) rather than naive first/last heuristics.
  - Protects `_keep_in_fp32_modules_strict` (MoE routers + `e_score_correction_bias`, short
    convs, attention residuals, loop message gates) and `message_gate.down_proj` (`min_dim < 256`)
    in exact `FP32` / `BF16` — avoiding both the `llama.cpp` looped-scale bug and Unsloth's
    documented `message_gate.down_proj` 4-bit loss spike.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import (
    P2_LUT_LIST,
    P2_MIDS_LIST,
    P4_LUT_LIST,
    PrimeLiveMoEExperts,
    PrimeLiveModule,
    block_gptq_p2_v4,
    gptq_quantize_prime,
    load_prime_safetensors,
    pack_p2_u8,
    pack_p4_u8,
    prepare_gptq_hessian,
    prepare_p2_v4_block_gptq,
    quantize_p2_v4_weighted,
    quantize_pack_prime_fast,
    save_prime_safetensors,
    set_submod,
    weight_to_2d_tap_separated,
)
from prime_quant.hip_quant import FMT_TO_ID, get_hip_quant_ext
from prime_quant.live_runtime import _get_fp32_patterns, _is_fp32_protected

EVAL_CODE_TEXT = """\
from collections import deque
from typing import Dict, List, Optional, Tuple


def shortest_path_with_keys(grid: List[str]) -> int:
    \"\"\"Returns minimum steps to collect all lowercase keys ('a'-'f') in a grid with doors ('A'-'F').\"\"\"
    rows, cols = len(grid), len(grid[0])
    all_keys = 0
    start_r = start_c = 0
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            if ch == '@':
                start_r, start_c = r, c
            elif 'a' <= ch <= 'f':
                all_keys |= 1 << (ord(ch) - ord('a'))

    q = deque([(start_r, start_c, 0, 0)])
    visited = {(start_r, start_c, 0)}
    while q:
        r, c, mask, dist = q.popleft()
        if mask == all_keys:
            return dist
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            ch = grid[nr][nc]
            if ch == '#':
                continue
            if 'A' <= ch <= 'F' and not (mask & (1 << (ord(ch) - ord('A')))):
                continue
            nmask = mask | (1 << (ord(ch) - ord('a'))) if 'a' <= ch <= 'f' else mask
            state = (nr, nc, nmask)
            if state not in visited:
                visited.add(state)
                q.append((nr, nc, nmask, dist + 1))
    return -1
"""

# Disjoint prose/math/chat snippets (zero overlap with eval_inkling2_kld.py!)
_DISJOINT_CALIB_SNIPPETS: List[str] = [
    """\
In distributed consensus protocols such as Raft and Multi-Paxos, state machine replication separates
leader election from log replication so that safety holds even under arbitrary network partitions.
Each server maintains a monotonically increasing term number and persists its current vote and log
entries to durable storage before acknowledging remote procedure calls. A leader commits an entry
only after replicating it to a quorum of followers during its current term, preventing stale leaders
from overwriting committed state upon reconnecting after a partition heals.
""",
    """\
Let G = (V, E) be a connected undirected graph with positive edge weights w: E -> R+.
Kruskal's algorithm sorts edges in non-decreasing order of weight and maintains a disjoint-set union
data structure with path compression and union by rank. For each edge (u, v), if Find(u) != Find(v),
the edge is added to the spanning forest T and the components are merged. By the cut property of
minimum spanning trees, every safe edge added belongs to some minimum spanning tree of G, yielding
O(|E| log |V|) total runtime.
""",
    """\
SELECT d.department_name,
       COUNT(e.employee_id) AS headcount,
       ROUND(AVG(e.salary), 2) AS avg_salary,
       PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY e.salary) AS median_salary
FROM departments d
LEFT JOIN employees e ON e.department_id = d.department_id
WHERE e.hire_date >= DATE '2022-01-01' AND e.status = 'ACTIVE'
GROUP BY d.department_name
HAVING COUNT(e.employee_id) >= 5
ORDER BY avg_salary DESC;
""",
    (
        "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"
        "<|message_user|><|content_text|>Explain how to implement a monotonic deque for sliding window maximum in O(n) time.<|end_message|>"
        "<|message_model|><|content_thinking|>We maintain indices in a deque whose values are strictly decreasing. "
        "Before pushing index i, pop from the back while nums[dq[-1]] <= nums[i]. "
        "Pop from the front if dq[0] <= i - k. Once i >= k - 1, nums[dq[0]] is the window maximum. "
        "Each element enters and leaves the deque at most once, so total time is O(n).<|end_message|>"
        "<|message_model|><|content_text|>Use a double-ended queue storing indices with strictly decreasing values. "
        "For each index `i`, evict out-of-window indices from the left (`dq[0] <= i - k`) and pop smaller values "
        "from the right (`nums[dq[-1]] <= nums[i]`) before appending `i`. The front `nums[dq[0]]` gives each "
        "window's maximum in O(1) amortized time per step.<|end_message|><|content_model_end_sampling|>"
    ),
]


def build_disjoint_calib_sequences(tokenizer, n_seqs: int = 8, seq_len: int = 512) -> List[List[int]]:
    """Builds `n_seqs` diverse `seq_len`-token sequences from Python stdlib + disjoint prose/SQL/chat."""
    import argparse as _m1
    import difflib as _m2
    import heapq as _m3
    import statistics as _m4
    import urllib.parse as _m5

    chunks: List[str] = list(_DISJOINT_CALIB_SNIPPETS)
    for mod in (_m3, _m4, _m2, _m5, _m1):
        try:
            src = inspect.getsource(mod)
            # Slice middle portions to cover code + docstrings cleanly
            chunks.append(src[:6000])
            if len(src) > 12000:
                chunks.append(src[8000:14000])
        except Exception:
            pass

    all_ids: List[int] = []
    for txt in chunks:
        all_ids.extend(tokenizer.encode(txt, add_special_tokens=False))

    seqs: List[List[int]] = []
    for i in range(n_seqs):
        s0 = (i * seq_len) % max(1, len(all_ids) - seq_len)
        seqs.append(all_ids[s0 : s0 + seq_len])
    return seqs


@torch.no_grad()
def collect_teacher_hessians(
    model: Inkling2LoopForConditionalGeneration,
    tokenizer,
    cache_path: Optional[str] = None,
    n_seqs: int = 6,
    seq_len: int = 512,
) -> Dict[str, torch.Tensor]:
    """
    Collects exact BF16 Teacher activation Hessians across all 48 logical passes on CPU:
      - `lin:<module_path>` -> `[cols, cols]` fp32 Hessian for attention projections & `lm_head`
      - `moe_gu:<layer>`    -> `[2304, 2304]` fp32 layer-input Hessian for `gate_up_proj`
      - `moe_dn_diag:<layer>` -> `[128, 1152]` fp32 per-expert diagonal SwiGLU energy + hit counts `moe_dn_cnt:<layer>`
    """
    if cache_path and os.path.exists(cache_path):
        print(f"[calib] Loading cached BF16 Teacher Hessians from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    seqs = build_disjoint_calib_sequences(tokenizer, n_seqs=n_seqs, seq_len=seq_len)
    print(f"[calib] Collecting BF16 Teacher Hessians over {len(seqs)} x {seq_len} = {len(seqs)*seq_len} disjoint tokens on CPU...", flush=True)

    lin_h: Dict[str, torch.Tensor] = {}
    lin_n: Dict[str, int] = {}
    moe_gu_h: Dict[int, torch.Tensor] = {}
    moe_gu_n: Dict[int, int] = {}
    moe_dn_sq: Dict[int, torch.Tensor] = {}
    moe_dn_cnt: Dict[int, torch.Tensor] = {}
    handles = []

    def make_lin_hook(name: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            n = x.shape[0]
            h = x.t() @ x
            if name not in lin_h:
                lin_h[name] = h
                lin_n[name] = n
            else:
                lin_h[name].add_(h)
                lin_n[name] += n
        return _hook

    n_layers = int(model.config.text_config.num_hidden_layers)
    n_experts = int(model.config.text_config.n_routed_experts)
    inter_dim = int(model.config.text_config.intermediate_size)
    h_dim = int(model.config.text_config.hidden_size)

    for li in range(n_layers):
        attn = model.model.language_model.layers[li].self_attn
        for sub in ("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.gate_proj", "o_proj.linear"):
            mpath = f"model.language_model.layers.{li}.self_attn.{sub}"
            cur = attn
            for p in sub.split("."):
                cur = getattr(cur, p)
            handles.append(cur.register_forward_hook(make_lin_hook(mpath)))

        moe_gu_h[li] = torch.zeros((h_dim, h_dim), dtype=torch.float32)
        moe_gu_n[li] = 0
        moe_dn_sq[li] = torch.zeros((n_experts, inter_dim), dtype=torch.float32)
        moe_dn_cnt[li] = torch.zeros((n_experts,), dtype=torch.float32)

        def make_moe_hook(layer_idx: int):
            def _hook(mod, inp, _out):
                hs, top_k_idx, _top_k_w = inp[0], inp[1], inp[2]
                x = hs.detach().float()
                moe_gu_h[layer_idx].add_(x.t() @ x)
                moe_gu_n[layer_idx] += int(x.shape[0])
                # Collect exact per-expert SwiGLU post-activation squared energy for down_proj
                expert_mask = F.one_hot(top_k_idx, num_classes=mod.num_experts + 1).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                for ei_t in expert_hit:
                    ei = int(ei_t[0].item())
                    if ei >= mod.num_experts:
                        continue
                    _, tok_idx = torch.where(expert_mask[ei])
                    cur_x = hs[tok_idx]
                    gu = F.linear(cur_x, mod.gate_up_proj[ei])
                    h_mid = mod._apply_gate(gu).float()
                    moe_dn_sq[layer_idx][ei].add_(h_mid.pow(2).sum(dim=0))
                    moe_dn_cnt[layer_idx][ei] += float(tok_idx.numel())
            return _hook

        handles.append(model.model.language_model.layers[li].mlp.experts.register_forward_hook(make_moe_hook(li)))

    handles.append(model.lm_head.register_forward_hook(make_lin_hook("lm_head")))

    t0 = time.time()
    try:
        for si, ids in enumerate(seqs):
            t_s = time.time()
            inp = torch.tensor([ids], dtype=torch.long, device="cpu")
            _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
            print(f"  [calib] seq {si + 1}/{len(seqs)} ({len(ids)} toks) in {time.time() - t_s:.1f}s", flush=True)
    finally:
        for h in handles:
            h.remove()

    payload: Dict[str, torch.Tensor] = {}
    for k, h in lin_h.items():
        payload[f"lin:{k}"] = (h / max(1, lin_n[k])).contiguous()
    for li in range(n_layers):
        payload[f"moe_gu:{li}"] = (moe_gu_h[li] / max(1, moe_gu_n[li])).contiguous()
        payload[f"moe_dn_sq:{li}"] = moe_dn_sq[li].contiguous()
        payload[f"moe_dn_cnt:{li}"] = moe_dn_cnt[li].contiguous()

    print(f"[calib] Collected {len(payload)} Hessian tensors in {time.time() - t0:.1f}s", flush=True)
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(payload, cache_path)
        print(f"[calib] Cached Hessians -> {cache_path} ({os.path.getsize(cache_path) / 1e6:.1f} MB)", flush=True)
    return payload


@torch.no_grad()
def quantize_chunk_diag_weighted(
    w_chunk: torch.Tensor,      # [n_e, rows, cols]
    h_diag_chunk: torch.Tensor, # [n_e, cols]
    fmt: str,
    group_size: int = 32,
    device: str = "cuda",
    max_frob_ratio: float = 1.35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched exact diagonal-Hessian weighted multi-ratio Lloyd-Max quantizer (`p2_0` or `p4_0`, `G=32`)
    over `[n_e, rows, cols]` experts minimizing `sum_j h_{e,j} (W_{e,i,j} - d_{e,i} * q_{e,i,j})^2`
    with monotonic per-row Frobenius safety gate.
    """
    n_e, rows, cols = w_chunk.shape
    G = group_size
    assert cols % G == 0
    n_groups = cols // G
    is_p2 = fmt == "p2_0"
    out_q_dtype = torch.uint8 if is_p2 else torch.int8

    hip_ext = (
        get_hip_quant_ext()
        if (torch.cuda.is_available() and str(device).startswith("cuda") and (G == 32 or (G == 64 and fmt == "p4_0")))
        else None
    )
    if hip_ext is not None:
        fmt_id = FMT_TO_ID[fmt]
        w_g_flat = w_chunk.reshape(n_e * rows, cols).to(device=device, dtype=torch.float32)
        h_dev = h_diag_chunk.to(device=device, dtype=torch.float32).contiguous()
        q_rtn_dev, d_rtn_dev, w_rtn_dev = hip_ext.prime_rtn_quant_unpacked_hip(
            w_g_flat, int(cols), int(fmt_id), int(G), True, False, None, 1
        )
        q_w, d_w, w_w = hip_ext.prime_rtn_quant_unpacked_hip(
            w_g_flat, int(cols), int(fmt_id), int(G), True, False, h_dev, int(rows)
        )
        hd_row = h_dev.unsqueeze(1).expand(n_e, rows, cols).reshape(n_e * rows, cols)
        dw_w = w_g_flat - w_w
        dw_r = w_g_flat - w_rtn_dev
        err_w_h = (dw_w.pow(2) * hd_row).sum(dim=1)
        err_r_h = (dw_r.pow(2) * hd_row).sum(dim=1)
        keep = err_w_h < err_r_h
        if max_frob_ratio is not None:
            keep = keep & (dw_w.pow(2).sum(dim=1) <= float(max_frob_ratio) * dw_r.pow(2).sum(dim=1))
        q_fin = torch.where(keep.unsqueeze(1), q_w, q_rtn_dev)
        d_fin = torch.where(keep.unsqueeze(1), d_w, d_rtn_dev)
        w_fin = torch.where(keep.unsqueeze(1), w_w, w_rtn_dev)
        del w_g_flat, h_dev, hd_row, dw_w, dw_r, q_rtn_dev, d_rtn_dev, w_rtn_dev, q_w, d_w, w_w
        return q_fin.cpu(), d_fin.cpu(), w_fin

    w_flat = w_chunk.reshape(n_e * rows, cols)
    q_rtn, d_rtn, w_rtn = gptq_quantize_prime(w_flat, cols, fmt=fmt, group_size=G, H_in=None, device=device)

    w_g = w_chunk.to(device=device, dtype=torch.float32)
    hd = h_diag_chunk.to(device=device, dtype=torch.float32).reshape(n_e, 1, n_groups, G)

    if is_p2:
        lut = torch.tensor(P2_LUT_LIST, device=device, dtype=torch.float32)
        mids = torch.tensor(P2_MIDS_LIST, device=device, dtype=torch.float32)
        zero_idx = 2
        ratios = [0.62, 0.72, 0.81, 0.89, 0.96, 1.03, 1.10]
        alphas = [r / 23.0 for r in ratios] + [-r / 23.0 for r in ratios] + [r / 17.0 for r in ratios] + [-r / 17.0 for r in ratios]
    else:
        lut = torch.tensor(P4_LUT_LIST, device=device, dtype=torch.float32)
        mids = 0.5 * (lut[:-1] + lut[1:])
        zero_idx = 8
        ratios = [0.76, 0.83, 0.89, 0.94, 0.98, 1.02, 1.06]
        alphas = [r / 127.0 for r in ratios] + [-r / 127.0 for r in ratios] + [r / 101.0 for r in ratios] + [-r / 101.0 for r in ratios]

    signed_alphas = torch.tensor(alphas, device=device, dtype=torch.float32).view(1, len(alphas), 1)
    s_cand = torch.sign(signed_alphas)

    wb = w_g.view(n_e, rows, n_groups, G).reshape(-1, G)
    hb = hd.expand(n_e, rows, n_groups, G).reshape(-1, G)
    n_blk = wb.shape[0]
    d_w_f = torch.empty((n_blk,), dtype=torch.float16, device=device)
    q_w_f = torch.empty((n_blk, G), dtype=out_q_dtype, device=device)

    for s0 in range(0, n_blk, 65536):
        s1 = min(s0 + 65536, n_blk)
        xb = wb[s0:s1]
        h_s = hb[s0:s1].unsqueeze(1)
        mx = xb.abs().amax(dim=1, keepdim=True).unsqueeze(1)
        nz = mx.squeeze(-1).squeeze(-1) > 0.0
        dc = (mx.clamp(min=1e-8) * signed_alphas).to(torch.float16).float()
        xbe = xb.unsqueeze(1)
        for _ in range(3):
            inv = torch.where(dc.abs() > 1e-8, 1.0 / torch.where(dc.abs() > 1e-8, dc, torch.ones_like(dc)), torch.zeros_like(dc))
            ic = torch.searchsorted(mids, xbe * inv)
            qc = lut[ic]
            nm = (h_s * xbe * qc).sum(dim=2, keepdim=True)
            dn = (h_s * qc * qc).sum(dim=2, keepdim=True).clamp(min=1e-8)
            dc = (s_cand * ((nm / dn) * s_cand).clamp(min=1e-7)).to(torch.float16).float()
        inv = torch.where(dc.abs() > 1e-8, 1.0 / torch.where(dc.abs() > 1e-8, dc, torch.ones_like(dc)), torch.zeros_like(dc))
        ic = torch.searchsorted(mids, xbe * inv)
        qc = lut[ic]
        err = (h_s * (xbe - dc * qc).pow(2)).sum(dim=2)
        bi = err.argmin(dim=1, keepdim=True)
        d_w_f[s0:s1] = torch.where(nz, dc.squeeze(2).gather(1, bi).squeeze(1), torch.zeros_like(xb[:, 0])).to(torch.float16)
        q_sel = ic.gather(1, bi.unsqueeze(2).expand(-1, 1, G)).squeeze(1)
        q_w_f[s0:s1] = torch.where(nz.unsqueeze(1), q_sel, torch.full_like(xb, zero_idx, dtype=torch.long)).to(out_q_dtype)

    d_w = d_w_f.view(n_e * rows, n_groups)
    q_w = q_w_f.view(n_e * rows, cols)
    w_w = (lut[q_w.long()].view(n_e * rows, n_groups, G) * d_w.float().unsqueeze(-1)).view(n_e * rows, cols)

    hd_row = h_diag_chunk.to(device=device, dtype=torch.float32).unsqueeze(1).expand(n_e, rows, cols).reshape(n_e * rows, cols)
    w_g_flat = w_g.reshape(n_e * rows, cols)
    if w_rtn.numel() == 0:
        w_rtn_dev = (lut[q_rtn.to(device, dtype=torch.long)].view(n_e * rows, n_groups, G) * d_rtn.to(device, dtype=torch.float32).unsqueeze(-1)).view(n_e * rows, cols)
    else:
        w_rtn_dev = w_rtn.to(device)
    dw_w = w_g_flat - w_w
    dw_r = w_g_flat - w_rtn_dev
    err_w_h = (dw_w.pow(2) * hd_row).sum(dim=1)
    err_r_h = (dw_r.pow(2) * hd_row).sum(dim=1)
    keep = err_w_h < err_r_h
    if max_frob_ratio is not None:
        keep = keep & (dw_w.pow(2).sum(dim=1) <= float(max_frob_ratio) * dw_r.pow(2).sum(dim=1))

    q_fin = torch.where(keep.unsqueeze(1), q_w, q_rtn.to(device))
    d_fin = torch.where(keep.unsqueeze(1), d_w, d_rtn.to(device))
    w_fin = torch.where(keep.unsqueeze(1), w_w, w_rtn_dev)
    del w_g, wb, hb, w_rtn, w_rtn_dev, w_w, dw_w, dw_r, hd_row
    return q_fin.cpu(), d_fin.cpu(), w_fin


@torch.no_grad()
def quantize_3d_experts_bank(
    w_3d: torch.Tensor,
    fmt: str,
    group_size: int = 32,
    expert_chunk: int = 32,
    device: str = "cuda",
    H_shared: Optional[torch.Tensor] = None,
    h_diag_per_expert: Optional[torch.Tensor] = None,
    max_frob_ratio: Optional[float] = 1.35,
    double_quant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Quantizes a 3D MoE tensor `[E, rows, cols]` in batched GPU chunks:
      - If `fmt == "p2_v4"`: runs 4D Gaussian VQ (`block_gptq_p2_v4` if `H_shared`, `quantize_p2_v4_weighted` if `h_diag_per_expert`, else unweighted).
      - Else if `H_shared` (`[cols, cols]`) is provided: runs full Schur-Metric Cholesky-GPTQ.
      - Else if `h_diag_per_expert` (`[E, cols]`) is provided: runs batched per-expert diagonal-Hessian Lloyd-Max.
      - Else: runs fused GPU isotropic multi-ratio Lloyd-Max + bit-pack + exact FP64 SNR (`quantize_pack_prime_fast`).
    """
    E, rows, cols = w_3d.shape
    assert cols % group_size == 0, f"cols={cols} must be divisible by group_size={group_size}"
    pack_div = 4 if fmt in ("p2_0", "q2_0", "p2_v4") else 2
    n_groups = cols // group_size

    if fmt == "p2_v4":
        q_pack = torch.empty((E, rows, cols // pack_div), dtype=torch.uint8, device="cpu")
        d_f16 = torch.empty((E, rows, n_groups), dtype=torch.float16, device="cpu")
        h_gu_diag = None
        if H_shared is not None and h_diag_per_expert is None:
            hd_raw = torch.diagonal(H_shared.float()).clamp(min=1e-8).to(device=device)
            h_gu_diag = (hd_raw / hd_raw.mean().clamp(min=1e-8)).clamp(0.15, 20.0).contiguous()

        sig_sq = 0.0
        err_sq = 0.0
        chunk_sz = 16 if (h_gu_diag is not None or h_diag_per_expert is not None) else 32
        for e0 in range(0, E, chunk_sz):
            e1 = min(e0 + chunk_sz, E)
            n_e = e1 - e0
            w_sub = w_3d[e0:e1].reshape(n_e * rows, cols)
            w_ref = w_sub.to(device=device, dtype=torch.float32)
            if h_gu_diag is not None:
                qp, dc, w_deq = quantize_p2_v4_weighted(
                    w_ref,
                    h_diag=h_gu_diag,
                    group_size=group_size,
                    n_iters=2,
                    max_frob_ratio=None,
                    double_quant=double_quant,
                    device=device,
                )
            elif h_diag_per_expert is not None:
                h_exp = (
                    h_diag_per_expert[e0:e1]
                    .to(device=device, dtype=torch.float32)
                    .unsqueeze(1)
                    .expand(n_e, rows, cols)
                    .reshape(n_e * rows, cols)
                )
                qp, dc, w_deq = quantize_p2_v4_weighted(
                    w_ref,
                    h_diag=h_exp,
                    group_size=group_size,
                    n_iters=2,
                    max_frob_ratio=None,
                    double_quant=double_quant,
                    device=device,
                )
            else:
                qp, dc, w_deq = quantize_p2_v4_weighted(
                    w_ref,
                    h_diag=None,
                    group_size=group_size,
                    n_iters=2,
                    max_frob_ratio=None,
                    double_quant=double_quant,
                    device=device,
                )
            sig_sq += float(w_ref.pow(2).sum().item())
            err_sq += float((w_ref - w_deq.float()).pow(2).sum().item())
            del w_ref, w_deq
            q_pack[e0:e1].copy_(qp.view(n_e, rows, cols // pack_div))
            d_f16[e0:e1].copy_(dc.view(n_e, rows, n_groups))

        del h_gu_diag
        snr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
        return q_pack, d_f16, snr_db

    # Zero-copy fused data-free fast path: BF16/FP16 -> packed uint8 + fp16 scales + exact FP64 SNR on GPU!
    if H_shared is None and h_diag_per_expert is None:
        qp_flat, d_flat, sig_sq, err_sq = quantize_pack_prime_fast(
            w_3d.reshape(E * rows, cols), cols, fmt=fmt, group_size=group_size, device=device
        )
        snr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
        return qp_flat.view(E, rows, cols // pack_div), d_flat.view(E, rows, n_groups), snr_db

    q_pack = torch.empty((E, rows, cols // pack_div), dtype=torch.uint8, device="cpu")
    d_f16 = torch.empty((E, rows, n_groups), dtype=torch.float16, device="cpu")

    precomp_h = (
        prepare_gptq_hessian(H_shared, cols, cols, group_size=group_size, device=device)
        if (H_shared is not None and h_diag_per_expert is None)
        else None
    )

    sig_sq = 0.0
    err_sq = 0.0
    chunk_sz = 32 if (H_shared is not None or h_diag_per_expert is not None) else expert_chunk
    for e0 in range(0, E, chunk_sz):
        e1 = min(e0 + chunk_sz, E)
        n_e = e1 - e0
        w_sub = w_3d[e0:e1]
        if h_diag_per_expert is not None:
            qc, dc, w_deq = quantize_chunk_diag_weighted(
                w_sub,
                h_diag_per_expert[e0:e1],
                fmt=fmt,
                group_size=group_size,
                device=device,
                max_frob_ratio=max_frob_ratio or 1.35,
            )
            w_ref = w_sub.reshape(n_e * rows, cols).to(device=device, dtype=torch.float32)
        else:
            w_chunk = w_sub.reshape(n_e * rows, cols)
            qc, dc, w_deq = gptq_quantize_prime(
                w_chunk,
                cols,
                fmt=fmt,
                group_size=group_size,
                H_in=H_shared,
                device=device,
                max_frob_ratio=max_frob_ratio if H_shared is not None else None,
                precomputed_hessian=precomp_h,
            )
            w_ref = w_chunk.to(device=device, dtype=torch.float32)
        sig_sq += float(w_ref.pow(2).sum().item())
        err_sq += float((w_ref - w_deq.float()).pow(2).sum().item())
        del w_ref, w_deq

        qp = pack_p2_u8(qc) if fmt == "p2_0" else pack_p4_u8(qc)
        q_pack[e0:e1].copy_(qp.view(n_e, rows, cols // pack_div))
        d_f16[e0:e1].copy_(dc.view(n_e, rows, n_groups))

    del precomp_h
    snr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
    return q_pack, d_f16, snr_db


@torch.no_grad()
def quantize_linear_or_emb(
    mod: nn.Module,
    fmt: str,
    group_size: int = 32,
    device: str = "cuda",
    H_in: Optional[torch.Tensor] = None,
    max_frob_ratio: Optional[float] = 1.35,
) -> Tuple[PrimeLiveModule, float]:
    w2, rows, cols, orig_shape, tap_perm = weight_to_2d_tap_separated(mod, G=group_size)
    if H_in is None:
        qp, dc, sig, err = quantize_pack_prime_fast(w2, cols, fmt=fmt, group_size=group_size, device=device)
        snr_db = 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30)) if sig > 0.0 else float("nan")
    elif rows > 32768:
        # Large vocab tables (lm_head: 200K rows) stream in 16K-row chunks, factorizing H_in ONCE!
        precomp_h = prepare_gptq_hessian(H_in, cols, w2.shape[1], group_size=group_size, device=device)
        q_cpu = torch.empty((rows, w2.shape[1]), dtype=torch.uint8 if fmt == "p2_0" else torch.int8, device="cpu")
        d_cpu = torch.empty((rows, w2.shape[1] // group_size), dtype=torch.float16, device="cpu")
        sig, err = 0.0, 0.0
        for r0 in range(0, rows, 16384):
            r1 = min(r0 + 16384, rows)
            qc, dc, w_deq = gptq_quantize_prime(
                w2[r0:r1],
                cols,
                fmt=fmt,
                group_size=group_size,
                H_in=H_in,
                device=device,
                max_frob_ratio=max_frob_ratio,
                precomputed_hessian=precomp_h,
            )
            w_ref = w2[r0:r1, :cols].to(device=device, dtype=torch.float32)
            sig += float(w_ref.pow(2).sum().item())
            err += float((w_ref - w_deq[:, :cols].float()).pow(2).sum().item())
            q_cpu[r0:r1].copy_(qc)
            d_cpu[r0:r1].copy_(dc)
            del w_ref, w_deq
        del precomp_h
        qp = pack_p2_u8(q_cpu) if fmt == "p2_0" else pack_p4_u8(q_cpu)
        dc = d_cpu
        snr_db = 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))
    else:
        qc, dc, w_deq = gptq_quantize_prime(
            w2, cols, fmt=fmt, group_size=group_size, H_in=H_in, device=device, max_frob_ratio=max_frob_ratio
        )
        if w_deq.numel() > 0:
            w_ref = w2[:, :cols].to(device=device, dtype=torch.float32)
            sig = float(w_ref.pow(2).sum().item())
            err = float((w_ref - w_deq[:, :cols].float()).pow(2).sum().item())
            snr_db = 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))
            del w_ref, w_deq
        else:
            snr_db = float("nan")
        qp = pack_p2_u8(qc) if fmt == "p2_0" else pack_p4_u8(qc)

    bt = mod.bias.detach().cpu().to(torch.bfloat16) if getattr(mod, "bias", None) is not None and mod.bias is not None else None
    op_kind = "embedding" if isinstance(mod, nn.Embedding) else "linear"
    live = PrimeLiveModule(
        op_kind=op_kind,
        fmt=fmt,
        orig_shape=orig_shape,
        cols=cols,
        tap_perm=tap_perm,
        q_pack=qp,
        d_f16=dc,
        bias=bt,
        compute_dtype=torch.bfloat16,
    )
    if op_kind == "embedding" and hasattr(mod, "embed_norm") and mod.embed_norm is not None:
        live.embed_norm = mod.embed_norm
    return live, snr_db


def _parse_layer_set(spec: str, n_layers: int) -> Set[int]:
    spec = (spec or "").strip().lower()
    if not spec or spec == "none":
        return set()
    if spec == "all":
        return set(range(n_layers))
    if spec == "loop":
        return set(range(6, 18))
    if spec == "loop_top8":
        return {5, 8, 9, 11, 12, 14, 15, 16}
    if spec == "loop_top4":
        return {9, 11, 14, 16}
    return {int(x.strip()) for x in spec.split(",") if x.strip()}


@torch.no_grad()
def eval_text_ppl(model: nn.Module, tokenizer, text: str, device: str) -> Tuple[float, float, int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0, :-1].float()
    targets = inp[0, 1:]
    loss = float(F.cross_entropy(logits, targets).item())
    return loss, math.exp(min(loss, 20.0)), len(ids)


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize thinkingmachines/Inkling-2-Mini to PRIME-Quant P2_G32 + P4_G32")
    ap.add_argument("--model-path", type=str, default="/data/prime_quant_models/Inkling-2-Mini")
    ap.add_argument("--out-safetensors", type=str, default="/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors")
    ap.add_argument("--report-json", type=str, default=None)
    ap.add_argument("--expert-fmt", type=str, default="p2_0", choices=["p2_0", "p2_v4", "p4_0"])
    ap.add_argument("--double-quant", action="store_true", help="Enable 2.31 bpw INT8 super-block double-quant scales for P2_V4")
    ap.add_argument("--protect-tail-experts", type=int, default=0, help="Legacy: keep final N MoE layers in P4_G32")
    ap.add_argument("--protect-layers", type=str, default="", help="Layer indices or preset (loop|loop_top8|loop_top4|11,16,14,9) to keep full MoE in P4_G32")
    ap.add_argument("--protect-down-layers", type=str, default="", help="Layer indices or preset (loop|loop_top8|loop_top4|all) to keep MoE down_proj ONLY in P4_G32 (+85 MB/layer)")
    ap.add_argument("--calib-gptq", action="store_true", help="Enable Teacher-BF16 Hessian-Aware Schur-GPTQ on attention, lm_head, and MoE")
    ap.add_argument("--calib-attn-only", action="store_true", help="Fast exact Schur-GPTQ on dense self_attn & lm_head only (25s, zero sparse-expert variance)")
    ap.add_argument("--hessian-cache", type=str, default="/data/prime_quant_models/inkling2_hessians.pt")
    ap.add_argument("--calib-seqs", type=int, default=6)
    ap.add_argument("--max-frob-ratio", type=float, default=1.35)
    ap.add_argument("--other-fmt", type=str, default="p4_0", choices=["p4_0", "bf16"])
    ap.add_argument("--min-linear-dim", type=int, default=256)
    ap.add_argument("--eval-ref-cpu", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})", flush=True)

    t0 = time.time()
    print("[1/5] Loading tokenizer & dequantizing official NVFP4/MXFP8 Inkling-2-Mini -> BF16 on CPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    cfg = AutoConfig.from_pretrained(args.model_path)
    n_layers = int(cfg.text_config.num_hidden_layers)

    prot_full = _parse_layer_set(args.protect_layers, n_layers)
    if args.protect_tail_experts > 0:
        prot_full.update(range(n_layers - args.protect_tail_experts, n_layers))
    prot_down = _parse_layer_set(args.protect_down_layers, n_layers) | prot_full

    use_hessians = args.calib_gptq or args.calib_attn_only
    use_moe_hess = args.calib_gptq and not args.calib_attn_only
    print(
        f"[cfg] expert_fmt={args.expert_fmt} | calib_attn={use_hessians} | calib_moe={use_moe_hess} | "
        f"protect_full={sorted(prot_full)} | protect_down_only={sorted(prot_down - prot_full)} | other_fmt={args.other_fmt}",
        flush=True,
    )

    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()
    print(f"[1/5] Loaded BF16 reference on CPU in {time.time() - t0:.1f}s", flush=True)

    hessians: Dict[str, torch.Tensor] = {}
    if use_hessians:
        hessians = collect_teacher_hessians(model, tokenizer, cache_path=args.hessian_cache, n_seqs=args.calib_seqs, seq_len=512)

    ref_code_loss, ref_code_ppl = None, None
    if args.eval_ref_cpu:
        ref_code_loss, ref_code_ppl, n_ev = eval_text_ppl(model, tokenizer, EVAL_CODE_TEXT, device="cpu")
        print(f"[ref] Official code_loss={ref_code_loss:.4f} | code_ppl={ref_code_ppl:.3f} ({n_ev} tokens)", flush=True)

    fp32_pats = _get_fp32_patterns(model)

    t_q = time.time()
    print(f"[2/5] Quantizing 24 MoE expert banks (24.46B params) on {device}...", flush=True)
    moe_snrs: List[Dict[str, object]] = []
    for li in range(n_layers):
        t_l = time.time()
        mpath = f"model.language_model.layers.{li}.mlp.experts"
        exp_mod = model.model.language_model.layers[li].mlp.experts
        gu_fmt = "p4_0" if li in prot_full else args.expert_fmt
        dn_fmt = "p4_0" if li in prot_down else args.expert_fmt

        h_gu = hessians.get(f"moe_gu:{li}") if use_moe_hess else None
        h_dn_diag = None
        if use_moe_hess and f"moe_dn_sq:{li}" in hessians:
            sq = hessians[f"moe_dn_sq:{li}"].float()
            cnt = hessians[f"moe_dn_cnt:{li}"].float().unsqueeze(1)
            # Empirical-Bayes shrinkage toward uniform for rarely activated experts
            raw_mean_sq = sq / cnt.clamp(min=1.0)
            row_mean = raw_mean_sq.mean(dim=1, keepdim=True).clamp(min=1e-8)
            normed = raw_mean_sq / row_mean
            conf = (cnt / (cnt + 16.0)).clamp(0.0, 0.90)
            h_dn_diag = (conf * normed + (1.0 - conf) * 1.0).clamp(0.15, 20.0)

        gu_q, gu_d, snr_gu = quantize_3d_experts_bank(
            exp_mod.gate_up_proj.data,
            fmt=gu_fmt,
            group_size=32,
            expert_chunk=8,
            device=device,
            H_shared=h_gu,
            max_frob_ratio=args.max_frob_ratio,
            double_quant=args.double_quant,
        )
        dn_q, dn_d, snr_dn = quantize_3d_experts_bank(
            exp_mod.down_proj.data,
            fmt=dn_fmt,
            group_size=32,
            expert_chunk=8,
            device=device,
            h_diag_per_expert=h_dn_diag,
            max_frob_ratio=args.max_frob_ratio,
            double_quant=args.double_quant,
        )
        live_moe = PrimeLiveMoEExperts(
            fmt=gu_fmt,
            dn_fmt=dn_fmt,
            num_experts=exp_mod.num_experts,
            hidden_dim=exp_mod.hidden_dim,
            intermediate_dim=exp_mod.intermediate_dim,
            gu_q=gu_q,
            gu_d=gu_d,
            dn_q=dn_q,
            dn_d=dn_d,
            act_fn=exp_mod.act_fn,
            compute_dtype=torch.bfloat16,
        )
        set_submod(model, mpath, live_moe)
        del exp_mod
        moe_snrs.append({"layer": li, "gu_fmt": gu_fmt, "dn_fmt": dn_fmt, "gu_snr_db": round(snr_gu, 2), "dn_snr_db": round(snr_dn, 2)})
        if li in (0, 5, 9, 11, 14, 16, 17, 23):
            print(
                f"  L{li:02d} [{gu_fmt}/{dn_fmt}] | gate_up SNR={snr_gu:5.2f} dB | down SNR={snr_dn:5.2f} dB | {time.time() - t_l:.1f}s",
                flush=True,
            )
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    mean_gu = sum(x["gu_snr_db"] for x in moe_snrs) / len(moe_snrs)
    mean_dn = sum(x["dn_snr_db"] for x in moe_snrs) / len(moe_snrs)
    print(f"[2/5] Quantized all 24 MoE banks in {time.time() - t_q:.1f}s | mean SNR: gate_up={mean_gu:.2f} dB, down={mean_dn:.2f} dB", flush=True)

    lin_snrs: List[float] = []
    n_p4_lin = 0
    if args.other_fmt == "p4_0":
        t_o = time.time()
        print("[3/5] Quantizing Attention (Schur-GPTQ if calib), embed_tokens, lm_head & Vision Tower -> P4_G32...", flush=True)
        emb_live, _ = quantize_linear_or_emb(model.model.language_model.embed_tokens, fmt="p4_0", group_size=32, device=device)
        set_submod(model, "model.language_model.embed_tokens", emb_live)
        n_p4_lin += 1

        targets = []
        for mname, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if _is_fp32_protected(mname, fp32_pats) or _is_fp32_protected(f"{mname}.weight", fp32_pats):
                continue
            if min(mod.in_features, mod.out_features) < args.min_linear_dim:
                continue
            targets.append((mname, mod))

        for mname, mod in targets:
            h_lin = hessians.get(f"lin:{mname}") if use_hessians else None
            live, snr = quantize_linear_or_emb(
                mod, fmt="p4_0", group_size=32, device=device, H_in=h_lin, max_frob_ratio=args.max_frob_ratio
            )
            set_submod(model, mname, live)
            n_p4_lin += 1
            if not math.isnan(snr):
                lin_snrs.append(snr)
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(
            f"[3/5] Quantized {n_p4_lin} non-MoE modules -> P4_G32 in {time.time() - t_o:.1f}s | "
            f"mean SNR={sum(lin_snrs) / max(1, len(lin_snrs)):.2f} dB (min={min(lin_snrs):.2f} dB)",
            flush=True,
        )

    t_s = time.time()
    print(f"[4/5] Saving compressed SafeTensors v2 -> {args.out_safetensors} ...", flush=True)
    extra_meta = {
        "source_model": "thinkingmachines/Inkling-2-Mini",
        "expert_fmt": args.expert_fmt,
        "calib_gptq": str(int(args.calib_gptq)),
        "protect_layers": ",".join(map(str, sorted(prot_full))),
        "protect_down_layers": ",".join(map(str, sorted(prot_down - prot_full))),
        "other_fmt": args.other_fmt,
    }
    sz_bytes = save_prime_safetensors(model, args.out_safetensors, extra_meta=extra_meta)
    print(f"[4/5] Saved {sz_bytes / 1e9:.3f} GB ({sz_bytes / (1024**3):.3f} GiB) in {time.time() - t_s:.1f}s", flush=True)

    del model, hessians
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    print("[5/5] Hydrating brand-new torch.device('meta') skeleton -> GPU VRAM & evaluating code PPL...", flush=True)
    t_load = time.time()
    with torch.device("meta"):
        live_model = Inkling2LoopForConditionalGeneration(cfg)
    load_stats = load_prime_safetensors(live_model, args.out_safetensors, device=device, compute_dtype=torch.bfloat16)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        alloc_gb = torch.cuda.memory_allocated() / 1e9
    else:
        alloc_gb = 0.0
    load_secs = time.time() - t_load
    q_code_loss, q_code_ppl, n_ev = eval_text_ppl(live_model, tokenizer, EVAL_CODE_TEXT, device=device)
    print(
        f"[5/5] Hydrated in {load_secs:.2f}s | Disk={load_stats['file_mb']/1e3:.3f} GB | "
        f"VRAM={load_stats['resident_vram_mb']/1e3:.3f} GB (alloc={alloc_gb:.3f} GB) | "
        f"code_ppl={q_code_ppl:.3f} (loss={q_code_loss:.4f}, {n_ev} toks)",
        flush=True,
    )

    report = {
        "source_model": args.model_path,
        "out_safetensors": args.out_safetensors,
        "calib_gptq": args.calib_gptq,
        "protect_layers": sorted(prot_full),
        "protect_down_only": sorted(prot_down - prot_full),
        "disk_gb": round(sz_bytes / 1e9, 3),
        "resident_vram_gb": round(load_stats["resident_vram_mb"] / 1e3, 3),
        "meta_load_secs": round(load_secs, 2),
        "moe_mean_gu_snr_db": round(mean_gu, 2),
        "moe_mean_dn_snr_db": round(mean_dn, 2),
        "moe_per_layer": moe_snrs,
        "quant_code_loss": round(q_code_loss, 4),
        "quant_code_ppl": round(q_code_ppl, 3),
    }
    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[done] Report saved to {args.report_json}", flush=True)


if __name__ == "__main__":
    main()
