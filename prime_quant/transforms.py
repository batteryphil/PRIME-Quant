# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
r"""
Zero-Runtime-Overhead Offline Similarity Pre-Transformations (`FP64 -> target_dtype`)
=====================================================================================
Applies exact function-preserving algebraic gauge transformations BEFORE quantization:

1. **MHA / GQA Value-Output Walsh-Hadamard Head Rotation (`H_d`, `d = head_dim`)**:
   - Standard MHA (`n_kv_heads == n_heads`, e.g., `UMT5-XXL` `H_64`, `Wan 2.2 DiT` `H_128`):
     `W_V' = (I_{n_h} \otimes H_d) W_V`,  `b_V' = b_V (I_{n_h} \otimes H_d^T)`,
     `W_O' = W_O (I_{n_h} \otimes H_d^T)`.
   - Grouped-Query Attention (`n_heads = g * n_kv_heads`, e.g., `Llama-3` 8 KV heads <-> 32 Q/O heads):
     Since each KV head `h_kv` is broadcast identically to `g` query heads `(g*h_kv .. g*h_kv + g - 1)`,
     rotating each KV head by symmetric orthogonal `H_d` rotates every repeated head output `att_h @ V_h`
     by `H_d^T = H_d`, which cancels identically against `W_O (I_{n_h} \otimes H_d)`!
   - Crucial property for `G = 32` group quantization: `H_d` is **strictly orthogonal** (`||H_d x||_2 = ||x||_2`),
     suppressing channel outliers *without* inflating intra-group dynamic range.

2. **SwiGLU `up_proj <-> down_proj` Outlier Equilibration (Per-Row / `G >= 64` LLM MLPs Only)**:
   - Balances `up_proj` row spikes against `down_proj` column spikes (`F.silu(gate) * (up * s) @ (down / s)`),
     simultaneously protecting dynamic Group-128 INT8 activation scales (`k_quant_g128`).
   - NOTE: Never apply non-orthogonal per-column diagonal scaling (`SmoothQuant`) before small-group (`G = 32`)
     weight-only quantization on iterative ODE/DiT blocks, as multiplying adjacent columns within a 32-weight
     block by varying scalars `[0.35, 2.85]` artificially inflates intra-group crest factors.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn


def build_hadamard_f64(n: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Constructs exact normalized Sylvester-Hadamard matrix `H_n` (`H_n^T = H_n`, `H_n^2 = I_n`) in `float64`."""
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard dimension must be a power of 2, got {n}"
    h = torch.tensor([[1.0]], device=device, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


@torch.no_grad()
def apply_mha_vo_hadamard(
    v_proj: nn.Linear,
    o_proj: nn.Linear,
    num_heads: int,
    head_dim: int,
    num_kv_heads: Optional[int] = None,
) -> None:
    """
    In-place exact `FP64` Walsh-Hadamard head rotation across `v_proj` and `o_proj`
    (supports both standard MHA and Grouped-Query Attention `num_kv_heads <= num_heads`).
    """
    n_kv = num_heads if num_kv_heads is None else num_kv_heads
    assert num_heads % n_kv == 0
    dev = v_proj.weight.device
    hd = build_hadamard_f64(head_dim, device=dev)

    wv = v_proj.weight.data.double().view(n_kv, head_dim, -1)
    v_proj.weight.data.copy_(
        torch.einsum("ij,hjk->hik", hd, wv).reshape(n_kv * head_dim, -1).to(v_proj.weight.dtype)
    )
    if v_proj.bias is not None:
        bv = v_proj.bias.data.double().view(n_kv, head_dim)
        v_proj.bias.data.copy_((bv @ hd.t()).reshape(-1).to(v_proj.bias.dtype))

    wo = o_proj.weight.data.double().view(-1, num_heads, head_dim)
    o_proj.weight.data.copy_(
        torch.einsum("ohj,ij->ohi", wo, hd).reshape(-1, num_heads * head_dim).to(o_proj.weight.dtype)
    )


@torch.no_grad()
def apply_swiglu_up_down_balance(
    up_proj: nn.Linear,
    down_proj: nn.Linear,
    clamp_min: float = 0.35,
    clamp_max: float = 2.0,
    mode: str = "l2_col",
) -> torch.Tensor:
    """
    In-place exact `FP64` SwiGLU intermediate-channel equilibration between `up_proj` (`[ffn, dim]`)
    and `down_proj` (`[dim, ffn]`) for `P2_G32`/`P4_G64` LLMs with dynamic INT8 activations.
    Returns the applied per-channel scale vector `s` where `up_proj' = up_proj / s` and `down_proj' = down_proj * s`
    (for `mode="l2_col"`, matching the production Llama-3 pipeline) or `up_proj' = up_proj * s`, `down_proj' = down_proj / s`
    (for `mode="amax_geom"`).
    """
    w_up = up_proj.weight.data.double()
    w_dn = down_proj.weight.data.double()
    if mode == "l2_col":
        col_n = w_dn.norm(dim=0).clamp(min=1e-12)
        s = (col_n.median() / col_n).clamp(clamp_min, clamp_max)
        up_proj.weight.data.copy_((w_up / s.unsqueeze(1)).to(up_proj.weight.dtype))
        if up_proj.bias is not None:
            up_proj.bias.data.copy_((up_proj.bias.data.double() / s).to(up_proj.bias.dtype))
        down_proj.weight.data.copy_((w_dn * s.unsqueeze(0)).to(down_proj.weight.dtype))
    elif mode == "amax_geom":
        r_up = w_up.abs().amax(dim=1).clamp(min=1e-6)
        c_dn = w_dn.abs().amax(dim=0).clamp(min=1e-6)
        s = torch.sqrt(c_dn / r_up).clamp(clamp_min, clamp_max)
        up_proj.weight.data.copy_((w_up * s.unsqueeze(1)).to(up_proj.weight.dtype))
        if up_proj.bias is not None:
            up_proj.bias.data.copy_((up_proj.bias.data.double() * s).to(up_proj.bias.dtype))
        down_proj.weight.data.copy_((w_dn / s.unsqueeze(0)).to(down_proj.weight.dtype))
    else:
        raise ValueError(f"Unknown SwiGLU balance mode={mode!r}; expected 'l2_col' or 'amax_geom'")
    return s.float()


def build_signed_perm_hadamard_f64(
    n: int,
    signs: torch.Tensor,
    perm: torch.Tensor,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Construct exact pre-Hadamard orthogonal Q = diag(signs) @ P @ H_n in FP64 (||Q Q^T - I_n|| ~ 1e-15).
    `signs` is +/-1 [n] and `perm` is an index permutation [n].
    Pre-multiplying by diag(signs) @ P rotates the input coordinates before H_n mixing so
    coherent column spikes no longer interfere constructively along any Hadamard row.
    """
    hd = build_hadamard_f64(n, device=device)
    s = signs.to(device=device, dtype=torch.float64).view(-1)
    p = perm.to(device=device, dtype=torch.long).view(-1)
    return s.unsqueeze(1) * hd[p, :]


def _quantize_p2_surrogate_mse(w_rot: torch.Tensor, group_size: int = 32) -> float:
    """Exact 1-step ALS P2_G32 MSE on symmetric 4-level codebook {-3, -1, +1, +3}."""
    rows, cols = w_rot.shape
    ng = cols // group_size
    g = w_rot[:, : ng * group_size].reshape(-1, group_size)
    s0 = (g.abs().amax(dim=1, keepdim=True) / 3.0).clamp(min=1e-9)
    idx = torch.clamp(torch.floor((g / s0 + 3.0) * 0.5 + 0.5), 0.0, 3.0)
    q = idx * 2.0 - 3.0
    s_opt = (g * q).sum(dim=1, keepdim=True) / q.pow(2).sum(dim=1, keepdim=True).clamp(min=1e-9)
    return float((g - s_opt * q).pow(2).sum().item())


@torch.no_grad()
def find_greedy_hadamard_alignment(
    w_2d: torch.Tensor,
    block_size: int = 64,
    group_size: int = 32,
    n_restarts: int = 3,
    max_sweeps: int = 2,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Greedy Hadamard Alignment (arXiv:2612.01389 style) for block-orthogonal P2_G32/P4_G32 preconditioning.
    Finds pre-Hadamard signed permutation Q = diag(signs) @ P @ H_d minimizing P2_G32 ALS MSE along `cols`.
    Returns `(Q_f64 [block_size, block_size], signs [block_size], perm [block_size])` where W' = W @ Q.
    """
    assert block_size > 0 and (block_size & (block_size - 1)) == 0
    dev = w_2d.device
    hd = build_hadamard_f64(block_size, device=dev).float()
    rows, cols = w_2d.shape
    n_blk = cols // block_size
    assert n_blk >= 1 and (block_size % min(block_size, group_size)) == 0
    gs = min(block_size, group_size)

    # Collapse [rows, n_blk * block_size] -> [(rows * n_blk), block_size] using top-energy rows for fast search
    w_blk = w_2d[:, : n_blk * block_size].float().reshape(-1, block_size)
    if w_blk.shape[0] > 512:
        row_e = w_blk.pow(2).sum(dim=1)
        top_idx = torch.topk(row_e, k=512, largest=True).indices
        w_sample = w_blk[top_idx]
    else:
        w_sample = w_blk

    # Candidate initializations: (1) identity (guaranteed baseline), (2) interleave high/low column energy, (3+) random
    col_energy = w_sample.pow(2).mean(dim=0)
    sorted_cols = torch.argsort(col_energy, descending=True)
    interleaved = torch.empty(block_size, dtype=torch.long, device=dev)
    lo, hi = 0, block_size - 1
    for i in range(block_size):
        if (i & 1) == 0:
            interleaved[i] = sorted_cols[lo]
            lo += 1
        else:
            interleaved[i] = sorted_cols[hi]
            hi -= 1

    inits = [
        (torch.ones(block_size, device=dev, dtype=torch.float32), torch.arange(block_size, device=dev)),
        (torch.ones(block_size, device=dev, dtype=torch.float32), interleaved),
    ]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    for _ in range(max(0, n_restarts)):
        rs = (torch.randint(0, 2, (block_size,), generator=gen, dtype=torch.int64) * 2 - 1).to(dev, dtype=torch.float32)
        rp = torch.randperm(block_size, generator=gen).to(dev)
        inits.append((rs, rp))

    best_score = float("inf")
    best_signs = torch.ones(block_size, device=dev, dtype=torch.float32)
    best_perm = torch.arange(block_size, device=dev, dtype=torch.long)

    # Order coordinates by energy so greedy refinement targets outlier-heavy dimensions first
    hot_coords = torch.argsort(col_energy, descending=True).tolist()
    half = block_size // 2

    for s_init, p_init in inits:
        signs = s_init.clone()
        perm = p_init.clone()
        q = signs.unsqueeze(1) * hd[perm, :]
        w_rot = w_sample @ q
        score = _quantize_p2_surrogate_mse(w_rot, group_size=gs)

        for _sw in range(max_sweeps):
            improved = False
            for j in hot_coords:
                p_j = int(perm[j].item())
                delta_s = (-2.0 * signs[j]) * w_sample[:, j : j + 1] @ hd[p_j : p_j + 1, :]
                w_rot_try = w_rot + delta_s
                sc_try = _quantize_p2_surrogate_mse(w_rot_try, group_size=gs)
                if sc_try < score * (1.0 - 1e-6):
                    signs[j] = -signs[j]
                    w_rot = w_rot_try
                    score = sc_try
                    improved = True
            for k in range(min(32, half)):
                a = hot_coords[k]
                b = hot_coords[block_size - 1 - k]
                pa = int(perm[a].item())
                pb = int(perm[b].item())
                if pa == pb:
                    continue
                diff_h = hd[pb : pb + 1, :] - hd[pa : pa + 1, :]
                delta_p = (signs[a] * w_sample[:, a : a + 1] - signs[b] * w_sample[:, b : b + 1]) @ diff_h
                w_rot_try = w_rot + delta_p
                sc_try = _quantize_p2_surrogate_mse(w_rot_try, group_size=gs)
                if sc_try < score * (1.0 - 1e-6):
                    perm[a], perm[b] = pb, pa
                    w_rot = w_rot_try
                    score = sc_try
                    improved = True
            if not improved:
                break

        if score < best_score:
            best_score = score
            best_signs = signs
            best_perm = perm

    q_f64 = build_signed_perm_hadamard_f64(block_size, best_signs, best_perm, device=dev)
    return q_f64, best_signs, best_perm


@torch.no_grad()
def apply_mha_vo_gha(
    v_proj: nn.Linear,
    o_proj: nn.Linear,
    num_heads: int,
    head_dim: int,
    num_kv_heads: Optional[int] = None,
    n_restarts: int = 3,
    max_sweeps: int = 2,
) -> Dict[str, Any]:
    """
    Function-preserving FP64 Greedy Hadamard Alignment across v_proj and o_proj.
    Optimizes Q = H_d @ diag(s) @ P on o_proj's head_dim blocks (where G=32 groups live)
    so W_O' = W_O @ (I_{nh} x Q) and W_V' = (I_{n_kv} x Q^T) @ W_V (exact cancellation!).
    """
    n_kv = num_heads if num_kv_heads is None else num_kv_heads
    assert num_heads % n_kv == 0
    dev = o_proj.weight.device
    wo_flat = o_proj.weight.data.reshape(-1, head_dim)
    before_crest = float(
        (wo_flat.abs().amax(dim=1).clamp(min=1e-9) / wo_flat.pow(2).mean(dim=1).sqrt().clamp(min=1e-9)).mean().item()
    )

    q_f64, signs, perm = find_greedy_hadamard_alignment(
        wo_flat, block_size=head_dim, group_size=32, n_restarts=n_restarts, max_sweeps=max_sweeps
    )
    qt_f64 = q_f64.t()

    # Exact algebraic cancellation: y = W_O (attn @ W_V x) = (W_O Q) (attn @ (Q^T W_V) x)
    wv = v_proj.weight.data.double().view(n_kv, head_dim, -1)
    v_proj.weight.data.copy_(
        torch.einsum("ij,hjk->hik", qt_f64, wv).reshape(n_kv * head_dim, -1).to(v_proj.weight.dtype)
    )
    if v_proj.bias is not None:
        bv = v_proj.bias.data.double().view(n_kv, head_dim)
        v_proj.bias.data.copy_((bv @ qt_f64.t()).reshape(-1).to(v_proj.bias.dtype))

    wo = o_proj.weight.data.double().view(-1, num_heads, head_dim)
    o_proj.weight.data.copy_(
        torch.einsum("ohj,ji->ohi", wo, q_f64).reshape(-1, num_heads * head_dim).to(o_proj.weight.dtype)
    )

    wo_after = o_proj.weight.data.reshape(-1, head_dim)
    after_crest = float(
        (wo_after.abs().amax(dim=1).clamp(min=1e-9) / wo_after.pow(2).mean(dim=1).sqrt().clamp(min=1e-9)).mean().item()
    )
    return {
        "head_dim": head_dim,
        "crest_before": round(before_crest, 4),
        "crest_after": round(after_crest, 4),
        "signs_flipped": int((signs < 0).sum().item()),
        "perm_changed": int((perm != torch.arange(head_dim, device=dev)).sum().item()),
    }


@torch.no_grad()
def apply_block_ortho(
    w2: torch.Tensor,
    q_blk: torch.Tensor,
    m_chunk: int = 131072,
) -> torch.Tensor:
    """
    Applies a block-orthogonal matrix `Q_blk [B, B]` cleanly across `[R, C]` (`C % B == 0`) via
    chunked matmuls (`M <= m_chunk`) so ROCm rocBLAS `M >= 524,288` row-zeroing is never triggered.
    Returns rotated `[R, C]` in `w2.dtype`.
    """
    assert w2.ndim == 2 and q_blk.ndim == 2 and q_blk.shape[0] == q_blk.shape[1]
    rows, cols = w2.shape
    blk = int(q_blk.shape[0])
    assert cols % blk == 0, f"cols={cols} must be divisible by block size B={blk}"
    dev = w2.device
    q_f32 = q_blk.to(device=dev, dtype=torch.float32)
    w_blk = w2.float().reshape(-1, blk)
    m_tot = w_blk.shape[0]
    if m_tot <= m_chunk:
        return (w_blk @ q_f32).reshape(rows, cols).to(w2.dtype)
    out = torch.empty((m_tot, blk), device=dev, dtype=torch.float32)
    for s0 in range(0, m_tot, m_chunk):
        s1 = min(s0 + m_chunk, m_tot)
        out[s0:s1] = w_blk[s0:s1] @ q_f32
    return out.reshape(rows, cols).to(w2.dtype)
