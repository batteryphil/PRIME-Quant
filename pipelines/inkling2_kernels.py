# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Exact Fused Triton Decode Kernels for `thinkingmachines/Inkling-2-Mini`
=======================================================================
Eliminates the `~43 ms/tok` non-quantized PyTorch/rocBLAS overhead inside `Inkling-2-Mini`'s
48-pass looped decode step while preserving 100% exact mathematical parity with Hugging Face
`transformers.models.inkling2_loop.modeling_inkling2_loop`:

  1. `short_conv1d_step_res_triton`       (176 calls/tok): in-place 4-tap conv state shift + residual / sqrt(5)
  2. `dyn_short_conv1d_step_res_triton`   ( 16 calls/tok): dynamic + static 4-tap conv state shift + residual / 3
  3. `message_gate_triton`                ( 96 calls/tok): 2-kernel fused RMSNorm + rank-64 tanh forget/message gate
  4. `attn_res_step_triton`               (120 calls/tok): 2-kernel fused Block & Message Attention Residuals (zero rocBLAS)
  5. `dense_gemv_triton`                  (112 calls/tok): fast M=1 FP32/BF16 GEMV for TopKRouter, sink_proj, weight_proj
  6. `inkling2_decode_attn_triton`        ( 48 calls/tok): fused GQA + RelativePositionBias + Per-Head Sink + Ring-Buffer
                                                           Sliding Window / Full Attention (supports 1K..32K+ context in
                                                           one single HIP/CUDA Graph with zero per-token KV cache roll!)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _short_conv1d_step_res_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    out_ptr,
    C,
    INV_SCALE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """In-place 4-tap static depthwise causal conv1d update + residual / sqrt(5) for B=1, T=1."""
    pid = tl.program_id(0)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c < C

    x_f = tl.load(x_ptr + c, mask=m, other=0.0).to(tl.float32)
    base = c * 4
    s0 = tl.load(state_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
    s1 = tl.load(state_ptr + base + 2, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(state_ptr + base + 3, mask=m, other=0.0).to(tl.float32)
    s3 = x_f

    tl.store(state_ptr + base + 0, s0.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 1, s1.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 2, s2.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 3, s3.to(state_ptr.dtype.element_ty), mask=m)

    w0 = tl.load(w_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + base + 2, mask=m, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + base + 3, mask=m, other=0.0).to(tl.float32)

    dot = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3
    out = (dot + x_f) * INV_SCALE
    tl.store(out_ptr + c, out.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _dyn_short_conv1d_step_res_kernel(
    x_ptr,
    state_ptr,
    static_w_ptr,  # [4, C] row-major: lag 0 = current token, lag 3 = oldest
    dyn_w_ptr,     # [num_heads, 4] row-major
    out_ptr,
    C,
    HEAD_DIM: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """In-place 4-tap dynamic+static causal conv1d update + residual / sqrt(9) for B=1, T=1."""
    pid = tl.program_id(0)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c < C
    h = c // HEAD_DIM

    x_f = tl.load(x_ptr + c, mask=m, other=0.0).to(tl.float32)
    base = c * 4
    s0 = tl.load(state_ptr + base + 1, mask=m, other=0.0).to(tl.float32)  # lag 3 (oldest)
    s1 = tl.load(state_ptr + base + 2, mask=m, other=0.0).to(tl.float32)  # lag 2
    s2 = tl.load(state_ptr + base + 3, mask=m, other=0.0).to(tl.float32)  # lag 1
    s3 = x_f                                                               # lag 0 (current)

    tl.store(state_ptr + base + 0, s0.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 1, s1.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 2, s2.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 3, s3.to(state_ptr.dtype.element_ty), mask=m)

    # static_w[lag, c] + dyn_w[h, lag] where lag 0 multiplies s3 (current) and lag 3 multiplies s0 (oldest)
    w_lag0 = tl.load(static_w_ptr + 0 * C + c, mask=m, other=0.0).to(tl.float32) + tl.load(dyn_w_ptr + h * 4 + 0, mask=m, other=0.0).to(tl.float32)
    w_lag1 = tl.load(static_w_ptr + 1 * C + c, mask=m, other=0.0).to(tl.float32) + tl.load(dyn_w_ptr + h * 4 + 1, mask=m, other=0.0).to(tl.float32)
    w_lag2 = tl.load(static_w_ptr + 2 * C + c, mask=m, other=0.0).to(tl.float32) + tl.load(dyn_w_ptr + h * 4 + 2, mask=m, other=0.0).to(tl.float32)
    w_lag3 = tl.load(static_w_ptr + 3 * C + c, mask=m, other=0.0).to(tl.float32) + tl.load(dyn_w_ptr + h * 4 + 3, mask=m, other=0.0).to(tl.float32)

    dot = s3 * w_lag0 + s2 * w_lag1 + s1 * w_lag2 + s0 * w_lag3
    out = (dot + x_f) * INV_SCALE
    tl.store(out_ptr + c, out.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _dense_gemv_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    cols,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Coalesced FP32/BF16 M=1 GEMV (y = W @ x) bypassing slow rocBLAS small-M Tensile kernels."""
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r < rows
    r_i64 = r.to(tl.int64)
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    k_offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, cols, BLOCK_K):
        k = k0 + k_offs
        k_mask = k < cols
        xv = tl.load(x_ptr + k, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + r_i64[:, None] * cols + k[None, :], mask=r_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(out_ptr + r, acc.to(out_ptr.dtype.element_ty), mask=r_mask)


@triton.jit
def _msg_gate_stage1_kernel(
    h_ptr,
    m_ptr,
    wdn_ptr,  # [R=64, 2*H] bf16/fp32
    g_ptr,    # [R=64] fp32
    R,
    H,
    eps,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused RMSNorm(h), RMSNorm(m), and down_proj -> g[64] in fp32 (exact cast parity with wdn.dtype)."""
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r < R
    r_i64 = r.to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)

    ss_h = 0.0
    ss_m = 0.0
    for k0 in range(0, H, BLOCK_K):
        k = k0 + k_offs
        km = k < H
        hv = tl.load(h_ptr + k, mask=km, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + k, mask=km, other=0.0).to(tl.float32)
        ss_h += tl.sum(hv * hv, axis=0)
        ss_m += tl.sum(mv * mv, axis=0)
    inv_h = tl.rsqrt(ss_h / H + eps)
    inv_m = tl.rsqrt(ss_m / H + eps)

    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    stride_r = 2 * H
    for k0 in range(0, H, BLOCK_K):
        k = k0 + k_offs
        km = k < H
        hv = tl.load(h_ptr + k, mask=km, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + k, mask=km, other=0.0).to(tl.float32)
        # Match upstream `gate_hidden_states.to(self.down_proj.weight.dtype)` rounding
        hn = (hv * inv_h).to(wdn_ptr.dtype.element_ty).to(tl.float32)
        mn = (mv * inv_m).to(wdn_ptr.dtype.element_ty).to(tl.float32)
        w0 = tl.load(wdn_ptr + r_i64[:, None] * stride_r + k[None, :], mask=r_mask[:, None] & km[None, :], other=0.0).to(tl.float32)
        w1 = tl.load(wdn_ptr + r_i64[:, None] * stride_r + (H + k)[None, :], mask=r_mask[:, None] & km[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w0 * hn[None, :] + w1 * mn[None, :], axis=1)
    tl.store(g_ptr + r, acc, mask=r_mask)


@triton.jit
def _msg_gate_stage2_kernel(
    h_ptr,
    m_ptr,
    g_ptr,    # [R=64] fp32
    wfg_ptr,  # [H, R=64] fp32
    wmg_ptr,  # [H, R=64] fp32
    out_ptr,  # [H] fp32
    H,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused tanh(w_fg @ g), tanh(w_mg @ g), and (1 - fg) * h + mg * m -> fp32."""
    pid = tl.program_id(0)
    h_idx = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = h_idx < H
    h_i64 = h_idx.to(tl.int64)

    r_offs = tl.arange(0, R)
    gv = tl.load(g_ptr + r_offs).to(tl.float32)

    off = h_i64[:, None] * R + r_offs[None, :]
    wfg = tl.load(wfg_ptr + off, mask=hm[:, None], other=0.0).to(tl.float32)
    fg = 2.0 * tl.sigmoid(2.0 * tl.sum(wfg * gv[None, :], axis=1)) - 1.0
    wmg = tl.load(wmg_ptr + off, mask=hm[:, None], other=0.0).to(tl.float32)
    mg = 2.0 * tl.sigmoid(2.0 * tl.sum(wmg * gv[None, :], axis=1)) - 1.0

    hv = tl.load(h_ptr + h_idx, mask=hm, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + h_idx, mask=hm, other=0.0).to(tl.float32)
    out = (1.0 - fg) * hv + mg * mv
    tl.store(out_ptr + h_idx, out, mask=hm)


@triton.jit
def _attn_res_stage1_kernel(
    bs_ptr,      # [S_prev, H]
    part_ptr,    # [H]
    q_ptr,       # [Q, H] fp32
    inv_rms_ptr, # [S] fp32
    scores_ptr,  # [Q, S] fp32
    S_prev,
    H,
    Q,
    Q_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass AttnRes stage 1: computes inv_rms[s] and (q @ v) * inv_rms / sqrt(H) in ONE pass over H."""
    s = tl.program_id(0)
    is_part = s == S_prev
    s_i64 = s.to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    q_offs = tl.arange(0, Q_PAD)
    qm = q_offs < Q
    q_i64 = q_offs.to(tl.int64)

    ss = 0.0
    acc = tl.zeros((Q_PAD,), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        k = k0 + k_offs
        km = k < H
        if is_part:
            v = tl.load(part_ptr + k, mask=km, other=0.0).to(tl.float32)
        else:
            v = tl.load(bs_ptr + s_i64 * H + k, mask=km, other=0.0).to(tl.float32)
        ss += tl.sum(v * v, axis=0)
        qv = tl.load(q_ptr + q_i64[:, None] * H + k[None, :], mask=qm[:, None] & km[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(qv * v[None, :], axis=1)

    inv_r = tl.rsqrt(ss / H + 1.0e-6)
    tl.store(inv_rms_ptr + s, inv_r)
    scale = inv_r * tl.rsqrt(tl.cast(H, tl.float32))
    S_tot = S_prev + 1
    tl.store(scores_ptr + q_i64 * S_tot + s, acc * scale, mask=qm)


@triton.jit
def _router_topk_kernel(
    logits_ptr,
    bias_ptr,
    out_w_ptr,
    out_idx_ptr,
    scale,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """Single-CTA fused sigmoid + bias + top-K + gather + normalize * scale (4.25x faster than 4 PyTorch kernels)."""
    offs = tl.arange(0, E)
    logits = tl.load(logits_ptr + offs).to(tl.float32)
    bias = tl.load(bias_ptr + offs).to(tl.float32)
    scores = tl.sigmoid(logits)
    biased = scores + bias

    w_sum = 0.0
    for k in tl.static_range(0, TOP_K):
        idx = tl.argmax(biased, axis=0)
        w_k = tl.sum(tl.where(offs == idx, scores, 0.0), axis=0)
        w_sum += w_k
        tl.store(out_idx_ptr + k, idx.to(tl.int64))
        tl.store(out_w_ptr + k, w_k)
        biased = tl.where(offs == idx, -1.0e30, biased)

    inv_sum = scale / (w_sum + 1.0e-20)
    k_offs = tl.arange(0, TOP_K)
    wk_all = tl.load(out_w_ptr + k_offs) * inv_sum
    tl.store(out_w_ptr + k_offs, wk_all)


@triton.jit
def _unweighted_rmsnorm_kernel(
    x_ptr,
    out_ptr,
    eps,
    D: tl.constexpr,
):
    """Single-kernel unweighted RMSNorm along last dim D (power-of-2; 8x faster than 4-op eager path)."""
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    xv = tl.load(x_ptr + row * D + d).to(tl.float32)
    inv_r = tl.rsqrt(tl.sum(xv * xv, axis=0) / D + eps)
    tl.store(out_ptr + row * D + d, (xv * inv_r).to(out_ptr.dtype.element_ty))


@triton.jit
def _attn_res_stage2_kernel(
    bs_ptr,      # [S_prev, H]
    part_ptr,    # [H]
    inv_rms_ptr, # [S] fp32
    scores_ptr,  # [Q, S] fp32
    out_ptr,     # [Q, H] fp32
    S_prev,
    H,
    Q,
    Q_PAD: tl.constexpr,
    S_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Applies exact softmax over S states and accumulates weighted normalized states -> [Q, H] fp32."""
    pid = tl.program_id(0)
    h = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = h < H
    h_i64 = h.to(tl.int64)

    S_tot = S_prev + 1
    s_offs = tl.arange(0, S_PAD)
    s_mask = s_offs < S_tot
    q_offs = tl.arange(0, Q_PAD)
    qm = q_offs < Q
    q_i64 = q_offs.to(tl.int64)

    # Load scores [Q_PAD, S_PAD] and compute softmax over axis=1
    sc = tl.load(
        scores_ptr + q_i64[:, None] * S_tot + s_offs[None, :],
        mask=qm[:, None] & s_mask[None, :],
        other=-1.0e9,
    )
    sc_max = tl.max(sc, axis=1)[:, None]
    ex = tl.where(s_mask[None, :], tl.exp(sc - sc_max), 0.0)
    w = ex / tl.sum(ex, axis=1)[:, None]  # [Q_PAD, S_PAD]

    inv_r = tl.load(inv_rms_ptr + s_offs, mask=s_mask, other=0.0)  # [S_PAD]
    w_eff = w * inv_r[None, :]  # [Q_PAD, S_PAD]

    acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
    for s in range(0, S_tot):
        if s == S_prev:
            v = tl.load(part_ptr + h, mask=hm, other=0.0).to(tl.float32)
        else:
            v = tl.load(bs_ptr + tl.cast(s, tl.int64) * H + h, mask=hm, other=0.0).to(tl.float32)
        ws = tl.sum(tl.where(s_offs[None, :] == s, w_eff, 0.0), axis=1)  # [Q_PAD]
        acc += ws[:, None] * v[None, :]

    tl.store(out_ptr + q_i64[:, None] * H + h_i64[None, :], acc, mask=qm[:, None] & hm[None, :])


@triton.jit
def _kv_cache_write_kernel(
    k_new_ptr,    # [H_kv, D]
    v_new_ptr,    # [H_kv, D]
    k_cache_ptr,  # [H_kv, L, D]
    v_cache_ptr,  # [H_kv, L, D]
    cur_pos_ptr,  # [1] int64
    L,
    IS_SLIDING: tl.constexpr,
    SLIDING_MASK: tl.constexpr,
    D: tl.constexpr,
):
    """Writes single-token K/V into StaticCache at `pos` (full) or `pos & (W-1)` (ring-buffer sliding)."""
    h = tl.program_id(0)
    d = tl.arange(0, D)
    pos = tl.load(cur_pos_ptr).to(tl.int64)
    slot = (pos & SLIDING_MASK) if IS_SLIDING else pos

    src_off = h.to(tl.int64) * D + d
    dst_off = (h.to(tl.int64) * L + slot) * D + d
    tl.store(k_cache_ptr + dst_off, tl.load(k_new_ptr + src_off))
    tl.store(v_cache_ptr + dst_off, tl.load(v_new_ptr + src_off))


@triton.jit
def _inkling2_decode_attn_kernel(
    q_ptr,          # [H_q, D] bf16
    k_cache_ptr,    # [H_kv, L, D] bf16
    v_cache_ptr,    # [H_kv, L, D] bf16
    rel_s_ptr,      # [H_q, D_REL] bf16
    rel_p_ptr,      # [D_REL, REL_EXTENT] bf16
    sinks_ptr,      # [H_q] bf16
    cur_pos_ptr,    # [1] int64
    out_ptr,        # [H_q, D] bf16
    L,
    scaling,
    GQA_GROUPS: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    SLIDING_WIN: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Exact fused GQA + RelativePositionBias + Per-Head Sink + Ring-Buffer Sliding/Full Decode Attention.
    Zero `repeat_kv`, zero `[H_q, L]` materialization, dynamic loop bound `j0 < n_valid` inside CUDA Graph.
    """
    h = tl.program_id(0)
    kv_h = h // GQA_GROUPS
    d = tl.arange(0, D)
    r_idx = tl.arange(0, D_REL)

    q = tl.load(q_ptr + h.to(tl.int64) * D + d).to(tl.float32) * scaling
    rs = tl.load(rel_s_ptr + h.to(tl.int64) * D_REL + r_idx).to(tl.float32)
    sink = tl.load(sinks_ptr + h).to(tl.float32)
    cur_pos = tl.load(cur_pos_ptr).to(tl.int32)

    n_valid = tl.minimum(cur_pos + 1, SLIDING_WIN) if IS_SLIDING else (cur_pos + 1)

    # Exact attention sink initialization: one extra logit `sink` with zero value vector
    m_i = sink
    l_i = 1.0
    acc = tl.zeros((D,), dtype=tl.float32)

    kv_base = kv_h.to(tl.int64) * L * D
    n_offs = tl.arange(0, BLOCK_N)
    j0 = 0
    while j0 < n_valid:
        j = j0 + n_offs
        j_mask = j < n_valid
        j_i64 = j.to(tl.int64)

        kv_off = kv_base + j_i64[:, None] * D + d[None, :]
        k_tile = tl.load(k_cache_ptr + kv_off, mask=j_mask[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k_tile * q[None, :], axis=1)

        if IS_SLIDING:
            dist = (cur_pos - j) & (SLIDING_WIN - 1)
        else:
            dist = cur_pos - j
        in_rel = j_mask & (dist >= 0) & (dist < REL_EXTENT)
        dist_safe = tl.where(in_rel, dist, 0).to(tl.int64)

        rp_off = r_idx[:, None].to(tl.int64) * REL_EXTENT + dist_safe[None, :]
        rp_tile = tl.load(rel_p_ptr + rp_off, mask=in_rel[None, :], other=0.0).to(tl.float32)
        bias = tl.sum(rp_tile * rs[:, None], axis=0)
        scores = scores + tl.where(in_rel, bias, 0.0)
        scores = tl.where(j_mask, scores, -1.0e9)

        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(j_mask, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(v_cache_ptr + kv_off, mask=j_mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new
        j0 += BLOCK_N

    out = acc / l_i
    tl.store(out_ptr + h.to(tl.int64) * D + d, out.to(out_ptr.dtype.element_ty))


def short_conv1d_step_res_triton(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight_2d: torch.Tensor,
) -> torch.Tensor:
    """Fast Triton 4-tap static short conv update + residual / sqrt(5) for `[1, 1, C]` decode."""
    C = x.shape[-1]
    out = torch.empty_like(x)
    BLOCK_C = 256
    _short_conv1d_step_res_kernel[(triton.cdiv(C, BLOCK_C),)](
        x.contiguous(),
        conv_state,
        weight_2d.contiguous(),
        out,
        C,
        INV_SCALE=1.0 / math.sqrt(5.0),
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


def dense_gemv_triton(x_1d: torch.Tensor, weight_2d: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Fast coalesced M=1 Triton GEMV for small/medium FP32/BF16 linear layers."""
    rows, cols = weight_2d.shape
    dt = out_dtype if out_dtype is not None else x_1d.dtype
    out = torch.empty((rows,), device=weight_2d.device, dtype=dt)
    BLOCK_R = 4 if rows <= 128 else 8
    _dense_gemv_kernel[(triton.cdiv(rows, BLOCK_R),)](
        x_1d.contiguous(),
        weight_2d.contiguous(),
        out,
        rows,
        cols,
        BLOCK_R=BLOCK_R,
        BLOCK_K=256,
        num_warps=4,
    )
    return out


def dyn_short_conv1d_step_res_triton(
    x: torch.Tensor,
    dynamic_input: torch.Tensor,
    conv_state: torch.Tensor,
    static_weight: torch.Tensor,
    weight_proj_w: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Fast Triton 4-tap dynamic+static short conv update + residual / 3 for `[1, 1, C]` decode."""
    C = x.shape[-1]
    dyn_w = dense_gemv_triton(dynamic_input.view(-1), weight_proj_w, out_dtype=torch.float32)
    out = torch.empty_like(x)
    BLOCK_C = 256
    _dyn_short_conv1d_step_res_kernel[(triton.cdiv(C, BLOCK_C),)](
        x.contiguous(),
        conv_state,
        static_weight.contiguous(),
        dyn_w,
        out,
        C,
        HEAD_DIM=C // num_heads,
        INV_SCALE=1.0 / 3.0,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


def message_gate_triton(
    h: torch.Tensor,
    m: torch.Tensor,
    w_dn: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact 2-kernel fused Triton Inkling2LoopMessageGate for `B*T == 1` (returns fp32 `[1, 1, H]`)."""
    R, two_H = w_dn.shape
    H = two_H // 2
    g = torch.empty((R,), device=h.device, dtype=torch.float32)
    BLOCK_R = 2
    _msg_gate_stage1_kernel[(triton.cdiv(R, BLOCK_R),)](
        h.contiguous(),
        m.contiguous(),
        w_dn.contiguous(),
        g,
        R,
        H,
        eps,
        BLOCK_R=BLOCK_R,
        BLOCK_K=512,
        num_warps=2,
    )
    out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
    BLOCK_H = 16
    _msg_gate_stage2_kernel[(triton.cdiv(H, BLOCK_H),)](
        h.contiguous(),
        m.contiguous(),
        g,
        w_fg.contiguous(),
        w_mg.contiguous(),
        out,
        H,
        R=R,
        BLOCK_H=BLOCK_H,
        num_warps=1,
    )
    return out


def router_topk_triton(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-CTA fused sigmoid + bias + top-K + gather + normalize * scale for `B*T == 1`."""
    E = int(bias.shape[-1])
    w_out = torch.empty((1, top_k), device=logits.device, dtype=torch.float32)
    i_out = torch.empty((1, top_k), device=logits.device, dtype=torch.long)
    _router_topk_kernel[(1,)](
        logits.contiguous(),
        bias.contiguous(),
        w_out,
        i_out,
        float(scale),
        E=E,
        TOP_K=int(top_k),
        num_warps=2,
    )
    return w_out, i_out


def unweighted_rmsnorm_triton(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-kernel unweighted RMSNorm along last dim D (power-of-2; 8x faster than eager)."""
    D = int(x.shape[-1])
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    n_rows = x_c.numel() // D
    _unweighted_rmsnorm_kernel[(n_rows,)](x_c, out, float(eps), D=D, num_warps=2)
    return out


def attn_res_step_triton(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """Exact 2-kernel fused Triton Block/Message Attention Residual for `B=1, T=1` -> `[1, 1, Q, H]` fp32."""
    S_prev = int(block_states.shape[-2])
    H = int(partial.shape[-1])
    q_2d = query.view(-1, H).contiguous()
    Q = int(q_2d.shape[0])
    Q_PAD = 1 << (Q - 1).bit_length()
    S_tot = S_prev + 1
    S_PAD = 1 << (S_tot - 1).bit_length()
    if S_PAD < 2:
        S_PAD = 2

    inv_rms = torch.empty((S_tot,), device=partial.device, dtype=torch.float32)
    scores = torch.empty((Q, S_tot), device=partial.device, dtype=torch.float32)
    bs_c = block_states.contiguous()
    p_c = partial.contiguous()
    _attn_res_stage1_kernel[(S_tot,)](
        bs_c,
        p_c,
        q_2d,
        inv_rms,
        scores,
        S_prev,
        H,
        Q,
        Q_PAD=Q_PAD,
        BLOCK_K=512,
        num_warps=4,
    )
    out = torch.empty((1, 1, Q, H), device=partial.device, dtype=torch.float32)
    BLOCK_H = 64
    _attn_res_stage2_kernel[(triton.cdiv(H, BLOCK_H),)](
        bs_c,
        p_c,
        inv_rms,
        scores,
        out,
        S_prev,
        H,
        Q,
        Q_PAD=Q_PAD,
        S_PAD=S_PAD,
        BLOCK_H=BLOCK_H,
        num_warps=2,
    )
    return out


def inkling2_decode_attn_triton(
    q: torch.Tensor,          # [1, 24, 1, 128]
    k_new: torch.Tensor,      # [1, 8, 1, 128]
    v_new: torch.Tensor,      # [1, 8, 1, 128]
    k_cache: torch.Tensor,    # [1, 8, L, 128]
    v_cache: torch.Tensor,    # [1, 8, L, 128]
    rel_states: torch.Tensor, # [1, 1, 24, 16]
    rel_proj: torch.Tensor,   # [16, 1024]
    sinks: torch.Tensor,      # [1, 24, 1, 1] or [24]
    cur_pos: torch.Tensor,    # [1] int64
    scaling: float,
    is_sliding: bool,
    sliding_window: int = 1024,
    rel_extent: int = 1024,
) -> torch.Tensor:
    """Writes single-token K/V into cache and runs exact fused GQA+RelBias+Sink attention -> `[1, 1, 24, 128]`."""
    H_q = int(q.shape[1])
    H_kv = int(k_cache.shape[1])
    L = int(k_cache.shape[2])
    D = int(q.shape[-1])
    D_rel = int(rel_states.shape[-1])

    _kv_cache_write_kernel[(H_kv,)](
        k_new.contiguous(),
        v_new.contiguous(),
        k_cache,
        v_cache,
        cur_pos,
        L,
        IS_SLIDING=is_sliding,
        SLIDING_MASK=sliding_window - 1,
        D=D,
        num_warps=2,
    )

    out = torch.empty((1, 1, H_q, D), device=q.device, dtype=q.dtype)
    _inkling2_decode_attn_kernel[(H_q,)](
        q.contiguous(),
        k_cache,
        v_cache,
        rel_states.contiguous(),
        rel_proj.contiguous(),
        sinks.contiguous(),
        cur_pos,
        out,
        L,
        scaling,
        GQA_GROUPS=H_q // H_kv,
        IS_SLIDING=is_sliding,
        SLIDING_WIN=sliding_window,
        REL_EXTENT=rel_extent,
        D=D,
        D_REL=D_rel,
        BLOCK_N=64,
        num_warps=4,
    )
    return out


# ==============================================================================
# Hyper-Fused v2 Decode Kernels (RDNA4 / CUDA 320 GB/s Peak + VAULT O(1) 100K+)
# ==============================================================================

@triton.jit
def _inkling2_qkv_prep_sliding_kernel(
    q_raw_ptr,      # [24, 128] bf16
    rel_raw_ptr,    # [24, 16] bf16
    k_raw_ptr,      # [8, 128] bf16
    v_raw_ptr,      # [8, 128] bf16
    q_h_ptr,        # [H] bf16 (input for fused sink_proj)
    sink_w_ptr,     # [24, H] bf16
    q_scale_ptr,    # [24, 128] bf16/fp32
    rel_scale_ptr,  # [24, 16] bf16/fp32
    k_state_ptr,    # [1024, 4] fp32
    k_cw_ptr,       # [1024, 4] fp32
    v_state_ptr,    # [1024, 4] fp32
    v_cw_ptr,       # [1024, 4] fp32
    q_out_ptr,      # [24, 128] bf16
    rel_out_ptr,    # [24, 16] bf16
    sinks_out_ptr,  # [24] bf16
    k_cache_ptr,    # [8, L, 128] bf16/int8 OR [8, L, 64] uint8 (FP4)
    v_cache_ptr,    # [8, L, 128] bf16/int8 OR [8, L, 64] uint8 (FP4)
    k_s_ptr,        # [8, L] fp16 (INT8) OR [8, L, 8] fp16 (FP4)
    v_s_ptr,        # [8, L] fp16 (INT8) OR [8, L, 8] fp16 (FP4)
    cur_pos_ptr,    # [1] int64
    L,
    H_in,
    q_thr,
    rel_thr,
    v_eps,
    KV_INT8: tl.constexpr,
    KV_FP4: tl.constexpr,
    INV_SQRT5: tl.constexpr,
    SLIDING_MASK: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Single-launch (`grid=(88,)`) fusion of ALL 8 pre-attention ops on sliding layers:
      pid  0..23: Q ScaledL2Clip -> q_out
      pid 24..47: Rel ScaledL2Clip -> rel_out
      pid 48..55: K ShortConv1d + L2Clip -> k_cache[kv_h, pos & 1023] (BF16 or fused INT8 G=128)
      pid 56..63: V ShortConv1d + UnweightedRMSNorm -> v_cache[kv_h, pos & 1023] (BF16 or fused INT8 G=128)
      pid 64..87: sink_proj GEMV (`[24, H] @ q_h`) -> sinks_out (eliminates 40 sink_proj launches!)
    """
    pid = tl.program_id(0)
    if pid < 24:
        h = pid.to(tl.int64)
        d = tl.arange(0, D)
        off = h * D + d
        x = tl.load(q_raw_ptr + off).to(tl.float32) * tl.load(q_scale_ptr + off).to(tl.float32)
        n = tl.sqrt(tl.sum(x * x, axis=0))
        sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0)
        tl.store(q_out_ptr + off, (x * sc).to(q_out_ptr.dtype.element_ty))
    elif pid < 48:
        h = (pid - 24).to(tl.int64)
        r = tl.arange(0, D_REL)
        off = h * D_REL + r
        x = tl.load(rel_raw_ptr + off).to(tl.float32) * tl.load(rel_scale_ptr + off).to(tl.float32)
        n = tl.sqrt(tl.sum(x * x, axis=0))
        sc = tl.minimum(rel_thr / (n + 1.0e-6), 1.0)
        tl.store(rel_out_ptr + off, (x * sc).to(rel_out_ptr.dtype.element_ty))
    elif pid < 56:
        kv_h = (pid - 48).to(tl.int64)
        d = tl.arange(0, D)
        c = kv_h * D + d
        x_f = tl.load(k_raw_ptr + c).to(tl.float32)
        base = c * 4
        s0 = tl.load(k_state_ptr + base + 1).to(tl.float32)
        s1 = tl.load(k_state_ptr + base + 2).to(tl.float32)
        s2 = tl.load(k_state_ptr + base + 3).to(tl.float32)
        s3 = x_f
        tl.store(k_state_ptr + base + 0, s0.to(k_state_ptr.dtype.element_ty))
        tl.store(k_state_ptr + base + 1, s1.to(k_state_ptr.dtype.element_ty))
        tl.store(k_state_ptr + base + 2, s2.to(k_state_ptr.dtype.element_ty))
        tl.store(k_state_ptr + base + 3, s3.to(k_state_ptr.dtype.element_ty))
        w0 = tl.load(k_cw_ptr + base + 0).to(tl.float32)
        w1 = tl.load(k_cw_ptr + base + 1).to(tl.float32)
        w2 = tl.load(k_cw_ptr + base + 2).to(tl.float32)
        w3 = tl.load(k_cw_ptr + base + 3).to(tl.float32)
        conv = ((s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + x_f) * INV_SQRT5).to(tl.bfloat16).to(tl.float32)
        n = tl.sqrt(tl.sum(conv * conv, axis=0))
        sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0)
        pos = tl.load(cur_pos_ptr).to(tl.int64)
        slot = pos & SLIDING_MASK
        kv_val = conv * sc
        if KV_FP4:
            xg = tl.reshape(kv_val, (8, 16))
            kv_s16 = tl.maximum(tl.max(tl.abs(xg), axis=1) / 6.0, 1.0e-8).to(tl.float16)
            g8 = tl.arange(0, 8)
            tl.store(k_s_ptr + (kv_h * L + slot) * 8 + g8, kv_s16)
            xn = xg / kv_s16.to(tl.float32)[:, None]
            xlo, xhi = tl.split(tl.reshape(xn, (64, 2)))
            axl = tl.abs(xlo)
            magl = (
                (axl >= 0.25).to(tl.int32) + (axl >= 0.75).to(tl.int32) + (axl >= 1.25).to(tl.int32)
                + (axl >= 1.75).to(tl.int32) + (axl >= 2.50).to(tl.int32) + (axl >= 3.50).to(tl.int32)
                + (axl >= 5.00).to(tl.int32)
            )
            ql = magl | tl.where(xlo < 0.0, 8, 0)
            axh = tl.abs(xhi)
            magh = (
                (axh >= 0.25).to(tl.int32) + (axh >= 0.75).to(tl.int32) + (axh >= 1.25).to(tl.int32)
                + (axh >= 1.75).to(tl.int32) + (axh >= 2.50).to(tl.int32) + (axh >= 3.50).to(tl.int32)
                + (axh >= 5.00).to(tl.int32)
            )
            qh = magh | tl.where(xhi < 0.0, 8, 0)
            d64 = tl.arange(0, 64)
            tl.store(k_cache_ptr + (kv_h * L + slot) * 64 + d64, (ql | (qh << 4)).to(tl.uint8))
        elif KV_INT8:
            kv_s16 = tl.maximum(tl.max(tl.abs(kv_val), axis=0) / 127.0, 1.0e-8).to(tl.float16)
            kv_q = tl.minimum(tl.maximum(tl.floor(kv_val / kv_s16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
            tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kv_q)
            tl.store(k_s_ptr + kv_h * L + slot, kv_s16)
        else:
            tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kv_val.to(k_cache_ptr.dtype.element_ty))
    elif pid < 64:
        kv_h = (pid - 56).to(tl.int64)
        d = tl.arange(0, D)
        c = kv_h * D + d
        x_f = tl.load(v_raw_ptr + c).to(tl.float32)
        base = c * 4
        s0 = tl.load(v_state_ptr + base + 1).to(tl.float32)
        s1 = tl.load(v_state_ptr + base + 2).to(tl.float32)
        s2 = tl.load(v_state_ptr + base + 3).to(tl.float32)
        s3 = x_f
        tl.store(v_state_ptr + base + 0, s0.to(v_state_ptr.dtype.element_ty))
        tl.store(v_state_ptr + base + 1, s1.to(v_state_ptr.dtype.element_ty))
        tl.store(v_state_ptr + base + 2, s2.to(v_state_ptr.dtype.element_ty))
        tl.store(v_state_ptr + base + 3, s3.to(v_state_ptr.dtype.element_ty))
        w0 = tl.load(v_cw_ptr + base + 0).to(tl.float32)
        w1 = tl.load(v_cw_ptr + base + 1).to(tl.float32)
        w2 = tl.load(v_cw_ptr + base + 2).to(tl.float32)
        w3 = tl.load(v_cw_ptr + base + 3).to(tl.float32)
        conv = ((s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + x_f) * INV_SQRT5).to(tl.bfloat16).to(tl.float32)
        inv_r = tl.rsqrt(tl.sum(conv * conv, axis=0) / D + v_eps)
        pos = tl.load(cur_pos_ptr).to(tl.int64)
        slot = pos & SLIDING_MASK
        kv_val = conv * inv_r
        if KV_FP4:
            xg = tl.reshape(kv_val, (8, 16))
            kv_s16 = tl.maximum(tl.max(tl.abs(xg), axis=1) / 6.0, 1.0e-8).to(tl.float16)
            g8 = tl.arange(0, 8)
            tl.store(v_s_ptr + (kv_h * L + slot) * 8 + g8, kv_s16)
            xn = xg / kv_s16.to(tl.float32)[:, None]
            xlo, xhi = tl.split(tl.reshape(xn, (64, 2)))
            axl = tl.abs(xlo)
            magl = (
                (axl >= 0.25).to(tl.int32) + (axl >= 0.75).to(tl.int32) + (axl >= 1.25).to(tl.int32)
                + (axl >= 1.75).to(tl.int32) + (axl >= 2.50).to(tl.int32) + (axl >= 3.50).to(tl.int32)
                + (axl >= 5.00).to(tl.int32)
            )
            ql = magl | tl.where(xlo < 0.0, 8, 0)
            axh = tl.abs(xhi)
            magh = (
                (axh >= 0.25).to(tl.int32) + (axh >= 0.75).to(tl.int32) + (axh >= 1.25).to(tl.int32)
                + (axh >= 1.75).to(tl.int32) + (axh >= 2.50).to(tl.int32) + (axh >= 3.50).to(tl.int32)
                + (axh >= 5.00).to(tl.int32)
            )
            qh = magh | tl.where(xhi < 0.0, 8, 0)
            d64 = tl.arange(0, 64)
            tl.store(v_cache_ptr + (kv_h * L + slot) * 64 + d64, (ql | (qh << 4)).to(tl.uint8))
        elif KV_INT8:
            kv_s16 = tl.maximum(tl.max(tl.abs(kv_val), axis=0) / 127.0, 1.0e-8).to(tl.float16)
            kv_q = tl.minimum(tl.maximum(tl.floor(kv_val / kv_s16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
            tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, kv_q)
            tl.store(v_s_ptr + kv_h * L + slot, kv_s16)
        else:
            tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, kv_val.to(v_cache_ptr.dtype.element_ty))
    else:
        sh = (pid - 64).to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)
        acc = 0.0
        row_base = sh * H_in
        for k0 in range(0, H_in, BLOCK_K):
            k = k0 + k_offs
            km = k < H_in
            xv = tl.load(q_h_ptr + k, mask=km, other=0.0).to(tl.float32)
            wv = tl.load(sink_w_ptr + row_base + k, mask=km, other=0.0).to(tl.float32)
            acc += tl.sum(xv * wv, axis=0)
        tl.store(sinks_out_ptr + sh, acc.to(sinks_out_ptr.dtype.element_ty))


@triton.jit
def _inkling2_qkv_prep_full_kernel(
    q_raw_ptr,       # [24, 128] bf16
    rel_raw_ptr,     # [24, 16] bf16
    k_raw_ptr,       # [8, 128] bf16
    v_raw_ptr,       # [8, 128] bf16
    q_h_ptr,         # [H] bf16 (input for fused sink_proj)
    k_h_ptr,         # [H] bf16 (input for fused k dyn_conv weight_proj)
    v_h_ptr,         # [H] bf16 (input for fused v dyn_conv weight_proj)
    sink_w_ptr,      # [24, H] bf16
    k_wp_ptr,        # [32, H] bf16 (k_proj.sconv.weight_proj.weight)
    v_wp_ptr,        # [32, H] bf16 (v_proj.sconv.weight_proj.weight)
    q_scale_ptr,     # [24, 128]
    rel_scale_ptr,   # [24, 16]
    k_state_ptr,     # [1024, 4]
    k_sw_ptr,        # [4, 1024] static_weight
    v_state_ptr,     # [1024, 4]
    v_sw_ptr,        # [4, 1024] static_weight
    q_out_ptr,       # [24, 128] bf16
    rel_out_ptr,     # [24, 16] bf16
    sinks_out_ptr,   # [24] bf16
    k_cache_ptr,     # [8, L, 128] bf16 or int8
    v_cache_ptr,     # [8, L, 128] bf16 or int8
    k_s_ptr,         # [8, L] fp16 (used when KV_INT8=True)
    v_s_ptr,         # [8, L] fp16 (used when KV_INT8=True)
    cur_pos_ptr,     # [1] int64
    write_slot_ptr,  # [1] int32 (used if USE_VAULT_SLOT=True)
    slot_pos_ptr,    # [L] int32 (updated at write_slot if USE_VAULT_SLOT=True)
    L,
    H_in,
    q_thr,
    rel_thr,
    v_eps,
    log_alpha,
    log_n_floor,
    KV_INT8: tl.constexpr,
    KV_FP4: tl.constexpr,
    USE_VAULT_SLOT: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Single-launch (`grid=(88,)`) fusion of ALL 10 pre-attention ops on full-attention layers:
      pid  0..23: Q LogScaledL2Clip -> q_out
      pid 24..47: Rel LogScaledL2Clip -> rel_out
      pid 48..55: Fused k_dw GEMV (4 taps) + K DynShortConv1d + L2Clip -> k_cache[kv_h, slot] (BF16 or INT8 G=128)
      pid 56..63: Fused v_dw GEMV (4 taps) + V DynShortConv1d + UnweightedRMSNorm -> v_cache[kv_h, slot] (BF16 or INT8 G=128)
      pid 64..87: Fused sink_proj GEMV -> sinks_out (eliminates 24 dense_gemv launches on full layers!)
    """
    pid = tl.program_id(0)
    if pid < 24:
        pos = tl.load(cur_pos_ptr).to(tl.int64)
        ratio = tl.maximum((pos.to(tl.float32) + 1.0) / log_n_floor, 1.0)
        ls = 1.0 + log_alpha * tl.log(ratio)
        h = pid.to(tl.int64)
        d = tl.arange(0, D)
        off = h * D + d
        x = tl.load(q_raw_ptr + off).to(tl.float32) * tl.load(q_scale_ptr + off).to(tl.float32)
        n = tl.sqrt(tl.sum(x * x, axis=0))
        sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0) * ls
        tl.store(q_out_ptr + off, (x * sc).to(q_out_ptr.dtype.element_ty))
    elif pid < 48:
        pos = tl.load(cur_pos_ptr).to(tl.int64)
        ratio = tl.maximum((pos.to(tl.float32) + 1.0) / log_n_floor, 1.0)
        ls = 1.0 + log_alpha * tl.log(ratio)
        h = (pid - 24).to(tl.int64)
        r = tl.arange(0, D_REL)
        off = h * D_REL + r
        x = tl.load(rel_raw_ptr + off).to(tl.float32) * tl.load(rel_scale_ptr + off).to(tl.float32)
        n = tl.sqrt(tl.sum(x * x, axis=0))
        sc = tl.minimum(rel_thr / (n + 1.0e-6), 1.0) * ls
        tl.store(rel_out_ptr + off, (x * sc).to(rel_out_ptr.dtype.element_ty))
    elif pid < 56:
        pos = tl.load(cur_pos_ptr).to(tl.int64)
        slot = tl.load(write_slot_ptr).to(tl.int64) if USE_VAULT_SLOT else pos
        kv_h = (pid - 48).to(tl.int64)
        # Compute 4 dynamic conv tap weights for this KV head in registers
        k_offs = tl.arange(0, BLOCK_K)
        dw0 = 0.0; dw1 = 0.0; dw2 = 0.0; dw3 = 0.0
        wp0 = (kv_h * 4 + 0) * H_in
        wp1 = (kv_h * 4 + 1) * H_in
        wp2 = (kv_h * 4 + 2) * H_in
        wp3 = (kv_h * 4 + 3) * H_in
        for k0 in range(0, H_in, BLOCK_K):
            k = k0 + k_offs
            km = k < H_in
            xv = tl.load(k_h_ptr + k, mask=km, other=0.0).to(tl.float32)
            dw0 += tl.sum(xv * tl.load(k_wp_ptr + wp0 + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw1 += tl.sum(xv * tl.load(k_wp_ptr + wp1 + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw2 += tl.sum(xv * tl.load(k_wp_ptr + wp2 + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw3 += tl.sum(xv * tl.load(k_wp_ptr + wp3 + k, mask=km, other=0.0).to(tl.float32), axis=0)
        dw0 = dw0.to(tl.bfloat16).to(tl.float32)
        dw1 = dw1.to(tl.bfloat16).to(tl.float32)
        dw2 = dw2.to(tl.bfloat16).to(tl.float32)
        dw3 = dw3.to(tl.bfloat16).to(tl.float32)

        d = tl.arange(0, D)
        c = kv_h * D + d
        C_tot = 8 * D
        x_f = tl.load(k_raw_ptr + c).to(tl.float32)
        base = c * 4
        s0 = tl.load(k_state_ptr + base + 1).to(tl.float32)
        s1 = tl.load(k_state_ptr + base + 2).to(tl.float32)
        s2 = tl.load(k_state_ptr + base + 3).to(tl.float32)
        s3 = x_f
        tl.store(k_state_ptr + base + 0, s0.to(k_state_ptr.dtype.element_ty))
        tl.store(k_state_ptr + base + 1, s1.to(k_state_ptr.dtype.element_ty))
        tl.store(k_state_ptr + base + 2, s2.to(k_state_ptr.dtype.element_ty))
        tl.store(k_state_ptr + base + 3, s3.to(k_state_ptr.dtype.element_ty))
        w0 = tl.load(k_sw_ptr + 0 * C_tot + c).to(tl.float32) + dw0
        w1 = tl.load(k_sw_ptr + 1 * C_tot + c).to(tl.float32) + dw1
        w2 = tl.load(k_sw_ptr + 2 * C_tot + c).to(tl.float32) + dw2
        w3 = tl.load(k_sw_ptr + 3 * C_tot + c).to(tl.float32) + dw3
        conv = ((s3 * w0 + s2 * w1 + s1 * w2 + s0 * w3 + x_f) * (1.0 / 3.0)).to(tl.bfloat16).to(tl.float32)
        n = tl.sqrt(tl.sum(conv * conv, axis=0))
        sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0)
        kv_val = conv * sc
        if KV_FP4:
            xg = tl.reshape(kv_val, (8, 16))
            kv_s16 = tl.maximum(tl.max(tl.abs(xg), axis=1) / 6.0, 1.0e-8).to(tl.float16)
            g8 = tl.arange(0, 8)
            tl.store(k_s_ptr + (kv_h * L + slot) * 8 + g8, kv_s16)
            xn = xg / kv_s16.to(tl.float32)[:, None]
            xlo, xhi = tl.split(tl.reshape(xn, (64, 2)))
            axl = tl.abs(xlo)
            magl = (
                (axl >= 0.25).to(tl.int32) + (axl >= 0.75).to(tl.int32) + (axl >= 1.25).to(tl.int32)
                + (axl >= 1.75).to(tl.int32) + (axl >= 2.50).to(tl.int32) + (axl >= 3.50).to(tl.int32)
                + (axl >= 5.00).to(tl.int32)
            )
            ql = magl | tl.where(xlo < 0.0, 8, 0)
            axh = tl.abs(xhi)
            magh = (
                (axh >= 0.25).to(tl.int32) + (axh >= 0.75).to(tl.int32) + (axh >= 1.25).to(tl.int32)
                + (axh >= 1.75).to(tl.int32) + (axh >= 2.50).to(tl.int32) + (axh >= 3.50).to(tl.int32)
                + (axh >= 5.00).to(tl.int32)
            )
            qh = magh | tl.where(xhi < 0.0, 8, 0)
            d64 = tl.arange(0, 64)
            tl.store(k_cache_ptr + (kv_h * L + slot) * 64 + d64, (ql | (qh << 4)).to(tl.uint8))
        elif KV_INT8:
            kv_s16 = tl.maximum(tl.max(tl.abs(kv_val), axis=0) / 127.0, 1.0e-8).to(tl.float16)
            kv_q = tl.minimum(tl.maximum(tl.floor(kv_val / kv_s16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
            tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kv_q)
            tl.store(k_s_ptr + kv_h * L + slot, kv_s16)
        else:
            tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kv_val.to(k_cache_ptr.dtype.element_ty))
        if USE_VAULT_SLOT and pid == 48:
            tl.store(slot_pos_ptr + slot, pos.to(tl.int32))
    elif pid < 64:
        pos = tl.load(cur_pos_ptr).to(tl.int64)
        slot = tl.load(write_slot_ptr).to(tl.int64) if USE_VAULT_SLOT else pos
        kv_h = (pid - 56).to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)
        dw0 = 0.0; dw1 = 0.0; dw2 = 0.0; dw3 = 0.0
        wp0 = (kv_h * 4 + 0) * H_in
        wp1 = (kv_h * 4 + 1) * H_in
        wp2 = (kv_h * 4 + 2) * H_in
        wp3 = (kv_h * 4 + 3) * H_in
        for k0 in range(0, H_in, BLOCK_K):
            k = k0 + k_offs
            km = k < H_in
            xv = tl.load(v_h_ptr + k, mask=km, other=0.0).to(tl.float32)
            dw0 += tl.sum(xv * tl.load(v_wp_ptr + wp0 + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw1 += tl.sum(xv * tl.load(v_wp_ptr + wp1 + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw2 += tl.sum(xv * tl.load(v_wp_ptr + wp2 + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw3 += tl.sum(xv * tl.load(v_wp_ptr + wp3 + k, mask=km, other=0.0).to(tl.float32), axis=0)
        dw0 = dw0.to(tl.bfloat16).to(tl.float32)
        dw1 = dw1.to(tl.bfloat16).to(tl.float32)
        dw2 = dw2.to(tl.bfloat16).to(tl.float32)
        dw3 = dw3.to(tl.bfloat16).to(tl.float32)

        d = tl.arange(0, D)
        c = kv_h * D + d
        C_tot = 8 * D
        x_f = tl.load(v_raw_ptr + c).to(tl.float32)
        base = c * 4
        s0 = tl.load(v_state_ptr + base + 1).to(tl.float32)
        s1 = tl.load(v_state_ptr + base + 2).to(tl.float32)
        s2 = tl.load(v_state_ptr + base + 3).to(tl.float32)
        s3 = x_f
        tl.store(v_state_ptr + base + 0, s0.to(v_state_ptr.dtype.element_ty))
        tl.store(v_state_ptr + base + 1, s1.to(v_state_ptr.dtype.element_ty))
        tl.store(v_state_ptr + base + 2, s2.to(v_state_ptr.dtype.element_ty))
        tl.store(v_state_ptr + base + 3, s3.to(v_state_ptr.dtype.element_ty))
        w0 = tl.load(v_sw_ptr + 0 * C_tot + c).to(tl.float32) + dw0
        w1 = tl.load(v_sw_ptr + 1 * C_tot + c).to(tl.float32) + dw1
        w2 = tl.load(v_sw_ptr + 2 * C_tot + c).to(tl.float32) + dw2
        w3 = tl.load(v_sw_ptr + 3 * C_tot + c).to(tl.float32) + dw3
        conv = ((s3 * w0 + s2 * w1 + s1 * w2 + s0 * w3 + x_f) * (1.0 / 3.0)).to(tl.bfloat16).to(tl.float32)
        inv_r = tl.rsqrt(tl.sum(conv * conv, axis=0) / D + v_eps)
        kv_val = conv * inv_r
        if KV_FP4:
            xg = tl.reshape(kv_val, (8, 16))
            kv_s16 = tl.maximum(tl.max(tl.abs(xg), axis=1) / 6.0, 1.0e-8).to(tl.float16)
            g8 = tl.arange(0, 8)
            tl.store(v_s_ptr + (kv_h * L + slot) * 8 + g8, kv_s16)
            xn = xg / kv_s16.to(tl.float32)[:, None]
            xlo, xhi = tl.split(tl.reshape(xn, (64, 2)))
            axl = tl.abs(xlo)
            magl = (
                (axl >= 0.25).to(tl.int32) + (axl >= 0.75).to(tl.int32) + (axl >= 1.25).to(tl.int32)
                + (axl >= 1.75).to(tl.int32) + (axl >= 2.50).to(tl.int32) + (axl >= 3.50).to(tl.int32)
                + (axl >= 5.00).to(tl.int32)
            )
            ql = magl | tl.where(xlo < 0.0, 8, 0)
            axh = tl.abs(xhi)
            magh = (
                (axh >= 0.25).to(tl.int32) + (axh >= 0.75).to(tl.int32) + (axh >= 1.25).to(tl.int32)
                + (axh >= 1.75).to(tl.int32) + (axh >= 2.50).to(tl.int32) + (axh >= 3.50).to(tl.int32)
                + (axh >= 5.00).to(tl.int32)
            )
            qh = magh | tl.where(xhi < 0.0, 8, 0)
            d64 = tl.arange(0, 64)
            tl.store(v_cache_ptr + (kv_h * L + slot) * 64 + d64, (ql | (qh << 4)).to(tl.uint8))
        elif KV_INT8:
            kv_s16 = tl.maximum(tl.max(tl.abs(kv_val), axis=0) / 127.0, 1.0e-8).to(tl.float16)
            kv_q = tl.minimum(tl.maximum(tl.floor(kv_val / kv_s16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
            tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, kv_q)
            tl.store(v_s_ptr + kv_h * L + slot, kv_s16)
        else:
            tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, kv_val.to(v_cache_ptr.dtype.element_ty))
    else:
        sh = (pid - 64).to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)
        acc = 0.0
        row_base = sh * H_in
        for k0 in range(0, H_in, BLOCK_K):
            k = k0 + k_offs
            km = k < H_in
            xv = tl.load(q_h_ptr + k, mask=km, other=0.0).to(tl.float32)
            wv = tl.load(sink_w_ptr + row_base + k, mask=km, other=0.0).to(tl.float32)
            acc += tl.sum(xv * wv, axis=0)
        tl.store(sinks_out_ptr + sh, acc.to(sinks_out_ptr.dtype.element_ty))


@triton.jit
def _inkling2_gqa_splitkv_stage1(
    q_ptr,          # [24, D] bf16
    k_cache_ptr,    # [8, L, D] bf16/int8 OR [8, L, D//2] uint8 (FP4)
    v_cache_ptr,    # [8, L, D] bf16/int8 OR [8, L, D//2] uint8 (FP4)
    k_s_ptr,        # [8, L] fp16 (INT8) OR [8, L, D//16] fp16 (FP4)
    v_s_ptr,        # [8, L] fp16 (INT8) OR [8, L, D//16] fp16 (FP4)
    rel_s_ptr,      # [24, D_REL] bf16
    rel_p_ptr,      # [D_REL, REL_EXTENT] bf16
    sinks_ptr,      # [24] bf16
    cur_pos_ptr,    # [1] int64
    n_valid_ptr,    # [1] int32 (used when USE_SLOT_POS=True)
    slot_pos_ptr,   # [L] int32 (used when USE_SLOT_POS=True)
    vault_bias_ptr, # [L] fp32 (optional sparse 1-head-per-group VAULT shingle resonance bias)
    tile_max_ptr,   # [MAX_TILES] int32 sortable float bits (used when RECORD_TILE_MAX=True)
    csa_tiles_ptr,  # [MAX_TILES] int32 active tile IDs (used when USE_CSA_TILES=True)
    csa_n_tiles_ptr,# [1] int32 number of active tiles (used when USE_CSA_TILES=True)
    part_out_ptr,   # [24, NUM_SPLITS, D] fp32
    part_m_ptr,     # [24, NUM_SPLITS] fp32
    part_l_ptr,     # [24, NUM_SPLITS] fp32
    L,
    scaling,
    KV_INT8: tl.constexpr,
    KV_FP4: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    USE_SLOT_POS: tl.constexpr,
    HAS_VAULT_BIAS: tl.constexpr,
    RECORD_TILE_MAX: tl.constexpr,
    USE_CSA_TILES: tl.constexpr,
    SLIDING_WIN: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """320 GB/s GQA-grouped Split-KV attention with BF16, INT8, or FP4 E2M1 KV + CSA2 cross-layer tile reuse + VAULT O(1)."""
    kv_h = tl.program_id(0)
    sp = tl.program_id(1)
    d = tl.arange(0, D)
    d64 = tl.arange(0, D // 2)
    g_idx = d64 // 8
    r_idx = tl.arange(0, D_REL)

    h0 = kv_h * 3
    h1 = h0 + 1
    h2 = h0 + 2
    if KV_FP4:
        q0_lo = tl.load(q_ptr + h0.to(tl.int64) * D + d64 * 2).to(tl.float32) * scaling
        q0_hi = tl.load(q_ptr + h0.to(tl.int64) * D + d64 * 2 + 1).to(tl.float32) * scaling
        q1_lo = tl.load(q_ptr + h1.to(tl.int64) * D + d64 * 2).to(tl.float32) * scaling
        q1_hi = tl.load(q_ptr + h1.to(tl.int64) * D + d64 * 2 + 1).to(tl.float32) * scaling
        q2_lo = tl.load(q_ptr + h2.to(tl.int64) * D + d64 * 2).to(tl.float32) * scaling
        q2_hi = tl.load(q_ptr + h2.to(tl.int64) * D + d64 * 2 + 1).to(tl.float32) * scaling
    else:
        q0 = tl.load(q_ptr + h0.to(tl.int64) * D + d).to(tl.float32) * scaling
        q1 = tl.load(q_ptr + h1.to(tl.int64) * D + d).to(tl.float32) * scaling
        q2 = tl.load(q_ptr + h2.to(tl.int64) * D + d).to(tl.float32) * scaling

    rs0 = tl.load(rel_s_ptr + h0.to(tl.int64) * D_REL + r_idx).to(tl.float32)
    rs1 = tl.load(rel_s_ptr + h1.to(tl.int64) * D_REL + r_idx).to(tl.float32)
    rs2 = tl.load(rel_s_ptr + h2.to(tl.int64) * D_REL + r_idx).to(tl.float32)

    cur_pos = tl.load(cur_pos_ptr).to(tl.int32)
    if USE_SLOT_POS:
        n_valid = tl.load(n_valid_ptr).to(tl.int32)
    else:
        n_valid = tl.minimum(cur_pos + 1, SLIDING_WIN) if IS_SLIDING else (cur_pos + 1)

    if USE_CSA_TILES:
        n_tiles = tl.load(csa_n_tiles_ptr).to(tl.int32)
    else:
        n_tiles = (n_valid + BLOCK_N - 1) // BLOCK_N
    tiles_per_sp = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    t_start = sp * tiles_per_sp
    t_end = tl.minimum(t_start + tiles_per_sp, n_tiles)

    if sp == 0:
        m0 = tl.load(sinks_ptr + h0).to(tl.float32); l0 = 1.0
        m1 = tl.load(sinks_ptr + h1).to(tl.float32); l1 = 1.0
        m2 = tl.load(sinks_ptr + h2).to(tl.float32); l2 = 1.0
    else:
        m0 = -1.0e9; l0 = 0.0
        m1 = -1.0e9; l1 = 0.0
        m2 = -1.0e9; l2 = 0.0

    if KV_FP4:
        acc0_lo = tl.zeros((D // 2,), dtype=tl.float32); acc0_hi = tl.zeros((D // 2,), dtype=tl.float32)
        acc1_lo = tl.zeros((D // 2,), dtype=tl.float32); acc1_hi = tl.zeros((D // 2,), dtype=tl.float32)
        acc2_lo = tl.zeros((D // 2,), dtype=tl.float32); acc2_hi = tl.zeros((D // 2,), dtype=tl.float32)
    else:
        acc0 = tl.zeros((D,), dtype=tl.float32)
        acc1 = tl.zeros((D,), dtype=tl.float32)
        acc2 = tl.zeros((D,), dtype=tl.float32)

    kv_base = kv_h.to(tl.int64) * L * D
    kv_p_base = kv_h.to(tl.int64) * L * (D // 2)
    sc_base = kv_h.to(tl.int64) * L
    sc4_base = kv_h.to(tl.int64) * L * (D // 16)
    n_offs = tl.arange(0, BLOCK_N)
    ti = t_start
    while ti < t_end:
        tile_id = tl.load(csa_tiles_ptr + ti).to(tl.int32) if USE_CSA_TILES else ti
        j = tile_id * BLOCK_N + n_offs
        j_mask = j < n_valid
        j_i64 = j.to(tl.int64)
        kv_off = kv_base + j_i64[:, None] * D + d[None, :]
        kvp_off = kv_p_base + j_i64[:, None] * (D // 2) + d64[None, :]
        sc4_off = sc4_base + j_i64[:, None] * (D // 16) + g_idx[None, :]

        if KV_FP4:
            k_pack = tl.load(k_cache_ptr + kvp_off, mask=j_mask[:, None], other=0)
            ks4 = tl.load(k_s_ptr + sc4_off, mask=j_mask[:, None], other=0.0).to(tl.float32)
            klm = k_pack & 7
            klv = tl.where(klm <= 4, klm.to(tl.float32) * 0.5, tl.where(klm == 5, 3.0, tl.where(klm == 6, 4.0, 6.0)))
            k_lo = tl.where((k_pack & 8) != 0, -klv, klv) * ks4
            khm = (k_pack >> 4) & 7
            khv = tl.where(khm <= 4, khm.to(tl.float32) * 0.5, tl.where(khm == 5, 3.0, tl.where(khm == 6, 4.0, 6.0)))
            k_hi = tl.where((k_pack & 128) != 0, -khv, khv) * ks4
            s0 = tl.sum(k_lo * q0_lo[None, :] + k_hi * q0_hi[None, :], axis=1)
            s1 = tl.sum(k_lo * q1_lo[None, :] + k_hi * q1_hi[None, :], axis=1)
            s2 = tl.sum(k_lo * q2_lo[None, :] + k_hi * q2_hi[None, :], axis=1)
        elif KV_INT8:
            ks = tl.load(k_s_ptr + sc_base + j_i64, mask=j_mask, other=0.0).to(tl.float32)
            k_tile = tl.load(k_cache_ptr + kv_off, mask=j_mask[:, None], other=0).to(tl.float32)
            s0 = tl.sum(k_tile * q0[None, :], axis=1) * ks
            s1 = tl.sum(k_tile * q1[None, :], axis=1) * ks
            s2 = tl.sum(k_tile * q2[None, :], axis=1) * ks
        else:
            k_tile = tl.load(k_cache_ptr + kv_off, mask=j_mask[:, None], other=0.0).to(tl.float32)
            s0 = tl.sum(k_tile * q0[None, :], axis=1)
            s1 = tl.sum(k_tile * q1[None, :], axis=1)
            s2 = tl.sum(k_tile * q2[None, :], axis=1)

        if USE_SLOT_POS:
            kpos = tl.load(slot_pos_ptr + j_i64, mask=j_mask, other=-1000000).to(tl.int32)
            dist = cur_pos - kpos
        elif IS_SLIDING:
            dist = (cur_pos - j) & (SLIDING_WIN - 1)
        else:
            dist = cur_pos - j

        in_rel = j_mask & (dist >= 0) & (dist < REL_EXTENT)
        any_rel = tl.max(in_rel.to(tl.int32), axis=0)
        if any_rel > 0:
            dist_safe = tl.where(in_rel, dist, 0).to(tl.int64)
            rp_off = r_idx[:, None].to(tl.int64) * REL_EXTENT + dist_safe[None, :]
            rp_tile = tl.load(rel_p_ptr + rp_off, mask=in_rel[None, :], other=0.0).to(tl.float32)
            s0 = s0 + tl.where(in_rel, tl.sum(rp_tile * rs0[:, None], axis=0), 0.0)
            s1 = s1 + tl.where(in_rel, tl.sum(rp_tile * rs1[:, None], axis=0), 0.0)
            s2 = s2 + tl.where(in_rel, tl.sum(rp_tile * rs2[:, None], axis=0), 0.0)

        if HAS_VAULT_BIAS:
            vb = tl.load(vault_bias_ptr + j_i64, mask=j_mask, other=0.0).to(tl.float32)
            # Sparse VAULT retrieval gating: bias ONLY 1/3 Q heads per GQA group (h0), leaving h1 & h2 untouched!
            s0 = s0 + vb

        s0 = tl.where(j_mask, s0, -1.0e9)
        s1 = tl.where(j_mask, s1, -1.0e9)
        s2 = tl.where(j_mask, s2, -1.0e9)

        if RECORD_TILE_MAX:
            tmax = tl.max(tl.maximum(tl.maximum(s0, s1), s2), axis=0)
            tbits = tmax.to(tl.int32, bitcast=True)
            tsort = tl.where(tbits >= 0, tbits, tbits ^ 0x7FFFFFFF)
            tl.atomic_max(tile_max_ptr + tile_id, tsort)

        if KV_FP4:
            v_pack = tl.load(v_cache_ptr + kvp_off, mask=j_mask[:, None], other=0)
            vs4 = tl.load(v_s_ptr + sc4_off, mask=j_mask[:, None], other=0.0).to(tl.float32)
            vlm = v_pack & 7
            vlv = tl.where(vlm <= 4, vlm.to(tl.float32) * 0.5, tl.where(vlm == 5, 3.0, tl.where(vlm == 6, 4.0, 6.0)))
            v_lo = tl.where((v_pack & 8) != 0, -vlv, vlv) * vs4
            vhm = (v_pack >> 4) & 7
            vhv = tl.where(vhm <= 4, vhm.to(tl.float32) * 0.5, tl.where(vhm == 5, 3.0, tl.where(vhm == 6, 4.0, 6.0)))
            v_hi = tl.where((v_pack & 128) != 0, -vhv, vhv) * vs4

            mn0 = tl.maximum(m0, tl.max(s0, axis=0))
            a0 = tl.exp(m0 - mn0); p0 = tl.where(j_mask, tl.exp(s0 - mn0), 0.0)
            l0 = l0 * a0 + tl.sum(p0, axis=0)
            acc0_lo = acc0_lo * a0 + tl.sum(p0[:, None] * v_lo, axis=0)
            acc0_hi = acc0_hi * a0 + tl.sum(p0[:, None] * v_hi, axis=0)
            m0 = mn0

            mn1 = tl.maximum(m1, tl.max(s1, axis=0))
            a1 = tl.exp(m1 - mn1); p1 = tl.where(j_mask, tl.exp(s1 - mn1), 0.0)
            l1 = l1 * a1 + tl.sum(p1, axis=0)
            acc1_lo = acc1_lo * a1 + tl.sum(p1[:, None] * v_lo, axis=0)
            acc1_hi = acc1_hi * a1 + tl.sum(p1[:, None] * v_hi, axis=0)
            m1 = mn1

            mn2 = tl.maximum(m2, tl.max(s2, axis=0))
            a2 = tl.exp(m2 - mn2); p2 = tl.where(j_mask, tl.exp(s2 - mn2), 0.0)
            l2 = l2 * a2 + tl.sum(p2, axis=0)
            acc2_lo = acc2_lo * a2 + tl.sum(p2[:, None] * v_lo, axis=0)
            acc2_hi = acc2_hi * a2 + tl.sum(p2[:, None] * v_hi, axis=0)
            m2 = mn2
        elif KV_INT8:
            vs = tl.load(v_s_ptr + sc_base + j_i64, mask=j_mask, other=0.0).to(tl.float32)
            v_tile = tl.load(v_cache_ptr + kv_off, mask=j_mask[:, None], other=0).to(tl.float32)

            mn0 = tl.maximum(m0, tl.max(s0, axis=0))
            a0 = tl.exp(m0 - mn0); p0 = tl.where(j_mask, tl.exp(s0 - mn0), 0.0)
            l0 = l0 * a0 + tl.sum(p0, axis=0); acc0 = acc0 * a0 + tl.sum((p0 * vs)[:, None] * v_tile, axis=0); m0 = mn0

            mn1 = tl.maximum(m1, tl.max(s1, axis=0))
            a1 = tl.exp(m1 - mn1); p1 = tl.where(j_mask, tl.exp(s1 - mn1), 0.0)
            l1 = l1 * a1 + tl.sum(p1, axis=0); acc1 = acc1 * a1 + tl.sum((p1 * vs)[:, None] * v_tile, axis=0); m1 = mn1

            mn2 = tl.maximum(m2, tl.max(s2, axis=0))
            a2 = tl.exp(m2 - mn2); p2 = tl.where(j_mask, tl.exp(s2 - mn2), 0.0)
            l2 = l2 * a2 + tl.sum(p2, axis=0); acc2 = acc2 * a2 + tl.sum((p2 * vs)[:, None] * v_tile, axis=0); m2 = mn2
        else:
            v_tile = tl.load(v_cache_ptr + kv_off, mask=j_mask[:, None], other=0.0).to(tl.float32)

            mn0 = tl.maximum(m0, tl.max(s0, axis=0))
            a0 = tl.exp(m0 - mn0); p0 = tl.where(j_mask, tl.exp(s0 - mn0), 0.0)
            l0 = l0 * a0 + tl.sum(p0, axis=0); acc0 = acc0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0); m0 = mn0

            mn1 = tl.maximum(m1, tl.max(s1, axis=0))
            a1 = tl.exp(m1 - mn1); p1 = tl.where(j_mask, tl.exp(s1 - mn1), 0.0)
            l1 = l1 * a1 + tl.sum(p1, axis=0); acc1 = acc1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0); m1 = mn1

            mn2 = tl.maximum(m2, tl.max(s2, axis=0))
            a2 = tl.exp(m2 - mn2); p2 = tl.where(j_mask, tl.exp(s2 - mn2), 0.0)
            l2 = l2 * a2 + tl.sum(p2, axis=0); acc2 = acc2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0); m2 = mn2

        ti += 1

    p_base0 = h0.to(tl.int64) * NUM_SPLITS + sp
    p_base1 = h1.to(tl.int64) * NUM_SPLITS + sp
    p_base2 = h2.to(tl.int64) * NUM_SPLITS + sp
    tl.store(part_m_ptr + p_base0, m0); tl.store(part_l_ptr + p_base0, l0)
    tl.store(part_m_ptr + p_base1, m1); tl.store(part_l_ptr + p_base1, l1)
    tl.store(part_m_ptr + p_base2, m2); tl.store(part_l_ptr + p_base2, l2)
    if KV_FP4:
        tl.store(part_out_ptr + p_base0 * D + d64 * 2, acc0_lo)
        tl.store(part_out_ptr + p_base0 * D + d64 * 2 + 1, acc0_hi)
        tl.store(part_out_ptr + p_base1 * D + d64 * 2, acc1_lo)
        tl.store(part_out_ptr + p_base1 * D + d64 * 2 + 1, acc1_hi)
        tl.store(part_out_ptr + p_base2 * D + d64 * 2, acc2_lo)
        tl.store(part_out_ptr + p_base2 * D + d64 * 2 + 1, acc2_hi)
    else:
        tl.store(part_out_ptr + p_base0 * D + d, acc0)
        tl.store(part_out_ptr + p_base1 * D + d, acc1)
        tl.store(part_out_ptr + p_base2 * D + d, acc2)


@triton.jit
def _csa_select_topk_kernel(
    tile_max_ptr,    # [MAX_TILES] int32 sortable bits
    n_valid_ptr,     # [1] int32
    out_tiles_ptr,   # [MAX_TILES] int32
    out_n_active_ptr,# [1] int32
    topk_tiles,
    pin_tiles,
    recent_tiles,
    MAX_TILES: tl.constexpr,
):
    """
    Single-block HIP-graph-safe CSA2 tile selector:
    Always retains `pin_tiles` + `recent_tiles`, plus top remaining middle tiles up to `topk_tiles`.
    Outputs strictly chronological tile indices.
    """
    n_valid = tl.load(n_valid_ptr).to(tl.int32)
    n_tiles = tl.minimum((n_valid + 63) // 64, MAX_TILES)
    t_idx = tl.arange(0, MAX_TILES)
    valid_t = t_idx < n_tiles

    if n_tiles <= topk_tiles:
        keep = valid_t
    else:
        keep = valid_t & ((t_idx < pin_tiles) | (t_idx >= (n_tiles - recent_tiles)))
        sc = tl.load(tile_max_ptr + t_idx, mask=valid_t, other=-2130706432)
        n_forced = tl.sum(keep.to(tl.int32), axis=0)
        n_extra = tl.maximum(topk_tiles - n_forced, 0)
        rem = tl.where(valid_t & (~keep), sc, -2130706432)
        while n_extra > 0:
            best_t = tl.argmax(rem, axis=0)
            is_best = t_idx == best_t
            keep = keep | is_best
            rem = tl.where(is_best, -2130706432, rem)
            n_extra -= 1

    pos = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    tl.store(out_tiles_ptr + pos, t_idx, mask=keep)
    tl.store(out_n_active_ptr, tl.sum(keep.to(tl.int32), axis=0))


@triton.jit
def _inkling2_gqa_splitkv_reduce(
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    o_gate_ptr,
    out_ptr,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
    HAS_OGATE: tl.constexpr,
):
    """Split-KV log-sum-exp reduce + optional FREE fused `o_gate` sigmoid gating (eliminates gated O_proj overhead!)."""
    h = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    s_offs = tl.arange(0, NUM_SPLITS)
    ms = tl.load(part_m_ptr + h * NUM_SPLITS + s_offs)
    ls = tl.load(part_l_ptr + h * NUM_SPLITS + s_offs)
    m_max = tl.max(ms, axis=0)
    ws = tl.where(ls > 0.0, tl.exp(ms - m_max), 0.0)
    l_tot = tl.sum(ls * ws, axis=0)

    acc = tl.zeros((D,), dtype=tl.float32)
    for sp in tl.static_range(0, NUM_SPLITS):
        w_sp = tl.sum(tl.where(s_offs == sp, ws, 0.0), axis=0)
        acc += w_sp * tl.load(part_out_ptr + (h * NUM_SPLITS + sp) * D + d)
    res = (acc / l_tot).to(out_ptr.dtype.element_ty).to(tl.float32)
    if HAS_OGATE:
        gv = tl.load(o_gate_ptr + h * D + d).to(tl.float32)
        res = res * tl.sigmoid(gv)
    tl.store(out_ptr + h * D + d, res.to(out_ptr.dtype.element_ty))


@triton.jit
def _short_conv1d_res_add_fp32_kernel(
    x_ptr,          # [H] bf16
    state_ptr,      # [H, 4] fp32
    w_ptr,          # [H, 4] fp32
    bres_ptr,       # [H] bf16/fp32 (block_residual)
    bs_dst_ptr,     # [H] bf16 (block_states_buf[0, 0, S_prev, :], written when WRITE_BS=True)
    out_fp32_ptr,   # [H] fp32
    H,
    INV_SCALE: tl.constexpr,
    ADD_RES: tl.constexpr,
    WRITE_BS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused post_attention_convolution + optional residual add OR in-place block_states append (kills aten::cat!)."""
    pid = tl.program_id(0)
    c = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    m = c < H
    c_i64 = c.to(tl.int64)
    x_f = tl.load(x_ptr + c_i64, mask=m, other=0.0).to(tl.float32)
    base = c_i64 * 4
    s0 = tl.load(state_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
    s1 = tl.load(state_ptr + base + 2, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(state_ptr + base + 3, mask=m, other=0.0).to(tl.float32)
    s3 = x_f
    tl.store(state_ptr + base + 0, s0.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 1, s1.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 2, s2.to(state_ptr.dtype.element_ty), mask=m)
    tl.store(state_ptr + base + 3, s3.to(state_ptr.dtype.element_ty), mask=m)

    w0 = tl.load(w_ptr + base + 0, mask=m, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + base + 1, mask=m, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + base + 2, mask=m, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + base + 3, mask=m, other=0.0).to(tl.float32)
    conv = ((s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + x_f) * INV_SCALE).to(tl.bfloat16).to(tl.float32)
    if ADD_RES:
        conv = conv + tl.load(bres_ptr + c_i64, mask=m, other=0.0).to(tl.float32)
    elif WRITE_BS:
        bv = tl.load(bres_ptr + c_i64, mask=m, other=0.0)
        tl.store(bs_dst_ptr + c_i64, bv.to(bs_dst_ptr.dtype.element_ty), mask=m)
    tl.store(out_fp32_ptr + c_i64, conv, mask=m)


@triton.jit
def _moe_reduce_conv_res_bf16_kernel(
    x_f32_ptr,    # [K, H] fp32
    e_ids_ptr,    # [K] int64
    w_tok_ptr,    # [K] fp32
    state_ptr,    # [H, 4] fp32
    conv_w_ptr,   # [H, 4] fp32
    res_ptr,      # [H] fp32
    out_ptr,      # [H] bf16
    H,
    num_experts,
    INV_SCALE: tl.constexpr,
    K_EXP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """5.9x faster fused MoE weighted_reduce + post_mlp_short_conv + (residual + x).to(bf16)."""
    pid = tl.program_id(0)
    r = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    rm = r < H
    r_i64 = r.to(tl.int64)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(0, K_EXP):
        e_raw = tl.load(e_ids_ptr + k).to(tl.int64)
        is_valid = (e_raw >= 0) & (e_raw < num_experts)
        wk = tl.where(is_valid, tl.load(w_tok_ptr + k).to(tl.float32), 0.0)
        xv = tl.load(x_f32_ptr + tl.cast(k, tl.int64) * H + r_i64, mask=rm, other=0.0)
        acc += wk * xv
    x_f = acc.to(tl.bfloat16).to(tl.float32)

    base = r_i64 * 4
    s0 = tl.load(state_ptr + base + 1, mask=rm, other=0.0).to(tl.float32)
    s1 = tl.load(state_ptr + base + 2, mask=rm, other=0.0).to(tl.float32)
    s2 = tl.load(state_ptr + base + 3, mask=rm, other=0.0).to(tl.float32)
    s3 = x_f
    tl.store(state_ptr + base + 0, s0.to(state_ptr.dtype.element_ty), mask=rm)
    tl.store(state_ptr + base + 1, s1.to(state_ptr.dtype.element_ty), mask=rm)
    tl.store(state_ptr + base + 2, s2.to(state_ptr.dtype.element_ty), mask=rm)
    tl.store(state_ptr + base + 3, s3.to(state_ptr.dtype.element_ty), mask=rm)

    w0 = tl.load(conv_w_ptr + base + 0, mask=rm, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + base + 1, mask=rm, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + base + 2, mask=rm, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + base + 3, mask=rm, other=0.0).to(tl.float32)
    conv_out = ((s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + x_f) * INV_SCALE).to(tl.bfloat16).to(tl.float32)

    res_v = tl.load(res_ptr + r_i64, mask=rm, other=0.0).to(tl.float32)
    tl.store(out_ptr + r_i64, (res_v + conv_out).to(out_ptr.dtype.element_ty), mask=rm)


@triton.jit
def _rmsnorm_to_bf16_kernel(
    x_ptr,      # [B, H] fp32 or bf16
    w_ptr,      # [B_w, H] bf16/fp32 (B_w = 1 if SHARED_W else B)
    out_ptr,    # [B, H] bf16
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    SHARED_W: tl.constexpr,
    eps,
):
    """Single-launch RMSNorm writing BF16 directly (eliminates FP32->BF16 aten::copy_!)."""
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H_PAD)
    m = offs < H
    xv = tl.load(x_ptr + b * H + offs, mask=m, other=0.0).to(tl.float32)
    inv_r = tl.rsqrt(tl.sum(xv * xv, axis=0) / H + eps)
    w_base = tl.cast(0, tl.int64) if SHARED_W else (b * H)
    wv = tl.load(w_ptr + w_base + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + b * H + offs, (xv * inv_r * wv).to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _attn_res_1launch_kernel(
    bs_ptr,      # [S_max, H] bf16/fp32
    p_ptr,       # [H] bf16/fp32
    q_ptr,       # [NUM_Q, H] fp32
    ln_w_ptr,    # [1 or NUM_Q, H] (used if FUSE_RMS_BF16=True)
    out_ptr,     # [NUM_Q, H] bf16 (if FUSE_RMS_BF16) else fp32
    S_prev,
    H: tl.constexpr,
    eps_ar,
    eps_ln,
    inv_sqrt_h,
    H_PAD: tl.constexpr,
    FUSE_RMS_BF16: tl.constexpr,
    SHARED_LN_W: tl.constexpr,
):
    """
    1.75x faster single-launch (`grid=(NUM_Q,)`) AttnRes + optional fused RMSNorm->BF16!
    1 CTA per query runs Q=1, Q=3, and Q=4 in parallel at ~7.4 us, cutting ~190 kernels/tok!
    """
    qid = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, H_PAD)
    hm = h < H
    h64 = h.to(tl.int64)

    qv = tl.load(q_ptr + qid * H + h64, mask=hm, other=0.0).to(tl.float32) * inv_sqrt_h
    m_cur = -1.0e9
    l_cur = 0.0
    acc = tl.zeros((H_PAD,), dtype=tl.float32)

    S_tot = S_prev + 1
    for s in range(0, S_tot):
        if s < S_prev:
            x = tl.load(bs_ptr + tl.cast(s, tl.int64) * H + h64, mask=hm, other=0.0).to(tl.float32)
        else:
            x = tl.load(p_ptr + h64, mask=hm, other=0.0).to(tl.float32)
        inv_r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps_ar)
        xn = x * inv_r
        sc = tl.sum(qv * xn, axis=0)
        mn = tl.maximum(m_cur, sc)
        a = tl.exp(m_cur - mn)
        p = tl.exp(sc - mn)
        l_cur = l_cur * a + p
        acc = acc * a + p * xn
        m_cur = mn

    y = acc / l_cur
    if FUSE_RMS_BF16:
        inv_y = tl.rsqrt(tl.sum(y * y, axis=0) / H + eps_ln)
        w_base = tl.cast(0, tl.int64) if SHARED_LN_W else (qid * H)
        w = tl.load(ln_w_ptr + w_base + h64, mask=hm, other=0.0).to(tl.float32)
        tl.store(out_ptr + qid * H + h64, (y * inv_y * w).to(out_ptr.dtype.element_ty), mask=hm)
    else:
        tl.store(out_ptr + qid * H + h64, y, mask=hm)


@triton.jit
def _router_gemv_1row_kernel(
    x_ptr,    # [K] bf16
    w_ptr,    # [R, K] fp32 or bf16
    out_ptr,  # [R] fp32
    xq_ptr,   # [K] int8 (used when FUSE_Q8=True)
    xs_ptr,   # [K//32] fp16 (used when FUSE_Q8=True)
    K,
    BLOCK_K: tl.constexpr,
    FUSE_Q8: tl.constexpr,
):
    """Fast 1-row-per-CTA Router GEMV (+ optional free fused Q8_G32 quantization of x for MoE!)."""
    r = tl.program_id(0).to(tl.int64)
    if FUSE_Q8:
        ng = K // 32
        if r < ng:
            go = tl.arange(0, 32)
            xg = tl.load(x_ptr + r * 32 + go).to(tl.float32)
            amax = tl.max(tl.abs(xg), axis=0)
            sc = tl.maximum(amax / 127.0, 1.0e-8)
            vn = tl.minimum(tl.maximum(xg / sc, -127.0), 127.0)
            q = (vn + tl.where(vn >= 0.0, 0.5, -0.5)).to(tl.int32).to(tl.int8)
            tl.store(xq_ptr + r * 32 + go, q)
            tl.store(xs_ptr + r, sc.to(tl.float16))
    acc = 0.0
    k_offs = tl.arange(0, BLOCK_K)
    row_base = r * K
    for k0 in range(0, K, BLOCK_K):
        k = k0 + k_offs
        km = k < K
        xv = tl.load(x_ptr + k, mask=km, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + row_base + k, mask=km, other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv, axis=0)
    tl.store(out_ptr + r, acc)


@triton.jit
def _router_topk_fast_kernel(
    logits_ptr,  # [E] fp32
    bias_ptr,    # [E] fp32
    w_out_ptr,   # [TOP_K] fp32
    i_out_ptr,   # [TOP_K] int64
    scale,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    E_PAD: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Unrolled TOP_K-pass argmax TopK over E experts (supports non-power-of-2 E & TOP_K, 1 warp)."""
    offs = tl.arange(0, E_PAD)
    em = offs < E
    lg = tl.load(logits_ptr + offs, mask=em, other=0.0).to(tl.float32)
    sc = tl.where(em, tl.sigmoid(lg), 0.0)
    bias = tl.load(bias_ptr + offs, mask=em, other=0.0).to(tl.float32)
    sb = tl.where(em, sc + bias, -1.0e9)
    w_sum = 0.0
    for ki in tl.static_range(0, TOP_K):
        idx = tl.argmax(sb, axis=0)
        w_val = tl.sum(tl.where(offs == idx, sc, 0.0), axis=0)
        tl.store(i_out_ptr + ki, idx.to(tl.int64))
        tl.store(w_out_ptr + ki, w_val)
        w_sum += w_val
        sb = tl.where(offs == idx, -1.0e9, sb)
    inv_s = scale / (w_sum + 1.0e-20)
    k_offs = tl.arange(0, K_PAD)
    km = k_offs < TOP_K
    tl.store(w_out_ptr + k_offs, tl.load(w_out_ptr + k_offs, mask=km, other=0.0) * inv_s, mask=km)


@triton.jit
def _msg_gate_batched_s1_kernel(
    h_ptr,        # [1, H] if SHARED_H else [3, H]
    m_ptr,        # [3, H]
    wdn_ptr,      # [3, R, 2*H] bf16
    g_ptr,        # [3, R] fp32
    R,
    H,
    eps,
    SHARED_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Batched 3-in-1 (Q, K, V) MessageGate Stage 1 (3x GPU occupancy, 1 launch instead of 3!)."""
    pid_r = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < R
    r_i64 = r.to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    h_base = tl.cast(0, tl.int64) if SHARED_H else (b * H)
    m_base = b * H

    ss_h = 0.0
    ss_m = 0.0
    for k0 in range(0, H, BLOCK_K):
        k = k0 + k_offs; km = k < H
        hv = tl.load(h_ptr + h_base + k, mask=km, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + m_base + k, mask=km, other=0.0).to(tl.float32)
        ss_h += tl.sum(hv * hv, axis=0)
        ss_m += tl.sum(mv * mv, axis=0)
    inv_h = tl.rsqrt(ss_h / H + eps)
    inv_m = tl.rsqrt(ss_m / H + eps)

    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    stride_r = 2 * H
    wdn_base = b * R * stride_r
    for k0 in range(0, H, BLOCK_K):
        k = k0 + k_offs; km = k < H
        hn = (tl.load(h_ptr + h_base + k, mask=km, other=0.0).to(tl.float32) * inv_h).to(wdn_ptr.dtype.element_ty).to(tl.float32)
        mn = (tl.load(m_ptr + m_base + k, mask=km, other=0.0).to(tl.float32) * inv_m).to(wdn_ptr.dtype.element_ty).to(tl.float32)
        w0 = tl.load(wdn_ptr + wdn_base + r_i64[:, None] * stride_r + k[None, :], mask=rm[:, None] & km[None, :], other=0.0).to(tl.float32)
        w1 = tl.load(wdn_ptr + wdn_base + r_i64[:, None] * stride_r + (H + k)[None, :], mask=rm[:, None] & km[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w0 * hn[None, :] + w1 * mn[None, :], axis=1)
    tl.store(g_ptr + b * R + r, acc, mask=rm)


@triton.jit
def _msg_gate_batched_s2_kernel(
    h_ptr,        # [1, H] if SHARED_H else [3, H]
    m_ptr,        # [3, H]
    g_ptr,        # [3, R] fp32
    wfg_ptr,      # [3, H, R] fp32
    wmg_ptr,      # [3, H, R] fp32
    out_ptr,      # [3, H] fp32
    H,
    SHARED_H: tl.constexpr,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Low-VGPR Batched 3-in-1 (Q, K, V) MessageGate Stage 2 -> [3, H] FP32 (261 GB/s cold GDDR6!)."""
    pid_h = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    h_idx = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = h_idx < H
    h_i64 = h_idx.to(tl.int64)

    r_offs = tl.arange(0, R)
    gv = tl.load(g_ptr + b * R + r_offs).to(tl.float32)
    off = b * H * R + h_i64[:, None] * R + r_offs[None, :]
    wfg = tl.load(wfg_ptr + off, mask=hm[:, None], other=0.0).to(tl.float32)
    fg = 2.0 * tl.sigmoid(2.0 * tl.sum(wfg * gv[None, :], axis=1)) - 1.0
    wmg = tl.load(wmg_ptr + off, mask=hm[:, None], other=0.0).to(tl.float32)
    mg = 2.0 * tl.sigmoid(2.0 * tl.sum(wmg * gv[None, :], axis=1)) - 1.0

    h_base = tl.cast(0, tl.int64) if SHARED_H else (b * H)
    hv = tl.load(h_ptr + h_base + h_i64, mask=hm, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + b * H + h_i64, mask=hm, other=0.0).to(tl.float32)
    tl.store(out_ptr + b * H + h_i64, (1.0 - fg) * hv + mg * mv, mask=hm)


# Pre-allocated reusable Split-KV scratch buffers per device (zero alloc inside HIP Graph)
_SPLITKV_SCRATCH: dict = {}


def _get_splitkv_scratch(device: torch.device, H_q: int, num_splits: int, D: int):
    key = (device, H_q, num_splits, D)
    buf = _SPLITKV_SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty((H_q, num_splits, D), device=device, dtype=torch.float32),
            torch.empty((H_q, num_splits), device=device, dtype=torch.float32),
            torch.empty((H_q, num_splits), device=device, dtype=torch.float32),
            torch.empty((1,), device=device, dtype=torch.int32),
        )
        _SPLITKV_SCRATCH[key] = buf
    return buf


def inkling2_qkv_prep_sliding_triton(
    q_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    q_h: torch.Tensor,
    sink_w: torch.Tensor,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    k_state: torch.Tensor,
    k_cw: torch.Tensor,
    v_state: torch.Tensor,
    v_cw: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cur_pos: torch.Tensor,
    q_thr: float,
    rel_thr: float,
    v_eps: float,
    sliding_window: int = 1024,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel sliding pre-attention prep + fused sink_proj + BF16/INT8 KV ring write -> (q_out, rel_out, sinks)."""
    q_out = torch.empty((24, 128), device=q_raw.device, dtype=q_raw.dtype)
    rel_out = torch.empty((24, 16), device=rel_raw.device, dtype=rel_raw.dtype)
    sinks_out = torch.empty((24,), device=q_raw.device, dtype=q_h.dtype)
    L = int(k_cache.shape[2])
    H_in = int(q_h.numel())
    kv_fp4 = (k_cache.dtype == torch.uint8) and (k_scale is not None) and (v_scale is not None)
    kv_int8 = (k_cache.dtype == torch.int8) and (k_scale is not None) and (v_scale is not None)
    has_sc = kv_fp4 or kv_int8
    _inkling2_qkv_prep_sliding_kernel[(88,)](
        q_raw, rel_raw, k_raw, v_raw, q_h, sink_w, q_scale, rel_scale,
        k_state, k_cw, v_state, v_cw,
        q_out, rel_out, sinks_out, k_cache, v_cache,
        k_scale if has_sc else q_out,
        v_scale if has_sc else q_out,
        cur_pos,
        L, H_in, float(q_thr), float(rel_thr), float(v_eps),
        KV_INT8=kv_int8, KV_FP4=kv_fp4,
        INV_SQRT5=1.0 / math.sqrt(5.0),
        SLIDING_MASK=sliding_window - 1,
        D=128, D_REL=16, BLOCK_K=512, num_warps=4,
    )
    return q_out, rel_out, sinks_out


def inkling2_qkv_prep_full_triton(
    q_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    sink_w: torch.Tensor,
    k_wp: torch.Tensor,
    v_wp: torch.Tensor,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    k_state: torch.Tensor,
    k_sw: torch.Tensor,
    v_state: torch.Tensor,
    v_sw: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cur_pos: torch.Tensor,
    q_thr: float,
    rel_thr: float,
    v_eps: float,
    log_alpha: float,
    log_n_floor: float,
    write_slot: Optional[torch.Tensor] = None,
    slot_pos: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel full-attention prep + fused sink_proj + fused k_dw/v_dw DynShortConv + BF16/INT8 KV write."""
    q_out = torch.empty((24, 128), device=q_raw.device, dtype=q_raw.dtype)
    rel_out = torch.empty((24, 16), device=rel_raw.device, dtype=rel_raw.dtype)
    sinks_out = torch.empty((24,), device=q_raw.device, dtype=q_h.dtype)
    L = int(k_cache.shape[2])
    H_in = int(q_h.numel())
    use_vault = write_slot is not None and slot_pos is not None
    kv_fp4 = (k_cache.dtype == torch.uint8) and (k_scale is not None) and (v_scale is not None)
    kv_int8 = (k_cache.dtype == torch.int8) and (k_scale is not None) and (v_scale is not None)
    has_sc = kv_fp4 or kv_int8
    ws_ptr = write_slot if use_vault else cur_pos
    sp_ptr = slot_pos if use_vault else cur_pos
    _inkling2_qkv_prep_full_kernel[(88,)](
        q_raw, rel_raw, k_raw, v_raw, q_h, k_h, v_h, sink_w, k_wp, v_wp, q_scale, rel_scale,
        k_state, k_sw, v_state, v_sw,
        q_out, rel_out, sinks_out, k_cache, v_cache,
        k_scale if has_sc else q_out,
        v_scale if has_sc else q_out,
        cur_pos, ws_ptr, sp_ptr,
        L, H_in, float(q_thr), float(rel_thr), float(v_eps), float(log_alpha), float(log_n_floor),
        KV_INT8=kv_int8, KV_FP4=kv_fp4, USE_VAULT_SLOT=use_vault, D=128, D_REL=16, BLOCK_K=512, num_warps=4,
    )
    return q_out, rel_out, sinks_out


def inkling2_decode_attn_gqa_splitkv_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    cur_pos: torch.Tensor,
    scaling: float,
    is_sliding: bool,
    sliding_window: int = 1024,
    rel_extent: int = 1024,
    n_valid: Optional[torch.Tensor] = None,
    slot_pos: Optional[torch.Tensor] = None,
    vault_bias: Optional[torch.Tensor] = None,
    o_gate: Optional[torch.Tensor] = None,
    num_splits: int = 8,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    tile_max: Optional[torch.Tensor] = None,
    csa_tiles: Optional[torch.Tensor] = None,
    csa_n_tiles: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """320 GB/s GQA-grouped Split-KV decode attention (BF16, INT8, or FP4 E2M1) + CSA2 tile reuse + fused o_gate."""
    L = int(k_cache.shape[2])
    p_out, p_m, p_l, dummy_i32 = _get_splitkv_scratch(q.device, 24, num_splits, 128)
    use_slot = n_valid is not None and slot_pos is not None
    has_vb = vault_bias is not None
    has_og = o_gate is not None
    kv_fp4 = (k_cache.dtype == torch.uint8) and (k_scale is not None) and (v_scale is not None)
    kv_int8 = (k_cache.dtype == torch.int8) and (k_scale is not None) and (v_scale is not None)
    has_sc = kv_fp4 or kv_int8
    rec_tm = tile_max is not None
    use_csa = (csa_tiles is not None) and (csa_n_tiles is not None)
    out = torch.empty((24, 128), device=q.device, dtype=q.dtype)
    _inkling2_gqa_splitkv_stage1[(8, num_splits)](
        q, k_cache, v_cache,
        k_scale if has_sc else out,
        v_scale if has_sc else out,
        rel_states, rel_proj, sinks, cur_pos,
        n_valid if use_slot else dummy_i32,
        slot_pos if use_slot else dummy_i32,
        vault_bias if has_vb else p_m,
        tile_max if rec_tm else dummy_i32,
        csa_tiles if use_csa else dummy_i32,
        csa_n_tiles if use_csa else dummy_i32,
        p_out, p_m, p_l,
        L, float(scaling),
        KV_INT8=kv_int8, KV_FP4=kv_fp4, IS_SLIDING=is_sliding, USE_SLOT_POS=use_slot, HAS_VAULT_BIAS=has_vb,
        RECORD_TILE_MAX=rec_tm, USE_CSA_TILES=use_csa,
        SLIDING_WIN=sliding_window, REL_EXTENT=rel_extent,
        NUM_SPLITS=num_splits, D=128, D_REL=16, BLOCK_N=64 if has_sc else 32, num_warps=4,
    )
    _inkling2_gqa_splitkv_reduce[(24,)](
        p_out, p_m, p_l, o_gate if has_og else out, out,
        NUM_SPLITS=num_splits, D=128, HAS_OGATE=has_og, num_warps=2,
    )
    return out


def csa_select_topk_tiles_gpu(
    tile_max_gpu: torch.Tensor,
    n_valid_gpu: torch.Tensor,
    out_tiles_gpu: torch.Tensor,
    out_n_active_gpu: torch.Tensor,
    topk_tiles: int,
    pin_tiles: int = 2,
    recent_tiles: int = 4,
) -> None:
    """HIP-graph-safe CSA2 tile selector: preserves pinned+recent tiles + top-scoring middle tiles."""
    max_tiles = int(out_tiles_gpu.numel())
    _csa_select_topk_kernel[(1,)](
        tile_max_gpu, n_valid_gpu, out_tiles_gpu, out_n_active_gpu,
        int(topk_tiles), int(pin_tiles), int(recent_tiles),
        MAX_TILES=max_tiles if (max_tiles & (max_tiles - 1)) == 0 else (1 << (max_tiles - 1).bit_length()),
        num_warps=4,
    )


def short_conv1d_res_add_fp32_triton(
    x_bf16: torch.Tensor,
    conv_state: torch.Tensor,
    weight_2d: torch.Tensor,
    block_residual: Optional[torch.Tensor] = None,
    bs_dst_slot: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused post_attention_convolution + residual add OR in-place block_states append (eliminates aten::cat!)."""
    H = int(x_bf16.numel())
    out = torch.empty((1, 1, H), device=x_bf16.device, dtype=torch.float32)
    write_bs = (bs_dst_slot is not None) and (block_residual is not None)
    add_res = (block_residual is not None) and (not write_bs)
    bres = block_residual if block_residual is not None else x_bf16
    bdst = bs_dst_slot if write_bs else x_bf16
    _short_conv1d_res_add_fp32_kernel[(triton.cdiv(H, 256),)](
        x_bf16, conv_state, weight_2d, bres, bdst, out, H,
        INV_SCALE=1.0 / math.sqrt(5.0), ADD_RES=add_res, WRITE_BS=write_bs, BLOCK_H=256, num_warps=4,
    )
    return out


def moe_reduce_conv_res_bf16_triton(
    out_kh_f32: torch.Tensor,
    e_ids: torch.Tensor,
    w_tok: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w_2d: torch.Tensor,
    residual_fp32: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """5.9x faster fused MoE reduce + post_mlp_short_conv + (residual + x).to(bf16) -> `[1, 1, H]` BF16."""
    K, H = int(out_kh_f32.shape[0]), int(out_kh_f32.shape[1])
    out = torch.empty((1, 1, H), device=out_kh_f32.device, dtype=torch.bfloat16)
    _moe_reduce_conv_res_bf16_kernel[(triton.cdiv(H, 128),)](
        out_kh_f32, e_ids, w_tok, conv_state, conv_w_2d, residual_fp32, out,
        H, num_experts, INV_SCALE=1.0 / math.sqrt(5.0), K_EXP=K, BLOCK_H=128, num_warps=4,
    )
    return out


def rmsnorm_to_bf16_triton(x: torch.Tensor, weight: torch.Tensor, eps: float, shared_w: bool = True) -> torch.Tensor:
    """Direct FP32/BF16 -> BF16 RMSNorm (supports `[1, 1, H]` or `[3, H]`, zero extra copy)."""
    H = int(x.shape[-1])
    B = int(x.numel()) // H
    H_PAD = 1 << (H - 1).bit_length()
    out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    _rmsnorm_to_bf16_kernel[(B,)](
        x, weight, out, H=H, H_PAD=H_PAD, SHARED_W=shared_w, eps=float(eps), num_warps=4,
    )
    return out


def attn_res_1launch_triton(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    query: torch.Tensor,
    s_prev: int,
    ln_w: Optional[torch.Tensor] = None,
    eps_ar: float = 1.0e-6,
    eps_ln: float = 1.0e-6,
    shared_ln_w: bool = True,
) -> torch.Tensor:
    """
    1-launch parallel-Q AttnRes (+ optional fused RMSNorm->BF16) supporting fixed zero-cat block_states buffer!
    Returns `[NUM_Q, H]` BF16 (when `ln_w` is provided) or `[NUM_Q, H]` FP32 (when `ln_w is None`).
    """
    H = int(partial_state.shape[-1])
    num_q = 1 if query.ndim == 1 else int(query.shape[0])
    H_PAD = 1 << (H - 1).bit_length()
    fuse_rms = ln_w is not None
    out = torch.empty((num_q, H), device=partial_state.device, dtype=torch.bfloat16 if fuse_rms else torch.float32)
    _attn_res_1launch_kernel[(num_q,)](
        block_states, partial_state, query, ln_w if fuse_rms else out, out,
        int(s_prev), H=H, eps_ar=float(eps_ar), eps_ln=float(eps_ln), inv_sqrt_h=H ** -0.5,
        H_PAD=H_PAD, FUSE_RMS_BF16=fuse_rms, SHARED_LN_W=shared_ln_w, num_warps=8,
    )
    return out


def router_gemv_topk_triton(
    x_bf16: torch.Tensor,
    weight_f32: torch.Tensor,
    bias_f32: torch.Tensor,
    top_k: int,
    scale: float,
    return_q8: bool = False,
):
    """Fast 1-row Router GEMV + 8-pass argmax TopK (+ optional free fused Q8_G32 quant of x_bf16)."""
    E, K = int(weight_f32.shape[0]), int(weight_f32.shape[1])
    logits = torch.empty((E,), device=x_bf16.device, dtype=torch.float32)
    fuse_q8 = bool(return_q8 and ((K & 31) == 0) and (E >= (K // 32)))
    if fuse_q8:
        xq = torch.empty((K,), device=x_bf16.device, dtype=torch.int8)
        xs = torch.empty((K // 32,), device=x_bf16.device, dtype=torch.float16)
        _router_gemv_1row_kernel[(E,)](x_bf16, weight_f32, logits, xq, xs, K, BLOCK_K=512, FUSE_Q8=True, num_warps=4)
    else:
        xq = None
        xs = None
        _router_gemv_1row_kernel[(E,)](x_bf16, weight_f32, logits, logits, logits, K, BLOCK_K=512, FUSE_Q8=False, num_warps=4)
    w_out = torch.empty((top_k,), device=x_bf16.device, dtype=torch.float32)
    i_out = torch.empty((top_k,), device=x_bf16.device, dtype=torch.int64)
    E_PAD = max(16, 1 << (E - 1).bit_length())
    K_PAD = max(1, 1 << (top_k - 1).bit_length())
    _router_topk_fast_kernel[(1,)](
        logits, bias_f32, w_out, i_out, float(scale), E=E, TOP_K=top_k, E_PAD=E_PAD, K_PAD=K_PAD, num_warps=1
    )
    if return_q8:
        return w_out, i_out, xq, xs
    return w_out, i_out


def message_gate_qkv_batched_triton(
    h: torch.Tensor,        # [1, H] (shared_h=True) or [B, H] (shared_h=False)
    m_qkv: torch.Tensor,    # [B, H]
    w_dn_3: torch.Tensor,   # [B, R, 2*H] bf16
    w_fg_3: torch.Tensor,   # [B, H, R] bf16/fp32
    w_mg_3: torch.Tensor,   # [B, H, R] bf16/fp32
    ln_w: torch.Tensor,     # [H] (shared_w=True) or [B, H] (shared_w=False)
    eps_mg: float,
    eps_ln: float,
    shared_h: bool,
    shared_ln_w: bool,
) -> torch.Tensor:
    """Batched B-in-1 (Q/K/V B=3 or MLP B=1) MessageGate (low-VGPR 261 GB/s S2) + direct RMSNorm -> `[B, H]` BF16."""
    B = int(w_dn_3.shape[0])
    R = int(w_dn_3.shape[1])
    H = int(w_dn_3.shape[2]) // 2
    g = torch.empty((B, R), device=h.device, dtype=torch.float32)
    _msg_gate_batched_s1_kernel[(triton.cdiv(R, 2), B)](
        h, m_qkv, w_dn_3, g, R, H, float(eps_mg), SHARED_H=shared_h, BLOCK_R=2, BLOCK_K=512, num_warps=2,
    )
    out_fp32 = torch.empty((B, H), device=h.device, dtype=torch.float32)
    _msg_gate_batched_s2_kernel[(triton.cdiv(H, 16), B)](
        h, m_qkv, g, w_fg_3, w_mg_3, out_fp32, H, SHARED_H=shared_h, R=R, BLOCK_H=16, num_warps=1,
    )
    return rmsnorm_to_bf16_triton(out_fp32, ln_w, eps_ln, shared_w=shared_ln_w)

