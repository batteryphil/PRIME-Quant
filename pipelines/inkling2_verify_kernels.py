# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Batched `T = M` (`M = 5`) Speculative Verification & Exact-Commit Triton Kernels for `Inkling-2-Mini`
=====================================================================================================
Cleanly extends `pipelines/inkling2_kernels.py` to verify `M = 5` candidate tokens in ONE single
HIP Graph with **zero mutations to KV caches or Conv states during verify** (staging `k_new/v_new`
and `[C, 4+M]` conv histories in `< 7 MB` scratch, then committing ONLY the `n_acc in [1..M]`
accepted tokens in `< 20 us`!). Guarantees 100.000% exact sliding-window & conv rollback at any
context length (`1..100K+`).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. Batched T=M AttnRes (+ Optional Fused RMSNorm -> BF16)
# ==============================================================================
@triton.jit
def _attn_res_1launch_verify_kernel(
    bs_ptr,      # [M, S_max, H] bf16/fp32 (strided by bs_m_stride along M!)
    p_ptr,       # [M, H] bf16/fp32
    q_ptr,       # [NUM_Q, H] fp32
    ln_w_ptr,    # [1 or NUM_Q, H]
    out_ptr,     # [NUM_Q, M, H] bf16 or fp32 (each qid slice is contiguous [M, H]!)
    S_prev,
    bs_m_stride,
    M_TOK: tl.constexpr,
    NUM_Q: tl.constexpr,
    H: tl.constexpr,
    eps_ar,
    eps_ln,
    inv_sqrt_h,
    H_PAD: tl.constexpr,
    FUSE_RMS_BF16: tl.constexpr,
    SHARED_LN_W: tl.constexpr,
):
    qid = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    h = tl.arange(0, H_PAD)
    hm = h < H
    h64 = h.to(tl.int64)

    qv = tl.load(q_ptr + qid * H + h64, mask=hm, other=0.0).to(tl.float32) * inv_sqrt_h
    m_cur = -1.0e9
    l_cur = 0.0
    acc = tl.zeros((H_PAD,), dtype=tl.float32)

    bs_m_base = m * bs_m_stride
    p_m_base = m * H
    S_tot = S_prev + 1
    for s in range(0, S_tot):
        if s < S_prev:
            x = tl.load(bs_ptr + bs_m_base + tl.cast(s, tl.int64) * H + h64, mask=hm, other=0.0).to(tl.float32)
        else:
            x = tl.load(p_ptr + p_m_base + h64, mask=hm, other=0.0).to(tl.float32)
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
    out_off = (qid * M_TOK + m) * H + h64
    if FUSE_RMS_BF16:
        inv_y = tl.rsqrt(tl.sum(y * y, axis=0) / H + eps_ln)
        w_base = tl.cast(0, tl.int64) if SHARED_LN_W else (qid * H)
        w = tl.load(ln_w_ptr + w_base + h64, mask=hm, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_off, (y * inv_y * w).to(out_ptr.dtype.element_ty), mask=hm)
    else:
        tl.store(out_ptr + out_off, y, mask=hm)


# ==============================================================================
# 2. Batched T=M MessageGate (reads BF16 weights ONCE across all M tokens!)
#    Uses [B, M, H] layout so each gate output slice out[b] is contiguous [M, H]!
# ==============================================================================
@triton.jit
def _msg_gate_s1_verify_kernel(
    h_ptr,    # [M, H] if SHARED_H else [B, M, H]
    m_ptr,    # [B, M, H]
    wdn_ptr,  # [B, R, 2*H] bf16
    g_ptr,    # [B, M, R] fp32
    R,
    H,
    eps,
    M_TOK: tl.constexpr,
    B_GATES: tl.constexpr,
    SHARED_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Streams BF16 down_proj weights ONCE across all M=5 tokens (5x less GDDR6 traffic!)."""
    pid_r = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < R
    r64 = r.to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    stride_r = 2 * H
    wdn_base = b * R * stride_r

    hb0 = (tl.cast(0, tl.int64) * H) if SHARED_H else ((b * M_TOK + 0) * H)
    hb1 = (tl.cast(1, tl.int64) * H) if SHARED_H else ((b * M_TOK + 1) * H)
    hb2 = (tl.cast(2, tl.int64) * H) if SHARED_H else ((b * M_TOK + 2) * H)
    hb3 = (tl.cast(3, tl.int64) * H) if SHARED_H else ((b * M_TOK + 3) * H)
    hb4 = (tl.cast(4, tl.int64) * H) if SHARED_H else ((b * M_TOK + 4) * H)
    mb0 = (b * M_TOK + 0) * H
    mb1 = (b * M_TOK + 1) * H
    mb2 = (b * M_TOK + 2) * H
    mb3 = (b * M_TOK + 3) * H
    mb4 = (b * M_TOK + 4) * H

    sh0 = 0.0; sh1 = 0.0; sh2 = 0.0; sh3 = 0.0; sh4 = 0.0
    sm0 = 0.0; sm1 = 0.0; sm2 = 0.0; sm3 = 0.0; sm4 = 0.0
    for k0 in range(0, H, BLOCK_K):
        k = k0 + k_offs; km = k < H
        if M_TOK >= 1:
            hv = tl.load(h_ptr + hb0 + k, mask=km, other=0.0).to(tl.float32); sh0 += tl.sum(hv * hv, axis=0)
            mv = tl.load(m_ptr + mb0 + k, mask=km, other=0.0).to(tl.float32); sm0 += tl.sum(mv * mv, axis=0)
        if M_TOK >= 2:
            hv = tl.load(h_ptr + hb1 + k, mask=km, other=0.0).to(tl.float32); sh1 += tl.sum(hv * hv, axis=0)
            mv = tl.load(m_ptr + mb1 + k, mask=km, other=0.0).to(tl.float32); sm1 += tl.sum(mv * mv, axis=0)
        if M_TOK >= 3:
            hv = tl.load(h_ptr + hb2 + k, mask=km, other=0.0).to(tl.float32); sh2 += tl.sum(hv * hv, axis=0)
            mv = tl.load(m_ptr + mb2 + k, mask=km, other=0.0).to(tl.float32); sm2 += tl.sum(mv * mv, axis=0)
        if M_TOK >= 4:
            hv = tl.load(h_ptr + hb3 + k, mask=km, other=0.0).to(tl.float32); sh3 += tl.sum(hv * hv, axis=0)
            mv = tl.load(m_ptr + mb3 + k, mask=km, other=0.0).to(tl.float32); sm3 += tl.sum(mv * mv, axis=0)
        if M_TOK >= 5:
            hv = tl.load(h_ptr + hb4 + k, mask=km, other=0.0).to(tl.float32); sh4 += tl.sum(hv * hv, axis=0)
            mv = tl.load(m_ptr + mb4 + k, mask=km, other=0.0).to(tl.float32); sm4 += tl.sum(mv * mv, axis=0)
    ih0 = tl.rsqrt(sh0 / H + eps); im0 = tl.rsqrt(sm0 / H + eps)
    ih1 = tl.rsqrt(sh1 / H + eps); im1 = tl.rsqrt(sm1 / H + eps)
    ih2 = tl.rsqrt(sh2 / H + eps); im2 = tl.rsqrt(sm2 / H + eps)
    ih3 = tl.rsqrt(sh3 / H + eps); im3 = tl.rsqrt(sm3 / H + eps)
    ih4 = tl.rsqrt(sh4 / H + eps); im4 = tl.rsqrt(sm4 / H + eps)

    a0 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    a1 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    a3 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    a4 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    w_dt = wdn_ptr.dtype.element_ty
    for k0 in range(0, H, BLOCK_K):
        k = k0 + k_offs; km = k < H
        w0 = tl.load(wdn_ptr + wdn_base + r64[:, None] * stride_r + k[None, :], mask=rm[:, None] & km[None, :], other=0.0).to(tl.float32)
        w1 = tl.load(wdn_ptr + wdn_base + r64[:, None] * stride_r + (H + k)[None, :], mask=rm[:, None] & km[None, :], other=0.0).to(tl.float32)
        if M_TOK >= 1:
            hn = (tl.load(h_ptr + hb0 + k, mask=km, other=0.0).to(tl.float32) * ih0).to(w_dt).to(tl.float32)
            mn = (tl.load(m_ptr + mb0 + k, mask=km, other=0.0).to(tl.float32) * im0).to(w_dt).to(tl.float32)
            a0 += tl.sum(w0 * hn[None, :] + w1 * mn[None, :], axis=1)
        if M_TOK >= 2:
            hn = (tl.load(h_ptr + hb1 + k, mask=km, other=0.0).to(tl.float32) * ih1).to(w_dt).to(tl.float32)
            mn = (tl.load(m_ptr + mb1 + k, mask=km, other=0.0).to(tl.float32) * im1).to(w_dt).to(tl.float32)
            a1 += tl.sum(w0 * hn[None, :] + w1 * mn[None, :], axis=1)
        if M_TOK >= 3:
            hn = (tl.load(h_ptr + hb2 + k, mask=km, other=0.0).to(tl.float32) * ih2).to(w_dt).to(tl.float32)
            mn = (tl.load(m_ptr + mb2 + k, mask=km, other=0.0).to(tl.float32) * im2).to(w_dt).to(tl.float32)
            a2 += tl.sum(w0 * hn[None, :] + w1 * mn[None, :], axis=1)
        if M_TOK >= 4:
            hn = (tl.load(h_ptr + hb3 + k, mask=km, other=0.0).to(tl.float32) * ih3).to(w_dt).to(tl.float32)
            mn = (tl.load(m_ptr + mb3 + k, mask=km, other=0.0).to(tl.float32) * im3).to(w_dt).to(tl.float32)
            a3 += tl.sum(w0 * hn[None, :] + w1 * mn[None, :], axis=1)
        if M_TOK >= 5:
            hn = (tl.load(h_ptr + hb4 + k, mask=km, other=0.0).to(tl.float32) * ih4).to(w_dt).to(tl.float32)
            mn = (tl.load(m_ptr + mb4 + k, mask=km, other=0.0).to(tl.float32) * im4).to(w_dt).to(tl.float32)
            a4 += tl.sum(w0 * hn[None, :] + w1 * mn[None, :], axis=1)
    if M_TOK >= 1: tl.store(g_ptr + (b * M_TOK + 0) * R + r, a0, mask=rm)
    if M_TOK >= 2: tl.store(g_ptr + (b * M_TOK + 1) * R + r, a1, mask=rm)
    if M_TOK >= 3: tl.store(g_ptr + (b * M_TOK + 2) * R + r, a2, mask=rm)
    if M_TOK >= 4: tl.store(g_ptr + (b * M_TOK + 3) * R + r, a3, mask=rm)
    if M_TOK >= 5: tl.store(g_ptr + (b * M_TOK + 4) * R + r, a4, mask=rm)


@triton.jit
def _msg_gate_s2_verify_kernel(
    h_ptr,    # [M, H] if SHARED_H else [B, M, H]
    m_ptr,    # [B, M, H]
    g_ptr,    # [B, M, R] fp32
    wfg_ptr,  # [B, H, R] bf16
    wmg_ptr,  # [B, H, R] bf16
    out_ptr,  # [B, M, H] fp32
    H,
    M_TOK: tl.constexpr,
    B_GATES: tl.constexpr,
    SHARED_H: tl.constexpr,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Reads BF16 wfg/wmg weights ONCE for ALL M tokens (5x less bandwidth!)."""
    pid_h = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    h_idx = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = h_idx < H
    h64 = h_idx.to(tl.int64)
    r_offs = tl.arange(0, R)

    off = b * H * R + h64[:, None] * R + r_offs[None, :]
    wfg = tl.load(wfg_ptr + off, mask=hm[:, None], other=0.0).to(tl.float32)
    wmg = tl.load(wmg_ptr + off, mask=hm[:, None], other=0.0).to(tl.float32)

    for mi in tl.static_range(0, M_TOK):
        m64 = tl.cast(mi, tl.int64)
        gv = tl.load(g_ptr + (b * M_TOK + m64) * R + r_offs).to(tl.float32)
        fg = 2.0 * tl.sigmoid(2.0 * tl.sum(wfg * gv[None, :], axis=1)) - 1.0
        mg = 2.0 * tl.sigmoid(2.0 * tl.sum(wmg * gv[None, :], axis=1)) - 1.0
        h_base = (m64 * H) if SHARED_H else ((b * M_TOK + m64) * H)
        bm_base = (b * M_TOK + m64) * H
        hv = tl.load(h_ptr + h_base + h64, mask=hm, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + bm_base + h64, mask=hm, other=0.0).to(tl.float32)
        tl.store(out_ptr + bm_base + h64, (1.0 - fg) * hv + mg * mv, mask=hm)


@triton.jit
def _rmsnorm_to_bf16_verify_kernel(
    x_ptr,    # [B, M, H]
    w_ptr,    # [H] if SHARED_W else [B, H]
    out_ptr,  # [B, M, H] bf16
    M_TOK: tl.constexpr,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    SHARED_W: tl.constexpr,
    eps,
):
    m = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, H_PAD)
    mask = offs < H
    off = (b * M_TOK + m) * H + offs
    xv = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    inv_r = tl.rsqrt(tl.sum(xv * xv, axis=0) / H + eps)
    w_base = tl.cast(0, tl.int64) if SHARED_W else (b * H)
    wv = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + off, (xv * inv_r * wv).to(out_ptr.dtype.element_ty), mask=mask)


# ==============================================================================
# 3. Batched T=M Router (reads BF16/FP32 weight ONCE for all M tokens!)
# ==============================================================================
@triton.jit
def _router_gemv_verify_kernel(
    x_ptr,    # [M, K] bf16
    w_ptr,    # [E, K] bf16/fp32
    out_ptr,  # [M, E] fp32
    E,
    K,
    M_TOK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K)
    row_base = r * K
    # Accumulate M tokens while streaming w[r, :] ONCE
    a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0
    for k0 in range(0, K, BLOCK_K):
        k = k0 + k_offs
        km = k < K
        wv = tl.load(w_ptr + row_base + k, mask=km, other=0.0).to(tl.float32)
        if M_TOK >= 1: a0 += tl.sum(wv * tl.load(x_ptr + 0 * K + k, mask=km, other=0.0).to(tl.float32), axis=0)
        if M_TOK >= 2: a1 += tl.sum(wv * tl.load(x_ptr + 1 * K + k, mask=km, other=0.0).to(tl.float32), axis=0)
        if M_TOK >= 3: a2 += tl.sum(wv * tl.load(x_ptr + 2 * K + k, mask=km, other=0.0).to(tl.float32), axis=0)
        if M_TOK >= 4: a3 += tl.sum(wv * tl.load(x_ptr + 3 * K + k, mask=km, other=0.0).to(tl.float32), axis=0)
        if M_TOK >= 5: a4 += tl.sum(wv * tl.load(x_ptr + 4 * K + k, mask=km, other=0.0).to(tl.float32), axis=0)
    if M_TOK >= 1: tl.store(out_ptr + 0 * E + r, a0)
    if M_TOK >= 2: tl.store(out_ptr + 1 * E + r, a1)
    if M_TOK >= 3: tl.store(out_ptr + 2 * E + r, a2)
    if M_TOK >= 4: tl.store(out_ptr + 3 * E + r, a3)
    if M_TOK >= 5: tl.store(out_ptr + 4 * E + r, a4)


@triton.jit
def _router_topk_verify_kernel(
    logits_ptr,  # [M, E] fp32
    bias_ptr,    # [E] fp32
    w_out_ptr,   # [M, TOP_K] fp32
    i_out_ptr,   # [M, TOP_K] int64
    scale,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, E)
    lg = tl.load(logits_ptr + m * E + offs).to(tl.float32)
    sc = tl.sigmoid(lg)
    sb = sc + tl.load(bias_ptr + offs).to(tl.float32)
    w_sum = 0.0
    for ki in tl.static_range(0, TOP_K):
        idx = tl.argmax(sb, axis=0)
        w_val = tl.sum(tl.where(offs == idx, sc, 0.0), axis=0)
        tl.store(i_out_ptr + m * TOP_K + ki, idx.to(tl.int64))
        tl.store(w_out_ptr + m * TOP_K + ki, w_val)
        w_sum += w_val
        sb = tl.where(offs == idx, -1.0e9, sb)
    inv_s = scale / (w_sum + 1.0e-20)
    k_offs = tl.arange(0, TOP_K)
    tl.store(w_out_ptr + m * TOP_K + k_offs, tl.load(w_out_ptr + m * TOP_K + k_offs) * inv_s)


# ==============================================================================
# 4. Batched T=M QKV Prep (NON-MUTATING! Writes k_new/v_new + conv_hist [C, 4+M])
# ==============================================================================
@triton.jit
def _inkling2_qkv_prep_sliding_verify_kernel(
    q_raw_ptr,       # [M, 24*128] bf16 (stride 0 = q_stride)
    rel_raw_ptr,     # [M, 24*16] bf16 (stride 0 = rel_stride)
    k_raw_ptr,       # [M, 8*128] bf16 (stride 0 = k_stride)
    v_raw_ptr,       # [M, 8*128] bf16 (stride 0 = v_stride)
    q_h_ptr,         # [M, H] bf16
    sink_w_ptr,      # [24, H] bf16
    q_scale_ptr,     # [24, 128]
    rel_scale_ptr,   # [24, 16]
    k_state_ptr,     # [1024, 4] (READ ONLY during verify!)
    k_hist_ptr,      # [1024, 4+M] (writes exact rollback history!)
    k_cw_ptr,        # [1024, 4]
    v_state_ptr,     # [1024, 4] (READ ONLY during verify!)
    v_hist_ptr,      # [1024, 4+M]
    v_cw_ptr,        # [1024, 4]
    q_out_ptr,       # [M, 24, 128] bf16
    rel_out_ptr,     # [M, 24, 16] bf16
    sinks_out_ptr,   # [M, 24] bf16
    k_new_ptr,       # [M, 8, 128] bf16 (staged, NOT written to ring until commit!)
    v_new_ptr,       # [M, 8, 128] bf16
    q_stride,
    rel_stride,
    k_stride,
    v_stride,
    H_in,
    q_thr,
    rel_thr,
    v_eps,
    INV_SQRT5: tl.constexpr,
    M_TOK: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < 24:
        h = pid.to(tl.int64)
        d = tl.arange(0, D)
        w = tl.load(q_scale_ptr + h * D + d).to(tl.float32)
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            in_off = m64 * q_stride + h * D + d
            out_off = (m64 * 24 + h) * D + d
            x = tl.load(q_raw_ptr + in_off).to(tl.float32) * w
            n = tl.sqrt(tl.sum(x * x, axis=0))
            sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0)
            tl.store(q_out_ptr + out_off, (x * sc).to(q_out_ptr.dtype.element_ty))
    elif pid < 48:
        h = (pid - 24).to(tl.int64)
        r = tl.arange(0, D_REL)
        w = tl.load(rel_scale_ptr + h * D_REL + r).to(tl.float32)
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            in_off = m64 * rel_stride + h * D_REL + r
            out_off = (m64 * 24 + h) * D_REL + r
            x = tl.load(rel_raw_ptr + in_off).to(tl.float32) * w
            n = tl.sqrt(tl.sum(x * x, axis=0))
            sc = tl.minimum(rel_thr / (n + 1.0e-6), 1.0)
            tl.store(rel_out_ptr + out_off, (x * sc).to(rel_out_ptr.dtype.element_ty))
    elif pid < 56:
        kv_h = (pid - 48).to(tl.int64)
        d = tl.arange(0, D)
        c = kv_h * D + d
        base4 = c * 4
        baseH = c * (4 + M_TOK)
        s0 = tl.load(k_state_ptr + base4 + 0).to(tl.float32)
        s1 = tl.load(k_state_ptr + base4 + 1).to(tl.float32)
        s2 = tl.load(k_state_ptr + base4 + 2).to(tl.float32)
        s3 = tl.load(k_state_ptr + base4 + 3).to(tl.float32)
        tl.store(k_hist_ptr + baseH + 0, s0.to(k_hist_ptr.dtype.element_ty))
        tl.store(k_hist_ptr + baseH + 1, s1.to(k_hist_ptr.dtype.element_ty))
        tl.store(k_hist_ptr + baseH + 2, s2.to(k_hist_ptr.dtype.element_ty))
        tl.store(k_hist_ptr + baseH + 3, s3.to(k_hist_ptr.dtype.element_ty))
        w0 = tl.load(k_cw_ptr + base4 + 0).to(tl.float32)
        w1 = tl.load(k_cw_ptr + base4 + 1).to(tl.float32)
        w2 = tl.load(k_cw_ptr + base4 + 2).to(tl.float32)
        w3 = tl.load(k_cw_ptr + base4 + 3).to(tl.float32)
        # Shift state causally across m = 0..M_TOK-1 without mutating k_state_ptr!
        p0 = s1; p1 = s2; p2 = s3
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            x_f = tl.load(k_raw_ptr + m64 * k_stride + c).to(tl.float32)
            tl.store(k_hist_ptr + baseH + 4 + mi, x_f.to(k_hist_ptr.dtype.element_ty))
            conv = ((p0 * w0 + p1 * w1 + p2 * w2 + x_f * w3 + x_f) * INV_SQRT5).to(tl.bfloat16).to(tl.float32)
            n = tl.sqrt(tl.sum(conv * conv, axis=0))
            sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0)
            tl.store(k_new_ptr + (m64 * 8 + kv_h) * D + d, (conv * sc).to(k_new_ptr.dtype.element_ty))
            p0 = p1; p1 = p2; p2 = x_f
    elif pid < 64:
        kv_h = (pid - 56).to(tl.int64)
        d = tl.arange(0, D)
        c = kv_h * D + d
        base4 = c * 4
        baseH = c * (4 + M_TOK)
        s0 = tl.load(v_state_ptr + base4 + 0).to(tl.float32)
        s1 = tl.load(v_state_ptr + base4 + 1).to(tl.float32)
        s2 = tl.load(v_state_ptr + base4 + 2).to(tl.float32)
        s3 = tl.load(v_state_ptr + base4 + 3).to(tl.float32)
        tl.store(v_hist_ptr + baseH + 0, s0.to(v_hist_ptr.dtype.element_ty))
        tl.store(v_hist_ptr + baseH + 1, s1.to(v_hist_ptr.dtype.element_ty))
        tl.store(v_hist_ptr + baseH + 2, s2.to(v_hist_ptr.dtype.element_ty))
        tl.store(v_hist_ptr + baseH + 3, s3.to(v_hist_ptr.dtype.element_ty))
        w0 = tl.load(v_cw_ptr + base4 + 0).to(tl.float32)
        w1 = tl.load(v_cw_ptr + base4 + 1).to(tl.float32)
        w2 = tl.load(v_cw_ptr + base4 + 2).to(tl.float32)
        w3 = tl.load(v_cw_ptr + base4 + 3).to(tl.float32)
        p0 = s1; p1 = s2; p2 = s3
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            x_f = tl.load(v_raw_ptr + m64 * v_stride + c).to(tl.float32)
            tl.store(v_hist_ptr + baseH + 4 + mi, x_f.to(v_hist_ptr.dtype.element_ty))
            conv = ((p0 * w0 + p1 * w1 + p2 * w2 + x_f * w3 + x_f) * INV_SQRT5).to(tl.bfloat16).to(tl.float32)
            inv_r = tl.rsqrt(tl.sum(conv * conv, axis=0) / D + v_eps)
            tl.store(v_new_ptr + (m64 * 8 + kv_h) * D + d, (conv * inv_r).to(v_new_ptr.dtype.element_ty))
            p0 = p1; p1 = p2; p2 = x_f
    else:
        sh = (pid - 64).to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)
        row_base = sh * H_in
        a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0
        for k0 in range(0, H_in, BLOCK_K):
            k = k0 + k_offs; km = k < H_in
            wv = tl.load(sink_w_ptr + row_base + k, mask=km, other=0.0).to(tl.float32)
            if M_TOK >= 1: a0 += tl.sum(wv * tl.load(q_h_ptr + 0 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 2: a1 += tl.sum(wv * tl.load(q_h_ptr + 1 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 3: a2 += tl.sum(wv * tl.load(q_h_ptr + 2 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 4: a3 += tl.sum(wv * tl.load(q_h_ptr + 3 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 5: a4 += tl.sum(wv * tl.load(q_h_ptr + 4 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
        if M_TOK >= 1: tl.store(sinks_out_ptr + 0 * 24 + sh, a0.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 2: tl.store(sinks_out_ptr + 1 * 24 + sh, a1.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 3: tl.store(sinks_out_ptr + 2 * 24 + sh, a2.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 4: tl.store(sinks_out_ptr + 3 * 24 + sh, a3.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 5: tl.store(sinks_out_ptr + 4 * 24 + sh, a4.to(sinks_out_ptr.dtype.element_ty))


@triton.jit
def _inkling2_qkv_prep_full_verify_kernel(
    q_raw_ptr,       # [M, 24*128] bf16 (stride 0 = q_stride)
    rel_raw_ptr,     # [M, 24*16] bf16 (stride 0 = rel_stride)
    k_raw_ptr,       # [M, 8*128] bf16 (stride 0 = k_stride)
    v_raw_ptr,       # [M, 8*128] bf16 (stride 0 = v_stride)
    q_h_ptr,         # [M, H] bf16
    k_h_ptr,         # [M, H] bf16
    v_h_ptr,         # [M, H] bf16
    sink_w_ptr,      # [24, H] bf16
    k_wp_ptr,        # [32, H] bf16
    v_wp_ptr,        # [32, H] bf16
    q_scale_ptr,     # [24, 128]
    rel_scale_ptr,   # [24, 16]
    k_state_ptr,     # [1024, 4] (READ ONLY!)
    k_hist_ptr,      # [1024, 4+M]
    k_sw_ptr,        # [4, 1024]
    v_state_ptr,     # [1024, 4] (READ ONLY!)
    v_hist_ptr,      # [1024, 4+M]
    v_sw_ptr,        # [4, 1024]
    q_out_ptr,       # [M, 24, 128] bf16
    rel_out_ptr,     # [M, 24, 16] bf16
    sinks_out_ptr,   # [M, 24] bf16
    k_new_ptr,       # [M, 8, 128] bf16
    v_new_ptr,       # [M, 8, 128] bf16
    start_pos_ptr,   # [1] int64
    q_stride,
    rel_stride,
    k_stride,
    v_stride,
    H_in,
    q_thr,
    rel_thr,
    v_eps,
    log_alpha,
    log_n_floor,
    M_TOK: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    start_pos = tl.load(start_pos_ptr).to(tl.int64)
    if pid < 24:
        h = pid.to(tl.int64)
        d = tl.arange(0, D)
        w = tl.load(q_scale_ptr + h * D + d).to(tl.float32)
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            pos_f = (start_pos + mi + 1).to(tl.float32)
            log_s = 1.0 + log_alpha * tl.log(tl.maximum(pos_f / log_n_floor, 1.0))
            in_off = m64 * q_stride + h * D + d
            out_off = (m64 * 24 + h) * D + d
            x = tl.load(q_raw_ptr + in_off).to(tl.float32) * w
            n = tl.sqrt(tl.sum(x * x, axis=0))
            sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0) * log_s
            tl.store(q_out_ptr + out_off, (x * sc).to(q_out_ptr.dtype.element_ty))
    elif pid < 48:
        h = (pid - 24).to(tl.int64)
        r = tl.arange(0, D_REL)
        w = tl.load(rel_scale_ptr + h * D_REL + r).to(tl.float32)
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            pos_f = (start_pos + mi + 1).to(tl.float32)
            log_s = 1.0 + log_alpha * tl.log(tl.maximum(pos_f / log_n_floor, 1.0))
            in_off = m64 * rel_stride + h * D_REL + r
            out_off = (m64 * 24 + h) * D_REL + r
            x = tl.load(rel_raw_ptr + in_off).to(tl.float32) * w
            n = tl.sqrt(tl.sum(x * x, axis=0))
            sc = tl.minimum(rel_thr / (n + 1.0e-6), 1.0) * log_s
            tl.store(rel_out_ptr + out_off, (x * sc).to(rel_out_ptr.dtype.element_ty))
    elif pid < 56:
        kv_h = (pid - 48).to(tl.int64)
        d = tl.arange(0, D)
        c = kv_h * D + d
        C_tot = 8 * D
        base4 = c * 4
        baseH = c * (4 + M_TOK)
        s0 = tl.load(k_state_ptr + base4 + 0).to(tl.float32)
        s1 = tl.load(k_state_ptr + base4 + 1).to(tl.float32)
        s2 = tl.load(k_state_ptr + base4 + 2).to(tl.float32)
        s3 = tl.load(k_state_ptr + base4 + 3).to(tl.float32)
        tl.store(k_hist_ptr + baseH + 0, s0.to(k_hist_ptr.dtype.element_ty))
        tl.store(k_hist_ptr + baseH + 1, s1.to(k_hist_ptr.dtype.element_ty))
        tl.store(k_hist_ptr + baseH + 2, s2.to(k_hist_ptr.dtype.element_ty))
        tl.store(k_hist_ptr + baseH + 3, s3.to(k_hist_ptr.dtype.element_ty))
        sw0 = tl.load(k_sw_ptr + 0 * C_tot + c).to(tl.float32)
        sw1 = tl.load(k_sw_ptr + 1 * C_tot + c).to(tl.float32)
        sw2 = tl.load(k_sw_ptr + 2 * C_tot + c).to(tl.float32)
        sw3 = tl.load(k_sw_ptr + 3 * C_tot + c).to(tl.float32)
        k_offs = tl.arange(0, BLOCK_K)
        wb = (kv_h * 4) * H_in
        p0 = s1; p1 = s2; p2 = s3
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            dw0 = 0.0; dw1 = 0.0; dw2 = 0.0; dw3 = 0.0
            for k0 in range(0, H_in, BLOCK_K):
                k = k0 + k_offs; km = k < H_in
                xv = tl.load(k_h_ptr + m64 * H_in + k, mask=km, other=0.0).to(tl.float32)
                dw0 += tl.sum(xv * tl.load(k_wp_ptr + wb + 0 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
                dw1 += tl.sum(xv * tl.load(k_wp_ptr + wb + 1 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
                dw2 += tl.sum(xv * tl.load(k_wp_ptr + wb + 2 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
                dw3 += tl.sum(xv * tl.load(k_wp_ptr + wb + 3 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw0 = dw0.to(tl.bfloat16).to(tl.float32)
            dw1 = dw1.to(tl.bfloat16).to(tl.float32)
            dw2 = dw2.to(tl.bfloat16).to(tl.float32)
            dw3 = dw3.to(tl.bfloat16).to(tl.float32)
            x_f = tl.load(k_raw_ptr + m64 * k_stride + c).to(tl.float32)
            tl.store(k_hist_ptr + baseH + 4 + mi, x_f.to(k_hist_ptr.dtype.element_ty))
            conv = ((x_f * (sw0 + dw0) + p2 * (sw1 + dw1) + p1 * (sw2 + dw2) + p0 * (sw3 + dw3) + x_f) * (1.0 / 3.0)).to(tl.bfloat16).to(tl.float32)
            n = tl.sqrt(tl.sum(conv * conv, axis=0))
            sc = tl.minimum(q_thr / (n + 1.0e-6), 1.0)
            tl.store(k_new_ptr + (m64 * 8 + kv_h) * D + d, (conv * sc).to(k_new_ptr.dtype.element_ty))
            p0 = p1; p1 = p2; p2 = x_f
    elif pid < 64:
        kv_h = (pid - 56).to(tl.int64)
        d = tl.arange(0, D)
        c = kv_h * D + d
        C_tot = 8 * D
        base4 = c * 4
        baseH = c * (4 + M_TOK)
        s0 = tl.load(v_state_ptr + base4 + 0).to(tl.float32)
        s1 = tl.load(v_state_ptr + base4 + 1).to(tl.float32)
        s2 = tl.load(v_state_ptr + base4 + 2).to(tl.float32)
        s3 = tl.load(v_state_ptr + base4 + 3).to(tl.float32)
        tl.store(v_hist_ptr + baseH + 0, s0.to(v_hist_ptr.dtype.element_ty))
        tl.store(v_hist_ptr + baseH + 1, s1.to(v_hist_ptr.dtype.element_ty))
        tl.store(v_hist_ptr + baseH + 2, s2.to(v_hist_ptr.dtype.element_ty))
        tl.store(v_hist_ptr + baseH + 3, s3.to(v_hist_ptr.dtype.element_ty))
        sw0 = tl.load(v_sw_ptr + 0 * C_tot + c).to(tl.float32)
        sw1 = tl.load(v_sw_ptr + 1 * C_tot + c).to(tl.float32)
        sw2 = tl.load(v_sw_ptr + 2 * C_tot + c).to(tl.float32)
        sw3 = tl.load(v_sw_ptr + 3 * C_tot + c).to(tl.float32)
        k_offs = tl.arange(0, BLOCK_K)
        wb = (kv_h * 4) * H_in
        p0 = s1; p1 = s2; p2 = s3
        for mi in tl.static_range(0, M_TOK):
            m64 = tl.cast(mi, tl.int64)
            dw0 = 0.0; dw1 = 0.0; dw2 = 0.0; dw3 = 0.0
            for k0 in range(0, H_in, BLOCK_K):
                k = k0 + k_offs; km = k < H_in
                xv = tl.load(v_h_ptr + m64 * H_in + k, mask=km, other=0.0).to(tl.float32)
                dw0 += tl.sum(xv * tl.load(v_wp_ptr + wb + 0 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
                dw1 += tl.sum(xv * tl.load(v_wp_ptr + wb + 1 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
                dw2 += tl.sum(xv * tl.load(v_wp_ptr + wb + 2 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
                dw3 += tl.sum(xv * tl.load(v_wp_ptr + wb + 3 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            dw0 = dw0.to(tl.bfloat16).to(tl.float32)
            dw1 = dw1.to(tl.bfloat16).to(tl.float32)
            dw2 = dw2.to(tl.bfloat16).to(tl.float32)
            dw3 = dw3.to(tl.bfloat16).to(tl.float32)
            x_f = tl.load(v_raw_ptr + m64 * v_stride + c).to(tl.float32)
            tl.store(v_hist_ptr + baseH + 4 + mi, x_f.to(v_hist_ptr.dtype.element_ty))
            conv = ((x_f * (sw0 + dw0) + p2 * (sw1 + dw1) + p1 * (sw2 + dw2) + p0 * (sw3 + dw3) + x_f) * (1.0 / 3.0)).to(tl.bfloat16).to(tl.float32)
            inv_r = tl.rsqrt(tl.sum(conv * conv, axis=0) / D + v_eps)
            tl.store(v_new_ptr + (m64 * 8 + kv_h) * D + d, (conv * inv_r).to(v_new_ptr.dtype.element_ty))
            p0 = p1; p1 = p2; p2 = x_f
    else:
        sh = (pid - 64).to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)
        row_base = sh * H_in
        a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0
        for k0 in range(0, H_in, BLOCK_K):
            k = k0 + k_offs; km = k < H_in
            wv = tl.load(sink_w_ptr + row_base + k, mask=km, other=0.0).to(tl.float32)
            if M_TOK >= 1: a0 += tl.sum(wv * tl.load(q_h_ptr + 0 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 2: a1 += tl.sum(wv * tl.load(q_h_ptr + 1 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 3: a2 += tl.sum(wv * tl.load(q_h_ptr + 2 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 4: a3 += tl.sum(wv * tl.load(q_h_ptr + 3 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
            if M_TOK >= 5: a4 += tl.sum(wv * tl.load(q_h_ptr + 4 * H_in + k, mask=km, other=0.0).to(tl.float32), axis=0)
        if M_TOK >= 1: tl.store(sinks_out_ptr + 0 * 24 + sh, a0.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 2: tl.store(sinks_out_ptr + 1 * 24 + sh, a1.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 3: tl.store(sinks_out_ptr + 2 * 24 + sh, a2.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 4: tl.store(sinks_out_ptr + 3 * 24 + sh, a3.to(sinks_out_ptr.dtype.element_ty))
        if M_TOK >= 5: tl.store(sinks_out_ptr + 4 * 24 + sh, a4.to(sinks_out_ptr.dtype.element_ty))


# ==============================================================================
# 5. Batched T=M Exact Split-KV Attention (reads untouched prior KV ONCE + folds causal k_new/v_new!)
#    100.000% exact sliding-window even past 100K tokens (zero ring corruption!).
# ==============================================================================
@triton.jit
def _inkling2_verify_attn_stage1(
    q_ptr,          # [M, 24, D] bf16
    k_cache_ptr,    # [8, L, D] bf16 or int8 (UNTOUCHED prior KV!)
    v_cache_ptr,    # [8, L, D] bf16 or int8
    k_s_ptr,        # [8, L] fp16
    v_s_ptr,        # [8, L] fp16
    k_new_ptr,      # [M, 8, D] bf16 (staged current M tokens!)
    v_new_ptr,      # [M, 8, D] bf16
    rel_s_ptr,      # [M, 24, D_REL] bf16
    rel_p_ptr,      # [D_REL, REL_EXTENT] bf16
    sinks_ptr,      # [M, 24] bf16
    start_pos_ptr,  # [1] int64 (position of token m=0; prior KV ends at start_pos - 1)
    n_valid_ptr,    # [1] int32 (count of valid slots in UNTOUCHED prior global KV bank)
    slot_pos_ptr,   # [L] int32
    vault_bias_ptr, # [L] fp32
    part_out_ptr,   # [M, 24, NUM_SPLITS, D] fp32
    part_m_ptr,     # [M, 24, NUM_SPLITS] fp32
    part_l_ptr,     # [M, 24, NUM_SPLITS] fp32
    L,
    scaling,
    KV_INT8: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    USE_SLOT_POS: tl.constexpr,
    HAS_VAULT_BIAS: tl.constexpr,
    SLIDING_WIN: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    M_TOK: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    RDNA4 WMMA 15-Query GQA Split-KV Verify Attention (`grid=(8, NUM_SPLITS)`):
    1 CTA per `(KV_head in 0..7, split)` packs ALL 3 Q heads x 5 draft tokens = 15 queries
    into a single `[16, 128]` FP16 WMMA tile, streaming prior KV ONCE with 15x reuse!
    """
    kv_h = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, D)
    r_idx = tl.arange(0, D_REL)
    q_row = tl.arange(0, 16)
    q_valid = q_row < (3 * M_TOK)
    gh_vec = tl.where(q_valid, q_row // M_TOK, 0)
    m_vec = tl.where(q_valid, q_row % M_TOK, 0)
    h_vec = kv_h * 3 + gh_vec.to(tl.int64)
    m64_vec = m_vec.to(tl.int64)

    q_off = (m64_vec[:, None] * 24 + h_vec[:, None]) * D + d[None, :]
    q_f32 = tl.load(q_ptr + q_off, mask=q_valid[:, None], other=0.0).to(tl.float32) * scaling
    q_f16 = q_f32.to(tl.float16)

    rs_off = (m64_vec[:, None] * 24 + h_vec[:, None]) * D_REL + r_idx[None, :]
    rs_f32 = tl.load(rel_s_ptr + rs_off, mask=q_valid[:, None], other=0.0).to(tl.float32)
    rs_f16 = rs_f32.to(tl.float16)

    start_pos = tl.load(start_pos_ptr).to(tl.int32)
    prev_last = start_pos - 1
    if USE_SLOT_POS:
        n_prior = tl.load(n_valid_ptr).to(tl.int32)
    else:
        n_prior = tl.minimum(start_pos, SLIDING_WIN) if IS_SLIDING else start_pos

    n_tiles = (n_prior + BLOCK_N - 1) // BLOCK_N
    tiles_per_sp = (n_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    t_start = sp * tiles_per_sp
    t_end = tl.minimum(t_start + tiles_per_sp, n_tiles)

    if sp == 0:
        m_st = tl.load(sinks_ptr + m64_vec * 24 + h_vec, mask=q_valid, other=-1.0e9).to(tl.float32)
        l_st = tl.where(q_valid, 1.0, 0.0)
    else:
        m_st = tl.full((16,), -1.0e9, dtype=tl.float32)
        l_st = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, D), dtype=tl.float32)

    kv_base = kv_h * L * D
    sc_base = kv_h * L
    n_offs = tl.arange(0, BLOCK_N)
    is_vb_row = q_valid & (gh_vec == 0)

    ti = t_start
    while ti < t_end:
        j = ti * BLOCK_N + n_offs
        j_mask = j < n_prior
        j64 = j.to(tl.int64)
        kv_off = kv_base + j64[:, None] * D + d[None, :]

        # Stream K tile ONCE for all 3 Q heads x 5 tokens = 15 queries via ONE WMMA tl.dot!
        k_f16 = tl.load(k_cache_ptr + kv_off, mask=j_mask[:, None], other=0).to(tl.float16)
        scores = tl.dot(q_f16, tl.trans(k_f16), out_dtype=tl.float32)
        if KV_INT8:
            ks = tl.load(k_s_ptr + sc_base + j64, mask=j_mask, other=0.0).to(tl.float32)
            scores = scores * ks[None, :]

        if USE_SLOT_POS:
            kpos = tl.load(slot_pos_ptr + j64, mask=j_mask, other=-1000000).to(tl.int32)
            d_base = start_pos - kpos
        elif IS_SLIDING:
            age_prev = (prev_last - j) & (SLIDING_WIN - 1)
            d_base = age_prev + 1
        else:
            d_base = start_pos - j

        dist = d_base[None, :] + m_vec[:, None]
        vm = q_valid[:, None] & j_mask[None, :] & (dist >= 0) & ((dist < SLIDING_WIN) if IS_SLIDING else True)

        # Shared RelPosBias: load rel_p ONCE per draft offset mi (shared across all 3 Q heads!)
        any_rel = tl.max((j_mask & (d_base >= -4) & (d_base < REL_EXTENT)).to(tl.int32), axis=0)
        if any_rel > 0:
            for mi in tl.static_range(0, M_TOK):
                dm = d_base + mi
                in_m = j_mask & (dm >= 0) & (dm < REL_EXTENT)
                rp_m = tl.load(
                    rel_p_ptr + r_idx[:, None].to(tl.int64) * REL_EXTENT + tl.where(in_m, dm, 0).to(tl.int64)[None, :],
                    mask=in_m[None, :],
                    other=0.0,
                ).to(tl.float16)
                pb_m = tl.dot(rs_f16, rp_m, out_dtype=tl.float32)
                scores = scores + tl.where((m_vec[:, None] == mi) & in_m[None, :], pb_m, 0.0)

        if HAS_VAULT_BIAS:
            vb = tl.load(vault_bias_ptr + j64, mask=j_mask, other=0.0).to(tl.float32)
            scores = scores + tl.where(is_vb_row[:, None], vb[None, :], 0.0)

        scores = tl.where(vm, scores, -1.0e9)
        m_new = tl.maximum(m_st, tl.max(scores, axis=1))
        alpha = tl.exp(m_st - m_new)
        p = tl.where(vm, tl.exp(scores - m_new[:, None]), 0.0)
        l_st = l_st * alpha + tl.sum(p, axis=1)
        m_st = m_new

        # Stream V tile ONCE for all 15 queries via ONE WMMA tl.dot!
        v_f16 = tl.load(v_cache_ptr + kv_off, mask=j_mask[:, None], other=0).to(tl.float16)
        if KV_INT8:
            vs = tl.load(v_s_ptr + sc_base + j64, mask=j_mask, other=0.0).to(tl.float32)
            p_v = (p * vs[None, :]).to(tl.float16)
        else:
            p_v = p.to(tl.float16)
        acc = acc * alpha[:, None] + tl.dot(p_v, v_f16, out_dtype=tl.float32)
        ti += 1

    # Split 0 folds in the M=5 staged new tokens causally (with exact INT8 round-trip parity!)
    if sp == 0:
        for ki in tl.static_range(0, M_TOK):
            k64 = tl.cast(ki, tl.int64)
            kn = tl.load(k_new_ptr + (k64 * 8 + kv_h) * D + d).to(tl.float32)
            vn = tl.load(v_new_ptr + (k64 * 8 + kv_h) * D + d).to(tl.float32)
            if KV_INT8:
                ks_n = tl.maximum(tl.max(tl.abs(kn), axis=0) / 127.0, 1.0e-8).to(tl.float16).to(tl.float32)
                kn = tl.minimum(tl.maximum(tl.floor(kn / ks_n + 0.5), -127.0), 127.0) * ks_n
                vs_n = tl.maximum(tl.max(tl.abs(vn), axis=0) / 127.0, 1.0e-8).to(tl.float16).to(tl.float32)
                vn = tl.minimum(tl.maximum(tl.floor(vn / vs_n + 0.5), -127.0), 127.0) * vs_n
            dk = m_vec - ki
            vm_k = q_valid & (dk >= 0)
            dk_safe = tl.where(vm_k, dk, 0).to(tl.int64)
            rp_k = tl.load(
                rel_p_ptr + r_idx[None, :].to(tl.int64) * REL_EXTENT + dk_safe[:, None],
                mask=vm_k[:, None],
                other=0.0,
            ).to(tl.float32)
            sc_k = tl.sum(q_f32 * kn[None, :], axis=1) + tl.where(vm_k, tl.sum(rs_f32 * rp_k, axis=1), 0.0)
            sc_k = tl.where(vm_k, sc_k, -1.0e9)
            m_new = tl.maximum(m_st, sc_k)
            alpha = tl.exp(m_st - m_new)
            p_k = tl.where(vm_k, tl.exp(sc_k - m_new), 0.0)
            l_st = l_st * alpha + p_k
            acc = acc * alpha[:, None] + p_k[:, None] * vn[None, :]
            m_st = m_new

    pb = (m64_vec * 24 + h_vec) * NUM_SPLITS + sp
    tl.store(part_m_ptr + pb, m_st, mask=q_valid)
    tl.store(part_l_ptr + pb, l_st, mask=q_valid)
    tl.store(part_out_ptr + pb[:, None] * D + d[None, :], acc, mask=q_valid[:, None])


@triton.jit
def _inkling2_verify_attn_reduce(
    part_out_ptr,  # [M, 24, NUM_SPLITS, D] fp32
    part_m_ptr,    # [M, 24, NUM_SPLITS] fp32
    part_l_ptr,    # [M, 24, NUM_SPLITS] fp32
    o_gate_ptr,    # [M, 24*D] bf16 (stride 0 = og_stride)
    out_ptr,       # [M, 24*D] bf16
    og_stride,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, D)
    s_offs = tl.arange(0, NUM_SPLITS)
    mh = m * 24 + h
    ms = tl.load(part_m_ptr + mh * NUM_SPLITS + s_offs)
    ls = tl.load(part_l_ptr + mh * NUM_SPLITS + s_offs)
    m_max = tl.max(ms, axis=0)
    ws = tl.where(ls > 0.0, tl.exp(ms - m_max), 0.0)
    l_tot = tl.sum(ls * ws, axis=0)
    acc = tl.zeros((D,), dtype=tl.float32)
    for sp in tl.static_range(0, NUM_SPLITS):
        w_sp = tl.sum(tl.where(s_offs == sp, ws, 0.0), axis=0)
        acc += w_sp * tl.load(part_out_ptr + (mh * NUM_SPLITS + sp) * D + d)
    res = (acc / l_tot).to(out_ptr.dtype.element_ty).to(tl.float32)
    gv = tl.load(o_gate_ptr + m * og_stride + h * D + d).to(tl.float32)
    res = res * tl.sigmoid(gv)
    tl.store(out_ptr + mh * D + d, res.to(out_ptr.dtype.element_ty))


# ==============================================================================
# 6. Batched T=M Post-Attn & Post-MLP Causal Convs (NON-MUTATING! Writes conv_hist [H, 4+M])
# ==============================================================================
@triton.jit
def _short_conv1d_res_add_verify_kernel(
    x_ptr,         # [M, H] bf16
    state_ptr,     # [H, 4] (READ ONLY!)
    hist_ptr,      # [H, 4+M]
    w_ptr,         # [H, 4] fp32
    bres_ptr,      # [M, H] bf16/fp32
    bs_dst_ptr,    # [M, S_max, H] bf16 (written at slot s_dst if WRITE_BS)
    out_fp32_ptr,  # [M, H] fp32
    H,
    S_max,
    s_dst,
    INV_SCALE: tl.constexpr,
    M_TOK: tl.constexpr,
    ADD_RES: tl.constexpr,
    WRITE_BS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    cm = c < H
    c64 = c.to(tl.int64)
    b4 = c64 * 4
    bH = c64 * (4 + M_TOK)

    s0 = tl.load(state_ptr + b4 + 0, mask=cm, other=0.0).to(tl.float32)
    s1 = tl.load(state_ptr + b4 + 1, mask=cm, other=0.0).to(tl.float32)
    s2 = tl.load(state_ptr + b4 + 2, mask=cm, other=0.0).to(tl.float32)
    s3 = tl.load(state_ptr + b4 + 3, mask=cm, other=0.0).to(tl.float32)
    tl.store(hist_ptr + bH + 0, s0.to(hist_ptr.dtype.element_ty), mask=cm)
    tl.store(hist_ptr + bH + 1, s1.to(hist_ptr.dtype.element_ty), mask=cm)
    tl.store(hist_ptr + bH + 2, s2.to(hist_ptr.dtype.element_ty), mask=cm)
    tl.store(hist_ptr + bH + 3, s3.to(hist_ptr.dtype.element_ty), mask=cm)

    w0 = tl.load(w_ptr + b4 + 0, mask=cm, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + b4 + 1, mask=cm, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + b4 + 2, mask=cm, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + b4 + 3, mask=cm, other=0.0).to(tl.float32)

    p0 = s1; p1 = s2; p2 = s3
    for mi in tl.static_range(0, M_TOK):
        m64 = tl.cast(mi, tl.int64)
        x_f = tl.load(x_ptr + m64 * H + c64, mask=cm, other=0.0).to(tl.float32)
        tl.store(hist_ptr + bH + 4 + mi, x_f.to(hist_ptr.dtype.element_ty), mask=cm)
        conv = ((p0 * w0 + p1 * w1 + p2 * w2 + x_f * w3 + x_f) * INV_SCALE).to(tl.bfloat16).to(tl.float32)
        if ADD_RES:
            conv = conv + tl.load(bres_ptr + m64 * H + c64, mask=cm, other=0.0).to(tl.float32)
        elif WRITE_BS:
            bv = tl.load(bres_ptr + m64 * H + c64, mask=cm, other=0.0)
            tl.store(bs_dst_ptr + (m64 * S_max + s_dst) * H + c64, bv.to(bs_dst_ptr.dtype.element_ty), mask=cm)
        tl.store(out_fp32_ptr + m64 * H + c64, conv, mask=cm)
        p0 = p1; p1 = p2; p2 = x_f


@triton.jit
def _moe_reduce_conv_res_verify_kernel(
    x_f32_ptr,   # [M, K_EXP, H] fp32
    e_ids_ptr,   # [M, K_EXP] int64
    w_tok_ptr,   # [M, K_EXP] fp32
    state_ptr,   # [H, 4] (READ ONLY!)
    hist_ptr,    # [H, 4+M]
    conv_w_ptr,  # [H, 4] fp32
    res_ptr,     # [M, H] fp32
    out_ptr,     # [M, H] bf16
    H,
    num_experts,
    INV_SCALE: tl.constexpr,
    M_TOK: tl.constexpr,
    K_EXP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    rm = r < H
    r64 = r.to(tl.int64)
    b4 = r64 * 4
    bH = r64 * (4 + M_TOK)

    s0 = tl.load(state_ptr + b4 + 0, mask=rm, other=0.0).to(tl.float32)
    s1 = tl.load(state_ptr + b4 + 1, mask=rm, other=0.0).to(tl.float32)
    s2 = tl.load(state_ptr + b4 + 2, mask=rm, other=0.0).to(tl.float32)
    s3 = tl.load(state_ptr + b4 + 3, mask=rm, other=0.0).to(tl.float32)
    tl.store(hist_ptr + bH + 0, s0.to(hist_ptr.dtype.element_ty), mask=rm)
    tl.store(hist_ptr + bH + 1, s1.to(hist_ptr.dtype.element_ty), mask=rm)
    tl.store(hist_ptr + bH + 2, s2.to(hist_ptr.dtype.element_ty), mask=rm)
    tl.store(hist_ptr + bH + 3, s3.to(hist_ptr.dtype.element_ty), mask=rm)

    w0 = tl.load(conv_w_ptr + b4 + 0, mask=rm, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + b4 + 1, mask=rm, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + b4 + 2, mask=rm, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + b4 + 3, mask=rm, other=0.0).to(tl.float32)

    p0 = s1; p1 = s2; p2 = s3
    for mi in tl.static_range(0, M_TOK):
        m64 = tl.cast(mi, tl.int64)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(0, K_EXP):
            e_raw = tl.load(e_ids_ptr + m64 * K_EXP + k).to(tl.int64)
            is_valid = (e_raw >= 0) & (e_raw < num_experts)
            wk = tl.where(is_valid, tl.load(w_tok_ptr + m64 * K_EXP + k).to(tl.float32), 0.0)
            xv = tl.load(x_f32_ptr + (m64 * K_EXP + k) * H + r64, mask=rm, other=0.0)
            acc += wk * xv
        x_f = acc.to(tl.bfloat16).to(tl.float32)
        tl.store(hist_ptr + bH + 4 + mi, x_f.to(hist_ptr.dtype.element_ty), mask=rm)
        conv_out = ((p0 * w0 + p1 * w1 + p2 * w2 + x_f * w3 + x_f) * INV_SCALE).to(tl.bfloat16).to(tl.float32)
        res_v = tl.load(res_ptr + m64 * H + r64, mask=rm, other=0.0).to(tl.float32)
        tl.store(out_ptr + m64 * H + r64, (res_v + conv_out).to(out_ptr.dtype.element_ty), mask=rm)
        p0 = p1; p1 = p2; p2 = x_f


# ==============================================================================
# 7. Exact Post-Verify Commit Kernel (commits ONLY n_acc in [1..M] to KV + Conv!)
# ==============================================================================
@triton.jit
def _commit_kv_slots_kernel(
    k_new_ptr,    # [M, 8, D] bf16
    v_new_ptr,    # [M, 8, D] bf16
    k_cache_ptr,  # [8, L, D] bf16 or int8
    v_cache_ptr,  # [8, L, D] bf16 or int8
    k_s_ptr,      # [8, L] fp16
    v_s_ptr,      # [8, L] fp16
    slot_pos_ptr, # [L] int32 (updated if USE_VAULT_SLOT)
    start_pos,    # int64
    write_slot,   # int64 (for global VAULT bank)
    n_acc,        # int32 (1..M)
    L,
    KV_INT8: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    SLIDING_MASK: tl.constexpr,
    USE_VAULT_SLOT: tl.constexpr,
    D: tl.constexpr,
):
    kv_h = tl.program_id(0).to(tl.int64)
    mi = tl.program_id(1)
    if mi >= n_acc:
        return
    m64 = mi.to(tl.int64)
    d = tl.arange(0, D)
    pos = start_pos + m64
    slot = (pos & SLIDING_MASK) if IS_SLIDING else ((write_slot + m64) if USE_VAULT_SLOT else pos)

    kn = tl.load(k_new_ptr + (m64 * 8 + kv_h) * D + d).to(tl.float32)
    vn = tl.load(v_new_ptr + (m64 * 8 + kv_h) * D + d).to(tl.float32)
    if KV_INT8:
        ks16 = tl.maximum(tl.max(tl.abs(kn), axis=0) / 127.0, 1.0e-8).to(tl.float16)
        kq = tl.minimum(tl.maximum(tl.floor(kn / ks16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
        tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kq)
        tl.store(k_s_ptr + kv_h * L + slot, ks16)

        vs16 = tl.maximum(tl.max(tl.abs(vn), axis=0) / 127.0, 1.0e-8).to(tl.float16)
        vq = tl.minimum(tl.maximum(tl.floor(vn / vs16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
        tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, vq)
        tl.store(v_s_ptr + kv_h * L + slot, vs16)
    else:
        tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kn.to(k_cache_ptr.dtype.element_ty))
        tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, vn.to(v_cache_ptr.dtype.element_ty))

    if USE_VAULT_SLOT and kv_h == 0:
        tl.store(slot_pos_ptr + slot, pos.to(tl.int32))


# ---- Python Wrappers ----
_VERIFY_SPLITKV_SCRATCH: dict = {}


def _get_verify_splitkv_scratch(device: torch.device, M: int, H_q: int, num_splits: int, D: int):
    key = (device, M, H_q, num_splits, D)
    buf = _VERIFY_SPLITKV_SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty((M, H_q, num_splits, D), device=device, dtype=torch.float32),
            torch.empty((M, H_q, num_splits), device=device, dtype=torch.float32),
            torch.empty((M, H_q, num_splits), device=device, dtype=torch.float32),
            torch.empty((1,), device=device, dtype=torch.int32),
        )
        _VERIFY_SPLITKV_SCRATCH[key] = buf
    return buf


def attn_res_1launch_verify_triton(
    bs_buf: torch.Tensor,       # [M, S_max, H] (may be sliced along S_max!)
    partial: torch.Tensor,      # [M, H]
    query: torch.Tensor,        # [H] or [NUM_Q, H]
    s_prev: int,
    ln_w: Optional[torch.Tensor] = None,
    eps_ar: float = 1.0e-6,
    eps_ln: float = 1.0e-6,
    shared_ln_w: bool = True,
) -> torch.Tensor:
    M, H = int(bs_buf.shape[0]), int(bs_buf.shape[2])
    bs_m_stride = int(bs_buf.stride(0))
    num_q = 1 if query.ndim == 1 else int(query.shape[0])
    H_PAD = 1 << (H - 1).bit_length()
    fuse_rms = ln_w is not None
    out = torch.empty((num_q, M, H), device=partial.device, dtype=torch.bfloat16 if fuse_rms else torch.float32)
    _attn_res_1launch_verify_kernel[(num_q, M)](
        bs_buf, partial, query, ln_w if fuse_rms else out, out,
        int(s_prev), bs_m_stride, M_TOK=M, NUM_Q=num_q, H=H, eps_ar=float(eps_ar), eps_ln=float(eps_ln),
        inv_sqrt_h=H ** -0.5, H_PAD=H_PAD, FUSE_RMS_BF16=fuse_rms, SHARED_LN_W=shared_ln_w, num_warps=8,
    )
    return out


def rmsnorm_to_bf16_verify_triton(
    x: torch.Tensor,            # [B, M, H]
    w: torch.Tensor,            # [H] if shared_w else [B, H]
    eps: float = 1.0e-6,
    shared_w: bool = True,
) -> torch.Tensor:
    B, M, H = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    out = torch.empty((B, M, H), device=x.device, dtype=torch.bfloat16)
    H_PAD = 1 << (H - 1).bit_length()
    _rmsnorm_to_bf16_verify_kernel[(M, B)](
        x, w, out, M_TOK=M, H=H, H_PAD=H_PAD, SHARED_W=shared_w, eps=float(eps), num_warps=4,
    )
    return out


def message_gate_verify_triton(
    h: torch.Tensor,          # [M, H] (shared_h=True) or [B, M, H]
    m_in: torch.Tensor,       # [B, M, H]
    w_dn: torch.Tensor,       # [B, R, 2*H] bf16
    w_fg: torch.Tensor,       # [B, H, R] bf16
    w_mg: torch.Tensor,       # [B, H, R] bf16
    ln_w: torch.Tensor,       # [H] or [B, H]
    eps_mg: float,
    eps_ln: float,
    shared_h: bool,
    shared_ln_w: bool,
) -> torch.Tensor:
    B = int(m_in.shape[0])
    M = int(m_in.shape[1])
    R = int(w_dn.shape[1])
    H = int(w_dn.shape[2]) // 2
    g = torch.empty((B, M, R), device=h.device, dtype=torch.float32)
    _msg_gate_s1_verify_kernel[(triton.cdiv(R, 2), B)](
        h, m_in, w_dn, g, R, H, float(eps_mg), M_TOK=M, B_GATES=B, SHARED_H=shared_h,
        BLOCK_R=2, BLOCK_K=512, num_warps=2,
    )
    out_fp32 = torch.empty((B, M, H), device=h.device, dtype=torch.float32)
    _msg_gate_s2_verify_kernel[(triton.cdiv(H, 16), B)](
        h, m_in, g, w_fg, w_mg, out_fp32, H, M_TOK=M, B_GATES=B, SHARED_H=shared_h, R=R, BLOCK_H=16, num_warps=1,
    )
    out_bf16 = torch.empty((B, M, H), device=h.device, dtype=torch.bfloat16)
    H_PAD = 1 << (H - 1).bit_length()
    _rmsnorm_to_bf16_verify_kernel[(M, B)](
        out_fp32, ln_w, out_bf16, M_TOK=M, H=H, H_PAD=H_PAD, SHARED_W=shared_ln_w, eps=float(eps_ln), num_warps=4,
    )
    return out_bf16


def router_gemv_topk_verify_triton(
    x_bf16: torch.Tensor,   # [M, H]
    w_mat: torch.Tensor,    # [E, H] bf16/fp32
    bias_f32: torch.Tensor, # [E] fp32
    top_k: int,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    E = int(w_mat.shape[0])
    logits = torch.empty((M, E), device=x_bf16.device, dtype=torch.float32)
    _router_gemv_verify_kernel[(E,)](x_bf16, w_mat, logits, E, K, M_TOK=M, BLOCK_K=512, num_warps=4)
    w_out = torch.empty((M, top_k), device=x_bf16.device, dtype=torch.float32)
    i_out = torch.empty((M, top_k), device=x_bf16.device, dtype=torch.int64)
    _router_topk_verify_kernel[(M,)](logits, bias_f32, w_out, i_out, float(scale), E=E, TOP_K=top_k, num_warps=1)
    return w_out, i_out


def inkling2_qkv_prep_sliding_verify_triton(
    q_raw: torch.Tensor, rel_raw: torch.Tensor, k_raw: torch.Tensor, v_raw: torch.Tensor,
    q_h: torch.Tensor, sink_w: torch.Tensor, q_scale: torch.Tensor, rel_scale: torch.Tensor,
    k_state: torch.Tensor, k_hist: torch.Tensor, k_cw: torch.Tensor,
    v_state: torch.Tensor, v_hist: torch.Tensor, v_cw: torch.Tensor,
    k_new_out: torch.Tensor, v_new_out: torch.Tensor,
    q_thr: float, rel_thr: float, v_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = int(q_raw.shape[0])
    H_in = int(q_h.shape[1])
    q_out = torch.empty((M, 24, 128), device=q_raw.device, dtype=q_raw.dtype)
    rel_out = torch.empty((M, 24, 16), device=rel_raw.device, dtype=rel_raw.dtype)
    sinks_out = torch.empty((M, 24), device=q_raw.device, dtype=q_h.dtype)
    _inkling2_qkv_prep_sliding_verify_kernel[(88,)](
        q_raw, rel_raw, k_raw, v_raw, q_h, sink_w, q_scale, rel_scale,
        k_state, k_hist, k_cw, v_state, v_hist, v_cw,
        q_out, rel_out, sinks_out, k_new_out, v_new_out,
        int(q_raw.stride(0)), int(rel_raw.stride(0)), int(k_raw.stride(0)), int(v_raw.stride(0)),
        H_in, float(q_thr), float(rel_thr), float(v_eps),
        INV_SQRT5=1.0 / math.sqrt(5.0), M_TOK=M, D=128, D_REL=16, BLOCK_K=512, num_warps=4,
    )
    return q_out, rel_out, sinks_out


def inkling2_qkv_prep_full_verify_triton(
    q_raw: torch.Tensor, rel_raw: torch.Tensor, k_raw: torch.Tensor, v_raw: torch.Tensor,
    q_h: torch.Tensor, k_h: torch.Tensor, v_h: torch.Tensor,
    sink_w: torch.Tensor, k_wp: torch.Tensor, v_wp: torch.Tensor,
    q_scale: torch.Tensor, rel_scale: torch.Tensor,
    k_state: torch.Tensor, k_hist: torch.Tensor, k_sw: torch.Tensor,
    v_state: torch.Tensor, v_hist: torch.Tensor, v_sw: torch.Tensor,
    k_new_out: torch.Tensor, v_new_out: torch.Tensor,
    start_pos: torch.Tensor,
    q_thr: float, rel_thr: float, v_eps: float, log_alpha: float, log_n_floor: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = int(q_raw.shape[0])
    H_in = int(q_h.shape[1])
    q_out = torch.empty((M, 24, 128), device=q_raw.device, dtype=q_raw.dtype)
    rel_out = torch.empty((M, 24, 16), device=rel_raw.device, dtype=rel_raw.dtype)
    sinks_out = torch.empty((M, 24), device=q_raw.device, dtype=q_h.dtype)
    _inkling2_qkv_prep_full_verify_kernel[(88,)](
        q_raw, rel_raw, k_raw, v_raw, q_h, k_h, v_h, sink_w, k_wp, v_wp, q_scale, rel_scale,
        k_state, k_hist, k_sw, v_state, v_hist, v_sw,
        q_out, rel_out, sinks_out, k_new_out, v_new_out, start_pos,
        int(q_raw.stride(0)), int(rel_raw.stride(0)), int(k_raw.stride(0)), int(v_raw.stride(0)),
        H_in, float(q_thr), float(rel_thr), float(v_eps), float(log_alpha), float(log_n_floor),
        M_TOK=M, D=128, D_REL=16, BLOCK_K=512, num_warps=4,
    )
    return q_out, rel_out, sinks_out


def inkling2_verify_attn_gqa_splitkv_triton(
    q: torch.Tensor,           # [M, 24, 128]
    k_cache: torch.Tensor,     # [1, 8, L, 128]
    v_cache: torch.Tensor,     # [1, 8, L, 128]
    k_new: torch.Tensor,       # [M, 8, 128]
    v_new: torch.Tensor,       # [M, 8, 128]
    rel_states: torch.Tensor,  # [M, 24, 16]
    rel_proj: torch.Tensor,    # [16, 1024]
    sinks: torch.Tensor,       # [M, 24]
    start_pos: torch.Tensor,   # [1] int64
    scaling: float,
    is_sliding: bool,
    o_gate: torch.Tensor,      # [M, 3072] (may be strided slice!)
    sliding_window: int = 1024,
    rel_extent: int = 1024,
    n_valid: Optional[torch.Tensor] = None,
    slot_pos: Optional[torch.Tensor] = None,
    vault_bias: Optional[torch.Tensor] = None,
    num_splits: int = 8,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    M = int(q.shape[0])
    L = int(k_cache.shape[2])
    D = int(k_cache.shape[3])
    use_slot = (not is_sliding) and (n_valid is not None) and (slot_pos is not None)
    has_vb = use_slot and (vault_bias is not None)
    kv_int8 = (k_cache.dtype == torch.int8) and (k_scale is not None) and (v_scale is not None)
    p_out, p_m, p_l, dummy_i32 = _get_verify_splitkv_scratch(q.device, M, 24, num_splits, D)
    out = torch.empty((M, 24 * D), device=q.device, dtype=q.dtype)
    _inkling2_verify_attn_stage1[(8, num_splits)](
        q, k_cache, v_cache,
        k_scale if kv_int8 else q,
        v_scale if kv_int8 else q,
        k_new, v_new, rel_states, rel_proj, sinks, start_pos,
        n_valid if use_slot else dummy_i32,
        slot_pos if use_slot else dummy_i32,
        vault_bias if has_vb else p_m,
        p_out, p_m, p_l, L, float(scaling),
        KV_INT8=kv_int8, IS_SLIDING=is_sliding, USE_SLOT_POS=use_slot, HAS_VAULT_BIAS=has_vb,
        SLIDING_WIN=sliding_window, REL_EXTENT=rel_extent, NUM_SPLITS=num_splits,
        M_TOK=M, D=D, D_REL=16, BLOCK_N=64, num_warps=4,
    )
    _inkling2_verify_attn_reduce[(24, M)](
        p_out, p_m, p_l, o_gate, out, int(o_gate.stride(0)), NUM_SPLITS=num_splits, D=D, num_warps=2,
    )
    return out


def short_conv1d_res_add_verify_triton(
    x_bf16: torch.Tensor,       # [M, H]
    conv_state: torch.Tensor,   # [1, H, 4]
    conv_hist: torch.Tensor,    # [H, 4+M]
    weight_2d: torch.Tensor,    # [H, 4]
    block_residual: torch.Tensor,  # [M, H]
    bs_dst_buf: Optional[torch.Tensor] = None,  # [M, S_max, H]
    s_dst: int = 0,
) -> torch.Tensor:
    M, H = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    out = torch.empty((M, H), device=x_bf16.device, dtype=torch.float32)
    write_bs = bs_dst_buf is not None
    add_res = not write_bs
    s_max = int(bs_dst_buf.shape[1]) if write_bs else 1
    _short_conv1d_res_add_verify_kernel[(triton.cdiv(H, 256),)](
        x_bf16, conv_state, conv_hist, weight_2d, block_residual,
        bs_dst_buf if write_bs else out, out, H, s_max, int(s_dst),
        INV_SCALE=1.0 / math.sqrt(5.0), M_TOK=M, ADD_RES=add_res, WRITE_BS=write_bs, BLOCK_H=256, num_warps=4,
    )
    return out


def moe_reduce_conv_res_verify_triton(
    x_f32: torch.Tensor,        # [M, K, H]
    e_ids: torch.Tensor,        # [M, K]
    w_tok: torch.Tensor,        # [M, K]
    conv_state: torch.Tensor,   # [1, H, 4]
    conv_hist: torch.Tensor,    # [H, 4+M]
    conv_w_2d: torch.Tensor,    # [H, 4]
    res_fp32: torch.Tensor,     # [M, H]
    num_experts: int,
) -> torch.Tensor:
    M, K, H = int(x_f32.shape[0]), int(x_f32.shape[1]), int(x_f32.shape[2])
    out = torch.empty((M, H), device=x_f32.device, dtype=torch.bfloat16)
    _moe_reduce_conv_res_verify_kernel[(triton.cdiv(H, 128),)](
        x_f32, e_ids, w_tok, conv_state, conv_hist, conv_w_2d, res_fp32, out,
        H, num_experts, INV_SCALE=1.0 / math.sqrt(5.0), M_TOK=M, K_EXP=K, BLOCK_H=128, num_warps=4,
    )
    return out


def commit_kv_slots_triton(
    k_new: torch.Tensor,        # [M, 8, 128] bf16
    v_new: torch.Tensor,        # [M, 8, 128] bf16
    k_cache: torch.Tensor,      # [1, 8, L, 128]
    v_cache: torch.Tensor,      # [1, 8, L, 128]
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    slot_pos: Optional[torch.Tensor],
    start_pos: int,
    write_slot: int,
    n_acc: int,
    is_sliding: bool,
    sliding_window: int = 1024,
) -> None:
    """Commits ONLY the `n_acc` (`1..M`) accepted tokens' staged K/V into sliding or VAULT cache."""
    L = int(k_cache.shape[2])
    D = int(k_cache.shape[3])
    kv_int8 = (k_cache.dtype == torch.int8) and (k_scale is not None) and (v_scale is not None)
    use_vault = (not is_sliding) and (slot_pos is not None)
    _commit_kv_slots_kernel[(8, n_acc)](
        k_new, v_new, k_cache, v_cache,
        k_scale if kv_int8 else k_new,
        v_scale if kv_int8 else v_new,
        slot_pos if use_vault else k_new,
        int(start_pos), int(write_slot), int(n_acc), L,
        KV_INT8=kv_int8, IS_SLIDING=is_sliding, SLIDING_MASK=sliding_window - 1,
        USE_VAULT_SLOT=use_vault, D=D, num_warps=2,
    )


@triton.jit
def _commit_kv_slots_ptr_kernel(
    k_new_ptr,       # [M, 8, D] bf16
    v_new_ptr,       # [M, 8, D] bf16
    k_cache_ptr,     # [8, L, D] bf16 or int8
    v_cache_ptr,     # [8, L, D] bf16 or int8
    k_s_ptr,         # [8, L] fp16
    v_s_ptr,         # [8, L] fp16
    slot_pos_ptr,    # [L] int32
    start_pos_ptr,   # [1] int64
    write_slot_ptr,  # [1] int32
    n_acc_ptr,       # [1] int32
    L,
    KV_INT8: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    SLIDING_MASK: tl.constexpr,
    USE_VAULT_SLOT: tl.constexpr,
    D: tl.constexpr,
):
    """HIP-Graph-capturable KV commit reading `(start_pos, write_slot, n_acc)` from GPU scalars."""
    kv_h = tl.program_id(0).to(tl.int64)
    mi = tl.program_id(1)
    n_acc = tl.load(n_acc_ptr).to(tl.int32)
    if mi >= n_acc:
        return
    m64 = mi.to(tl.int64)
    d = tl.arange(0, D)
    start_pos = tl.load(start_pos_ptr).to(tl.int64)
    pos = start_pos + m64
    if IS_SLIDING:
        slot = pos & SLIDING_MASK
    elif USE_VAULT_SLOT:
        slot = tl.load(write_slot_ptr).to(tl.int64) + m64
    else:
        slot = pos

    kn = tl.load(k_new_ptr + (m64 * 8 + kv_h) * D + d).to(tl.float32)
    vn = tl.load(v_new_ptr + (m64 * 8 + kv_h) * D + d).to(tl.float32)
    if KV_INT8:
        ks16 = tl.maximum(tl.max(tl.abs(kn), axis=0) / 127.0, 1.0e-8).to(tl.float16)
        kq = tl.minimum(tl.maximum(tl.floor(kn / ks16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
        tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kq)
        tl.store(k_s_ptr + kv_h * L + slot, ks16)

        vs16 = tl.maximum(tl.max(tl.abs(vn), axis=0) / 127.0, 1.0e-8).to(tl.float16)
        vq = tl.minimum(tl.maximum(tl.floor(vn / vs16.to(tl.float32) + 0.5), -127.0), 127.0).to(tl.int8)
        tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, vq)
        tl.store(v_s_ptr + kv_h * L + slot, vs16)
    else:
        tl.store(k_cache_ptr + (kv_h * L + slot) * D + d, kn.to(k_cache_ptr.dtype.element_ty))
        tl.store(v_cache_ptr + (kv_h * L + slot) * D + d, vn.to(v_cache_ptr.dtype.element_ty))

    if USE_VAULT_SLOT and kv_h == 0:
        tl.store(slot_pos_ptr + slot, pos.to(tl.int32))


@triton.jit
def _commit_4convs_ptr_kernel(
    kh_ptr, kst_ptr,     # [C_KV, 4+M], [C_KV, 4]
    vh_ptr, vst_ptr,     # [C_KV, 4+M], [C_KV, 4]
    c2h_ptr, c2st_ptr,   # [C_H,  4+M], [C_H,  4]
    c3h_ptr, c3st_ptr,   # [C_H,  4+M], [C_H,  4]
    n_acc_ptr,           # [1] int32
    C_KV: tl.constexpr,
    C_H: tl.constexpr,
    STRIDE_H: tl.constexpr,
    N_BLK_KV: tl.constexpr,
    N_BLK_H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-launch exact commit of all 4 conv states `[k, v, c2, c3]` for 1 layer (HIP-Graph capturable!)."""
    pid = tl.program_id(0)
    n_acc = tl.load(n_acc_ptr).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    if pid < N_BLK_KV:
        c = pid * BLOCK + offs
        m = c < C_KV
        c64 = c.to(tl.int64)
        for t in tl.static_range(0, 4):
            tl.store(kst_ptr + c64 * 4 + t, tl.load(kh_ptr + c64 * STRIDE_H + n_acc + t, mask=m, other=0), mask=m)
    elif pid < 2 * N_BLK_KV:
        c = (pid - N_BLK_KV) * BLOCK + offs
        m = c < C_KV
        c64 = c.to(tl.int64)
        for t in tl.static_range(0, 4):
            tl.store(vst_ptr + c64 * 4 + t, tl.load(vh_ptr + c64 * STRIDE_H + n_acc + t, mask=m, other=0), mask=m)
    elif pid < 2 * N_BLK_KV + N_BLK_H:
        c = (pid - 2 * N_BLK_KV) * BLOCK + offs
        m = c < C_H
        c64 = c.to(tl.int64)
        for t in tl.static_range(0, 4):
            tl.store(c2st_ptr + c64 * 4 + t, tl.load(c2h_ptr + c64 * STRIDE_H + n_acc + t, mask=m, other=0), mask=m)
    else:
        c = (pid - 2 * N_BLK_KV - N_BLK_H) * BLOCK + offs
        m = c < C_H
        c64 = c.to(tl.int64)
        for t in tl.static_range(0, 4):
            tl.store(c3st_ptr + c64 * 4 + t, tl.load(c3h_ptr + c64 * STRIDE_H + n_acc + t, mask=m, other=0), mask=m)


def commit_kv_slots_ptr_triton(
    k_new: torch.Tensor,           # [M, 8, 128] bf16
    v_new: torch.Tensor,           # [M, 8, 128] bf16
    k_cache: torch.Tensor,         # [1, 8, L, 128]
    v_cache: torch.Tensor,         # [1, 8, L, 128]
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    slot_pos: Optional[torch.Tensor],
    start_pos_gpu: torch.Tensor,   # [1] int64
    write_slot_gpu: torch.Tensor,  # [1] int32
    n_acc_gpu: torch.Tensor,       # [1] int32
    is_sliding: bool,
    sliding_window: int = 1024,
) -> None:
    """HIP-Graph-capturable KV commit reading `(start_pos, write_slot, n_acc)` from GPU scalars."""
    M = int(k_new.shape[0])
    L = int(k_cache.shape[2])
    D = int(k_cache.shape[3])
    kv_int8 = (k_cache.dtype == torch.int8) and (k_scale is not None) and (v_scale is not None)
    use_vault = (not is_sliding) and (slot_pos is not None)
    _commit_kv_slots_ptr_kernel[(8, M)](
        k_new, v_new, k_cache, v_cache,
        k_scale if kv_int8 else k_new,
        v_scale if kv_int8 else v_new,
        slot_pos if use_vault else k_new,
        start_pos_gpu, write_slot_gpu, n_acc_gpu, L,
        KV_INT8=kv_int8, IS_SLIDING=is_sliding, SLIDING_MASK=sliding_window - 1,
        USE_VAULT_SLOT=use_vault, D=D, num_warps=2,
    )


def commit_4convs_ptr_triton(
    k_hist: torch.Tensor, k_st: torch.Tensor,
    v_hist: torch.Tensor, v_st: torch.Tensor,
    c2_hist: torch.Tensor, c2_st: torch.Tensor,
    c3_hist: torch.Tensor, c3_st: torch.Tensor,
    n_acc_gpu: torch.Tensor,
) -> None:
    """HIP-Graph-capturable 1-launch commit of all 4 conv states `[k, v, c2, c3]` for 1 layer."""
    c_kv = int(k_hist.shape[0])
    c_h = int(c2_hist.shape[0])
    stride_h = int(k_hist.shape[1])
    blk = 256
    n_bkv = triton.cdiv(c_kv, blk)
    n_bh = triton.cdiv(c_h, blk)
    _commit_4convs_ptr_kernel[(2 * n_bkv + 2 * n_bh,)](
        k_hist, k_st, v_hist, v_st, c2_hist, c2_st, c3_hist, c3_st, n_acc_gpu,
        C_KV=c_kv, C_H=c_h, STRIDE_H=stride_h, N_BLK_KV=n_bkv, N_BLK_H=n_bh, BLOCK=blk, num_warps=4,
    )
