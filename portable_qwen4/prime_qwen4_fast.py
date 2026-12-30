# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
High-Speed Portable Decode Kernels & HIPGraph/CUDAGraph Engine for Qwen4-35B-A3B PRIME-Quant
=============================================================================================
Works portably on AMD ROCm (HIPGraph + RDNA4 HIP + Triton) and NVIDIA CUDA (CUDAGraph + Triton),
with clean automatic fallback to eager PyTorch for hybrid GPU+CPU offload, Apple MPS, and CPU.

Key optimizations:
  1. Fused Triton `causal_conv1d_update + SiLU` (eliminates ~8 PyTorch ops/layer)
  2. Fused Triton `PLE` dilated depthwise conv1d + `SiLU` (dilation=3, K=4)
  3. Fused Triton `recurrent_gated_delta_rule + RMSNormGated` (collapses ~28 ops -> 1 launch)
  4. Static FlashDecoding GQA (`pos < indexer_budget`) + fused `sigmoid(gate)` epilogue
  5. Fused Triton 4-stream `HyperConnection` RMSNorm, weighted mix-mean, and gated inject
  6. Single-replay `torch.cuda.CUDAGraph` / HIPGraph covering all 40 layers (or `T=3` looped passes)
     + `hyper_connection_mixer` + `lm_head`, with 40us async CPU PLE n-gram prefetch!
"""

from __future__ import annotations

import math
import types
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON = True
except Exception:
    _triton = None
    _tl = None
    _HAS_TRITON = False

from prime_qwen4_hip import get_qwen4_hip_ext
from prime_qwen4_runtime import _gemv_prime_g32_fast


if _HAS_TRITON:

    @_triton.jit
    def _conv1d_update_silu_kernel(
        x_ptr, st_ptr, w_ptr, b_ptr, out_ptr,
        C, HAS_BIAS: _tl.constexpr, BLOCK_C: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        c = pid * BLOCK_C + _tl.arange(0, BLOCK_C)
        m = c < C
        c64 = c.to(_tl.int64)
        s1 = _tl.load(st_ptr + c64 * 4 + 1, mask=m, other=0.0).to(_tl.float32)
        s2 = _tl.load(st_ptr + c64 * 4 + 2, mask=m, other=0.0).to(_tl.float32)
        s3 = _tl.load(st_ptr + c64 * 4 + 3, mask=m, other=0.0).to(_tl.float32)
        xv = _tl.load(x_ptr + c64, mask=m, other=0.0).to(_tl.float32)

        _tl.store(st_ptr + c64 * 4 + 0, s1.to(st_ptr.dtype.element_ty), mask=m)
        _tl.store(st_ptr + c64 * 4 + 1, s2.to(st_ptr.dtype.element_ty), mask=m)
        _tl.store(st_ptr + c64 * 4 + 2, s3.to(st_ptr.dtype.element_ty), mask=m)
        _tl.store(st_ptr + c64 * 4 + 3, xv.to(st_ptr.dtype.element_ty), mask=m)

        w0 = _tl.load(w_ptr + c64 * 4 + 0, mask=m, other=0.0).to(_tl.float32)
        w1 = _tl.load(w_ptr + c64 * 4 + 1, mask=m, other=0.0).to(_tl.float32)
        w2 = _tl.load(w_ptr + c64 * 4 + 2, mask=m, other=0.0).to(_tl.float32)
        w3 = _tl.load(w_ptr + c64 * 4 + 3, mask=m, other=0.0).to(_tl.float32)
        y = s1 * w0 + s2 * w1 + s3 * w2 + xv * w3
        if HAS_BIAS:
            y += _tl.load(b_ptr + c64, mask=m, other=0.0).to(_tl.float32)
        y_silu = y * _tl.sigmoid(y)
        _tl.store(out_ptr + c64, y_silu.to(out_ptr.dtype.element_ty), mask=m)

    @_triton.jit
    def _ple_dilated_conv_silu_kernel(
        x_ptr, st_ptr, w_ptr, out_ptr, C, BLOCK_C: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        c = pid * BLOCK_C + _tl.arange(0, BLOCK_C)
        m = c < C
        c64 = c.to(_tl.int64)
        base = c64 * 9
        s0 = _tl.load(st_ptr + base + 0, mask=m, other=0.0).to(_tl.float32)
        s1 = _tl.load(st_ptr + base + 1, mask=m, other=0.0).to(_tl.float32)
        s2 = _tl.load(st_ptr + base + 2, mask=m, other=0.0).to(_tl.float32)
        s3 = _tl.load(st_ptr + base + 3, mask=m, other=0.0).to(_tl.float32)
        s4 = _tl.load(st_ptr + base + 4, mask=m, other=0.0).to(_tl.float32)
        s5 = _tl.load(st_ptr + base + 5, mask=m, other=0.0).to(_tl.float32)
        s6 = _tl.load(st_ptr + base + 6, mask=m, other=0.0).to(_tl.float32)
        s7 = _tl.load(st_ptr + base + 7, mask=m, other=0.0).to(_tl.float32)
        s8 = _tl.load(st_ptr + base + 8, mask=m, other=0.0).to(_tl.float32)
        xv = _tl.load(x_ptr + c64, mask=m, other=0.0).to(_tl.float32)

        dt = st_ptr.dtype.element_ty
        _tl.store(st_ptr + base + 0, s1.to(dt), mask=m)
        _tl.store(st_ptr + base + 1, s2.to(dt), mask=m)
        _tl.store(st_ptr + base + 2, s3.to(dt), mask=m)
        _tl.store(st_ptr + base + 3, s4.to(dt), mask=m)
        _tl.store(st_ptr + base + 4, s5.to(dt), mask=m)
        _tl.store(st_ptr + base + 5, s6.to(dt), mask=m)
        _tl.store(st_ptr + base + 6, s7.to(dt), mask=m)
        _tl.store(st_ptr + base + 7, s8.to(dt), mask=m)
        _tl.store(st_ptr + base + 8, xv.to(dt), mask=m)

        w0 = _tl.load(w_ptr + c64 * 4 + 0, mask=m, other=0.0).to(_tl.float32)
        w1 = _tl.load(w_ptr + c64 * 4 + 1, mask=m, other=0.0).to(_tl.float32)
        w2 = _tl.load(w_ptr + c64 * 4 + 2, mask=m, other=0.0).to(_tl.float32)
        w3 = _tl.load(w_ptr + c64 * 4 + 3, mask=m, other=0.0).to(_tl.float32)
        y = s0 * w0 + s3 * w1 + s6 * w2 + xv * w3
        y_silu = y * _tl.sigmoid(y)
        _tl.store(out_ptr + c64, y_silu.to(out_ptr.dtype.element_ty), mask=m)

    @_triton.jit
    def _gated_delta_core_kernel(
        qkv_ptr, b_ptr, a_ptr, alog_ptr, dtbias_ptr, rec_ptr, tmp_o_ptr,
        kv_group_ratio: _tl.constexpr, key_dim: _tl.constexpr,
        HEAD_K: _tl.constexpr, HEAD_V: _tl.constexpr, BLOCK_V: _tl.constexpr,
    ):
        vh = _tl.program_id(0)
        kh = vh // kv_group_ratio
        k_offs = _tl.arange(0, HEAD_K)
        q_raw = _tl.load(qkv_ptr + kh * HEAD_K + k_offs).to(_tl.float32)
        k_raw = _tl.load(qkv_ptr + key_dim + kh * HEAD_K + k_offs).to(_tl.float32)

        q_inv = _tl.rsqrt(_tl.sum(q_raw * q_raw, axis=0) + 1.0e-6)
        k_inv = _tl.rsqrt(_tl.sum(k_raw * k_raw, axis=0) + 1.0e-6)
        q_norm = q_raw * (q_inv * 0.08838834764831845)  # 1 / sqrt(128)
        k_norm = k_raw * k_inv

        b_val = _tl.load(b_ptr + vh).to(_tl.float32)
        a_val = _tl.load(a_ptr + vh).to(_tl.float32)
        alog = _tl.load(alog_ptr + vh).to(_tl.float32)
        dt_b = _tl.load(dtbias_ptr + vh).to(_tl.float32)
        beta = _tl.sigmoid(b_val)
        u = a_val + dt_b
        sp = _tl.where(u > 20.0, u, _tl.log(1.0 + _tl.exp(_tl.minimum(u, 20.0))))
        g_exp = _tl.exp(-_tl.exp(alog) * sp)

        rec_head_ptr = rec_ptr + vh.to(_tl.int64) * (HEAD_K * HEAD_V)
        v_head_base = 2 * key_dim + vh * HEAD_V
        for v0 in range(0, HEAD_V, BLOCK_V):
            vo = v0 + _tl.arange(0, BLOCK_V)
            v_val = _tl.load(qkv_ptr + v_head_base + vo).to(_tl.float32)
            s_idx = k_offs[:, None] * HEAD_V + vo[None, :]
            s_tile = _tl.load(rec_head_ptr + s_idx).to(_tl.float32)
            s_tile = s_tile * g_exp
            kv_mem = _tl.sum(s_tile * k_norm[:, None], axis=0)
            delta = (v_val - kv_mem) * beta
            s_tile = s_tile + k_norm[:, None] * delta[None, :]
            _tl.store(rec_head_ptr + s_idx, s_tile.to(rec_ptr.dtype.element_ty))
            o_tile = _tl.sum(s_tile * q_norm[:, None], axis=0)
            _tl.store(tmp_o_ptr + vh * HEAD_V + vo, o_tile)

    @_triton.jit
    def _rmsnorm_gated_epilogue_kernel(
        tmp_o_ptr, norm_w_ptr, z_ptr, out_ptr,
        HEAD_V: _tl.constexpr, RMS_EPS: _tl.constexpr, USE_SILU: _tl.constexpr,
    ):
        vh = _tl.program_id(0)
        vo = _tl.arange(0, HEAD_V)
        out_dt = out_ptr.dtype.element_ty
        o_raw = _tl.load(tmp_o_ptr + vh * HEAD_V + vo).to(out_dt).to(_tl.float32)
        inv_rms = _tl.rsqrt(_tl.sum(o_raw * o_raw, axis=0) * (1.0 / HEAD_V) + RMS_EPS)
        o_cast = (o_raw * inv_rms).to(out_dt).to(_tl.float32)
        nw = _tl.load(norm_w_ptr + vo).to(out_dt).to(_tl.float32)
        zv = _tl.load(z_ptr + vh * HEAD_V + vo).to(_tl.float32)
        gate_v = (zv * _tl.sigmoid(zv)) if USE_SILU else _tl.sigmoid(zv)
        _tl.store(out_ptr + vh * HEAD_V + vo, ((o_cast * nw) * gate_v).to(out_dt))

    @_triton.jit
    def _kv_write_rope_kernel(
        q_ptr, k_ptr, v_ptr, cos_ptr, sin_ptr,
        q_out_ptr, k_buf_ptr, v_buf_ptr,
        cpos_ptr, rpos_ptr, max_seq,
        N_QH: _tl.constexpr, N_KVH: _tl.constexpr,
        HD: _tl.constexpr, ROPE_DIM: _tl.constexpr, FLAT_K_ONLY: _tl.constexpr,
    ):
        hid = _tl.program_id(0)
        d = _tl.arange(0, HD)
        cpos = _tl.load(cpos_ptr).to(_tl.int64)
        rpos = _tl.load(rpos_ptr).to(_tl.int64)

        is_q = hid < N_QH
        kv_idx = hid - N_QH
        in_p = _tl.where(is_q, q_ptr + hid * HD + d, k_ptr + kv_idx * HD + d)
        xv = _tl.load(in_p).to(_tl.float32)

        half_r: _tl.constexpr = ROPE_DIM // 2
        in_rope = d < ROPE_DIM
        mate_d = _tl.where(d < half_r, d + half_r, d - half_r)
        in_p2 = _tl.where(is_q, q_ptr + hid * HD + mate_d, k_ptr + kv_idx * HD + mate_d)
        xm = _tl.load(in_p2).to(_tl.float32)
        rot_mate = _tl.where(d < half_r, -xm, xm)
        cv = _tl.load(cos_ptr + rpos * ROPE_DIM + d, mask=in_rope, other=1.0).to(_tl.float32)
        sv = _tl.load(sin_ptr + rpos * ROPE_DIM + d, mask=in_rope, other=0.0).to(_tl.float32)
        x_rot = _tl.where(in_rope, xv * cv + rot_mate * sv, xv)

        if is_q:
            _tl.store(q_out_ptr + hid * HD + d, x_rot.to(q_out_ptr.dtype.element_ty))
        else:
            if FLAT_K_ONLY:
                _tl.store(k_buf_ptr + kv_idx.to(_tl.int64) * HD + d, x_rot.to(k_buf_ptr.dtype.element_ty))
            else:
                stride_kh = max_seq.to(_tl.int64) * HD
                dst = k_buf_ptr + kv_idx.to(_tl.int64) * stride_kh + cpos * HD + d
                _tl.store(dst, x_rot.to(k_buf_ptr.dtype.element_ty))
                vv = _tl.load(v_ptr + kv_idx * HD + d)
                _tl.store(v_buf_ptr + kv_idx.to(_tl.int64) * stride_kh + cpos * HD + d, vv)

    @_triton.jit
    def _kv_pair_quant_p4_kernel(
        k_src_ptr, v_src_ptr,
        kq_buf_ptr, kd_buf_ptr, vq_buf_ptr, vd_buf_ptr,
        cpos_ptr, max_seq,
        N_KVH: _tl.constexpr, HD: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        NG: _tl.constexpr = HD // 32
        HALF_HD: _tl.constexpr = HD // 2
        is_v = pid >= (N_KVH * NG)
        rem = pid - (N_KVH * NG) if is_v else pid
        kvh = rem // NG
        g = rem % NG
        cpos = _tl.load(cpos_ptr).to(_tl.int64)

        src = v_src_ptr if is_v else k_src_ptr
        q_buf = vq_buf_ptr if is_v else kq_buf_ptr
        d_buf = vd_buf_ptr if is_v else kd_buf_ptr

        j = _tl.arange(0, 16)
        base32 = kvh.to(_tl.int64) * HD + g * 32
        ev = _tl.load(src + base32 + j * 2).to(_tl.float32)
        od = _tl.load(src + base32 + j * 2 + 1).to(_tl.float32)

        amax = _tl.maximum(_tl.max(_tl.abs(ev), axis=0), _tl.max(_tl.abs(od), axis=0))
        d_f16 = _tl.maximum(amax * (1.0 / 127.0), 1.0e-8).to(_tl.float16)
        inv_d = 1.0 / d_f16.to(_tl.float32)

        es = ev * inv_d
        os = od * inv_d
        qe = (
            (es >= -114.0).to(_tl.int32) + (es >= -90.5).to(_tl.int32) + (es >= -71.0).to(_tl.int32)
            + (es >= -54.0).to(_tl.int32) + (es >= -39.5).to(_tl.int32) + (es >= -27.0).to(_tl.int32)
            + (es >= -15.5).to(_tl.int32) + (es >= -5.0).to(_tl.int32) + (es >= 5.0).to(_tl.int32)
            + (es >= 15.5).to(_tl.int32) + (es >= 27.0).to(_tl.int32) + (es >= 39.5).to(_tl.int32)
            + (es >= 54.0).to(_tl.int32) + (es >= 71.0).to(_tl.int32) + (es >= 90.5).to(_tl.int32)
        )
        qo = (
            (os >= -114.0).to(_tl.int32) + (os >= -90.5).to(_tl.int32) + (os >= -71.0).to(_tl.int32)
            + (os >= -54.0).to(_tl.int32) + (os >= -39.5).to(_tl.int32) + (os >= -27.0).to(_tl.int32)
            + (os >= -15.5).to(_tl.int32) + (os >= -5.0).to(_tl.int32) + (os >= 5.0).to(_tl.int32)
            + (os >= 15.5).to(_tl.int32) + (os >= 27.0).to(_tl.int32) + (os >= 39.5).to(_tl.int32)
            + (os >= 54.0).to(_tl.int32) + (os >= 71.0).to(_tl.int32) + (os >= 90.5).to(_tl.int32)
        )
        pk = (qe | (qo << 4)).to(_tl.uint8)
        ms = max_seq.to(_tl.int64)
        q_dst = q_buf + (kvh.to(_tl.int64) * ms + cpos) * HALF_HD + g * 16 + j
        d_dst = d_buf + (kvh.to(_tl.int64) * ms + cpos) * NG + g
        _tl.store(q_dst, pk)
        _tl.store(d_dst, d_f16)

    @_triton.jit
    def _static_gqa_decode_p4_kernel(
        q_ptr, kq_buf_ptr, kd_buf_ptr, vq_buf_ptr, vd_buf_ptr,
        p4_lo_ptr, p4_hi_ptr, gate_ptr, out_ptr,
        cpos_ptr, max_seq, scaling,
        KV_RATIO: _tl.constexpr, HD: _tl.constexpr, BLOCK_T: _tl.constexpr,
    ):
        qh = _tl.program_id(0)
        kvh = qh // KV_RATIO
        HALF_HD: _tl.constexpr = HD // 2
        NG: _tl.constexpr = HD // 32
        hd2 = _tl.arange(0, HALF_HD)
        g_half = hd2 // 16
        cpos = _tl.load(cpos_ptr)
        n_kv = cpos + 1

        q_ev = _tl.load(q_ptr + qh * HD + hd2 * 2).to(_tl.float32) * scaling
        q_od = _tl.load(q_ptr + qh * HD + hd2 * 2 + 1).to(_tl.float32) * scaling

        ms = max_seq.to(_tl.int64)
        kqb = kq_buf_ptr + kvh.to(_tl.int64) * ms * HALF_HD
        kdb = kd_buf_ptr + kvh.to(_tl.int64) * ms * NG
        vqb = vq_buf_ptr + kvh.to(_tl.int64) * ms * HALF_HD
        vdb = vd_buf_ptr + kvh.to(_tl.int64) * ms * NG

        m_i = -1.0e9
        l_i = 0.0
        acc_ev = _tl.zeros((HALF_HD,), dtype=_tl.float32)
        acc_od = _tl.zeros((HALF_HD,), dtype=_tl.float32)
        t_offs = _tl.arange(0, BLOCK_T)
        for t0 in range(0, n_kv, BLOCK_T):
            ts = t0 + t_offs
            tm = ts < n_kv
            q_ptrs = ts.to(_tl.int64)[:, None] * HALF_HD + hd2[None, :]
            d_ptrs = ts.to(_tl.int64)[:, None] * NG + g_half[None, :]

            k_pk = _tl.load(kqb + q_ptrs, mask=tm[:, None], other=0).to(_tl.int32)
            k_df = _tl.load(kdb + d_ptrs, mask=tm[:, None], other=0.0).to(_tl.float32)
            k_ev = _tl.load(p4_lo_ptr + k_pk) * k_df
            k_od = _tl.load(p4_hi_ptr + k_pk) * k_df

            qk = _tl.sum(k_ev * q_ev[None, :] + k_od * q_od[None, :], axis=1)
            qk = _tl.where(tm, qk, -1.0e9)
            m_ij = _tl.maximum(m_i, _tl.max(qk, axis=0))
            p = _tl.exp(qk - m_ij)
            alpha = _tl.exp(m_i - m_ij)
            l_i = l_i * alpha + _tl.sum(p, axis=0)

            v_pk = _tl.load(vqb + q_ptrs, mask=tm[:, None], other=0).to(_tl.int32)
            v_df = _tl.load(vdb + d_ptrs, mask=tm[:, None], other=0.0).to(_tl.float32)
            v_ev = _tl.load(p4_lo_ptr + v_pk) * v_df
            v_od = _tl.load(p4_hi_ptr + v_pk) * v_df
            acc_ev = acc_ev * alpha + _tl.sum(p[:, None] * v_ev, axis=0)
            acc_od = acc_od * alpha + _tl.sum(p[:, None] * v_od, axis=0)
            m_i = m_ij

        inv_l = 1.0 / l_i
        o_dt = out_ptr.dtype.element_ty
        o_ev = (acc_ev * inv_l).to(o_dt).to(_tl.float32)
        o_od = (acc_od * inv_l).to(o_dt).to(_tl.float32)
        g_ev = _tl.load(gate_ptr + qh * HD + hd2 * 2).to(_tl.float32)
        g_od = _tl.load(gate_ptr + qh * HD + hd2 * 2 + 1).to(_tl.float32)
        _tl.store(out_ptr + qh * HD + hd2 * 2, (o_ev * _tl.sigmoid(g_ev)).to(o_dt))
        _tl.store(out_ptr + qh * HD + hd2 * 2 + 1, (o_od * _tl.sigmoid(g_od)).to(o_dt))

    @_triton.jit
    def _static_gqa_decode_kernel(
        q_ptr, k_buf_ptr, v_buf_ptr, gate_ptr, out_ptr,
        cpos_ptr, max_seq, scaling,
        KV_RATIO: _tl.constexpr, HD: _tl.constexpr, BLOCK_T: _tl.constexpr,
    ):
        qh = _tl.program_id(0)
        kvh = qh // KV_RATIO
        d = _tl.arange(0, HD)
        cpos = _tl.load(cpos_ptr)
        n_kv = cpos + 1

        q_vec = _tl.load(q_ptr + qh * HD + d).to(_tl.float32) * scaling
        stride_kh = max_seq.to(_tl.int64) * HD
        kb = k_buf_ptr + kvh.to(_tl.int64) * stride_kh
        vb = v_buf_ptr + kvh.to(_tl.int64) * stride_kh

        m_i = -1.0e9
        l_i = 0.0
        acc = _tl.zeros((HD,), dtype=_tl.float32)
        t_offs = _tl.arange(0, BLOCK_T)
        for t0 in range(0, n_kv, BLOCK_T):
            ts = t0 + t_offs
            tm = ts < n_kv
            ptrs = ts.to(_tl.int64)[:, None] * HD + d[None, :]
            k_tile = _tl.load(kb + ptrs, mask=tm[:, None], other=0.0).to(_tl.float32)
            qk = _tl.sum(k_tile * q_vec[None, :], axis=1)
            qk = _tl.where(tm, qk, -1.0e9)
            m_ij = _tl.maximum(m_i, _tl.max(qk, axis=0))
            p = _tl.exp(qk - m_ij)
            alpha = _tl.exp(m_i - m_ij)
            l_i = l_i * alpha + _tl.sum(p, axis=0)
            v_tile = _tl.load(vb + ptrs, mask=tm[:, None], other=0.0).to(_tl.float32)
            acc = acc * alpha + _tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_ij

        o = acc * (1.0 / l_i)
        o_dt = out_ptr.dtype.element_ty
        o_bf = o.to(o_dt).to(_tl.float32)
        gv = _tl.load(gate_ptr + qh * HD + d).to(_tl.float32)
        res = o_bf * _tl.sigmoid(gv)
        _tl.store(out_ptr + qh * HD + d, res.to(o_dt))

    @_triton.jit
    def _grouped_rmsnorm_1p_kernel(
        x_ptr, w_ptr, out_ptr, EPS: _tl.constexpr, GS: _tl.constexpr,
    ):
        g = _tl.program_id(0)
        offs = _tl.arange(0, GS)
        idx = g * GS + offs
        xf = _tl.load(x_ptr + idx).to(_tl.float32)
        inv = _tl.rsqrt(_tl.sum(xf * xf, axis=0) * (1.0 / GS) + EPS)
        wf = _tl.load(w_ptr + idx).to(_tl.float32)
        y = xf * inv * (1.0 + wf)
        _tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty))

    @_triton.jit
    def _rmsnorm_head_1p_kernel(
        x_ptr, w_ptr, out_ptr, N_HEADS: _tl.constexpr, EPS: _tl.constexpr, HD: _tl.constexpr,
    ):
        h = _tl.program_id(0)
        d = _tl.arange(0, HD)
        xf = _tl.load(x_ptr + h * HD + d).to(_tl.float32)
        inv = _tl.rsqrt(_tl.sum(xf * xf, axis=0) * (1.0 / HD) + EPS)
        wf = _tl.load(w_ptr + d).to(_tl.float32)
        _tl.store(out_ptr + h * HD + d, (xf * inv * (1.0 + wf)).to(out_ptr.dtype.element_ty))

    @_triton.jit
    def _hc_mix_mean_kernel(
        up_ptr, normed_ptr, out_ptr, HC_COUNT: _tl.constexpr, HS: _tl.constexpr, BLOCK_D: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        d = pid * BLOCK_D + _tl.arange(0, BLOCK_D)
        m = d < HS
        acc = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        for s in range(HC_COUNT):
            idx = s * HS + d
            u = _tl.load(up_ptr + idx, mask=m, other=0.0).to(_tl.float32)
            n = _tl.load(normed_ptr + idx, mask=m, other=0.0).to(_tl.float32)
            acc += _tl.sigmoid(u) * n
        _tl.store(out_ptr + d, (acc * (1.0 / HC_COUNT)).to(out_ptr.dtype.element_ty), mask=m)

    @_triton.jit
    def _hc_inject_kernel(
        hyper_ptr, blk_ptr, inj_logits_ptr, out_ptr, HS: _tl.constexpr, BLOCK_D: _tl.constexpr,
    ):
        s = _tl.program_id(1)
        d = _tl.program_id(0) * BLOCK_D + _tl.arange(0, BLOCK_D)
        m = d < HS
        w = 2.0 * _tl.sigmoid(_tl.load(inj_logits_ptr + s).to(_tl.float32) * 0.25)
        h = _tl.load(hyper_ptr + s * HS + d, mask=m, other=0.0).to(_tl.float32)
        b = _tl.load(blk_ptr + d, mask=m, other=0.0).to(_tl.float32)
        _tl.store(out_ptr + s * HS + d, (h + b * w).to(out_ptr.dtype.element_ty), mask=m)


def triton_conv1d_update_silu(x_1c: torch.Tensor, conv_state: torch.Tensor, w_c4: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    C = int(conv_state.shape[1])
    out = torch.empty((1, C), device=x_1c.device, dtype=x_1c.dtype)
    _conv1d_update_silu_kernel[(_triton.cdiv(C, 256),)](
        x_1c.reshape(-1), conv_state.reshape(-1), w_c4.reshape(-1), bias if bias is not None else out, out,
        C, HAS_BIAS=(bias is not None), BLOCK_C=256, num_warps=4,
    )
    return out


def triton_ple_dilated_conv_silu(x_1c: torch.Tensor, ple_conv_state: torch.Tensor, w_c4: torch.Tensor) -> torch.Tensor:
    C = int(ple_conv_state.shape[1])
    out = torch.empty((1, C), device=x_1c.device, dtype=x_1c.dtype)
    _ple_dilated_conv_silu_kernel[(_triton.cdiv(C, 256),)](
        x_1c.reshape(-1), ple_conv_state.reshape(-1), w_c4.reshape(-1), out, C, BLOCK_C=256, num_warps=4,
    )
    return out


def triton_gated_delta_rmsnorm_gated(
    mixed_qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor, rec_state: torch.Tensor,
    norm_w: torch.Tensor, tmp_o: torch.Tensor,
    num_k_heads: int = 16, num_v_heads: int = 32, head_dim: int = 128, rms_eps: float = 1e-6,
    use_silu: bool = False,
) -> torch.Tensor:
    out = torch.empty((1, num_v_heads * head_dim), device=mixed_qkv.device, dtype=mixed_qkv.dtype)
    _gated_delta_core_kernel[(num_v_heads,)](
        mixed_qkv.reshape(-1), b.reshape(-1), a.reshape(-1),
        A_log.reshape(-1), dt_bias.reshape(-1), rec_state.reshape(-1), tmp_o.reshape(-1),
        kv_group_ratio=num_v_heads // num_k_heads, key_dim=num_k_heads * head_dim,
        HEAD_K=head_dim, HEAD_V=head_dim, BLOCK_V=32, num_warps=4,
    )
    _rmsnorm_gated_epilogue_kernel[(num_v_heads,)](
        tmp_o.reshape(-1), norm_w.reshape(-1), z.reshape(-1), out,
        HEAD_V=head_dim, RMS_EPS=float(rms_eps), USE_SILU=bool(use_silu), num_warps=4,
    )
    return out


def triton_grouped_rmsnorm_1p(x: torch.Tensor, w: torch.Tensor, hc_count: int = 4, hidden_size: int = 2048, eps: float = 1e-6) -> torch.Tensor:
    out = torch.empty_like(x)
    _grouped_rmsnorm_1p_kernel[(hc_count,)](x.reshape(-1), w.reshape(-1), out.reshape(-1), EPS=float(eps), GS=hidden_size, num_warps=4)
    return out


def triton_hc_mix_mean(up_logits: torch.Tensor, normed: torch.Tensor, hc_count: int = 4, hidden_size: int = 2048) -> torch.Tensor:
    out = torch.empty((1, hidden_size), device=normed.device, dtype=normed.dtype)
    _hc_mix_mean_kernel[(_triton.cdiv(hidden_size, 256),)](
        up_logits.reshape(-1), normed.reshape(-1), out, HC_COUNT=hc_count, HS=hidden_size, BLOCK_D=256, num_warps=4,
    )
    return out


def triton_hc_inject(hyper_in: torch.Tensor, blk_out: torch.Tensor, inj_logits: torch.Tensor, hc_count: int = 4, hidden_size: int = 2048) -> torch.Tensor:
    out = torch.empty_like(hyper_in)
    _hc_inject_kernel[(_triton.cdiv(hidden_size, 256), hc_count)](
        hyper_in.reshape(-1), blk_out.reshape(-1), inj_logits.reshape(-1), out.reshape(-1),
        HS=hidden_size, BLOCK_D=256, num_warps=4,
    )
    return out


def _fast_linear_t1(mod: nn.Module, x_1d: torch.Tensor, hip_ext) -> torch.Tensor:
    if hasattr(mod, "q_pack"):
        if hip_ext is not None and mod.fmt in ("p4_0", "p2_0") and mod.cols == mod.pcols and (mod.pcols & 31) == 0:
            use_sd4 = (mod.fmt == "p2_0") and (mod.rows >= 1024) and (mod.pcols >= 1024)
            return hip_ext.gemv_t1_hip(x_1d, mod.q_pack, mod.d_f16, mod.bias, mod.fmt == "p4_0", 0.0, False, use_sd4)
        return _gemv_prime_g32_fast(x_1d, mod.q_pack, mod.d_f16, mod.bias, mod.fmt, mod.rows, mod.cols, mod.pcols)
    return F.linear(x_1d, mod.weight, mod.bias)


def install_qwen4_fast_decode(model: nn.Module) -> None:
    """Attach fused T=1 Triton+HIP patches for eager & hybrid GPU+CPU execution."""
    if not _HAS_TRITON:
        return
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextGatedDeltaNet,
        Qwen4MoeTextGatedResidual,
    )

    hip_ext = get_qwen4_hip_ext()
    tmp_o_by_dev: Dict[torch.device, torch.Tensor] = {}

    def _get_tmp_o(dev: torch.device) -> torch.Tensor:
        t = tmp_o_by_dev.get(dev)
        if t is None:
            t = torch.empty((32, 128), device=dev, dtype=torch.float32)
            tmp_o_by_dev[dev] = t
        return t

    for mod in model.modules():
        if isinstance(mod, Qwen4MoeTextGatedDeltaNet):
            orig_fwd = mod.forward

            def _mk_gdn(m: Qwen4MoeTextGatedDeltaNet, orig):
                w_conv = m.conv1d.weight.squeeze(1)
                b_conv = m.conv1d.bias

                def _fast_gdn(hidden_states, cache=None, attention_mask=None, **kwargs):
                    bs, sl, _ = hidden_states.shape
                    if (
                        bs != 1 or sl != 1 or cache is None or not hidden_states.is_cuda
                        or cache.is_recording_past(m.layer_idx)
                    ):
                        return orig(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                    rec_st = cache.get_recurrent_state(m.layer_idx, state_idx=0)
                    conv_st = cache.get_conv_state(m.layer_idx, state_idx=0)
                    if rec_st is None or conv_st is None or not conv_st.is_cuda or not rec_st.is_cuda:
                        return orig(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

                    x1 = hidden_states.reshape(-1).contiguous()
                    qkv_raw = _fast_linear_t1(m.in_proj_qkv, x1, hip_ext)
                    cache.increase_count(m.layer_idx, 0)
                    qkv_conv = triton_conv1d_update_silu(qkv_raw, conv_st, w_conv, b_conv)
                    z1 = _fast_linear_t1(m.in_proj_z, x1, hip_ext)
                    b1 = F.linear(x1, m.in_proj_b.weight)
                    a1 = F.linear(x1, m.in_proj_a.weight)
                    core = triton_gated_delta_rmsnorm_gated(
                        qkv_conv, z1, b1, a1, m.A_log, m.dt_bias, rec_st,
                        m.norm.weight, _get_tmp_o(x1.device),
                        num_k_heads=m.num_k_heads, num_v_heads=m.num_v_heads,
                        head_dim=m.head_v_dim, rms_eps=m.norm.variance_epsilon,
                        use_silu=(getattr(m.norm, "activation", "sigmoid") == "silu"),
                    )
                    return _fast_linear_t1(m.out_proj, core.reshape(-1), hip_ext).view(1, 1, -1)

                return _fast_gdn

            mod.forward = _mk_gdn(mod, orig_fwd)

        elif isinstance(mod, Qwen4MoeTextGatedResidual):
            orig_hc = mod.forward

            def _mk_hc(m: Qwen4MoeTextGatedResidual, orig):
                def _fast_hc(hyper_input: torch.Tensor):
                    if hyper_input.ndim != 3 or hyper_input.shape[0] != 1 or hyper_input.shape[1] != 1 or not hyper_input.is_cuda:
                        return orig(hyper_input)
                    normed = triton_grouped_rmsnorm_1p(
                        hyper_input, m.hc_norm.weight, hc_count=m.hc_count,
                        hidden_size=m.hidden_size, eps=m.hc_norm.eps,
                    )
                    n1 = normed.reshape(-1)
                    mix_d = _fast_linear_t1(m.input_mix_weight_down, n1, hip_ext)
                    mix_act = F.silu(mix_d * (1.0 / m.hc_count))
                    up_l = _fast_linear_t1(m.input_mix_weight_up, mix_act, hip_ext)
                    mixed = triton_hc_mix_mean(up_l, normed, hc_count=m.hc_count, hidden_size=m.hidden_size).view(1, 1, -1)
                    if m.block_inject_weight is None:
                        return mixed
                    inj = F.linear(normed, m.block_inject_weight.weight)
                    inj = 2.0 * torch.sigmoid(inj * (1.0 / m.hc_count))
                    return mixed, hyper_input, inj

                return _fast_hc

            mod.forward = _mk_hc(mod, orig_hc)


_P4_LEVELS = [-127.0, -101.0, -80.0, -62.0, -46.0, -33.0, -21.0, -10.0, 0.0, 10.0, 21.0, 33.0, 46.0, 62.0, 80.0, 101.0]
_P4_MIDPOINTS = [-114.0, -90.5, -71.0, -54.0, -39.5, -27.0, -15.5, -5.0, 5.0, 15.5, 27.0, 39.5, 54.0, 71.0, 90.5]
_P4_LO_HI_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_p4_lo_hi(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    pair = _P4_LO_HI_CACHE.get(device)
    if pair is None:
        lv = torch.tensor(_P4_LEVELS, device=device, dtype=torch.float32)
        idx = torch.arange(256, device=device, dtype=torch.long)
        pair = (lv[idx & 15].contiguous(), lv[(idx >> 4) & 15].contiguous())
        _P4_LO_HI_CACHE[device] = pair
    return pair


def _quantize_p4_g32_tensor(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K*32] tensor into PRIME-P4 uint8 nibbles and float16 scales."""
    shape = x.shape
    ng = shape[-1] // 32
    xg = x.float().reshape(*shape[:-1], ng, 32)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    df = (amax / 127.0).clamp_min(1e-8).to(torch.float16)
    xs = (xg / df.float().clamp_min(1e-8)).clamp(-127.0, 127.0)
    mids = torch.tensor(_P4_MIDPOINTS, device=x.device, dtype=torch.float32)
    q = torch.bucketize(xs, mids).to(torch.uint8)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(*shape[:-1], shape[-1] // 2).contiguous()
    return packed, df.squeeze(-1).contiguous()


class StaticQwen4Cache:
    """Fixed-address GPU/CPU decode state enabling single-replay HIPGraph / CUDAGraph execution."""

    def __init__(self, model: nn.Module, max_seq_len: int = 4096, num_passes: int = 1, kv_cache: str = "p4"):
        lm = model.model.language_model
        cfg = lm.config
        self.device = lm.embed_tokens.q_pack.device
        self.dtype = lm.embed_tokens.compute_dtype
        self.max_seq_len = int(max_seq_len)
        self.num_passes = int(num_passes)
        self.kv_cache = str(kv_cache or "p4").lower()
        self.n_layers = int(cfg.num_hidden_layers)
        self.layer_types = list(cfg.layer_types)

        ad = getattr(lm, "_prime_loop_adapter", None)
        self.core_start = ad.core_start if (ad is not None and num_passes > 1) else 0
        self.core_end = ad.core_end if (ad is not None and num_passes > 1) else 0

        # Identify which cache slots need linear conv/recurrent state vs QSA KV buffers
        self.conv_states: Dict[Tuple[int, int], torch.Tensor] = {}
        self.rec_states: Dict[Tuple[int, int], torch.Tensor] = {}
        self.k_bufs: Dict[Tuple[int, int], torch.Tensor] = {}
        self.v_bufs: Dict[Tuple[int, int], torch.Tensor] = {}
        self.k_q_bufs: Dict[Tuple[int, int], torch.Tensor] = {}
        self.k_d_bufs: Dict[Tuple[int, int], torch.Tensor] = {}
        self.v_q_bufs: Dict[Tuple[int, int], torch.Tensor] = {}
        self.v_d_bufs: Dict[Tuple[int, int], torch.Tensor] = {}
        self.ple_conv_state: Optional[torch.Tensor] = None
        self.ple_layer_idx: Optional[int] = None
        self.ple_token_history: List[int] = []
        self.rope_delta: int = 0

        gdn_0 = next(l.linear_attn for l in lm.layers if hasattr(l, "linear_attn"))
        conv_dim = gdn_0.conv1d.weight.shape[0]
        conv_k = gdn_0.conv1d.weight.shape[2]
        n_vh, kd, vd = gdn_0.num_v_heads, gdn_0.head_k_dim, gdn_0.head_v_dim

        qsa_0 = next(l.self_attn for l in lm.layers if hasattr(l, "self_attn"))
        n_kvh = int(cfg.num_key_value_heads)
        hd = qsa_0.head_dim

        for p in range(self.num_passes):
            l_start, l_end = (0, self.n_layers) if p == 0 else (self.core_start, self.core_end)
            for li in range(l_start, l_end):
                if self.layer_types[li] == "linear_attention":
                    self.conv_states[(p, li)] = torch.zeros((1, conv_dim, conv_k), device=self.device, dtype=self.dtype)
                    self.rec_states[(p, li)] = torch.zeros((1, n_vh, kd, vd), device=self.device, dtype=torch.float32)
                elif self.kv_cache == "p4":
                    self.k_q_bufs[(p, li)] = torch.zeros((1, n_kvh, self.max_seq_len, hd // 2), device=self.device, dtype=torch.uint8)
                    self.k_d_bufs[(p, li)] = torch.zeros((1, n_kvh, self.max_seq_len, hd // 32), device=self.device, dtype=torch.float16)
                    self.v_q_bufs[(p, li)] = torch.zeros((1, n_kvh, self.max_seq_len, hd // 2), device=self.device, dtype=torch.uint8)
                    self.v_d_bufs[(p, li)] = torch.zeros((1, n_kvh, self.max_seq_len, hd // 32), device=self.device, dtype=torch.float16)
                else:
                    self.k_bufs[(p, li)] = torch.zeros((1, n_kvh, self.max_seq_len, hd), device=self.device, dtype=self.dtype)
                    self.v_bufs[(p, li)] = torch.zeros((1, n_kvh, self.max_seq_len, hd), device=self.device, dtype=self.dtype)

        # Tiny fixed [1, n_kvh, 1, hd] scratch used by RoPE->P4 quantization
        self.k_rot_tmp = torch.zeros((1, n_kvh, 1, hd), device=self.device, dtype=self.dtype)

        for li, lmod in enumerate(lm.layers):
            if lmod.ple is not None:
                self.ple_layer_idx = li
                hc_h = cfg.hc_count * cfg.hidden_size
                st_len = lmod.ple.short_conv_state_len
                self.ple_conv_state = torch.zeros((1, hc_h, st_len), device=self.device, dtype=self.dtype)
                break

        # Precompute M-RoPE cos/sin table for 1D text decode positions 0..max_seq_len+255
        max_pos_tbl = self.max_seq_len + 256
        pos_1d = torch.arange(max_pos_tbl, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        x_dummy = torch.empty((1, max_pos_tbl, cfg.hidden_size), device=self.device, dtype=self.dtype)
        with torch.no_grad():
            cos_t, sin_t = lm.rotary_emb(x_dummy, pos_1d)
        self.cos_table = cos_t[0].contiguous()  # [max_pos_tbl, rope_dim]
        self.sin_table = sin_t[0].contiguous()  # [max_pos_tbl, rope_dim]
        self.tmp_o = torch.empty((n_vh, vd), device=self.device, dtype=torch.float32)

    def load_from_dynamic_cache(self, dyn_cache: Any, prompt_ids: List[int], rope_delta: int = 0) -> None:
        self.rope_delta = int(rope_delta)
        self.ple_token_history = list(prompt_ids)
        c_list = [dyn_cache] + list(getattr(dyn_cache, "_prime_loop_caches", []))
        for p in range(min(self.num_passes, len(c_list))):
            dc = c_list[p]
            l_start, l_end = (0, self.n_layers) if p == 0 else (self.core_start, self.core_end)
            for li in range(l_start, l_end):
                layer_c = dc.layers[li]
                if self.layer_types[li] == "linear_attention":
                    cs = layer_c.conv_states[0] if layer_c.is_conv_states_initialized[0] else None
                    rs = layer_c.recurrent_states[0] if layer_c.is_recurrent_states_initialized[0] else None
                    if cs is not None:
                        self.conv_states[(p, li)].copy_(cs[:, :, -self.conv_states[(p, li)].shape[-1]:])
                    if rs is not None:
                        self.rec_states[(p, li)].copy_(rs)
                else:
                    seq_k = int(layer_c.keys.shape[2])
                    if seq_k > self.max_seq_len:
                        raise ValueError(f"Prefill seq_k={seq_k} exceeds StaticQwen4Cache max_seq_len={self.max_seq_len}")
                    if self.kv_cache == "p4":
                        kq, kd = _quantize_p4_g32_tensor(layer_c.keys)
                        vq, vd = _quantize_p4_g32_tensor(layer_c.values)
                        self.k_q_bufs[(p, li)][:, :, :seq_k, :].copy_(kq)
                        self.k_d_bufs[(p, li)][:, :, :seq_k, :].copy_(kd)
                        self.v_q_bufs[(p, li)][:, :, :seq_k, :].copy_(vq)
                        self.v_d_bufs[(p, li)][:, :, :seq_k, :].copy_(vd)
                    else:
                        self.k_bufs[(p, li)][:, :, :seq_k, :].copy_(layer_c.keys)
                        self.v_bufs[(p, li)][:, :, :seq_k, :].copy_(layer_c.values)

        if self.ple_layer_idx is not None and self.ple_conv_state is not None:
            plc = dyn_cache.layers[self.ple_layer_idx]
            pcs = plc.conv_states.get(1)
            if pcs is not None:
                self.ple_conv_state.copy_(pcs[:, :, -self.ple_conv_state.shape[-1]:])


class PrimeQwen4GraphDecoder:
    """Single-replay HIPGraph / CUDAGraph decode engine for Qwen4-35B-A3B PRIME-Quant."""

    def __init__(self, model: nn.Module, num_passes: int = 1, loop_cd_omega: float = 0.0, max_seq_len: Optional[int] = None, kv_cache: str = "p4"):
        self.model = model
        self.lm = model.model.language_model
        self.cfg = self.lm.config
        self.device = self.lm.embed_tokens.q_pack.device
        self.dtype = self.lm.embed_tokens.compute_dtype
        self.hip_ext = get_qwen4_hip_ext()
        self.num_passes = int(num_passes)
        self.loop_cd_omega = float(loop_cd_omega)
        self.kv_cache = str(kv_cache or "p4").lower()

        budget = int(getattr(self.cfg, "indexer_budget", 4096))
        if max_seq_len is None:
            free_b, _ = torch.cuda.mem_get_info(self.device)
            # P4 KV cache uses only 5.6 KB/tok (3.56x less than BF16's 20 KB/tok)
            cap = 16384 if (self.kv_cache == "p4" and free_b >= 2.5e9) else (8192 if free_b >= 8e9 else 4096)
            max_seq_len = min(budget, cap)
        self.max_seq_len = min(int(max_seq_len), budget)
        self.cache = StaticQwen4Cache(model, max_seq_len=self.max_seq_len, num_passes=self.num_passes, kv_cache=self.kv_cache)
        self._p4_lo, self._p4_hi = _get_p4_lo_hi(self.device)

        # PLE layer CPU hashing metadata
        self.ple_mod = self.lm.layers[self.cache.ple_layer_idx].ple if self.cache.ple_layer_idx is not None else None
        if self.ple_mod is not None:
            ng = self.ple_mod.ple_embedding
            self.ple_eos_id = int(ng.eos_token_id)
            self.ple_ngram_size = int(ng.ngram_size)
            self.ple_heads_per_ng = int(ng.heads_per_ngram)
            self.ple_mults = [int(x) for x in ng.layer_multipliers.tolist()]
            self.ple_vsizes = [int(x) for x in ng.ngram_heads_vocab_sizes.tolist()]
            self.ple_voffs = [int(x) for x in ng.ngram_heads_offsets.tolist()]
            self.ple_dim = int(self.cfg.ple_embed_dim)
            self.g_ple_emb = torch.empty((1, self.ple_dim), device=self.device, dtype=self.dtype)
        else:
            self.g_ple_emb = None

        # Pre-combine weights per layer for single-launch projections
        self._ab_weights: Dict[int, torch.Tensor] = {}
        self._qkvz_cat: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._se_gu_cat: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for li, lmod in enumerate(self.lm.layers):
            if hasattr(lmod, "linear_attn"):
                gdn = lmod.linear_attn
                self._ab_weights[li] = torch.cat(
                    [gdn.in_proj_b.weight.data, gdn.in_proj_a.weight.data], dim=0
                ).contiguous()
                if (
                    hasattr(gdn.in_proj_qkv, "q_pack") and hasattr(gdn.in_proj_z, "q_pack")
                    and gdn.in_proj_qkv.fmt == "p4_0" and gdn.in_proj_z.fmt == "p4_0"
                    and gdn.in_proj_qkv.bias is None and gdn.in_proj_z.bias is None
                    and gdn.in_proj_qkv.pcols == gdn.in_proj_z.pcols
                ):
                    self._qkvz_cat[li] = (
                        torch.cat([gdn.in_proj_qkv.q_pack, gdn.in_proj_z.q_pack], dim=0).contiguous(),
                        torch.cat([gdn.in_proj_qkv.d_f16, gdn.in_proj_z.d_f16], dim=0).contiguous(),
                    )
            if hasattr(lmod, "mlp") and hasattr(lmod.mlp, "shared_expert"):
                se = lmod.mlp.shared_expert
                if (
                    hasattr(se.gate_proj, "q_pack") and hasattr(se.up_proj, "q_pack")
                    and se.gate_proj.fmt == "p4_0" and se.up_proj.fmt == "p4_0"
                    and se.gate_proj.bias is None and se.up_proj.bias is None
                ):
                    self._se_gu_cat[li] = (
                        torch.cat([se.gate_proj.q_pack, se.up_proj.q_pack], dim=0).contiguous(),
                        torch.cat([se.gate_proj.d_f16, se.up_proj.d_f16], dim=0).contiguous(),
                    )

        # Pre-allocate fixed GPU I/O tensors for graph capture
        self.g_tok = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.g_cpos = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.g_rpos = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self.g_logits: Optional[torch.Tensor] = None
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.cur_pos: int = 0
        self.dyn_cache: Optional[Any] = None

    @staticmethod
    def can_use(model: nn.Module, stats: Dict[str, Any]) -> bool:
        if not (_HAS_TRITON and stats.get("cpu_layers", 1) == 0):
            return False
        dev = model.model.language_model.embed_tokens.q_pack.device
        return dev.type == "cuda"

    def _compute_ple_cpu(self, tok_id: int) -> torch.Tensor:
        self.cache.ple_token_history.append(int(tok_id))
        hist = self.cache.ple_token_history
        eos = self.ple_eos_id
        # Shift right ignoring EOS across last `ngram_size` tokens
        # In the latest contiguous non-EOS segment ending at len(hist)-1:
        t_cur = int(hist[-1])
        t_p1 = int(hist[-2]) if len(hist) >= 2 and hist[-2] != eos and t_cur != eos else eos
        t_p2 = (
            int(hist[-3])
            if (len(hist) >= 3 and hist[-3] != eos and hist[-2] != eos and t_cur != eos)
            else eos
        )
        shifts = (t_cur, t_p1, t_p2)
        m0, m1, m2 = self.ple_mults[0], self.ple_mults[1], self.ple_mults[2]
        hpg = self.ple_heads_per_ng
        ids_list: List[int] = []
        # Bigrams
        mix2 = (shifts[0] * m0) ^ (shifts[1] * m1)
        for j in range(hpg):
            ids_list.append((mix2 % self.ple_vsizes[j]) + self.ple_voffs[j])
        # Trigrams
        mix3 = mix2 ^ (shifts[2] * m2)
        for j in range(hpg, 2 * hpg):
            ids_list.append((mix3 % self.ple_vsizes[j]) + self.ple_voffs[j])
        idx_t = torch.tensor(ids_list, dtype=torch.long, device="cpu")
        emb = self.ple_mod.ple_embedding.ngram_embedding(idx_t).reshape(1, self.ple_dim)
        return emb.to(dtype=self.dtype)

    def _run_layer_t1(self, li: int, pass_idx: int, h4: torch.Tensor) -> torch.Tensor:
        lmod = self.lm.layers[li]
        hc_c = self.cfg.hc_count
        hs = self.cfg.hidden_size
        he = self.hip_ext

        if lmod.ple is not None and self.g_ple_emb is not None:
            p = lmod.ple
            ple_k = _fast_linear_t1(p.key_proj, self.g_ple_emb.reshape(-1), he)
            ple_kn = triton_grouped_rmsnorm_1p(ple_k.view(1, -1), p.norm_key.weight, hc_c, hs, p.norm_key.eps).view(hc_c, hs)
            ple_v = _fast_linear_t1(p.value_proj, self.g_ple_emb.reshape(-1), he).view(1, hs)
            h_qn = triton_grouped_rmsnorm_1p(h4.view(1, -1), p.norm_query.weight, hc_c, hs, p.norm_query.eps).view(hc_c, hs)
            gate = (ple_kn * h_qn).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(hs))
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gv = (torch.sigmoid(gate) * ple_v).reshape(1, hc_c * hs)
            gv_n = triton_grouped_rmsnorm_1p(gv, p.norm_conv.weight, hc_c, hs, p.norm_conv.eps)
            sc = triton_ple_dilated_conv_silu(gv_n, self.cache.ple_conv_state, p.conv1d.weight.squeeze(1))
            h4 = (h4.view(1, -1) + gv + sc.view(1, -1)).view(1, 1, hc_c * hs)

        # Attn / LinearAttn block + HyperConnection
        ahc = lmod.attn_hyper_connection
        use_hc_hip = (
            he is not None and hasattr(he, "hc_pre_hip")
            and getattr(ahc.input_mix_weight_down, "fmt", None) == "p4_0"
            and getattr(ahc.input_mix_weight_up, "fmt", None) == "p4_0"
            and hc_c == 4
        )
        if use_hc_hip:
            x_in, inj_a = he.hc_pre_hip(
                h4, ahc.hc_norm.weight,
                ahc.input_mix_weight_down.q_pack, ahc.input_mix_weight_down.d_f16,
                ahc.input_mix_weight_up.q_pack, ahc.input_mix_weight_up.d_f16,
                ahc.block_inject_weight.weight, float(ahc.hc_norm.eps),
            )
        else:
            normed_a = triton_grouped_rmsnorm_1p(h4, ahc.hc_norm.weight, hc_c, hs, ahc.hc_norm.eps)
            na1 = normed_a.reshape(-1)
            mix_d = _fast_linear_t1(ahc.input_mix_weight_down, na1, he)
            up_l = _fast_linear_t1(ahc.input_mix_weight_up, F.silu(mix_d * (1.0 / hc_c)), he)
            x_in = triton_hc_mix_mean(up_l, normed_a, hc_c, hs).reshape(-1)
            inj_a = F.linear(na1.view(1, -1), ahc.block_inject_weight.weight).reshape(-1)

        c_key = (pass_idx, li)
        if self.cache.layer_types[li] == "linear_attention":
            gdn = lmod.linear_attn
            use_gdn_hip = (
                he is not None and hasattr(he, "gdn_core_rmsnorm_hip")
                and gdn.conv1d.bias is None
                and gdn.head_k_dim == 128 and gdn.head_v_dim == 128
            )
            if use_gdn_hip:
                if li in self._qkvz_cat:
                    qp_qz, df_qz = self._qkvz_cat[li]
                    qkvz = he.gemv_t1_hip(x_in, qp_qz, df_qz, None, True, 0.0, False, False)
                    qkv_rows = gdn.in_proj_qkv.rows
                    qkv_raw, z1 = qkvz[:qkv_rows], qkvz[qkv_rows:]
                else:
                    qkv_raw = _fast_linear_t1(gdn.in_proj_qkv, x_in, he)
                    z1 = _fast_linear_t1(gdn.in_proj_z, x_in, he)
                qkv_conv = he.gdn_conv_update_silu_hip(qkv_raw, self.cache.conv_states[c_key][0], gdn.conv1d.weight.squeeze(1))
                ab = he.bf16_gemv_hip(x_in, self._ab_weights[li])
                core = he.gdn_core_rmsnorm_hip(
                    qkv_conv, z1, ab, gdn.A_log, gdn.dt_bias, self.cache.rec_states[c_key][0], gdn.norm.weight,
                    gdn.num_k_heads, gdn.num_v_heads, gdn.head_v_dim, float(gdn.norm.variance_epsilon),
                    bool(getattr(gdn.norm, "activation", "sigmoid") == "silu"),
                )
            else:
                qkv_raw = _fast_linear_t1(gdn.in_proj_qkv, x_in, he)
                qkv_conv = triton_conv1d_update_silu(qkv_raw, self.cache.conv_states[c_key], gdn.conv1d.weight.squeeze(1), gdn.conv1d.bias)
                z1 = _fast_linear_t1(gdn.in_proj_z, x_in, he)
                ab = F.linear(x_in, self._ab_weights[li])
                b1, a1 = ab[: gdn.num_v_heads], ab[gdn.num_v_heads :]
                core = triton_gated_delta_rmsnorm_gated(
                    qkv_conv, z1, b1, a1, gdn.A_log, gdn.dt_bias, self.cache.rec_states[c_key],
                    gdn.norm.weight, self.cache.tmp_o,
                    num_k_heads=gdn.num_k_heads, num_v_heads=gdn.num_v_heads,
                    head_dim=gdn.head_v_dim, rms_eps=gdn.norm.variance_epsilon,
                    use_silu=(getattr(gdn.norm, "activation", "sigmoid") == "silu"),
                )
            attn_out = _fast_linear_t1(gdn.out_proj, core.reshape(-1), he)
        else:
            sa = lmod.self_attn
            hd = sa.head_dim
            n_qh = self.cfg.num_attention_heads
            n_kvh = self.cfg.num_key_value_heads
            qg = _fast_linear_t1(sa.q_proj, x_in, he).view(n_qh, hd * 2)
            q_raw, gate = qg[:, :hd].contiguous(), qg[:, hd:].contiguous()
            k_raw = _fast_linear_t1(sa.k_proj, x_in, he).view(n_kvh, hd)
            v_raw = _fast_linear_t1(sa.v_proj, x_in, he).view(n_kvh, hd)

            q_norm = torch.empty_like(q_raw)
            k_norm = torch.empty_like(k_raw)
            _rmsnorm_head_1p_kernel[(n_qh,)](q_raw.reshape(-1), sa.q_norm.weight, q_norm.reshape(-1), N_HEADS=n_qh, EPS=float(sa.q_norm.eps), HD=hd, num_warps=4)
            _rmsnorm_head_1p_kernel[(n_kvh,)](k_raw.reshape(-1), sa.k_norm.weight, k_norm.reshape(-1), N_HEADS=n_kvh, EPS=float(sa.k_norm.eps), HD=hd, num_warps=4)

            q_rot = torch.empty_like(q_norm)
            gqa_out = torch.empty((n_qh * hd,), device=self.device, dtype=self.dtype)
            if self.cache.kv_cache == "p4":
                kq_buf = self.cache.k_q_bufs[c_key]
                kd_buf = self.cache.k_d_bufs[c_key]
                vq_buf = self.cache.v_q_bufs[c_key]
                vd_buf = self.cache.v_d_bufs[c_key]
                _kv_write_rope_kernel[(n_qh + n_kvh,)](
                    q_norm.reshape(-1), k_norm.reshape(-1), v_raw.reshape(-1),
                    self.cache.cos_table.reshape(-1), self.cache.sin_table.reshape(-1),
                    q_rot.reshape(-1), self.cache.k_rot_tmp.reshape(-1), v_raw.reshape(-1),
                    self.g_cpos, self.g_rpos, 1,
                    N_QH=n_qh, N_KVH=n_kvh, HD=hd, ROPE_DIM=self.cache.cos_table.shape[-1],
                    FLAT_K_ONLY=True, num_warps=4,
                )
                _kv_pair_quant_p4_kernel[(2 * n_kvh * (hd // 32),)](
                    self.cache.k_rot_tmp.reshape(-1), v_raw.reshape(-1),
                    kq_buf.reshape(-1), kd_buf.reshape(-1), vq_buf.reshape(-1), vd_buf.reshape(-1),
                    self.g_cpos, self.max_seq_len, N_KVH=n_kvh, HD=hd, num_warps=1,
                )
                _static_gqa_decode_p4_kernel[(n_qh,)](
                    q_rot.reshape(-1), kq_buf.reshape(-1), kd_buf.reshape(-1),
                    vq_buf.reshape(-1), vd_buf.reshape(-1),
                    self._p4_lo, self._p4_hi, gate.reshape(-1), gqa_out,
                    self.g_cpos, self.max_seq_len, sa.scaling,
                    KV_RATIO=n_qh // n_kvh, HD=hd, BLOCK_T=64, num_warps=4,
                )
            else:
                k_buf = self.cache.k_bufs[c_key]
                v_buf = self.cache.v_bufs[c_key]
                _kv_write_rope_kernel[(n_qh + n_kvh,)](
                    q_norm.reshape(-1), k_norm.reshape(-1), v_raw.reshape(-1),
                    self.cache.cos_table.reshape(-1), self.cache.sin_table.reshape(-1),
                    q_rot.reshape(-1), k_buf.reshape(-1), v_buf.reshape(-1),
                    self.g_cpos, self.g_rpos, self.max_seq_len,
                    N_QH=n_qh, N_KVH=n_kvh, HD=hd, ROPE_DIM=self.cache.cos_table.shape[-1],
                    FLAT_K_ONLY=False, num_warps=4,
                )
                _static_gqa_decode_kernel[(n_qh,)](
                    q_rot.reshape(-1), k_buf.reshape(-1), v_buf.reshape(-1),
                    gate.reshape(-1), gqa_out, self.g_cpos, self.max_seq_len, sa.scaling,
                    KV_RATIO=n_qh // n_kvh, HD=hd, BLOCK_T=64, num_warps=4,
                )
            attn_out = _fast_linear_t1(sa.o_proj, gqa_out, he)

        if use_hc_hip:
            h4 = he.hc_inject_hip(h4, attn_out, inj_a)
        else:
            h4 = triton_hc_inject(h4, attn_out, inj_a, hc_c, hs)

        # MoE + Shared Expert block + HyperConnection
        mhc = lmod.mlp_hyper_connection
        use_mhc_hip = (
            he is not None and hasattr(he, "hc_pre_hip")
            and getattr(mhc.input_mix_weight_down, "fmt", None) == "p4_0"
            and getattr(mhc.input_mix_weight_up, "fmt", None) == "p4_0"
            and hc_c == 4
        )
        if use_mhc_hip:
            mx_in, inj_m = he.hc_pre_hip(
                h4, mhc.hc_norm.weight,
                mhc.input_mix_weight_down.q_pack, mhc.input_mix_weight_down.d_f16,
                mhc.input_mix_weight_up.q_pack, mhc.input_mix_weight_up.d_f16,
                mhc.block_inject_weight.weight, float(mhc.hc_norm.eps),
            )
        else:
            normed_m = triton_grouped_rmsnorm_1p(h4, mhc.hc_norm.weight, hc_c, hs, mhc.hc_norm.eps)
            nm1 = normed_m.reshape(-1)
            mix_dm = _fast_linear_t1(mhc.input_mix_weight_down, nm1, he)
            up_lm = _fast_linear_t1(mhc.input_mix_weight_up, F.silu(mix_dm * (1.0 / hc_c)), he)
            mx_in = triton_hc_mix_mean(up_lm, normed_m, hc_c, hs).reshape(-1)
            inj_m = F.linear(nm1.view(1, -1), mhc.block_inject_weight.weight).reshape(-1)

        moe = lmod.mlp
        exp = moe.experts
        se = moe.shared_expert
        use_moe_hip = (
            he is not None and hasattr(he, "moe_router_topk_hip")
            and hasattr(exp, "gu_q") and li in self._se_gu_cat
            and getattr(se.down_proj, "fmt", None) == "p4_0"
            and se.down_proj.bias is None
            and self.cfg.num_experts <= 256
        )
        if use_moe_hip:
            r_idx, r_w_f32 = he.moe_router_topk_hip(mx_in, moe.gate.weight, int(moe.gate.top_k), bool(moe.gate.norm_topk_prob))
            e_out = he.moe_qwen4_t1_hip(
                mx_in, exp.gu_q, exp.gu_d, exp.dn_q, exp.dn_d,
                r_idx[0], r_w_f32, exp.intermediate_dim, exp.fmt == "p4_0", exp.dn_fmt == "p4_0",
            ).reshape(-1)
            gu_qp, gu_df = self._se_gu_cat[li]
            h_se, se_gate = he.se_gu_silu_gate_hip(mx_in, gu_qp, gu_df, moe.shared_expert_gate.weight, se.gate_proj.rows)
            mlp_out = he.se_down_add_hip(h_se, se.down_proj.q_pack, se.down_proj.d_f16, e_out, se_gate)
        else:
            r_logits = F.linear(mx_in.view(1, -1), moe.gate.weight)
            r_probs = F.softmax(r_logits, dtype=torch.float32, dim=-1)
            r_w, r_idx = torch.topk(r_probs, moe.gate.top_k, dim=-1)
            if moe.gate.norm_topk_prob:
                r_w = r_w / r_w.sum(dim=-1, keepdim=True)
            e_out = moe.experts(mx_in.view(1, -1), r_idx, r_w.to(r_logits.dtype)).reshape(-1)
            sg = _fast_linear_t1(se.gate_proj, mx_in, he)
            su = _fast_linear_t1(se.up_proj, mx_in, he)
            sd = _fast_linear_t1(se.down_proj, F.silu(sg) * su, he)
            se_gate = torch.sigmoid(F.linear(mx_in.view(1, -1), moe.shared_expert_gate.weight).reshape(-1))
            mlp_out = e_out + sd * se_gate

        if use_mhc_hip:
            return he.hc_inject_hip(h4, mlp_out, inj_m)
        return triton_hc_inject(h4, mlp_out, inj_m, hc_c, hs)

    def _step_core_gpu(self) -> torch.Tensor:
        hs = self.cfg.hidden_size
        hc_c = self.cfg.hc_count
        he = self.hip_ext

        emb = self.lm.embed_tokens(self.g_tok)  # [1, 2048]
        h4 = emb.reshape(1, 1, hs).repeat(1, 1, hc_c)

        ad = getattr(self.lm, "_prime_loop_adapter", None)
        if self.num_passes > 1 and ad is not None:
            cs, ce = ad.core_start, ad.core_end
            for li in range(0, cs):
                h4 = self._run_layer_t1(li, 0, h4)
            anchor = h4
            for li in range(cs, ce):
                h4 = self._run_layer_t1(li, 0, h4)
            s_0 = h4
            s_prev = s_0
            s_penult = s_0
            for p_idx in range(1, self.num_passes):
                h_p = ad.apply_workspace_entry(p_idx, anchor, s_prev)
                for li in range(cs, ce):
                    h_p = ad.apply_mixer(p_idx, li, h_p, s_prev)
                    h_p = self._run_layer_t1(li, p_idx, h_p)
                s_penult = s_prev
                s_prev = h_p
            s_ref = s_0 if ad.loop_cd_ref == "first" else s_penult
            h4 = ad.apply_loop_cd(s_prev, s_ref, omega=self.loop_cd_omega, num_passes=self.num_passes)
            for li in range(ce, self.cfg.num_hidden_layers):
                h4 = self._run_layer_t1(li, 0, h4)
        else:
            for li in range(self.cfg.num_hidden_layers):
                h4 = self._run_layer_t1(li, 0, h4)

        hcm = self.lm.hyper_connection_mixer
        normed_f = triton_grouped_rmsnorm_1p(h4, hcm.hc_norm.weight, hc_c, hs, hcm.hc_norm.eps)
        nf1 = normed_f.reshape(-1)
        mix_df = _fast_linear_t1(hcm.input_mix_weight_down, nf1, he)
        up_lf = _fast_linear_t1(hcm.input_mix_weight_up, F.silu(mix_df * (1.0 / hc_c)), he)
        final_h = triton_hc_mix_mean(up_lf, normed_f, hc_c, hs).reshape(-1)
        logits = _fast_linear_t1(self.model.lm_head, final_h, he)
        return logits.view(1, 1, -1)

    def ensure_captured(self) -> None:
        if self.graph is not None:
            return
        # Save state while warming up 2 dummy steps on current cache? Better: save scratch or capture BEFORE prefill!
        # Since static buffers start zeroed during capture warmup (and prefill overwrites them), capturing before first prefill
        # keeps all real prefill state 100% clean!
        with torch.no_grad():
            if self.g_ple_emb is not None:
                self.g_ple_emb.zero_()
            self.g_tok.fill_(1)
            self.g_cpos.fill_(0)
            self.g_rpos.fill_(0)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._step_core_gpu()
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.g_logits = self._step_core_gpu()
            self.graph = g
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def prefill(self, inputs: Dict[str, Any]) -> Tuple[torch.Tensor, int]:
        from transformers.cache_utils import DynamicCache

        self.ensure_captured()
        dc = DynamicCache(config=self.cfg)
        prompt_ids = inputs["input_ids"][0].tolist()
        out = self.model(**inputs, cache=dc, use_cache=True, logits_to_keep=1)
        rope_delta = 0
        rd = getattr(self.model.model, "rope_deltas", None)
        if rd is not None:
            rope_delta = int(rd.reshape(-1)[0].item())
        self.dyn_cache = dc
        self.cur_pos = len(prompt_ids)
        self.cache.load_from_dynamic_cache(dc, prompt_ids, rope_delta=rope_delta)
        return out.logits[:, -1:].clone(), len(prompt_ids)

    @torch.no_grad()
    def step(self, token_id: int) -> torch.Tensor:
        if self.cur_pos >= self.max_seq_len:
            raise RuntimeError(f"cur_pos={self.cur_pos} >= max_seq_len={self.max_seq_len}")
        if self.g_ple_emb is not None:
            ple_cpu = self._compute_ple_cpu(token_id)
            self.g_ple_emb.copy_(ple_cpu, non_blocking=True)
        self.g_tok.fill_(int(token_id))
        self.g_cpos.fill_(int(self.cur_pos))
        self.g_rpos.fill_(int(self.cur_pos + self.cache.rope_delta))
        self.graph.replay()
        self.cur_pos += 1
        return self.g_logits
