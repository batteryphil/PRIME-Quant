# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Standalone Cross-Platform PRIME-Quant Runtime (`CUDA` / `ROCm` / `Apple MPS` / `CPU + SIMD`)
=============================================================================================
Zero-dependency portable runtime for `Qwen4-35B-A3B` PRIME-Quant (`P4_G32` / `P2_G32` / `Q2_G32`)
sharded checkpoints (`prime_index.json`):

- **AMD ROCm:** Optional RDNA4 HIP C++ accelerator -> Triton fused GEMV/MoE -> PyTorch fallback
- **NVIDIA CUDA:** Triton fused GEMV/MoE -> PyTorch fallback
- **Apple Silicon MPS:** Vectorized PyTorch LUT unpack (`0 MB` CPU-offloaded 20B PLE)
- **CPU (x86_64 AVX-512/AVX2, ARM64 NEON):** Optional OpenMP + C99 SIMD (`--cpu-simd`) or pure PyTorch
- **VRAM Auto-Fit (`device="auto"`):** Automatically keeps the 20B PLE n-gram table on CPU
  (`0 MB` VRAM) and spills overflow decoder layers to CPU when GPU VRAM < non-PLE footprint.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

P2_LUT_LIST: List[float] = [-23.0, -7.0, 5.0, 17.0]
P4_LUT_LIST: List[float] = [
    -127.0, -101.0, -80.0, -62.0, -46.0, -33.0, -21.0, -10.0,
    0.0, 10.0, 21.0, 33.0, 46.0, 62.0, 80.0, 101.0,
]

_BYTE_LUT_CACHE: Dict[Tuple[torch.device, torch.dtype, str], torch.Tensor] = {}
_TRITON_LUT_CACHE: Dict[Tuple[torch.device, str], torch.Tensor] = {}
_CPU_SIMD_LIB: Optional[ctypes.CDLL] = None
_CPU_SIMD_TRIED: bool = False

try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _unpack_p4_g32_triton(qp_ptr, df_ptr, lut_ptr, out_ptr, n_blocks, BLOCK_B: _tl.constexpr):
        pid = _tl.program_id(0)
        b = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        b_mask = b < n_blocks
        scale = _tl.load(df_ptr + b, mask=b_mask, other=0.0).to(_tl.float32)
        offs16 = _tl.arange(0, 16)
        packed = _tl.load(qp_ptr + b[:, None] * 16 + offs16[None, :], mask=b_mask[:, None], other=0).to(_tl.int32)
        v_lo = _tl.load(lut_ptr + (packed & 0x0F)) * scale[:, None]
        v_hi = _tl.load(lut_ptr + ((packed >> 4) & 0x0F)) * scale[:, None]
        v_full = _tl.interleave(v_lo, v_hi).to(out_ptr.dtype.element_ty)
        offs32 = _tl.arange(0, 32)
        _tl.store(out_ptr + b[:, None] * 32 + offs32[None, :], v_full, mask=b_mask[:, None])

    @_triton.jit
    def _unpack_p2_g32_triton(qp_ptr, df_ptr, lut_ptr, out_ptr, n_blocks, BLOCK_B: _tl.constexpr):
        pid = _tl.program_id(0)
        b = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        b_mask = b < n_blocks
        scale = _tl.load(df_ptr + b, mask=b_mask, other=0.0).to(_tl.float32)
        offs8 = _tl.arange(0, 8)
        packed = _tl.load(qp_ptr + b[:, None] * 8 + offs8[None, :], mask=b_mask[:, None], other=0).to(_tl.int32)
        c0 = _tl.load(lut_ptr + (packed & 0x03)) * scale[:, None]
        c1 = _tl.load(lut_ptr + ((packed >> 2) & 0x03)) * scale[:, None]
        c2 = _tl.load(lut_ptr + ((packed >> 4) & 0x03)) * scale[:, None]
        c3 = _tl.load(lut_ptr + ((packed >> 6) & 0x03)) * scale[:, None]
        v_full = _tl.interleave(_tl.interleave(c0, c2), _tl.interleave(c1, c3)).to(out_ptr.dtype.element_ty)
        offs32 = _tl.arange(0, 32)
        _tl.store(out_ptr + b[:, None] * 32 + offs32[None, :], v_full, mask=b_mask[:, None])

    @_triton.jit
    def _unpack_q2_g32_triton(qp_ptr, df_ptr, out_ptr, n_blocks, BLOCK_B: _tl.constexpr):
        pid = _tl.program_id(0)
        b = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        b_mask = b < n_blocks
        scale = _tl.load(df_ptr + b, mask=b_mask, other=0.0).to(_tl.float32)
        offs8 = _tl.arange(0, 8)
        packed = _tl.load(qp_ptr + b[:, None] * 8 + offs8[None, :], mask=b_mask[:, None], other=0).to(_tl.int32)
        c0 = ((packed & 0x03) - 2).to(_tl.float32) * scale[:, None]
        c1 = (((packed >> 2) & 0x03) - 2).to(_tl.float32) * scale[:, None]
        c2 = (((packed >> 4) & 0x03) - 2).to(_tl.float32) * scale[:, None]
        c3 = (((packed >> 6) & 0x03) - 2).to(_tl.float32) * scale[:, None]
        v_full = _tl.interleave(_tl.interleave(c0, c2), _tl.interleave(c1, c3)).to(out_ptr.dtype.element_ty)
        offs32 = _tl.arange(0, 32)
        _tl.store(out_ptr + b[:, None] * 32 + offs32[None, :], v_full, mask=b_mask[:, None])

    @_triton.jit
    def _gemv_2bit_g32_triton(
        x_ptr, qp_ptr, df_ptr, lut_ptr, bias_ptr, e_ids_ptr, out_ptr,
        rows, cols_real, pack_cols, n_groups, num_experts, stride_qe, stride_de, stride_xk,
        IS_MOE: _tl.constexpr, HAS_BIAS: _tl.constexpr, BLOCK_R: _tl.constexpr, GROUPS_K: _tl.constexpr,
    ):
        pid_r = _tl.program_id(0)
        r = pid_r * BLOCK_R + _tl.arange(0, BLOCK_R)
        r_mask = r < rows
        r_i64 = r.to(_tl.int64)
        if IS_MOE:
            pid_k = _tl.program_id(1)
            e_idx = _tl.minimum(_tl.maximum(_tl.load(e_ids_ptr + pid_k).to(_tl.int64), 0), num_experts - 1)
            qp_base, df_base = e_idx * stride_qe, e_idx * stride_de
            x_base, out_base = pid_k.to(_tl.int64) * stride_xk, pid_k.to(_tl.int64) * rows
        else:
            qp_base = _tl.cast(0, _tl.int64)
            df_base = _tl.cast(0, _tl.int64)
            x_base = _tl.cast(0, _tl.int64)
            out_base = _tl.cast(0, _tl.int64)

        acc = _tl.zeros((BLOCK_R,), dtype=_tl.float32)
        g_offs, b_offs, x_offs = _tl.arange(0, GROUPS_K), _tl.arange(0, GROUPS_K * 8), _tl.arange(0, GROUPS_K * 32)
        for g0 in range(0, n_groups, GROUPS_K):
            g = g0 + g_offs
            scale = _tl.load(df_ptr + df_base + r_i64[:, None] * n_groups + g[None, :], mask=r_mask[:, None] & (g < n_groups)[None, :], other=0.0).to(_tl.float32)
            xc = g0 * 32 + x_offs
            xv = _tl.load(x_ptr + x_base + xc, mask=xc < cols_real, other=0.0).to(_tl.float32)
            xe, xo = _tl.split(xv.reshape(GROUPS_K * 16, 2))
            x0, x2 = _tl.split(xe.reshape(GROUPS_K * 8, 2))
            x1, x3 = _tl.split(xo.reshape(GROUPS_K * 8, 2))
            kb = g0 * 8 + b_offs
            packed = _tl.load(qp_ptr + qp_base + r_i64[:, None] * pack_cols + kb[None, :], mask=r_mask[:, None] & (kb < pack_cols)[None, :], other=0).to(_tl.int32)
            dot = (
                _tl.load(lut_ptr + (packed & 3)) * x0[None, :]
                + _tl.load(lut_ptr + ((packed >> 2) & 3)) * x1[None, :]
                + _tl.load(lut_ptr + ((packed >> 4) & 3)) * x2[None, :]
                + _tl.load(lut_ptr + ((packed >> 6) & 3)) * x3[None, :]
            ).reshape(BLOCK_R, GROUPS_K, 8)
            acc += _tl.sum(_tl.sum(dot, axis=2) * scale, axis=1)
        if HAS_BIAS:
            acc += _tl.load(bias_ptr + r, mask=r_mask, other=0.0).to(_tl.float32)
        _tl.store(out_ptr + out_base + r_i64, acc.to(out_ptr.dtype.element_ty), mask=r_mask)

    @_triton.jit
    def _gemv_p4_g32_triton(
        x_ptr, qp_ptr, df_ptr, lut_ptr, bias_ptr, e_ids_ptr, out_ptr,
        rows, cols_real, pack_cols, n_groups, num_experts, stride_qe, stride_de, stride_xk,
        IS_MOE: _tl.constexpr, HAS_BIAS: _tl.constexpr, BLOCK_R: _tl.constexpr, GROUPS_K: _tl.constexpr,
    ):
        pid_r = _tl.program_id(0)
        r = pid_r * BLOCK_R + _tl.arange(0, BLOCK_R)
        r_mask = r < rows
        r_i64 = r.to(_tl.int64)
        if IS_MOE:
            pid_k = _tl.program_id(1)
            e_idx = _tl.minimum(_tl.maximum(_tl.load(e_ids_ptr + pid_k).to(_tl.int64), 0), num_experts - 1)
            qp_base, df_base = e_idx * stride_qe, e_idx * stride_de
            x_base, out_base = pid_k.to(_tl.int64) * stride_xk, pid_k.to(_tl.int64) * rows
        else:
            qp_base = _tl.cast(0, _tl.int64)
            df_base = _tl.cast(0, _tl.int64)
            x_base = _tl.cast(0, _tl.int64)
            out_base = _tl.cast(0, _tl.int64)

        acc = _tl.zeros((BLOCK_R,), dtype=_tl.float32)
        g_offs, b_offs, x_offs = _tl.arange(0, GROUPS_K), _tl.arange(0, GROUPS_K * 16), _tl.arange(0, GROUPS_K * 32)
        for g0 in range(0, n_groups, GROUPS_K):
            g = g0 + g_offs
            scale = _tl.load(df_ptr + df_base + r_i64[:, None] * n_groups + g[None, :], mask=r_mask[:, None] & (g < n_groups)[None, :], other=0.0).to(_tl.float32)
            xc = g0 * 32 + x_offs
            xv = _tl.load(x_ptr + x_base + xc, mask=xc < cols_real, other=0.0).to(_tl.float32)
            x0, x1 = _tl.split(xv.reshape(GROUPS_K * 16, 2))
            kb = g0 * 16 + b_offs
            packed = _tl.load(qp_ptr + qp_base + r_i64[:, None] * pack_cols + kb[None, :], mask=r_mask[:, None] & (kb < pack_cols)[None, :], other=0).to(_tl.int32)
            dot = (_tl.load(lut_ptr + (packed & 0x0F)) * x0[None, :] + _tl.load(lut_ptr + ((packed >> 4) & 0x0F)) * x1[None, :]).reshape(BLOCK_R, GROUPS_K, 16)
            acc += _tl.sum(_tl.sum(dot, axis=2) * scale, axis=1)
        if HAS_BIAS:
            acc += _tl.load(bias_ptr + r, mask=r_mask, other=0.0).to(_tl.float32)
        _tl.store(out_ptr + out_base + r_i64, acc.to(out_ptr.dtype.element_ty), mask=r_mask)

    @_triton.jit
    def _moe_gu_act_2bit_triton(
        x_ptr, qp_ptr, df_ptr, lut_ptr, e_ids_ptr, out_ptr,
        I_dim, cols_real, pack_cols, n_groups, num_experts, stride_qe, stride_de,
        BLOCK_R: _tl.constexpr, GROUPS_K: _tl.constexpr,
    ):
        pid_r, pid_k = _tl.program_id(0), _tl.program_id(1)
        r = pid_r * BLOCK_R + _tl.arange(0, BLOCK_R)
        rm = r < I_dim
        rg, ru = r.to(_tl.int64), (r + I_dim).to(_tl.int64)
        e_idx = _tl.minimum(_tl.maximum(_tl.load(e_ids_ptr + pid_k).to(_tl.int64), 0), num_experts - 1)
        qp_base, df_base = e_idx * stride_qe, e_idx * stride_de
        acc_g, acc_u = _tl.zeros((BLOCK_R,), dtype=_tl.float32), _tl.zeros((BLOCK_R,), dtype=_tl.float32)
        g_offs, b_offs, x_offs = _tl.arange(0, GROUPS_K), _tl.arange(0, GROUPS_K * 8), _tl.arange(0, GROUPS_K * 32)
        for g0 in range(0, n_groups, GROUPS_K):
            g = g0 + g_offs
            gm = g < n_groups
            sg = _tl.load(df_ptr + df_base + rg[:, None] * n_groups + g[None, :], mask=rm[:, None] & gm[None, :], other=0.0).to(_tl.float32)
            su = _tl.load(df_ptr + df_base + ru[:, None] * n_groups + g[None, :], mask=rm[:, None] & gm[None, :], other=0.0).to(_tl.float32)
            xc = g0 * 32 + x_offs
            xv = _tl.load(x_ptr + xc, mask=xc < cols_real, other=0.0).to(_tl.float32)
            xe, xo = _tl.split(xv.reshape(GROUPS_K * 16, 2))
            x0, x2 = _tl.split(xe.reshape(GROUPS_K * 8, 2))
            x1, x3 = _tl.split(xo.reshape(GROUPS_K * 8, 2))
            kb = g0 * 8 + b_offs
            kbm = kb < pack_cols
            pg = _tl.load(qp_ptr + qp_base + rg[:, None] * pack_cols + kb[None, :], mask=rm[:, None] & kbm[None, :], other=0).to(_tl.int32)
            pu = _tl.load(qp_ptr + qp_base + ru[:, None] * pack_cols + kb[None, :], mask=rm[:, None] & kbm[None, :], other=0).to(_tl.int32)
            dg = (_tl.load(lut_ptr + (pg & 3)) * x0[None, :] + _tl.load(lut_ptr + ((pg >> 2) & 3)) * x1[None, :] + _tl.load(lut_ptr + ((pg >> 4) & 3)) * x2[None, :] + _tl.load(lut_ptr + ((pg >> 6) & 3)) * x3[None, :]).reshape(BLOCK_R, GROUPS_K, 8)
            du = (_tl.load(lut_ptr + (pu & 3)) * x0[None, :] + _tl.load(lut_ptr + ((pu >> 2) & 3)) * x1[None, :] + _tl.load(lut_ptr + ((pu >> 4) & 3)) * x2[None, :] + _tl.load(lut_ptr + ((pu >> 6) & 3)) * x3[None, :]).reshape(BLOCK_R, GROUPS_K, 8)
            acc_g += _tl.sum(_tl.sum(dg, axis=2) * sg, axis=1)
            acc_u += _tl.sum(_tl.sum(du, axis=2) * su, axis=1)
        res = acc_g * _tl.sigmoid(acc_g) * acc_u
        _tl.store(out_ptr + pid_k.to(_tl.int64) * I_dim + rg, res.to(out_ptr.dtype.element_ty), mask=rm)

    @_triton.jit
    def _moe_gu_act_p4_triton(
        x_ptr, qp_ptr, df_ptr, lut_ptr, e_ids_ptr, out_ptr,
        I_dim, cols_real, pack_cols, n_groups, num_experts, stride_qe, stride_de,
        BLOCK_R: _tl.constexpr, GROUPS_K: _tl.constexpr,
    ):
        pid_r, pid_k = _tl.program_id(0), _tl.program_id(1)
        r = pid_r * BLOCK_R + _tl.arange(0, BLOCK_R)
        rm = r < I_dim
        rg, ru = r.to(_tl.int64), (r + I_dim).to(_tl.int64)
        e_idx = _tl.minimum(_tl.maximum(_tl.load(e_ids_ptr + pid_k).to(_tl.int64), 0), num_experts - 1)
        qp_base, df_base = e_idx * stride_qe, e_idx * stride_de
        acc_g, acc_u = _tl.zeros((BLOCK_R,), dtype=_tl.float32), _tl.zeros((BLOCK_R,), dtype=_tl.float32)
        g_offs, b_offs, x_offs = _tl.arange(0, GROUPS_K), _tl.arange(0, GROUPS_K * 16), _tl.arange(0, GROUPS_K * 32)
        for g0 in range(0, n_groups, GROUPS_K):
            g = g0 + g_offs
            gm = g < n_groups
            sg = _tl.load(df_ptr + df_base + rg[:, None] * n_groups + g[None, :], mask=rm[:, None] & gm[None, :], other=0.0).to(_tl.float32)
            su = _tl.load(df_ptr + df_base + ru[:, None] * n_groups + g[None, :], mask=rm[:, None] & gm[None, :], other=0.0).to(_tl.float32)
            xc = g0 * 32 + x_offs
            xv = _tl.load(x_ptr + xc, mask=xc < cols_real, other=0.0).to(_tl.float32)
            x0, x1 = _tl.split(xv.reshape(GROUPS_K * 16, 2))
            kb = g0 * 16 + b_offs
            kbm = kb < pack_cols
            pg = _tl.load(qp_ptr + qp_base + rg[:, None] * pack_cols + kb[None, :], mask=rm[:, None] & kbm[None, :], other=0).to(_tl.int32)
            pu = _tl.load(qp_ptr + qp_base + ru[:, None] * pack_cols + kb[None, :], mask=rm[:, None] & kbm[None, :], other=0).to(_tl.int32)
            dg = (_tl.load(lut_ptr + (pg & 0x0F)) * x0[None, :] + _tl.load(lut_ptr + ((pg >> 4) & 0x0F)) * x1[None, :]).reshape(BLOCK_R, GROUPS_K, 16)
            du = (_tl.load(lut_ptr + (pu & 0x0F)) * x0[None, :] + _tl.load(lut_ptr + ((pu >> 4) & 0x0F)) * x1[None, :]).reshape(BLOCK_R, GROUPS_K, 16)
            acc_g += _tl.sum(_tl.sum(dg, axis=2) * sg, axis=1)
            acc_u += _tl.sum(_tl.sum(du, axis=2) * su, axis=1)
        res = acc_g * _tl.sigmoid(acc_g) * acc_u
        _tl.store(out_ptr + pid_k.to(_tl.int64) * I_dim + rg, res.to(out_ptr.dtype.element_ty), mask=rm)

    @_triton.jit
    def _moe_dn_weighted_triton(
        x_ptr, qp_ptr, df_ptr, lut_ptr, e_ids_ptr, w_tok_ptr, out_ptr,
        rows, cols_real, pack_cols, n_groups, num_experts, stride_qe, stride_de, stride_xk,
        IS_P4: _tl.constexpr, K_EXP: _tl.constexpr, BLOCK_R: _tl.constexpr, GROUPS_K: _tl.constexpr,
    ):
        pid_r = _tl.program_id(0)
        r = pid_r * BLOCK_R + _tl.arange(0, BLOCK_R)
        rm = r < rows
        r_i64 = r.to(_tl.int64)
        acc = _tl.zeros((BLOCK_R,), dtype=_tl.float32)
        g_offs = _tl.arange(0, GROUPS_K)
        x_offs = _tl.arange(0, GROUPS_K * 32)
        b_offs = _tl.arange(0, GROUPS_K * (16 if IS_P4 else 8))
        for k in range(0, K_EXP):
            e_raw = _tl.load(e_ids_ptr + k).to(_tl.int64)
            ok = (e_raw >= 0) & (e_raw < num_experts)
            e_idx = _tl.minimum(_tl.maximum(e_raw, 0), num_experts - 1)
            wk = _tl.where(ok, _tl.load(w_tok_ptr + k).to(_tl.float32), 0.0)
            qp_base, df_base = e_idx * stride_qe, e_idx * stride_de
            x_base = _tl.cast(k, _tl.int64) * stride_xk
            e_acc = _tl.zeros((BLOCK_R,), dtype=_tl.float32)
            for g0 in range(0, n_groups, GROUPS_K):
                g = g0 + g_offs
                gm = g < n_groups
                scale = _tl.load(df_ptr + df_base + r_i64[:, None] * n_groups + g[None, :], mask=rm[:, None] & gm[None, :], other=0.0).to(_tl.float32)
                xc = g0 * 32 + x_offs
                xv = _tl.load(x_ptr + x_base + xc, mask=xc < cols_real, other=0.0).to(_tl.float32)
                kb = g0 * (16 if IS_P4 else 8) + b_offs
                pk = _tl.load(qp_ptr + qp_base + r_i64[:, None] * pack_cols + kb[None, :], mask=rm[:, None] & (kb < pack_cols)[None, :], other=0).to(_tl.int32)
                if IS_P4:
                    x0, x1 = _tl.split(xv.reshape(GROUPS_K * 16, 2))
                    dot = (_tl.load(lut_ptr + (pk & 0x0F)) * x0[None, :] + _tl.load(lut_ptr + ((pk >> 4) & 0x0F)) * x1[None, :]).reshape(BLOCK_R, GROUPS_K, 16)
                else:
                    xe, xo = _tl.split(xv.reshape(GROUPS_K * 16, 2))
                    x0, x2 = _tl.split(xe.reshape(GROUPS_K * 8, 2))
                    x1, x3 = _tl.split(xo.reshape(GROUPS_K * 8, 2))
                    dot = (
                        _tl.load(lut_ptr + (pk & 3)) * x0[None, :]
                        + _tl.load(lut_ptr + ((pk >> 2) & 3)) * x1[None, :]
                        + _tl.load(lut_ptr + ((pk >> 4) & 3)) * x2[None, :]
                        + _tl.load(lut_ptr + ((pk >> 6) & 3)) * x3[None, :]
                    ).reshape(BLOCK_R, GROUPS_K, 8)
                e_acc += _tl.sum(_tl.sum(dot, axis=2) * scale, axis=1)
            acc += wk * e_acc
        _tl.store(out_ptr + r_i64, acc.to(out_ptr.dtype.element_ty), mask=rm)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


_C_SHIM_SRC = r"""
#include "prime_simd_cpu.h"
#include <stdlib.h>
#include <math.h>

static void pq_internal_gemv(
    const uint8_t *q_pack, const uint16_t *d_f16, const float *x,
    float *y, uint32_t rows, uint32_t cols, int is_p4)
{
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    uint32_t n_blk = cols >> 5;
    int8_t  *xp_buf = (int8_t  *)malloc((size_t)cols);
    float   *sc_buf = (float   *)malloc((size_t)n_blk * sizeof(float));
    int32_t *s23    = (int32_t *)malloc((size_t)n_blk * sizeof(int32_t));
    pq_q8_g32_t xq;
    xq.xp2 = is_p4 ? NULL : xp_buf;
    xq.xp4 = is_p4 ? xp_buf : NULL;
    xq.x_sc = sc_buf;
    xq.x_sum23 = s23;
    pq_quant_x_q8_g32(x, cols, &xq);
    if (is_p4) pq_gemv_p4_g32_q8(q_pack, d_f16, &xq, y, rows);
    else       pq_gemv_p2_g32_q8(q_pack, d_f16, &xq, y, rows);
    free(xp_buf); free(sc_buf); free(s23);
#else
    size_t q_stride = is_p4 ? (size_t)(cols >> 1) : (size_t)(cols >> 2);
    size_t d_stride = (size_t)(cols >> 5);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (uint32_t r = 0; r < rows; r++) {
        y[r] = is_p4
            ? pq_dot_p4_g32_f32(q_pack + (size_t)r * q_stride, d_f16 + (size_t)r * d_stride, x, cols)
            : pq_dot_p2_g32_f32(q_pack + (size_t)r * q_stride, d_f16 + (size_t)r * d_stride, x, cols);
    }
#endif
}

void pq_cpu_gemv_f32(
    const uint8_t *q_pack, const uint16_t *d_f16, const float *x,
    float *y, uint32_t rows, uint32_t cols, int is_p4)
{
    pq_internal_gemv(q_pack, d_f16, x, y, rows, cols, is_p4);
}

void pq_cpu_moe_decode_f32(
    const uint8_t *gu_q, const uint16_t *gu_d,
    const uint8_t *dn_q, const uint16_t *dn_d,
    const int64_t *e_ids, const float *e_w,
    const float *x, float *out,
    uint32_t k_exp, uint32_t num_experts, uint32_t h_dim, uint32_t inter_dim,
    int is_p4_gu, int is_p4_dn)
{
    size_t gu_q_e = (size_t)(2u * inter_dim) * (is_p4_gu ? (h_dim >> 1) : (h_dim >> 2));
    size_t gu_d_e = (size_t)(2u * inter_dim) * (h_dim >> 5);
    size_t dn_q_e = (size_t)h_dim * (is_p4_dn ? (inter_dim >> 1) : (inter_dim >> 2));
    size_t dn_d_e = (size_t)h_dim * (inter_dim >> 5);

    float *gu_buf  = (float *)malloc((size_t)(2u * inter_dim) * sizeof(float));
    float *mid_buf = (float *)malloc((size_t)inter_dim * sizeof(float));
    float *dn_buf  = (float *)malloc((size_t)h_dim * sizeof(float));
    for (uint32_t i = 0; i < h_dim; i++) out[i] = 0.0f;

    for (uint32_t k = 0; k < k_exp; k++) {
        int64_t ei = e_ids[k];
        if (ei < 0 || ei >= (int64_t)num_experts) continue;
        float w = e_w[k];
        pq_internal_gemv(gu_q + (size_t)ei * gu_q_e, gu_d + (size_t)ei * gu_d_e, x, gu_buf, 2u * inter_dim, h_dim, is_p4_gu);
        for (uint32_t j = 0; j < inter_dim; j++) {
            float g = gu_buf[j];
            mid_buf[j] = (g / (1.0f + expf(-g))) * gu_buf[inter_dim + j];
        }
        pq_internal_gemv(dn_q + (size_t)ei * dn_q_e, dn_d + (size_t)ei * dn_d_e, mid_buf, dn_buf, h_dim, inter_dim, is_p4_dn);
        for (uint32_t i = 0; i < h_dim; i++) out[i] += w * dn_buf[i];
    }
    free(gu_buf); free(mid_buf); free(dn_buf);
}
"""


def _get_cpu_simd_lib(enable: bool = False) -> Optional[ctypes.CDLL]:
    global _CPU_SIMD_LIB, _CPU_SIMD_TRIED
    if not enable:
        return None
    if _CPU_SIMD_TRIED:
        return _CPU_SIMD_LIB
    _CPU_SIMD_TRIED = True
    here = os.path.dirname(os.path.abspath(__file__))
    hdr = os.path.join(here, "prime_simd_cpu.h")
    if not os.path.exists(hdr):
        return None
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        return None
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "prime_quant_cpu")
    os.makedirs(cache_dir, exist_ok=True)
    arch = platform.machine()
    so_path = os.path.join(cache_dir, f"pq_simd_runtime_{arch}_v1.so")
    if not os.path.exists(so_path):
        c_path = os.path.join(cache_dir, f"pq_simd_runtime_{arch}_v1.c")
        with open(c_path, "w") as f:
            f.write(_C_SHIM_SRC)
        base_flags = [cc, "-O3", "-shared", "-fPIC", f"-I{here}", c_path, "-o", so_path, "-lm"]
        attempts = [
            base_flags + ["-march=native", "-fopenmp"],
            base_flags + ["-fopenmp"],
            base_flags + ["-march=native"],
            base_flags,
        ]
        compiled = False
        for cmd in attempts:
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0 and os.path.exists(so_path):
                compiled = True
                break
        if not compiled:
            return None
    try:
        lib = ctypes.CDLL(so_path)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_int64)
        lib.pq_cpu_gemv_f32.argtypes = [u8p, u16p, f32p, f32p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
        lib.pq_cpu_moe_decode_f32.argtypes = [
            u8p, u16p, u8p, u16p, i64p, f32p, f32p, f32p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ]
        _CPU_SIMD_LIB = lib
    except Exception:
        _CPU_SIMD_LIB = None
    return _CPU_SIMD_LIB


def _get_hip_rdna4_cached():
    if getattr(torch.version, "hip", None) is None:
        return None
    try:
        from prime_qwen4_hip import get_qwen4_hip_ext
        ext = get_qwen4_hip_ext()
        if ext is not None:
            return ext
    except Exception:
        pass
    try:
        from prime_quant.hip_rdna4 import get_hip_rdna4_ext
        return get_hip_rdna4_ext()
    except Exception:
        return None


def _get_triton_lut(device: torch.device, fmt: str) -> torch.Tensor:
    key = (device, fmt)
    lut = _TRITON_LUT_CACHE.get(key)
    if lut is None:
        vals = P4_LUT_LIST if fmt == "p4_0" else (P2_LUT_LIST if fmt == "p2_0" else [-2.0, -1.0, 0.0, 1.0])
        lut = torch.tensor(vals, device=device, dtype=torch.float32).contiguous()
        _TRITON_LUT_CACHE[key] = lut
    return lut


def _get_byte_lut(device: torch.device, dtype: torch.dtype, fmt: str) -> torch.Tensor:
    key = (device, dtype, fmt)
    lut = _BYTE_LUT_CACHE.get(key)
    if lut is None:
        idx = torch.arange(256, dtype=torch.int32)
        if fmt == "q2_0":
            lut = torch.stack([(idx & 3) - 2, ((idx >> 2) & 3) - 2, ((idx >> 4) & 3) - 2, ((idx >> 6) & 3) - 2], dim=-1)
        elif fmt == "p2_0":
            p2 = torch.tensor(P2_LUT_LIST, dtype=torch.float32)
            lut = torch.stack([p2[idx & 3], p2[(idx >> 2) & 3], p2[(idx >> 4) & 3], p2[(idx >> 6) & 3]], dim=-1)
        else:
            p4 = torch.tensor(P4_LUT_LIST, dtype=torch.float32)
            lut = torch.stack([p4[idx & 0x0F], p4[(idx >> 4) & 0x0F]], dim=-1)
        lut = lut.to(device=device, dtype=dtype).contiguous()
        _BYTE_LUT_CACHE[key] = lut
    return lut


def _unpack_packed_2d_fast(
    qp: torch.Tensor, df: torch.Tensor, fmt: str, rows: int, pcols: int, group_size: int, target_dtype: torch.dtype
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and qp.is_cuda
        and group_size == 32
        and fmt in ("p4_0", "p2_0", "q2_0")
        and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (pcols & 31) == 0
    ):
        qp_c, df_c = qp.contiguous(), df.contiguous()
        w2 = torch.empty((rows, pcols), device=qp.device, dtype=target_dtype)
        nb = rows * (pcols // 32)
        grid = (_triton.cdiv(nb, 32),)
        if fmt == "p4_0":
            _unpack_p4_g32_triton[grid](qp_c, df_c, _get_triton_lut(qp.device, "p4_0"), w2, nb, BLOCK_B=32)
        elif fmt == "p2_0":
            _unpack_p2_g32_triton[grid](qp_c, df_c, _get_triton_lut(qp.device, "p2_0"), w2, nb, BLOCK_B=32)
        else:
            _unpack_q2_g32_triton[grid](qp_c, df_c, w2, nb, BLOCK_B=32)
        return w2
    lut = _get_byte_lut(qp.device, torch.float32, fmt)
    cv = F.embedding(qp.to(torch.long), lut).view(rows, pcols // group_size, group_size)
    return (cv * df.float().unsqueeze(-1)).to(target_dtype).view(rows, pcols)


def _gemv_prime_g32_fast(
    x_1d: torch.Tensor, qp: torch.Tensor, df: torch.Tensor, bias: Optional[torch.Tensor],
    fmt: str, rows: int, cols_real: int, pcols: int,
) -> torch.Tensor:
    x_c = x_1d.contiguous()
    if qp.is_cuda and x_c.dtype == torch.bfloat16 and cols_real == pcols and (pcols & 31) == 0 and fmt in ("p4_0", "p2_0"):
        hip_ext = _get_hip_rdna4_cached()
        if hip_ext is not None:
            use_sd4_p2 = (fmt == "p2_0") and (rows >= 1024) and (pcols >= 1024)
            return hip_ext.gemv_t1_hip(
                x_c, qp, df, bias.contiguous() if bias is not None else None, fmt == "p4_0", 0.0, False, use_sd4_p2
            )
    out = torch.empty((rows,), device=qp.device, dtype=x_1d.dtype)
    n_groups, pack_cols = pcols // 32, qp.shape[1]
    has_bias = bias is not None
    b_ptr = bias.contiguous() if has_bias else out
    lut = _get_triton_lut(qp.device, fmt)
    BLOCK_R = 8 if rows >= 256 else 4
    grid = (_triton.cdiv(rows, BLOCK_R),)
    if fmt == "p4_0":
        _gemv_p4_g32_triton[grid](x_c, qp, df, lut, b_ptr, out, out, rows, cols_real, pack_cols, n_groups, 1, 0, 0, 0, IS_MOE=False, HAS_BIAS=has_bias, BLOCK_R=BLOCK_R, GROUPS_K=8 if n_groups >= 8 else 4, num_warps=2)
    else:
        _gemv_2bit_g32_triton[grid](x_c, qp, df, lut, b_ptr, out, out, rows, cols_real, pack_cols, n_groups, 1, 0, 0, 0, IS_MOE=False, HAS_BIAS=has_bias, BLOCK_R=BLOCK_R, GROUPS_K=8, num_warps=2)
    return out


def reconstruct_from_2d(w2: torch.Tensor, orig_shape: Tuple[int, ...], tap_perm: bool, dtype: torch.dtype) -> torch.Tensor:
    if not tap_perm:
        return w2.reshape(orig_shape).to(dtype)
    c_out, c_in, sp = orig_shape[0], orig_shape[1], orig_shape[2:]
    inv_perm = [0, len(orig_shape) - 1] + list(range(1, len(orig_shape) - 1))
    return w2.view(c_out, *sp, c_in).permute(*inv_perm).contiguous().to(dtype)


class PrimeLiveModule(nn.Module):
    use_cpu_simd: bool = False

    def __init__(
        self, op_kind: str, fmt: str, orig_shape: Tuple[int, ...], cols: int, tap_perm: bool,
        q_pack: torch.Tensor, d_f16: torch.Tensor, bias: Optional[torch.Tensor] = None,
        compute_dtype: torch.dtype = torch.bfloat16, conv_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.op_kind = op_kind
        self.fmt = fmt
        self.orig_shape = orig_shape
        self.rows = q_pack.shape[0]
        self.cols = cols
        self.pcols = q_pack.shape[1] * (4 if fmt in ("q2_0", "p2_0") else 2)
        self.group_size = self.pcols // d_f16.shape[1]
        self.tap_perm = tap_perm
        self.compute_dtype = compute_dtype
        self.conv_kwargs = conv_kwargs or {}
        if op_kind == "linear":
            self.in_features, self.out_features = orig_shape[1], orig_shape[0]
        elif op_kind == "embedding":
            self.num_embeddings, self.embedding_dim = orig_shape[0], orig_shape[1]
        else:
            self.out_channels = orig_shape[0]
            self.in_channels = orig_shape[1] * self.conv_kwargs.get("groups", 1)
            self.kernel_size = orig_shape[2:]
            self.stride = self.conv_kwargs.get("stride", 1)
            self.padding = self.conv_kwargs.get("padding", 0)
            self.dilation = self.conv_kwargs.get("dilation", 1)
            self.groups = self.conv_kwargs.get("groups", 1)
        self.register_buffer("q_pack", q_pack.to(torch.uint8).contiguous())
        self.register_buffer("d_f16", d_f16.to(torch.float16).contiguous())
        self._dtype_anchor = nn.Parameter(torch.empty(0, dtype=compute_dtype), requires_grad=False)
        if bias is not None:
            self.register_buffer("bias", bias.to(compute_dtype).contiguous())
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        return self._dtype_anchor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.op_kind == "embedding":
            flat = x.reshape(-1)
            n_sel = int(flat.numel())
            flat_idx = flat.to(device=self.q_pack.device, dtype=torch.long)
            w2 = _unpack_packed_2d_fast(
                self.q_pack.index_select(0, flat_idx),
                self.d_f16.index_select(0, flat_idx),
                self.fmt, n_sel, self.pcols, self.group_size, self.compute_dtype,
            )
            if self.pcols > self.cols:
                w2 = w2[:, : self.cols]
            out = w2.view(*x.shape, self.cols)
            return out.to(x.device) if out.device != x.device else out

        dt = x.dtype
        if (
            self.op_kind == "linear"
            and _HAS_TRITON
            and self.q_pack.is_cuda
            and self.group_size == 32
            and not self.tap_perm
            and self.fmt in ("p4_0", "p2_0", "q2_0")
            and dt in (torch.bfloat16, torch.float16, torch.float32)
            and x.numel() == self.cols
        ):
            y = _gemv_prime_g32_fast(x.reshape(-1), self.q_pack, self.d_f16, self.bias, self.fmt, self.rows, self.cols, self.pcols)
            return y.view(*x.shape[:-1], self.rows)

        if (
            self.op_kind == "linear"
            and self.use_cpu_simd
            and self.q_pack.device.type == "cpu"
            and self.group_size == 32
            and not self.tap_perm
            and self.cols == self.pcols
            and self.fmt in ("p4_0", "p2_0")
            and x.numel() == self.cols
        ):
            lib = _get_cpu_simd_lib(True)
            if lib is not None:
                xf = x.reshape(-1).detach().to(torch.float32).contiguous()
                out_f = torch.empty((self.rows,), dtype=torch.float32)
                lib.pq_cpu_gemv_f32(
                    ctypes.cast(self.q_pack.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.cast(self.d_f16.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
                    ctypes.cast(xf.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    ctypes.cast(out_f.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                    self.rows, self.cols, 1 if self.fmt == "p4_0" else 0,
                )
                if self.bias is not None:
                    out_f = out_f + self.bias.float()
                return out_f.to(dt).view(*x.shape[:-1], self.rows)

        w2 = _unpack_packed_2d_fast(self.q_pack, self.d_f16, self.fmt, self.rows, self.pcols, self.group_size, dt)
        if self.pcols > self.cols:
            w2 = w2[:, : self.cols]
        w = reconstruct_from_2d(w2, self.orig_shape, self.tap_perm, dt)
        b = (self.bias if self.bias.dtype == dt else self.bias.to(dt)) if self.bias is not None else None
        if self.op_kind == "linear":
            return F.linear(x, w, b)
        if self.op_kind == "conv2d":
            return F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)
        return F.conv3d(x, w, b, self.stride, self.padding, self.dilation, self.groups)


class PrimeLiveMoEExperts(nn.Module):
    use_cpu_simd: bool = False

    def __init__(
        self, fmt: str, num_experts: int, hidden_dim: int, intermediate_dim: int,
        gu_q: torch.Tensor, gu_d: torch.Tensor, dn_q: torch.Tensor, dn_d: torch.Tensor,
        act_fn: nn.Module, compute_dtype: torch.dtype = torch.bfloat16, dn_fmt: Optional[str] = None,
    ):
        super().__init__()
        self.fmt = fmt
        self.dn_fmt = dn_fmt or fmt
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.compute_dtype = compute_dtype
        self.act_fn = act_fn
        self._is_silu = isinstance(act_fn, nn.SiLU)
        gu_pm = 4 if self.fmt in ("q2_0", "p2_0") else 2
        dn_pm = 4 if self.dn_fmt in ("q2_0", "p2_0") else 2
        self.gu_rows, self.gu_pcols = int(gu_q.shape[1]), int(gu_q.shape[2]) * gu_pm
        self.dn_rows, self.dn_pcols = int(dn_q.shape[1]), int(dn_q.shape[2]) * dn_pm
        self.group_size = self.gu_pcols // int(gu_d.shape[2])
        self.register_buffer("gu_q", gu_q.to(torch.uint8).contiguous())
        self.register_buffer("gu_d", gu_d.to(torch.float16).contiguous())
        self.register_buffer("dn_q", dn_q.to(torch.uint8).contiguous())
        self.register_buffer("dn_d", dn_d.to(torch.float16).contiguous())

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        T, H = hidden_states.shape
        dt = hidden_states.dtype

        if T == 1:
            e_raw = top_k_index[0]
            if (
                self.gu_q.is_cuda
                and self._is_silu
                and dt == torch.bfloat16
                and self.group_size == 32
                and self.gu_pcols == H
                and self.dn_pcols == self.intermediate_dim
                and self.fmt in ("p4_0", "p2_0")
                and self.dn_fmt in ("p4_0", "p2_0")
            ):
                hip_ext = _get_hip_rdna4_cached()
                if hip_ext is not None and hasattr(hip_ext, "moe_qwen4_t1_hip"):
                    return hip_ext.moe_qwen4_t1_hip(
                        hidden_states[0],
                        self.gu_q, self.gu_d, self.dn_q, self.dn_d,
                        e_raw, top_k_weights[0].float(),
                        self.intermediate_dim, self.fmt == "p4_0", self.dn_fmt == "p4_0",
                    )

            if _HAS_TRITON and self.gu_q.is_cuda and self.group_size == 32 and dt in (torch.bfloat16, torch.float16, torch.float32):
                K = int(e_raw.shape[0])
                x_c, e_c = hidden_states[0].contiguous(), e_raw.contiguous()
                if self._is_silu and self.gu_rows == 2 * self.intermediate_dim:
                    h_mid = torch.empty((K, self.intermediate_dim), device=self.gu_q.device, dtype=dt)
                    lut_gu = _get_triton_lut(self.gu_q.device, self.fmt)
                    ng_gu, pc_gu = self.gu_pcols // 32, int(self.gu_q.shape[2])
                    if self.fmt == "p4_0":
                        _moe_gu_act_p4_triton[(_triton.cdiv(self.intermediate_dim, 8), K)](
                            x_c, self.gu_q, self.gu_d, lut_gu, e_c, h_mid, self.intermediate_dim, H, pc_gu, ng_gu,
                            self.num_experts, int(self.gu_q.stride(0)), int(self.gu_d.stride(0)),
                            BLOCK_R=8 if self.intermediate_dim >= 64 else 4, GROUPS_K=8 if ng_gu >= 8 else 4, num_warps=2,
                        )
                    else:
                        _moe_gu_act_2bit_triton[(_triton.cdiv(self.intermediate_dim, 4), K)](
                            x_c, self.gu_q, self.gu_d, lut_gu, e_c, h_mid, self.intermediate_dim, H, pc_gu, ng_gu,
                            self.num_experts, int(self.gu_q.stride(0)), int(self.gu_d.stride(0)),
                            BLOCK_R=4, GROUPS_K=8 if ng_gu >= 8 else 4, num_warps=1,
                        )
                else:
                    e_ids = e_raw.clamp(0, self.num_experts - 1).contiguous()
                    gu_out = torch.empty((K, self.gu_rows), device=self.gu_q.device, dtype=dt)
                    lut_gu = _get_triton_lut(self.gu_q.device, self.fmt)
                    fn_gu = _gemv_p4_g32_triton if self.fmt == "p4_0" else _gemv_2bit_g32_triton
                    fn_gu[(_triton.cdiv(self.gu_rows, 8), K)](
                        x_c, self.gu_q, self.gu_d, lut_gu, gu_out, e_ids, gu_out, self.gu_rows, H, int(self.gu_q.shape[2]),
                        self.gu_pcols // 32, self.num_experts, int(self.gu_q.stride(0)), int(self.gu_d.stride(0)), 0,
                        IS_MOE=True, HAS_BIAS=False, BLOCK_R=8, GROUPS_K=4, num_warps=2,
                    )
                    gate, up = gu_out.chunk(2, dim=-1)
                    h_mid = self.act_fn(gate) * up

                lut_dn = _get_triton_lut(self.dn_q.device, self.dn_fmt)
                out = torch.empty((1, self.dn_rows), device=self.dn_q.device, dtype=dt)
                if self.dn_fmt in ("p4_0", "p2_0"):
                    _moe_dn_weighted_triton[(_triton.cdiv(self.dn_rows, 8),)](
                        h_mid.contiguous(), self.dn_q, self.dn_d, lut_dn, e_c, top_k_weights[0].contiguous(), out,
                        self.dn_rows, self.intermediate_dim, int(self.dn_q.shape[2]), self.dn_pcols // 32,
                        self.num_experts, int(self.dn_q.stride(0)), int(self.dn_d.stride(0)), int(h_mid.stride(0)),
                        IS_P4=(self.dn_fmt == "p4_0"), K_EXP=K, BLOCK_R=8, GROUPS_K=4, num_warps=2,
                    )
                    return out
                out_kh = torch.empty((K, self.dn_rows), device=self.dn_q.device, dtype=torch.float32)
                _gemv_2bit_g32_triton[(_triton.cdiv(self.dn_rows, 8), K)](
                    h_mid.contiguous(), self.dn_q, self.dn_d, lut_dn, out_kh, e_c, out_kh, self.dn_rows, self.intermediate_dim,
                    int(self.dn_q.shape[2]), self.dn_pcols // 32, self.num_experts, int(self.dn_q.stride(0)), int(self.dn_d.stride(0)),
                    int(h_mid.stride(0)), IS_MOE=True, HAS_BIAS=False, BLOCK_R=8, GROUPS_K=4, num_warps=1,
                )
                return (out_kh * top_k_weights[0].float().unsqueeze(-1)).sum(dim=0, keepdim=True).to(dt)

            if (
                self.use_cpu_simd
                and self.gu_q.device.type == "cpu"
                and self.group_size == 32
                and self._is_silu
                and self.gu_pcols == H
                and self.dn_pcols == self.intermediate_dim
                and self.fmt in ("p4_0", "p2_0")
                and self.dn_fmt in ("p4_0", "p2_0")
            ):
                lib = _get_cpu_simd_lib(True)
                if lib is not None:
                    xf = hidden_states[0].detach().to(torch.float32).contiguous()
                    ei64 = e_raw.detach().to(torch.int64).contiguous()
                    ew32 = top_k_weights[0].detach().to(torch.float32).contiguous()
                    out_f = torch.empty((1, self.dn_rows), dtype=torch.float32)
                    lib.pq_cpu_moe_decode_f32(
                        ctypes.cast(self.gu_q.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.cast(self.gu_d.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
                        ctypes.cast(self.dn_q.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.cast(self.dn_d.data_ptr(), ctypes.POINTER(ctypes.c_uint16)),
                        ctypes.cast(ei64.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                        ctypes.cast(ew32.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                        ctypes.cast(xf.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                        ctypes.cast(out_f.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                        int(e_raw.shape[0]), self.num_experts, H, self.intermediate_dim,
                        1 if self.fmt == "p4_0" else 0, 1 if self.dn_fmt == "p4_0" else 0,
                    )
                    return out_f.to(dt)

            valid = ((e_raw >= 0) & (e_raw < self.num_experts)).to(torch.float32)
            e_ids = e_raw.clamp(0, self.num_experts - 1).to(torch.long)
            w_tok = (top_k_weights[0].float() * valid).unsqueeze(-1)
            K = int(e_ids.shape[0])
            w_gu = _unpack_packed_2d_fast(
                self.gu_q.index_select(0, e_ids).reshape(K * self.gu_rows, -1),
                self.gu_d.index_select(0, e_ids).reshape(K * self.gu_rows, -1),
                self.fmt, K * self.gu_rows, self.gu_pcols, self.group_size, dt,
            )[:, :H].view(K, self.gu_rows, H)
            gu_out = torch.bmm(hidden_states.expand(K, H).unsqueeze(1), w_gu.transpose(1, 2)).squeeze(1)
            del w_gu
            gate, up = gu_out.chunk(2, dim=-1)
            h_mid = self.act_fn(gate) * up
            w_dn = _unpack_packed_2d_fast(
                self.dn_q.index_select(0, e_ids).reshape(K * self.dn_rows, -1),
                self.dn_d.index_select(0, e_ids).reshape(K * self.dn_rows, -1),
                self.dn_fmt, K * self.dn_rows, self.dn_pcols, self.group_size, dt,
            )[:, : self.intermediate_dim].view(K, self.dn_rows, self.intermediate_dim)
            dn_out = torch.bmm(h_mid.unsqueeze(1), w_dn.transpose(1, 2)).squeeze(1).float()
            del w_dn
            return (dn_out * w_tok).sum(dim=0, keepdim=True).to(dt)

        if T > 1024:
            return torch.cat([self.forward(hidden_states[t0 : min(t0 + 1024, T)], top_k_index[t0 : min(t0 + 1024, T)], top_k_weights[t0 : min(t0 + 1024, T)]) for t0 in range(0, T, 1024)], dim=0)

        K = int(top_k_index.shape[1])
        flat_e, flat_w = top_k_index.reshape(-1), top_k_weights.reshape(-1)
        flat_e_safe = torch.where((flat_e < 0) | (flat_e >= self.num_experts), torch.full_like(flat_e, self.num_experts), flat_e)
        perm = torch.argsort(flat_e_safe)
        tok_ids = torch.div(perm, K, rounding_mode="floor")
        counts = torch.bincount(flat_e_safe, minlength=self.num_experts + 1).cpu().tolist()
        n_valid = sum(counts[: self.num_experts])
        if n_valid == 0:
            return torch.zeros_like(hidden_states)

        perm_v, tok_ids_v = perm[:n_valid], tok_ids[:n_valid]
        x_sorted = hidden_states.index_select(0, tok_ids_v)
        w_sorted = flat_w.index_select(0, perm_v).to(torch.float32).unsqueeze(-1)
        active = []
        off = 0
        for e_idx in range(self.num_experts):
            cnt = counts[e_idx]
            if cnt > 0:
                active.append((e_idx, off, cnt))
                off += cnt

        gu_sorted = torch.empty((n_valid, self.gu_rows), device=hidden_states.device, dtype=dt)
        for b0 in range(0, len(active), 32):
            grp = active[b0 : b0 + 32]
            e_t = torch.tensor([g[0] for g in grp], device=hidden_states.device, dtype=torch.long)
            w_gu_b = _unpack_packed_2d_fast(self.gu_q.index_select(0, e_t).reshape(len(grp) * self.gu_rows, -1), self.gu_d.index_select(0, e_t).reshape(len(grp) * self.gu_rows, -1), self.fmt, len(grp) * self.gu_rows, self.gu_pcols, self.group_size, dt)[:, :H].view(len(grp), self.gu_rows, H)
            for gi, (_, s0, cnt) in enumerate(grp):
                torch.mm(x_sorted[s0 : s0 + cnt], w_gu_b[gi].t(), out=gu_sorted[s0 : s0 + cnt])
            del w_gu_b
        gate, up = gu_sorted.chunk(2, dim=-1)
        h_mid_sorted = self.act_fn(gate) * up
        del gu_sorted, x_sorted

        out_sorted = torch.empty((n_valid, self.dn_rows), device=hidden_states.device, dtype=dt)
        for b0 in range(0, len(active), 32):
            grp = active[b0 : b0 + 32]
            e_t = torch.tensor([g[0] for g in grp], device=hidden_states.device, dtype=torch.long)
            w_dn_b = _unpack_packed_2d_fast(self.dn_q.index_select(0, e_t).reshape(len(grp) * self.dn_rows, -1), self.dn_d.index_select(0, e_t).reshape(len(grp) * self.dn_rows, -1), self.dn_fmt, len(grp) * self.dn_rows, self.dn_pcols, self.group_size, dt)[:, : self.intermediate_dim].view(len(grp), self.dn_rows, self.intermediate_dim)
            for gi, (_, s0, cnt) in enumerate(grp):
                torch.mm(h_mid_sorted[s0 : s0 + cnt], w_dn_b[gi].t(), out=out_sorted[s0 : s0 + cnt])
            del w_dn_b
        del h_mid_sorted

        out_tk = torch.zeros((T * K, self.dn_rows), device=hidden_states.device, dtype=torch.float32)
        out_tk.index_copy_(0, perm_v, out_sorted.to(torch.float32) * w_sorted)
        return out_tk.view(T, K, self.dn_rows).sum(dim=1).to(dt)


def resolve_prime_device(device: str = "auto") -> str:
    if device and device != "auto":
        return str(device)
    if torch.cuda.is_available():
        return "cuda"
    mps_be = getattr(torch.backends, "mps", None)
    if mps_be is not None and mps_be.is_available():
        return "mps"
    return "cpu"


def _get_submod(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


def _set_submod(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    if parts[-1].isdigit():
        parent[int(parts[-1])] = new_mod
    else:
        setattr(parent, parts[-1], new_mod)


def _layer_idx_from_name(name: str) -> Optional[int]:
    parts = name.split(".")
    for i in range(len(parts) - 1):
        if parts[i] == "layers" and parts[i + 1].isdigit():
            if i == 0 or parts[i - 1] in ("language_model", "model"):
                return int(parts[i + 1])
    return None


def _move_tree(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == dev else obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, dev) for k, v in obj.items()}
    return obj


@torch.no_grad()
def load_prime_qwen4_sharded(
    skeleton_model: nn.Module,
    model_dir: str,
    device: str = "auto",
    compute_dtype: torch.dtype = torch.bfloat16,
    cpu_module_patterns: Tuple[str, ...] = ("ple.ple_embedding.ngram_embedding",),
    max_gpu_vram_gb: Optional[float] = None,
    cpu_simd: bool = False,
    enable_fast_decode: bool = True,
) -> Dict[str, Any]:
    with open(os.path.join(model_dir, "prime_index.json")) as f:
        idx_obj = json.load(f)
    meta: Dict[str, str] = idx_obj.get("metadata", {})
    weight_map: Dict[str, str] = idx_obj["weight_map"]
    split_specs: Dict[str, Dict[str, Any]] = idx_obj.get("split_tensors", {})
    target_dev_str = resolve_prime_device(device)
    target_dev = torch.device(target_dev_str)

    PrimeLiveModule.use_cpu_simd = bool(cpu_simd)
    PrimeLiveMoEExperts.use_cpu_simd = bool(cpu_simd)
    if cpu_simd:
        _get_cpu_simd_lib(True)

    shard_bytes: Dict[str, int] = {}
    for sh in sorted(set(weight_map.values())):
        with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                dt_s = str(sl.get_dtype())
                eb = 4 if ("F32" in dt_s or "I32" in dt_s) else (2 if ("BF16" in dt_s or "F16" in dt_s) else 1)
                for d in sl.get_shape():
                    eb *= int(d)
                shard_bytes[k] = eb

    layer_bytes: Dict[int, int] = {}
    base_bytes = 0
    for tk, nb in shard_bytes.items():
        ok = tk.split(".__part_")[0] if ".__part_" in tk else tk
        if any(p in ok for p in cpu_module_patterns):
            continue
        li = _layer_idx_from_name(ok)
        if li is None:
            base_bytes += nb
        else:
            layer_bytes[li] = layer_bytes.get(li, 0) + nb

    n_layers = (max(layer_bytes.keys()) + 1) if layer_bytes else 0
    layer_device: Dict[int, str] = {}
    if target_dev.type == "cpu":
        layer_device = {li: "cpu" for li in range(n_layers)}
    else:
        gpu_budget_b: Optional[int] = None
        if target_dev.type == "cuda":
            import gc as _gc
            _gc.collect()
            torch.cuda.empty_cache()
            free_b, _ = torch.cuda.mem_get_info(target_dev)
            gpu_budget_b = int(free_b) - int(2.2 * 1e9)
            if max_gpu_vram_gb is not None:
                gpu_budget_b = min(gpu_budget_b, int(float(max_gpu_vram_gb) * 1e9))
        elif max_gpu_vram_gb is not None:
            gpu_budget_b = int(float(max_gpu_vram_gb) * 1e9)
        used = base_bytes
        for li in range(n_layers):
            lb = layer_bytes.get(li, 0)
            if gpu_budget_b is None or (used + lb <= gpu_budget_b):
                layer_device[li] = target_dev_str
                used += lb
            else:
                layer_device[li] = "cpu"
        if n_layers > 0 and all(v == "cpu" for v in layer_device.values()):
            target_dev_str = "cpu"
            target_dev = torch.device("cpu")

    def _dest(name: str) -> str:
        if any(p in name for p in cpu_module_patterns) or target_dev.type == "cpu":
            return "cpu"
        li = _layer_idx_from_name(name)
        return layer_device.get(li, target_dev_str) if li is not None else target_dev_str

    _DMAP = {"uint8": torch.uint8, "int8": torch.int8, "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32, "int64": torch.int64}

    def _read(k: str) -> torch.Tensor:
        if k in split_specs:
            sp = split_specs[k]
            out = torch.empty(tuple(sp["shape"]), dtype=_DMAP[sp["dtype"]], device="cpu")
            r0 = 0
            for pk in sp["parts"]:
                with safe_open(os.path.join(model_dir, weight_map[pk]), framework="pt", device="cpu") as sf:
                    ch = sf.get_tensor(pk)
                out[r0 : r0 + int(ch.shape[0])].copy_(ch)
                r0 += int(ch.shape[0])
                del ch
            return out
        with safe_open(os.path.join(model_dir, weight_map[k]), framework="pt", device="cpu") as sf:
            return sf.get_tensor(k)

    def _has(k: str) -> bool:
        return (k in weight_map) or (k in split_specs)

    n_2bit = n_4bit = 0
    for mk, mval in sorted(meta.items()):
        if not mk.startswith("mod:"):
            continue
        mname = mk[4:]
        op_kind, fmt, tap_s, cols_s, shape_s, conv_s = mval.split(";", 5)
        try:
            if isinstance(skeleton_model.get_submodule(mname), nn.Embedding):
                op_kind = "embedding"
        except Exception:
            pass
        conv_kw = {}
        if conv_s:
            st_s, pa_s, di_s, gr_s = conv_s.split("|")
            def _pt(s: str):
                s = s.strip()
                return tuple(int(x.strip()) for x in s[1:-1].split(",") if x.strip()) if s.startswith("(") else int(s)
            conv_kw = {"stride": _pt(st_s), "padding": _pt(pa_s), "dilation": _pt(di_s), "groups": int(gr_s)}
        dest = _dest(mname)
        live = PrimeLiveModule(
            op_kind=op_kind, fmt=fmt, orig_shape=tuple(int(x) for x in shape_s.split(",")),
            cols=int(cols_s), tap_perm=bool(int(tap_s)),
            q_pack=_read(f"{mname}.__q").to(dest), d_f16=_read(f"{mname}.__d").to(dest),
            bias=_read(f"{mname}.__b").to(dest) if _has(f"{mname}.__b") else None,
            compute_dtype=compute_dtype, conv_kwargs=conv_kw,
        ).to(dest)
        _set_submod(skeleton_model, mname, live)
        n_2bit += int(fmt in ("p2_0", "q2_0"))
        n_4bit += int(fmt not in ("p2_0", "q2_0"))

    for mk, mval in sorted(meta.items()):
        if not mk.startswith("moe:"):
            continue
        mname = mk[4:]
        fmt_spec, ne_s, hd_s, id_s = mval.split(";", 3)
        fmt, dn_fmt = fmt_spec.split("/", 1) if "/" in fmt_spec else (fmt_spec, fmt_spec)
        dest = _dest(mname)
        old_m = _get_submod(skeleton_model, mname)
        live_moe = PrimeLiveMoEExperts(
            fmt=fmt, num_experts=int(ne_s), hidden_dim=int(hd_s), intermediate_dim=int(id_s),
            gu_q=_read(f"{mname}.__gu_q").to(dest), gu_d=_read(f"{mname}.__gu_d").to(dest),
            dn_q=_read(f"{mname}.__dn_q").to(dest), dn_d=_read(f"{mname}.__dn_d").to(dest),
            act_fn=getattr(old_m, "act_fn", nn.SiLU()), compute_dtype=compute_dtype, dn_fmt=dn_fmt,
        ).to(dest)
        _set_submod(skeleton_model, mname, live_moe)
        n_2bit += int(fmt in ("p2_0", "q2_0") or dn_fmt in ("p2_0", "q2_0"))
        n_4bit += int(not (fmt in ("p2_0", "q2_0") or dn_fmt in ("p2_0", "q2_0")))

    q_suf = (".__q", ".__d", ".__b", ".__gu_q", ".__gu_d", ".__dn_q", ".__dn_d")
    for k in sorted(set(k.split(".__part_")[0] for k in weight_map) | set(split_specs)):
        if any(k.endswith(s) for s in q_suf):
            continue
        dest = _dest(k)
        parts = k.split(".")
        par = _get_submod(skeleton_model, ".".join(parts[:-1])) if len(parts) > 1 else skeleton_model
        leaf = parts[-1]
        t_src = _read(k)
        if hasattr(par, "_parameters") and leaf in par._parameters and par._parameters[leaf] is not None:
            dt_t = torch.float32 if t_src.dtype == torch.float32 else (compute_dtype if t_src.is_floating_point() else t_src.dtype)
            par._parameters[leaf] = nn.Parameter(t_src.to(device=dest, dtype=dt_t), requires_grad=False)
        elif hasattr(par, "_buffers") and leaf in par._buffers:
            par._buffers[leaf] = t_src.to(device=dest)

    for mpath, mod in skeleton_model.named_modules():
        if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor) and mod.inv_freq.is_meta:
            fn = getattr(mod, "compute_default_rope_parameters", None) or getattr(mod, "compute_axial_rope_parameters", None)
            if fn is not None:
                inv_f, sc = fn(mod.config)
                d = _dest(f"{mpath}.inv_freq" if mpath else "inv_freq")
                mod.register_buffer("inv_freq", inv_f.to(d), persistent=False)
                if hasattr(mod, "original_inv_freq"):
                    mod.register_buffer("original_inv_freq", inv_f.clone().to(d), persistent=False)
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = sc

    gpu_layers = sum(1 for d in layer_device.values() if d != "cpu")
    cpu_layers = sum(1 for d in layer_device.values() if d == "cpu")
    if gpu_layers > 0 and cpu_layers > 0:
        lm_root = skeleton_model.model.language_model
        for li, lmod in enumerate(lm_root.layers):
            ldev = torch.device(layer_device[li])

            def _mk_pre(d: torch.device):
                def _pre(_m, args, kw):
                    return tuple(_move_tree(a, d) for a in args), {k: (v if k in ("cache", "past_key_values") else _move_tree(v, d)) for k, v in kw.items()}
                return _pre

            lmod.register_forward_pre_hook(_mk_pre(ldev), with_kwargs=True)
        lm_root.hyper_connection_mixer.register_forward_pre_hook(lambda _m, args: tuple(_move_tree(a, target_dev) for a in args))
        skeleton_model.lm_head.register_forward_pre_hook(lambda _m, args: tuple(_move_tree(a, target_dev) for a in args))

    if enable_fast_decode and target_dev.type == "cuda" and _HAS_TRITON:
        try:
            from prime_qwen4_fast import install_qwen4_fast_decode
            install_qwen4_fast_decode(skeleton_model)
        except Exception as exc:
            print(f"[prime_qwen4_runtime] fast decode hook skipped ({exc})", flush=True)

    skeleton_model.eval()
    gpu_b = sum(int(t.numel()) * int(t.element_size()) for t in list(skeleton_model.buffers()) + list(skeleton_model.parameters()) if not t.is_meta and t.device.type != "cpu")
    cpu_b = sum(int(t.numel()) * int(t.element_size()) for t in list(skeleton_model.buffers()) + list(skeleton_model.parameters()) if not t.is_meta and t.device.type == "cpu")
    return {
        "device": target_dev_str,
        "gpu_layers": gpu_layers,
        "cpu_layers": cpu_layers,
        "modules_2bit": n_2bit,
        "modules_4bit": n_4bit,
        "resident_gpu_mb": round(gpu_b / 1e6, 2),
        "resident_cpu_mb": round(cpu_b / 1e6, 2),
        "disk_gb": round(sum(idx_obj.get("shard_sizes_bytes", {}).values()) / 1e9, 3),
    }
