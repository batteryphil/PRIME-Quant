# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Standalone Native AMD ROCm HIP Accelerator for Qwen4-35B-A3B PRIME-Quant (`P2_G32` / `P4_G32`)
=============================================================================================
Zero external dependencies beyond PyTorch + ROCm `hipcc`. Compiles once into
`~/.cache/prime_quant_qwen4_hip` and returns `None` cleanly on CUDA / MPS / CPU.

Exports (all 100% HIPGraph / `torch.cuda.CUDAGraph` capturable, zero host syncs):
  - `gemv_t1_hip(x_bf16, qp, df, bias, is_p4, softcap, out_fp32, use_sd4_p2)`
  - `moe_qwen4_t1_hip(x_bf16, gu_q, gu_d, dn_q, dn_d, e_ids, e_w, I_dim, is_p4_gu, is_p4_dn)`
  - `hc_pre_hip(h4, hc_norm_w, down_q, down_d, up_q, up_d, inj_w, hc_eps)` -> `(x_in, inj_out)`
  - `hc_inject_hip(h4, blk_out, inj_logits)` -> `h4_out`
  - `moe_router_topk_hip(x_bf16, gate_w_bf16, top_k, norm_topk)` -> `(top_idx, top_w_f32)`
  - `se_gu_silu_gate_hip(x_bf16, gu_q, gu_d, seg_w_bf16, I_dim)` -> `(h_se, se_gate_f32)`
  - `se_down_add_hip(h_se, dn_q, dn_d, e_out, se_gate_f32)` -> `mlp_out`
  - `bf16_gemv_hip(x_bf16, w_bf16)` -> `out_bf16`
  - `gdn_conv_update_silu_hip(qkv_raw, conv_state, conv_w)` -> `qkv_conv`
  - `gdn_core_rmsnorm_hip(qkv_conv, z, ab, A_log, dt_bias, rec_state, norm_w, num_k_heads, num_v_heads, head_dim, rms_eps, use_silu)` -> `core_out`
"""

from __future__ import annotations

import os
import shutil
from typing import Optional

import torch

_P2 = [-23, -7, 5, 17]
_P4 = [-127, -101, -80, -62, -46, -33, -21, -10, 0, 10, 21, 33, 46, 62, 80, 101]


def _f16_bits(v: float) -> int:
    return int(torch.tensor(float(v), dtype=torch.float16).view(torch.uint16).item())


def _build_hip_source() -> str:
    p2_h2_lo = [(_f16_bits(_P2[b & 3]) | (_f16_bits(_P2[(b >> 2) & 3]) << 16)) for b in range(256)]
    p2_h2_hi = [(_f16_bits(_P2[(b >> 4) & 3]) | (_f16_bits(_P2[(b >> 6) & 3]) << 16)) for b in range(256)]
    p4_h2 = [(_f16_bits(_P4[b & 15]) | (_f16_bits(_P4[(b >> 4) & 15]) << 16)) for b in range(256)]
    p2_i8x4 = [
        (
            (_P2[b & 3] & 0xFF)
            | ((_P2[(b >> 2) & 3] & 0xFF) << 8)
            | ((_P2[(b >> 4) & 3] & 0xFF) << 16)
            | ((_P2[(b >> 6) & 3] & 0xFF) << 24)
        )
        for b in range(256)
    ]

    def fmt_u32(arr):
        return ", ".join(f"0x{v:08x}u" for v in arr)

    return f"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __constant__ uint32_t c_p2_h2_lo[256] = {{ {fmt_u32(p2_h2_lo)} }};
__device__ __constant__ uint32_t c_p2_h2_hi[256] = {{ {fmt_u32(p2_h2_hi)} }};
__device__ __constant__ uint32_t c_p4_h2[256]    = {{ {fmt_u32(p4_h2)} }};
__device__ __constant__ uint32_t c_p2_i8x4[256]  = {{ {fmt_u32(p2_i8x4)} }};

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {{
    return __uint_as_float((uint32_t)bits << 16);
}}
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {{
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}}
__device__ __forceinline__ float bf16_round_f32(float x) {{
    return bf16_to_f32(f32_to_bf16(x));
}}
__device__ __forceinline__ _Float16_2 u32_to_f16x2(uint32_t u) {{
    return *reinterpret_cast<const _Float16_2*>(&u);
}}
__device__ __forceinline__ _Float16_2 bf16pair_to_f16x2(uint32_t pair) {{
    __half2 h = __floats2half2_rn(
        bf16_to_f32((uint16_t)(pair & 0xFFFFu)),
        bf16_to_f32((uint16_t)(pair >> 16))
    );
    return *reinterpret_cast<const _Float16_2*>(&h);
}}
__device__ __forceinline__ void load_x_f16x2(const uint16_t* __restrict__ x_bf16, int g, _Float16_2 xh[16]) {{
    const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + (g << 5));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
        uint4 v = xp[i];
        xh[i * 4 + 0] = bf16pair_to_f16x2(v.x);
        xh[i * 4 + 1] = bf16pair_to_f16x2(v.y);
        xh[i * 4 + 2] = bf16pair_to_f16x2(v.z);
        xh[i * 4 + 3] = bf16pair_to_f16x2(v.w);
    }}
}}
template <int W_G>
__device__ __forceinline__ float subwave_sum(float v) {{
    if constexpr (W_G >= 32) v += __shfl_down(v, 16, W_G);
    if constexpr (W_G >= 16) v += __shfl_down(v, 8, W_G);
    if constexpr (W_G >= 8)  v += __shfl_down(v, 4, W_G);
    if constexpr (W_G >= 4)  v += __shfl_down(v, 2, W_G);
    if constexpr (W_G >= 2)  v += __shfl_down(v, 1, W_G);
    return v;
}}

__device__ __forceinline__ float dot_p2_fdot2_lds(
    uint2 pk, const _Float16_2 xh[16], const uint32_t* l_lo, const uint32_t* l_hi
) {{
    float d = 0.0f;
    uint32_t u0 = pk.x, u1 = pk.y;
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[u0 & 0xFFu]),         xh[0],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[u0 & 0xFFu]),         xh[1],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[(u0 >> 8) & 0xFFu]),  xh[2],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[(u0 >> 8) & 0xFFu]),  xh[3],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[(u0 >> 16) & 0xFFu]), xh[4],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[(u0 >> 16) & 0xFFu]), xh[5],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[(u0 >> 24) & 0xFFu]), xh[6],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[(u0 >> 24) & 0xFFu]), xh[7],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[u1 & 0xFFu]),         xh[8],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[u1 & 0xFFu]),         xh[9],  d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[(u1 >> 8) & 0xFFu]),  xh[10], d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[(u1 >> 8) & 0xFFu]),  xh[11], d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[(u1 >> 16) & 0xFFu]), xh[12], d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[(u1 >> 16) & 0xFFu]), xh[13], d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_lo[(u1 >> 24) & 0xFFu]), xh[14], d, false);
    d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_hi[(u1 >> 24) & 0xFFu]), xh[15], d, false);
    return d;
}}

__device__ __forceinline__ float dot_p4_fdot2_lds(
    uint4 pk, const _Float16_2 xh[16], const uint32_t* l_p4
) {{
    float d = 0.0f;
    const uint32_t wv[4] = {{pk.x, pk.y, pk.z, pk.w}};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {{
        uint32_t u = wv[w];
        const int base = w * 4;
        d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_p4[u & 0xFFu]),         xh[base + 0], d, false);
        d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_p4[(u >> 8) & 0xFFu]),  xh[base + 1], d, false);
        d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_p4[(u >> 16) & 0xFFu]), xh[base + 2], d, false);
        d = __builtin_amdgcn_fdot2(u32_to_f16x2(l_p4[(u >> 24) & 0xFFu]), xh[base + 3], d, false);
    }}
    return d;
}}

__device__ __forceinline__ int32_t dot_p2_sudot4(uint2 pk, uint4 x0, uint4 x1, const uint32_t* l_p2) {{
    int32_t a = 0;
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[pk.x & 0xFFu],         true, (int)x0.x, a, false);
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[(pk.x >> 8) & 0xFFu],  true, (int)x0.y, a, false);
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[(pk.x >> 16) & 0xFFu], true, (int)x0.z, a, false);
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[(pk.x >> 24) & 0xFFu], true, (int)x0.w, a, false);
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[pk.y & 0xFFu],         true, (int)x1.x, a, false);
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[(pk.y >> 8) & 0xFFu],  true, (int)x1.y, a, false);
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[(pk.y >> 16) & 0xFFu], true, (int)x1.z, a, false);
    a = __builtin_amdgcn_sudot4(true, (int)l_p2[(pk.y >> 24) & 0xFFu], true, (int)x1.w, a, false);
    return a;
}}

__global__ __launch_bounds__(256)
void quant_x_q8_g32_kernel(
    const uint16_t* __restrict__ x_bf16,
    int8_t*         __restrict__ x_q8,
    __half*         __restrict__ x_sc,
    int n_groups_total
) {{
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g >= n_groups_total) return;
    const int64_t idx = (int64_t)g * 32 + lane;
    float v = bf16_to_f32(x_bf16[idx]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    float sc = fmaxf(amax / 127.0f, 1.0e-8f);
    int q = __float2int_rn(v / sc);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    x_q8[idx] = (int8_t)q;
    if (lane == 0) x_sc[g] = __float2half(sc);
}}

// ---- 1. Dense T=1 GEMV ----
template <int WAVES, int W_G, int R_SW, bool IS_P4, bool HAS_SOFTCAP, bool OUT_FP32>
__global__ __launch_bounds__(WAVES * 32)
void gemv_t1_fdot2_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const uint16_t* __restrict__ bias_bf16,
    const float*    __restrict__ bias_f32,
    void*           __restrict__ out_ptr,
    int rows, int n_groups, int bias_kind, float softcap
) {{
    __shared__ uint32_t l_a[256];
    __shared__ uint32_t l_b[IS_P4 ? 1 : 256];
    const int tid = threadIdx.x;
    if constexpr (IS_P4) {{
        for (int i = tid; i < 256; i += WAVES * 32) l_a[i] = c_p4_h2[i];
    }} else {{
        for (int i = tid; i < 256; i += WAVES * 32) {{ l_a[i] = c_p2_h2_lo[i]; l_b[i] = c_p2_h2_hi[i]; }}
    }}
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r0 = (blockIdx.x * SWPB + (tid / W_G)) * R_SW;
    const int gl = tid & (W_G - 1);
    if (r0 >= rows) return;

    float acc[R_SW];
    #pragma unroll
    for (int i = 0; i < R_SW; ++i) acc[i] = 0.0f;

    if constexpr (IS_P4) {{
        const int64_t pack_cols = (int64_t)n_groups * 16;
        for (int g = gl; g < n_groups; g += W_G) {{
            _Float16_2 xh[16];
            load_x_f16x2(x_bf16, g, xh);
            #pragma unroll
            for (int i = 0; i < R_SW; ++i) {{
                int ri = (r0 + i < rows) ? (r0 + i) : (rows - 1);
                uint4 pk = reinterpret_cast<const uint4*>(qp + (int64_t)ri * pack_cols)[g];
                acc[i] = fmaf(dot_p4_fdot2_lds(pk, xh, l_a), __half2float(df[(int64_t)ri * n_groups + g]), acc[i]);
            }}
        }}
    }} else {{
        const int64_t pack_cols = (int64_t)n_groups * 8;
        for (int g = gl; g < n_groups; g += W_G) {{
            _Float16_2 xh[16];
            load_x_f16x2(x_bf16, g, xh);
            #pragma unroll
            for (int i = 0; i < R_SW; ++i) {{
                int ri = (r0 + i < rows) ? (r0 + i) : (rows - 1);
                uint2 pk = reinterpret_cast<const uint2*>(qp + (int64_t)ri * pack_cols)[g];
                acc[i] = fmaf(dot_p2_fdot2_lds(pk, xh, l_a, l_b), __half2float(df[(int64_t)ri * n_groups + g]), acc[i]);
            }}
        }}
    }}

    #pragma unroll
    for (int i = 0; i < R_SW; ++i) {{
        float v = subwave_sum<W_G>(acc[i]);
        int ri = r0 + i;
        if (gl == 0 && ri < rows) {{
            if (bias_kind == 1) v += bf16_to_f32(bias_bf16[ri]);
            else if (bias_kind == 2) v += bias_f32[ri];
            if constexpr (HAS_SOFTCAP) {{
                float ab = bf16_to_f32(f32_to_bf16(v));
                v = tanhf(ab / softcap) * softcap;
            }}
            if constexpr (OUT_FP32) reinterpret_cast<float*>(out_ptr)[ri] = v;
            else reinterpret_cast<uint16_t*>(out_ptr)[ri] = f32_to_bf16(v);
        }}
    }}
}}

template <int WAVES, int W_G, bool HAS_SOFTCAP, bool OUT_FP32>
__global__ __launch_bounds__(WAVES * 32)
void gemv_t1_p2_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const uint16_t* __restrict__ bias_bf16,
    const float*    __restrict__ bias_f32,
    void*           __restrict__ out_ptr,
    int rows, int n_groups, int bias_kind, float softcap
) {{
    __shared__ uint32_t l_p2[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p2[i] = c_p2_i8x4[i];
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    const int64_t r64 = (int64_t)r;
    const uint2* qr = reinterpret_cast<const uint2*>(qp + r64 * (int64_t)n_groups * 8);
    const __half* dr = df + r64 * n_groups;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
    float acc = 0.0f;
    for (int g = gl; g < n_groups; g += W_G) {{
        acc = fmaf((float)dot_p2_sudot4(qr[g], x4[g * 2], x4[g * 2 + 1], l_p2),
                   __half2float(dr[g]) * __half2float(x_sc[g]), acc);
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) {{
        if (bias_kind == 1) v += bf16_to_f32(bias_bf16[r]);
        else if (bias_kind == 2) v += bias_f32[r];
        if constexpr (HAS_SOFTCAP) {{
            float ab = bf16_to_f32(f32_to_bf16(v));
            v = tanhf(ab / softcap) * softcap;
        }}
        if constexpr (OUT_FP32) reinterpret_cast<float*>(out_ptr)[r] = v;
        else reinterpret_cast<uint16_t*>(out_ptr)[r] = f32_to_bf16(v);
    }}
}}

// ---- 2. Generic Arbitrary-K Qwen4 MoE Gate+Up+SiLU & Down+WeightedReduce ----
// Fast RDNA4 sudot4 P2_0 Gate+Up+SiLU kernel
__global__ __launch_bounds__(128)
void moe_qwen4_gu_silu_p2_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ gu_q,
    const __half*   __restrict__ gu_d,
    const int64_t*  __restrict__ e_ids,
    uint16_t*       __restrict__ h_mid_bf16,
    int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de
) {{
    __shared__ uint32_t l_p2[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) l_p2[i] = c_p2_i8x4[i];
    __syncthreads();

    const int k = blockIdx.y;
    const int r = blockIdx.x * 4 + (tid >> 5);
    const int lane = tid & 31;
    if (r >= I_dim) return;

    const int64_t er = e_ids[k];
    const bool valid = (er >= 0 && er < num_experts);
    const int64_t eidx = valid ? er : 0;
    const int64_t pack_cols = (int64_t)n_groups * 8;

    const uint2* qg = reinterpret_cast<const uint2*>(gu_q + eidx * stride_qe + (int64_t)r * pack_cols);
    const __half* dg = gu_d + eidx * stride_de + (int64_t)r * n_groups;
    const uint2* qu = reinterpret_cast<const uint2*>(gu_q + eidx * stride_qe + (int64_t)(r + I_dim) * pack_cols);
    const __half* du = gu_d + eidx * stride_de + (int64_t)(r + I_dim) * n_groups;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);

    float ag = 0.0f, au = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {{
        uint4 x0 = x4[g * 2];
        uint4 x1 = x4[g * 2 + 1];
        float xs = __half2float(x_sc[g]);
        ag = fmaf((float)dot_p2_sudot4(qg[g], x0, x1, l_p2), __half2float(dg[g]) * xs, ag);
        au = fmaf((float)dot_p2_sudot4(qu[g], x0, x1, l_p2), __half2float(du[g]) * xs, au);
    }}
    float g_val = subwave_sum<32>(ag);
    float u_val = subwave_sum<32>(au);
    if (lane == 0) {{
        float silu_g = valid ? (g_val / (1.0f + expf(-g_val))) : 0.0f;
        h_mid_bf16[(int64_t)k * I_dim + r] = f32_to_bf16(silu_g * (valid ? u_val : 0.0f));
    }}
}}

// Fast RDNA4 sudot4 P2_0 Down+WeightedReduce kernel
template <int W_G>
__global__ __launch_bounds__(128)
void moe_qwen4_dn_reduce_p2_sd4_kernel(
    const int8_t*   __restrict__ hm_q8,
    const __half*   __restrict__ hm_sc,
    const uint8_t*  __restrict__ dn_q,
    const __half*   __restrict__ dn_d,
    const int64_t*  __restrict__ e_ids,
    const float*    __restrict__ w_tok,
    uint16_t*       __restrict__ out_bf16,
    int K_exp, int H_dim, int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de
) {{
    __shared__ uint32_t l_p2[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) l_p2[i] = c_p2_i8x4[i];
    __syncthreads();

    constexpr int SWPB = 128 / W_G;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= H_dim) return;

    const int64_t pack_cols = (int64_t)n_groups * 8;
    const int64_t r64 = (int64_t)r;
    float acc = 0.0f;

    for (int k = 0; k < K_exp; ++k) {{
        int64_t er = e_ids[k];
        if (er < 0 || er >= num_experts) continue;
        float wk = w_tok[k];
        const uint2* qr = reinterpret_cast<const uint2*>(dn_q + er * stride_qe + r64 * pack_cols);
        const __half* dr = dn_d + er * stride_de + r64 * n_groups;
        const uint4* x4 = reinterpret_cast<const uint4*>(hm_q8 + (int64_t)k * I_dim);
        const __half* xs = hm_sc + (int64_t)k * n_groups;
        for (int g = gl; g < n_groups; g += W_G) {{
            float sc = __half2float(dr[g]) * __half2float(xs[g]) * wk;
            acc = fmaf((float)dot_p2_sudot4(qr[g], x4[g * 2], x4[g * 2 + 1], l_p2), sc, acc);
        }}
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) out_bf16[r] = f32_to_bf16(v);
}}

// fdot2 fallback (used for P4_0 MoE experts)
template <bool IS_P4>
__global__ __launch_bounds__(128)
void moe_qwen4_gu_silu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ gu_q,
    const __half*   __restrict__ gu_d,
    const int64_t*  __restrict__ e_ids,
    uint16_t*       __restrict__ h_mid_bf16,
    int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de
) {{
    __shared__ uint32_t l_a[256];
    __shared__ uint32_t l_b[IS_P4 ? 1 : 256];
    const int tid = threadIdx.x;
    if constexpr (IS_P4) {{
        for (int i = tid; i < 256; i += 128) l_a[i] = c_p4_h2[i];
    }} else {{
        for (int i = tid; i < 256; i += 128) {{ l_a[i] = c_p2_h2_lo[i]; l_b[i] = c_p2_h2_hi[i]; }}
    }}
    __syncthreads();

    const int k = blockIdx.y;
    const int r = blockIdx.x * 4 + (tid >> 5);
    const int lane = tid & 31;
    if (r >= I_dim) return;

    const int64_t er = e_ids[k];
    const bool valid = (er >= 0 && er < num_experts);
    const int64_t eidx = valid ? er : 0;
    const int64_t bytes_per_g = IS_P4 ? 16 : 8;
    const int64_t pack_cols = (int64_t)n_groups * bytes_per_g;

    const uint8_t* qg = gu_q + eidx * stride_qe + (int64_t)r * pack_cols;
    const __half*  dg = gu_d + eidx * stride_de + (int64_t)r * n_groups;
    const uint8_t* qu = qg + (int64_t)I_dim * pack_cols;
    const __half*  du = dg + (int64_t)I_dim * n_groups;

    float ag = 0.0f, au = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {{
        _Float16_2 xh[16];
        load_x_f16x2(x_bf16, g, xh);
        if constexpr (IS_P4) {{
            uint4 pkg = reinterpret_cast<const uint4*>(qg)[g];
            uint4 pku = reinterpret_cast<const uint4*>(qu)[g];
            ag = fmaf(dot_p4_fdot2_lds(pkg, xh, l_a), __half2float(dg[g]), ag);
            au = fmaf(dot_p4_fdot2_lds(pku, xh, l_a), __half2float(du[g]), au);
        }} else {{
            uint2 pkg = reinterpret_cast<const uint2*>(qg)[g];
            uint2 pku = reinterpret_cast<const uint2*>(qu)[g];
            ag = fmaf(dot_p2_fdot2_lds(pkg, xh, l_a, l_b), __half2float(dg[g]), ag);
            au = fmaf(dot_p2_fdot2_lds(pku, xh, l_a, l_b), __half2float(du[g]), au);
        }}
    }}
    float g_val = subwave_sum<32>(ag);
    float u_val = subwave_sum<32>(au);
    if (lane == 0) {{
        float silu_g = valid ? (g_val / (1.0f + expf(-g_val))) : 0.0f;
        h_mid_bf16[(int64_t)k * I_dim + r] = f32_to_bf16(silu_g * (valid ? u_val : 0.0f));
    }}
}}

template <bool IS_P4, int W_G>
__global__ __launch_bounds__(128)
void moe_qwen4_dn_reduce_kernel(
    const uint16_t* __restrict__ h_mid_bf16,
    const uint8_t*  __restrict__ dn_q,
    const __half*   __restrict__ dn_d,
    const int64_t*  __restrict__ e_ids,
    const float*    __restrict__ w_tok,
    uint16_t*       __restrict__ out_bf16,
    int K_exp, int H_dim, int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de
) {{
    __shared__ uint32_t l_a[256];
    __shared__ uint32_t l_b[IS_P4 ? 1 : 256];
    const int tid = threadIdx.x;
    if constexpr (IS_P4) {{
        for (int i = tid; i < 256; i += 128) l_a[i] = c_p4_h2[i];
    }} else {{
        for (int i = tid; i < 256; i += 128) {{ l_a[i] = c_p2_h2_lo[i]; l_b[i] = c_p2_h2_hi[i]; }}
    }}
    __syncthreads();

    constexpr int SWPB = 128 / W_G;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= H_dim) return;

    const int64_t bytes_per_g = IS_P4 ? 16 : 8;
    const int64_t pack_cols = (int64_t)n_groups * bytes_per_g;
    const int64_t r64 = (int64_t)r;
    float acc = 0.0f;

    for (int k = 0; k < K_exp; ++k) {{
        int64_t er = e_ids[k];
        if (er < 0 || er >= num_experts) continue;
        float wk = w_tok[k];
        const uint8_t* qr = dn_q + er * stride_qe + r64 * pack_cols;
        const __half*  dr = dn_d + er * stride_de + r64 * n_groups;
        const uint16_t* xk = h_mid_bf16 + (int64_t)k * I_dim;
        for (int g = gl; g < n_groups; g += W_G) {{
            _Float16_2 xh[16];
            load_x_f16x2(xk, g, xh);
            float sc = __half2float(dr[g]) * wk;
            if constexpr (IS_P4) {{
                acc = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qr)[g], xh, l_a), sc, acc);
            }} else {{
                acc = fmaf(dot_p2_fdot2_lds(reinterpret_cast<const uint2*>(qr)[g], xh, l_a, l_b), sc, acc);
            }}
        }}
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) out_bf16[r] = f32_to_bf16(v);
}}

// ---- 3. Fused HyperConnection Kernels ----
// Stream-wise 1+weight RMSNorm over h4[HC_COUNT, HS] (grid=HC_COUNT, block=256)
__global__ __launch_bounds__(256)
void hc_norm_kernel(
    const uint16_t* __restrict__ h4,
    const uint16_t* __restrict__ w_norm,
    uint16_t*       __restrict__ normed,
    int HS, float eps
) {{
    __shared__ float smem[8];
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t base = (int64_t)s * HS;
    float ss = 0.0f;
    for (int d = tid; d < HS; d += 256) {{
        float x = bf16_to_f32(h4[base + d]);
        ss += x * x;
    }}
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {{
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 8);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / (float)HS) + eps);
    }}
    __syncthreads();
    const float inv = smem[0];
    for (int d = tid; d < HS; d += 256) {{
        int64_t idx = base + d;
        float x = bf16_to_f32(h4[idx]);
        float w = 1.0f + bf16_to_f32(w_norm[idx]);
        normed[idx] = f32_to_bf16(x * inv * w);
    }}
}}

// Computes BOTH silu(down @ normed * (1/hc_count)) AND block_inject @ normed in 1 launch!
// grid((down_rows + 3) / 4 + 1), block(128) (4 waves = 4 rows; last CTA computes hc_count inj rows)
__global__ __launch_bounds__(128)
void hc_down_silu_inj_p4_kernel(
    const uint16_t* __restrict__ normed,
    const uint8_t*  __restrict__ down_qp,
    const __half*   __restrict__ down_df,
    const uint16_t* __restrict__ inj_w,
    uint16_t*       __restrict__ md_silu,
    uint16_t*       __restrict__ inj_out,
    int down_rows, int n_groups, int hc_count
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bidx = blockIdx.x;
    const int inj_cta = (down_rows + 3) >> 2;

    if (bidx == inj_cta) {{
        if (wid < hc_count) {{
            const int cols = n_groups * 32;
            const int64_t row_off = (int64_t)wid * cols;
            float acc = 0.0f;
            const uint4* wp = reinterpret_cast<const uint4*>(inj_w + row_off);
            const uint4* np = reinterpret_cast<const uint4*>(normed);
            const int n_u4 = cols >> 3;
            for (int i = lane; i < n_u4; i += 32) {{
                uint4 wv = wp[i];
                uint4 nv = np[i];
                acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)), bf16_to_f32((uint16_t)(nv.x & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)),      bf16_to_f32((uint16_t)(nv.x >> 16)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), bf16_to_f32((uint16_t)(nv.y & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)),      bf16_to_f32((uint16_t)(nv.y >> 16)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), bf16_to_f32((uint16_t)(nv.z & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)),      bf16_to_f32((uint16_t)(nv.z >> 16)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), bf16_to_f32((uint16_t)(nv.w & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)),      bf16_to_f32((uint16_t)(nv.w >> 16)), acc);
            }}
            float s = subwave_sum<32>(acc);
            if (lane == 0) inj_out[wid] = f32_to_bf16(s);
        }}
        return;
    }}

    for (int i = tid; i < 256; i += 128) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    const int r = bidx * 4 + wid;
    if (r >= down_rows) return;
    const int64_t pack_cols = (int64_t)n_groups * 16;
    const uint4* qr = reinterpret_cast<const uint4*>(down_qp + (int64_t)r * pack_cols);
    const __half* dr = down_df + (int64_t)r * n_groups;
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {{
        _Float16_2 xh[16];
        load_x_f16x2(normed, g, xh);
        acc = fmaf(dot_p4_fdot2_lds(qr[g], xh, l_p4), __half2float(dr[g]), acc);
    }}
    float v = subwave_sum<32>(acc);
    if (lane == 0) {{
        float scaled = bf16_round_f32(v) * (1.0f / (float)hc_count);
        md_silu[r] = f32_to_bf16(scaled / (1.0f + expf(-scaled)));
    }}
}}

// Fuses input_mix_weight_up (8192 x 256 P4) + sigmoid(up) * normed + stream mean -> x_in[2048]!
// Specialized 1 Wave32 per hidden dim d (4 streams x 8 groups = 32 lanes), grid(HS/4), block(128).
__global__ __launch_bounds__(128)
void hc_up_mix_p4_kernel(
    const uint16_t* __restrict__ md_silu,
    const uint16_t* __restrict__ normed,
    const uint8_t*  __restrict__ up_qp,
    const __half*   __restrict__ up_df,
    uint16_t*       __restrict__ x_in,
    int HS
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    const int d = blockIdx.x * 4 + (tid >> 5);
    if (d >= HS) return;
    const int lane = tid & 31;
    const int s = lane >> 3;  // 0..3
    const int g = lane & 7;   // 0..7 (since cols=256 => 8 groups)

    _Float16_2 xh[16];
    load_x_f16x2(md_silu, g, xh);

    const int64_t row = (int64_t)s * HS + d;
    uint4 pk = reinterpret_cast<const uint4*>(up_qp + row * 128)[g];
    float sc = __half2float(up_df[row * 8 + g]);
    float partial = dot_p4_fdot2_lds(pk, xh, l_p4) * sc;

    // Reduce across the 8 groups for stream s (XOR mask 4, 2, 1)
    partial += __shfl_xor(partial, 4, 32);
    partial += __shfl_xor(partial, 2, 32);
    partial += __shfl_xor(partial, 1, 32);

    float contrib = 0.0f;
    if (g == 0) {{
        float gate = 1.0f / (1.0f + expf(-bf16_round_f32(partial)));
        contrib = gate * bf16_to_f32(normed[row]);
    }}
    // Sum contributions from lanes 0, 8, 16, 24 via XOR 8 and 16
    contrib += __shfl_xor(contrib, 8, 32);
    contrib += __shfl_xor(contrib, 16, 32);
    if (lane == 0) {{
        x_in[d] = f32_to_bf16(contrib * 0.25f);
    }}
}}

// Vectorized HyperConnection inject: h4_out[s, d] = h4[s, d] + blk[d] * (2 * sigmoid(inj[s] * 0.25))
__global__ __launch_bounds__(256)
void hc_inject_kernel(
    const uint16_t* __restrict__ h4,
    const uint16_t* __restrict__ blk,
    const uint16_t* __restrict__ inj,
    uint16_t*       __restrict__ out,
    int HS, int hc_count
) {{
    const int d = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (d >= HS) return;
    const uint2 bv = *reinterpret_cast<const uint2*>(blk + d);
    float b0 = bf16_to_f32((uint16_t)(bv.x & 0xFFFFu));
    float b1 = bf16_to_f32((uint16_t)(bv.x >> 16));
    float b2 = bf16_to_f32((uint16_t)(bv.y & 0xFFFFu));
    float b3 = bf16_to_f32((uint16_t)(bv.y >> 16));
    for (int s = 0; s < hc_count; ++s) {{
        float w = 2.0f / (1.0f + expf(-(bf16_to_f32(inj[s]) * 0.25f)));
        int64_t idx = (int64_t)s * HS + d;
        const uint2 hv = *reinterpret_cast<const uint2*>(h4 + idx);
        uint2 ov;
        uint16_t o0 = f32_to_bf16(bf16_to_f32((uint16_t)(hv.x & 0xFFFFu)) + b0 * w);
        uint16_t o1 = f32_to_bf16(bf16_to_f32((uint16_t)(hv.x >> 16))      + b1 * w);
        uint16_t o2 = f32_to_bf16(bf16_to_f32((uint16_t)(hv.y & 0xFFFFu)) + b2 * w);
        uint16_t o3 = f32_to_bf16(bf16_to_f32((uint16_t)(hv.y >> 16))      + b3 * w);
        ov.x = (uint32_t)o0 | ((uint32_t)o1 << 16);
        ov.y = (uint32_t)o2 | ((uint32_t)o3 << 16);
        *reinterpret_cast<uint2*>(out + idx) = ov;
    }}
}}

// ---- 4. Fast BF16 GEMV & MoE Router + Shared Expert Fused Kernels ----
// Generic Wave32-per-row BF16 GEMV (writes float or bf16)
template <bool OUT_FP32>
__global__ __launch_bounds__(128)
void bf16_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    void*           __restrict__ out_ptr,
    int rows, int cols
) {{
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const uint4* wp = reinterpret_cast<const uint4*>(w_bf16 + (int64_t)r * cols);
    const uint4* xp = reinterpret_cast<const uint4*>(x_bf16);
    const int n_u4 = cols >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n_u4; i += 32) {{
        uint4 wv = wp[i];
        uint4 xv = xp[i];
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)), acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)),      bf16_to_f32((uint16_t)(xv.x >> 16)), acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)), acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)),      bf16_to_f32((uint16_t)(xv.y >> 16)), acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.z & 0xFFFFu)), acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)),      bf16_to_f32((uint16_t)(xv.z >> 16)), acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.w & 0xFFFFu)), acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)),      bf16_to_f32((uint16_t)(xv.w >> 16)), acc);
    }}
    float v = subwave_sum<32>(acc);
    if (lane == 0) {{
        if constexpr (OUT_FP32) reinterpret_cast<float*>(out_ptr)[r] = bf16_round_f32(v);
        else reinterpret_cast<uint16_t*>(out_ptr)[r] = f32_to_bf16(v);
    }}
}}

// Softmax + TopK + Normalize over E=256 logits in 1 CTA!
__global__ __launch_bounds__(256)
void moe_softmax_topk_kernel(
    const float* __restrict__ logits,
    int64_t*     __restrict__ out_idx,
    float*       __restrict__ out_w,
    int E, int top_k, bool norm_topk
) {{
    __shared__ float smem[256];
    __shared__ float red[8];
    const int tid = threadIdx.x;
    float v = (tid < E) ? logits[tid] : -1.0e30f;

    float mx = v;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {{
        float m = (tid < 8) ? red[tid] : -1.0e30f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 8));
        if (tid == 0) red[0] = m;
    }}
    __syncthreads();
    float ev = (tid < E) ? expf(v - red[0]) : 0.0f;

    float es = ev;
    for (int off = 16; off > 0; off >>= 1) es += __shfl_xor(es, off, 32);
    if ((tid & 31) == 0) red[tid >> 5] = es;
    __syncthreads();
    if (tid < 32) {{
        float s = (tid < 8) ? red[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, 8);
        if (tid == 0) red[0] = 1.0f / s;
    }}
    __syncthreads();
    smem[tid] = ev * red[0];
    __syncthreads();

    // Wave 0 selects top_k across 256 elements (8 per lane)
    if (tid < 32) {{
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {{
            float bv = -2.0f;
            int bi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {{
                int idx = tid * 8 + j;
                float val = smem[idx];
                if (idx < E && val > bv) {{ bv = val; bi = idx; }}
            }}
            for (int off = 16; off > 0; off >>= 1) {{
                float ov = __shfl_xor(bv, off, 32);
                int oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
            }}
            if (tid == 0) {{
                out_idx[k] = (int64_t)bi;
                out_w[k] = bv;
                w_sum += bv;
                smem[bi] = -2.0f;
            }}
            __threadfence_block();
        }}
        if (tid == 0 && norm_topk && w_sum > 0.0f) {{
            float inv = 1.0f / w_sum;
            for (int k = 0; k < top_k; ++k) out_w[k] = bf16_round_f32(out_w[k] * inv);
        }}
    }}
}}

// Fused shared_expert gate_proj + up_proj (P4_0) + SiLU*up AND shared_expert_gate scalar!
// grid((I_dim + 1) / 2 + 1), block(64): 1 wave for gate row r, 1 wave for up row r (2 rows/CTA),
// except last CTA computes se_gate = sigmoid(dot(seg_w, x))!
__global__ __launch_bounds__(64)
void se_gu_silu_gate_p4_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ gu_qp,
    const __half*   __restrict__ gu_df,
    const uint16_t* __restrict__ seg_w,
    uint16_t*       __restrict__ h_se,
    float*          __restrict__ se_gate_out,
    int I_dim, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int r = blockIdx.x;

    if (r == I_dim) {{
        if (wid == 0) {{
            const int cols = n_groups * 32;
            const uint4* wp = reinterpret_cast<const uint4*>(seg_w);
            const uint4* xp = reinterpret_cast<const uint4*>(x_bf16);
            const int n_u4 = cols >> 3;
            float acc = 0.0f;
            for (int i = lane; i < n_u4; i += 32) {{
                uint4 wv = wp[i];
                uint4 xv = xp[i];
                acc = fmaf(bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.x & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.x >> 16)),      bf16_to_f32((uint16_t)(xv.x >> 16)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.y & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.y >> 16)),      bf16_to_f32((uint16_t)(xv.y >> 16)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.z & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.z >> 16)),      bf16_to_f32((uint16_t)(xv.z >> 16)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), bf16_to_f32((uint16_t)(xv.w & 0xFFFFu)), acc);
                acc = fmaf(bf16_to_f32((uint16_t)(wv.w >> 16)),      bf16_to_f32((uint16_t)(xv.w >> 16)), acc);
            }}
            float s = subwave_sum<32>(acc);
            if (lane == 0) se_gate_out[0] = 1.0f / (1.0f + expf(-bf16_round_f32(s)));
        }}
        return;
    }}

    for (int i = tid; i < 256; i += 64) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    const int64_t pack_cols = (int64_t)n_groups * 16;
    const int64_t row_idx = (wid == 0) ? (int64_t)r : (int64_t)(r + I_dim);
    const uint4* qr = reinterpret_cast<const uint4*>(gu_qp + row_idx * pack_cols);
    const __half* dr = gu_df + row_idx * n_groups;
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {{
        _Float16_2 xh[16];
        load_x_f16x2(x_bf16, g, xh);
        acc = fmaf(dot_p4_fdot2_lds(qr[g], xh, l_p4), __half2float(dr[g]), acc);
    }}
    float v = subwave_sum<32>(acc);
    __shared__ float s_g;
    if (wid == 0 && lane == 0) s_g = bf16_round_f32(v);
    __syncthreads();
    if (wid == 1 && lane == 0) {{
        float g = s_g;
        float u = bf16_round_f32(v);
        float sg = bf16_round_f32(g / (1.0f + expf(-g)));
        h_se[r] = f32_to_bf16(sg * u);
    }}
}}

// Fused se_down (2048 x 512 P4_0, ng=16) * se_gate + e_out -> mlp_out!
__global__ __launch_bounds__(128)
void se_down_add_p4_kernel(
    const uint16_t* __restrict__ h_se,
    const uint8_t*  __restrict__ dn_qp,
    const __half*   __restrict__ dn_df,
    const uint16_t* __restrict__ e_out,
    const float*    __restrict__ se_gate,
    uint16_t*       __restrict__ mlp_out,
    int rows, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    // W_G = 16 since n_groups = 16 -> 8 rows per CTA
    const int r = blockIdx.x * 8 + (tid >> 4);
    const int gl = tid & 15;
    if (r >= rows) return;
    const uint4* qr = reinterpret_cast<const uint4*>(dn_qp + (int64_t)r * (int64_t)n_groups * 16);
    const __half* dr = dn_df + (int64_t)r * n_groups;
    float acc = 0.0f;
    for (int g = gl; g < n_groups; g += 16) {{
        _Float16_2 xh[16];
        load_x_f16x2(h_se, g, xh);
        acc = fmaf(dot_p4_fdot2_lds(qr[g], xh, l_p4), __half2float(dr[g]), acc);
    }}
    float v = subwave_sum<16>(acc);
    if (gl == 0) {{
        float sd = bf16_round_f32(v) * se_gate[0];
        mlp_out[r] = f32_to_bf16(bf16_to_f32(e_out[r]) + sd);
    }}
}}

// ---- 5. Fused GatedDeltaNet HIP Kernels ----
__global__ __launch_bounds__(256)
void gdn_conv_update_silu_kernel(
    const uint16_t* __restrict__ qkv_raw,
    uint16_t*       __restrict__ conv_state,  // [C, 4]
    const uint16_t* __restrict__ conv_w,      // [C, 4]
    uint16_t*       __restrict__ qkv_out,
    int C
) {{
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int64_t base = (int64_t)c * 4;
    uint2 st = *reinterpret_cast<const uint2*>(conv_state + base);
    uint2 wv = *reinterpret_cast<const uint2*>(conv_w + base);
    uint16_t s1 = (uint16_t)(st.x >> 16);
    uint16_t s2 = (uint16_t)(st.y & 0xFFFFu);
    uint16_t s3 = (uint16_t)(st.y >> 16);
    uint16_t s4 = qkv_raw[c];
    uint2 nst;
    nst.x = (uint32_t)s1 | ((uint32_t)s2 << 16);
    nst.y = (uint32_t)s3 | ((uint32_t)s4 << 16);
    *reinterpret_cast<uint2*>(conv_state + base) = nst;

    float acc = bf16_to_f32(s1) * bf16_to_f32((uint16_t)(wv.x & 0xFFFFu));
    acc = fmaf(bf16_to_f32(s2), bf16_to_f32((uint16_t)(wv.x >> 16)), acc);
    acc = fmaf(bf16_to_f32(s3), bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), acc);
    acc = fmaf(bf16_to_f32(s4), bf16_to_f32((uint16_t)(wv.y >> 16)), acc);
    qkv_out[c] = f32_to_bf16(acc / (1.0f + expf(-acc)));
}}

// Single-kernel GatedDeltaCore + RMSNormGated across all num_v_heads (1 CTA per vh, 128 threads = 4 waves)
// Assumptions checked at launch: HEAD_K == 128, HEAD_V == 128.
template <bool DT_IS_F32>
__global__ __launch_bounds__(128)
void gdn_core_rmsnorm_kernel(
    const uint16_t* __restrict__ qkv_conv,
    const uint16_t* __restrict__ z_bf16,
    const uint16_t* __restrict__ ab_bf16,    // [2 * num_v_heads] (b first, a second)
    const float*    __restrict__ A_log,
    const void*     __restrict__ dt_bias_ptr,
    float*          __restrict__ rec_state,  // [num_v_heads, 128, 128]
    const uint16_t* __restrict__ norm_w,     // [128]
    uint16_t*       __restrict__ out_bf16,   // [num_v_heads * 128]
    int kv_group_ratio, int num_v_heads, int key_dim, float rms_eps, bool use_silu
) {{
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_o[128];
    __shared__ float s_red[4][32];

    const int vh = blockIdx.x;
    const int kh = vh / kv_group_ratio;
    const int tid = threadIdx.x;       // 0..127
    const int wid = tid >> 5;          // 0..3
    const int lane = tid & 31;         // 0..31

    // Step 1: Load and L2-normalize q & k across 128 dims + cache v
    float q_raw = bf16_to_f32(qkv_conv[kh * 128 + tid]);
    float k_raw = bf16_to_f32(qkv_conv[key_dim + kh * 128 + tid]);
    float v_val = bf16_to_f32(qkv_conv[2 * key_dim + vh * 128 + tid]);
    s_v[tid] = v_val;

    float q2 = q_raw * q_raw, k2 = k_raw * k_raw;
    for (int off = 16; off > 0; off >>= 1) {{
        q2 += __shfl_xor(q2, off, 32);
        k2 += __shfl_xor(k2, off, 32);
    }}
    if (lane == 0) {{ s_red[0][wid] = q2; s_red[1][wid] = k2; }}
    __syncthreads();
    float inv_q = rsqrtf(s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + 1.0e-6f) * 0.08838834764831845f; // 1/sqrt(128)
    float inv_k = rsqrtf(s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + 1.0e-6f);
    s_q[tid] = q_raw * inv_q;
    s_k[tid] = k_raw * inv_k;
    __syncthreads();

    float bv = bf16_to_f32(ab_bf16[vh]);
    float av = bf16_to_f32(ab_bf16[num_v_heads + vh]);
    float beta = 1.0f / (1.0f + expf(-bv));
    float dt_b = DT_IS_F32
        ? reinterpret_cast<const float*>(dt_bias_ptr)[vh]
        : bf16_to_f32(reinterpret_cast<const uint16_t*>(dt_bias_ptr)[vh]);
    float u = av + dt_b;
    float sp = (u > 20.0f) ? u : log1pf(expf(u));
    float g_exp = expf(-expf(A_log[vh]) * sp);

    float* rec_vh = rec_state + (int64_t)vh * 16384;
    const int k_base = wid * 32;

    // Step 2: 4 chunks of 32 V columns; wave w handles 32 K rows so 32 floats stay in registers!
    for (int v0 = 0; v0 < 128; v0 += 32) {{
        const int v_col = v0 + lane;
        float sv[32];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {{
            float s = rec_vh[(k_base + r) * 128 + v_col] * g_exp;
            sv[r] = s;
            kv_part = fmaf(s, s_k[k_base + r], kv_part);
        }}
        s_red[wid][lane] = kv_part;
        __syncthreads();
        float kv_mem = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        float delta = (s_v[v_col] - kv_mem) * beta;
        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {{
            float ns = fmaf(s_k[k_base + r], delta, sv[r]);
            rec_vh[(k_base + r) * 128 + v_col] = ns;
            o_part = fmaf(ns, s_q[k_base + r], o_part);
        }}
        s_red[wid][lane] = o_part;
        __syncthreads();
        if (wid == 0) {{
            s_o[v_col] = bf16_round_f32(s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]);
        }}
        __syncthreads();
    }}

    // Step 3: RMSNormGated epilogue in LDS/registers
    float o_raw = s_o[tid];
    float o2 = o_raw * o_raw;
    for (int off = 16; off > 0; off >>= 1) o2 += __shfl_xor(o2, off, 32);
    if (lane == 0) s_red[0][wid] = o2;
    __syncthreads();
    float inv_rms = rsqrtf((s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]) * (1.0f / 128.0f) + rms_eps);
    float o_cast = bf16_round_f32(o_raw * inv_rms);
    float nw = bf16_to_f32(norm_w[tid]);
    float zv = bf16_to_f32(z_bf16[vh * 128 + tid]);
    float sig = 1.0f / (1.0f + expf(-zv));
    float gate_v = use_silu ? (zv * sig) : sig;
    out_bf16[vh * 128 + tid] = f32_to_bf16((o_cast * nw) * gate_v);
}}

// ---- PyBind11 Wrappers ----
torch::Tensor gemv_t1_hip(
    torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df,
    c10::optional<torch::Tensor> bias, bool is_p4, float softcap, bool out_fp32, bool use_sd4_p2
) {{
    const int rows = qp.size(0), ng = df.size(1), cols = ng * 32;
    auto out = torch::empty({{rows}}, x_bf16.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    int bias_kind = 0;
    const uint16_t* b16 = nullptr;
    const float* b32 = nullptr;
    if (bias.has_value()) {{
        if (bias->scalar_type() == torch::kFloat32) {{ bias_kind = 2; b32 = bias->data_ptr<float>(); }}
        else {{ bias_kind = 1; b16 = reinterpret_cast<const uint16_t*>(bias->data_ptr()); }}
    }}
    const bool has_sc = (softcap > 0.0f);

    if (!is_p4 && use_sd4_p2) {{
        auto xq = torch::empty({{cols}}, x_bf16.options().dtype(torch::kInt8));
        auto xs = torch::empty({{ng}}, x_bf16.options().dtype(torch::kFloat16));
        quant_x_q8_g32_kernel<<<(ng + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), ng);
        if ((ng & 31) == 0 && rows >= 1024) {{
            dim3 grid((rows + 3) / 4), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 32, true, true><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 32, false, true><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_p2_sd4_kernel<4, 32, false, false><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }} else if ((ng & 15) == 0) {{
            dim3 grid((rows + 7) / 8), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 16, true, true><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 16, false, true><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_p2_sd4_kernel<4, 16, false, false><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }} else {{
            dim3 grid((rows + 15) / 16), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 8, true, true><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 8, false, true><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_p2_sd4_kernel<4, 8, false, false><<<grid, block, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }}
        return out;
    }}

    if (is_p4) {{
        if ((ng & 31) == 0 && rows <= 512 && !has_sc && !out_fp32) {{
            dim3 grid(rows), block(32);
            gemv_t1_fdot2_kernel<1, 32, 1, true, false, false><<<grid, block, 0, st>>>(
                reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()),
                b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap);
        }} else if ((ng & 15) == 0) {{
            dim3 grid((rows + 15) / 16), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, true, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, true, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 16, 2, true, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }} else {{
            dim3 grid((rows + 15) / 16), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 1, true, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 1, true, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 8, 1, true, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }}
    }} else {{
        dim3 grid((rows + 15) / 16), block(128);
        if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, false, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, false, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        else {{ gemv_t1_fdot2_kernel<4, 16, 2, false, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
    }}
    return out;
}}

torch::Tensor moe_qwen4_t1_hip(
    torch::Tensor x_bf16,
    torch::Tensor gu_q, torch::Tensor gu_d,
    torch::Tensor dn_q, torch::Tensor dn_d,
    torch::Tensor e_ids, torch::Tensor w_tok,
    int I_dim, bool is_p4_gu, bool is_p4_dn
) {{
    auto x_c = x_bf16.contiguous();
    auto e_c = e_ids.contiguous();
    auto w_c = w_tok.contiguous();
    const int K_exp = (int)e_c.size(0);
    const int num_experts = (int)gu_q.size(0);
    const int ng_gu = (int)gu_d.size(2);
    const int H_dim = (int)dn_q.size(1);
    const int ng_dn = (int)dn_d.size(2);
    auto h_mid = torch::empty({{K_exp, I_dim}}, x_c.options().dtype(torch::kBFloat16));
    auto out = torch::empty({{1, H_dim}}, x_c.options().dtype(torch::kBFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();

    dim3 g1((I_dim + 3) / 4, K_exp), b1(128);
    if (is_p4_gu) {{
        moe_qwen4_gu_silu_kernel<true><<<g1, b1, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
            gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            e_c.data_ptr<int64_t>(), reinterpret_cast<uint16_t*>(h_mid.data_ptr()),
            I_dim, ng_gu, num_experts, gu_q.stride(0), gu_d.stride(0));
    }} else {{
        auto xq = torch::empty({{ng_gu * 32}}, x_c.options().dtype(torch::kInt8));
        auto xs = torch::empty({{ng_gu}}, x_c.options().dtype(torch::kFloat16));
        quant_x_q8_g32_kernel<<<(ng_gu + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), ng_gu);
        moe_qwen4_gu_silu_p2_sd4_kernel<<<g1, b1, 0, st>>>(
            xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
            gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            e_c.data_ptr<int64_t>(), reinterpret_cast<uint16_t*>(h_mid.data_ptr()),
            I_dim, ng_gu, num_experts, gu_q.stride(0), gu_d.stride(0));
    }}

    if (!is_p4_dn) {{
        const int tot_g = K_exp * ng_dn;
        auto hq = torch::empty({{K_exp * I_dim}}, x_c.options().dtype(torch::kInt8));
        auto hs = torch::empty({{tot_g}}, x_c.options().dtype(torch::kFloat16));
        quant_x_q8_g32_kernel<<<(tot_g + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(h_mid.data_ptr()), hq.data_ptr<int8_t>(), reinterpret_cast<__half*>(hs.data_ptr()), tot_g);
        if ((ng_dn & 15) == 0 && ng_dn <= 16) {{
            dim3 g2((H_dim + 7) / 8), b2(128);
            moe_qwen4_dn_reduce_p2_sd4_kernel<16><<<g2, b2, 0, st>>>(
                hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()),
                dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()),
                e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
                reinterpret_cast<uint16_t*>(out.data_ptr()),
                K_exp, H_dim, I_dim, ng_dn, num_experts, dn_q.stride(0), dn_d.stride(0));
        }} else {{
            dim3 g2((H_dim + 3) / 4), b2(128);
            moe_qwen4_dn_reduce_p2_sd4_kernel<32><<<g2, b2, 0, st>>>(
                hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()),
                dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()),
                e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
                reinterpret_cast<uint16_t*>(out.data_ptr()),
                K_exp, H_dim, I_dim, ng_dn, num_experts, dn_q.stride(0), dn_d.stride(0));
        }}
        return out;
    }}

    if ((ng_dn & 15) == 0 && ng_dn <= 16) {{
        dim3 g2((H_dim + 7) / 8), b2(128);
        moe_qwen4_dn_reduce_kernel<true, 16><<<g2, b2, 0, st>>>(
            reinterpret_cast<const uint16_t*>(h_mid.data_ptr()),
            dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()),
            e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            K_exp, H_dim, I_dim, ng_dn, num_experts, dn_q.stride(0), dn_d.stride(0));
    }} else {{
        dim3 g2((H_dim + 3) / 4), b2(128);
        moe_qwen4_dn_reduce_kernel<true, 32><<<g2, b2, 0, st>>>(
            reinterpret_cast<const uint16_t*>(h_mid.data_ptr()),
            dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()),
            e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            K_exp, H_dim, I_dim, ng_dn, num_experts, dn_q.stride(0), dn_d.stride(0));
    }}
    return out;
}}

std::vector<torch::Tensor> hc_pre_hip(
    torch::Tensor h4, torch::Tensor hc_norm_w,
    torch::Tensor down_qp, torch::Tensor down_df,
    torch::Tensor up_qp, torch::Tensor up_df,
    torch::Tensor inj_w, float hc_eps
) {{
    const int hc_count = 4;
    const int HS = (int)(hc_norm_w.numel() / hc_count);
    const int down_rows = (int)down_qp.size(0);
    const int ng_down = (int)down_df.size(1);
    auto opts = h4.options();
    auto normed = torch::empty({{hc_count * HS}}, opts.dtype(torch::kBFloat16));
    auto md_silu = torch::empty({{down_rows}}, opts.dtype(torch::kBFloat16));
    auto inj_out = torch::empty({{hc_count}}, opts.dtype(torch::kBFloat16));
    auto x_in = torch::empty({{HS}}, opts.dtype(torch::kBFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();

    hc_norm_kernel<<<hc_count, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(h4.data_ptr()),
        reinterpret_cast<const uint16_t*>(hc_norm_w.data_ptr()),
        reinterpret_cast<uint16_t*>(normed.data_ptr()), HS, hc_eps);

    hc_down_silu_inj_p4_kernel<<<(down_rows + 3) / 4 + 1, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(normed.data_ptr()),
        down_qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(down_df.data_ptr()),
        reinterpret_cast<const uint16_t*>(inj_w.data_ptr()),
        reinterpret_cast<uint16_t*>(md_silu.data_ptr()),
        reinterpret_cast<uint16_t*>(inj_out.data_ptr()),
        down_rows, ng_down, hc_count);

    hc_up_mix_p4_kernel<<<(HS + 3) / 4, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(md_silu.data_ptr()),
        reinterpret_cast<const uint16_t*>(normed.data_ptr()),
        up_qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(up_df.data_ptr()),
        reinterpret_cast<uint16_t*>(x_in.data_ptr()), HS);

    return {{x_in, inj_out}};
}}

torch::Tensor hc_inject_hip(torch::Tensor h4, torch::Tensor blk_out, torch::Tensor inj_logits) {{
    const int hc_count = (int)inj_logits.numel();
    const int HS = (int)(blk_out.numel());
    auto out = torch::empty_like(h4);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    hc_inject_kernel<<<((HS / 4) + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(h4.data_ptr()),
        reinterpret_cast<const uint16_t*>(blk_out.data_ptr()),
        reinterpret_cast<const uint16_t*>(inj_logits.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()), HS, hc_count);
    return out;
}}

torch::Tensor bf16_gemv_hip(torch::Tensor x_bf16, torch::Tensor w_bf16) {{
    const int rows = (int)w_bf16.size(0);
    const int cols = (int)w_bf16.size(1);
    auto out = torch::empty({{rows}}, x_bf16.options().dtype(torch::kBFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    bf16_gemv_kernel<false><<<(rows + 3) / 4, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_bf16.data_ptr()),
        out.data_ptr(), rows, cols);
    return out;
}}

std::vector<torch::Tensor> moe_router_topk_hip(
    torch::Tensor x_bf16, torch::Tensor gate_w_bf16, int top_k, bool norm_topk
) {{
    const int E = (int)gate_w_bf16.size(0);
    const int cols = (int)gate_w_bf16.size(1);
    auto logits = torch::empty({{E}}, x_bf16.options().dtype(torch::kFloat32));
    auto out_idx = torch::empty({{1, top_k}}, x_bf16.options().dtype(torch::kLong));
    auto out_w = torch::empty({{top_k}}, x_bf16.options().dtype(torch::kFloat32));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    bf16_gemv_kernel<true><<<(E + 3) / 4, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        reinterpret_cast<const uint16_t*>(gate_w_bf16.data_ptr()),
        logits.data_ptr(), E, cols);
    moe_softmax_topk_kernel<<<1, 256, 0, st>>>(
        logits.data_ptr<float>(), out_idx.data_ptr<int64_t>(), out_w.data_ptr<float>(),
        E, top_k, norm_topk);
    return {{out_idx, out_w}};
}}

std::vector<torch::Tensor> se_gu_silu_gate_hip(
    torch::Tensor x_bf16, torch::Tensor gu_qp, torch::Tensor gu_df, torch::Tensor seg_w, int I_dim
) {{
    const int ng = (int)gu_df.size(1);
    auto h_se = torch::empty({{I_dim}}, x_bf16.options().dtype(torch::kBFloat16));
    auto se_gate = torch::empty({{1}}, x_bf16.options().dtype(torch::kFloat32));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    se_gu_silu_gate_p4_kernel<<<I_dim + 1, 64, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        gu_qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_df.data_ptr()),
        reinterpret_cast<const uint16_t*>(seg_w.data_ptr()),
        reinterpret_cast<uint16_t*>(h_se.data_ptr()),
        se_gate.data_ptr<float>(), I_dim, ng);
    return {{h_se, se_gate}};
}}

torch::Tensor se_down_add_hip(
    torch::Tensor h_se, torch::Tensor dn_qp, torch::Tensor dn_df, torch::Tensor e_out, torch::Tensor se_gate
) {{
    const int rows = (int)dn_qp.size(0);
    const int ng = (int)dn_df.size(1);
    auto out = torch::empty({{rows}}, h_se.options().dtype(torch::kBFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    se_down_add_p4_kernel<<<(rows + 7) / 8, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(h_se.data_ptr()),
        dn_qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_df.data_ptr()),
        reinterpret_cast<const uint16_t*>(e_out.data_ptr()),
        se_gate.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()), rows, ng);
    return out;
}}

torch::Tensor gdn_conv_update_silu_hip(
    torch::Tensor qkv_raw, torch::Tensor conv_state, torch::Tensor conv_w
) {{
    const int C = (int)qkv_raw.numel();
    auto out = torch::empty({{C}}, qkv_raw.options().dtype(torch::kBFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    gdn_conv_update_silu_kernel<<<(C + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(qkv_raw.data_ptr()),
        reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
        reinterpret_cast<const uint16_t*>(conv_w.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()), C);
    return out;
}}

torch::Tensor gdn_core_rmsnorm_hip(
    torch::Tensor qkv_conv, torch::Tensor z_bf16, torch::Tensor ab_bf16,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor rec_state, torch::Tensor norm_w,
    int num_k_heads, int num_v_heads, int head_dim, float rms_eps, bool use_silu
) {{
    auto out = torch::empty({{num_v_heads * head_dim}}, qkv_conv.options().dtype(torch::kBFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    if (dt_bias.scalar_type() == torch::kFloat32) {{
        gdn_core_rmsnorm_kernel<true><<<num_v_heads, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(qkv_conv.data_ptr()),
            reinterpret_cast<const uint16_t*>(z_bf16.data_ptr()),
            reinterpret_cast<const uint16_t*>(ab_bf16.data_ptr()),
            A_log.data_ptr<float>(),
            dt_bias.data_ptr(),
            rec_state.data_ptr<float>(),
            reinterpret_cast<const uint16_t*>(norm_w.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            num_v_heads / num_k_heads, num_v_heads, num_k_heads * head_dim, rms_eps, use_silu);
    }} else {{
        gdn_core_rmsnorm_kernel<false><<<num_v_heads, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(qkv_conv.data_ptr()),
            reinterpret_cast<const uint16_t*>(z_bf16.data_ptr()),
            reinterpret_cast<const uint16_t*>(ab_bf16.data_ptr()),
            A_log.data_ptr<float>(),
            dt_bias.data_ptr(),
            rec_state.data_ptr<float>(),
            reinterpret_cast<const uint16_t*>(norm_w.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            num_v_heads / num_k_heads, num_v_heads, num_k_heads * head_dim, rms_eps, use_silu);
    }}
    return out;
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("gemv_t1_hip", &gemv_t1_hip);
    m.def("moe_qwen4_t1_hip", &moe_qwen4_t1_hip);
    m.def("hc_pre_hip", &hc_pre_hip);
    m.def("hc_inject_hip", &hc_inject_hip);
    m.def("bf16_gemv_hip", &bf16_gemv_hip);
    m.def("moe_router_topk_hip", &moe_router_topk_hip);
    m.def("se_gu_silu_gate_hip", &se_gu_silu_gate_hip);
    m.def("se_down_add_hip", &se_down_add_hip);
    m.def("gdn_conv_update_silu_hip", &gdn_conv_update_silu_hip);
    m.def("gdn_core_rmsnorm_hip", &gdn_core_rmsnorm_hip);
}}
"""


_EXT = None
_EXT_TRIED = False


def get_qwen4_hip_ext():
    """Lazy-compiles once into `~/.cache/prime_quant_qwen4_hip` and returns native ROCm HIP extension."""
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None):
        return None
    if shutil.which("hipcc") is None:
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        cache_dir = os.path.expanduser("~/.cache/prime_quant_qwen4_hip")
        os.makedirs(cache_dir, exist_ok=True)
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "gfx1200").split(":")[0] or "gfx1200"
        _EXT = load_inline(
            name=f"prime_quant_qwen4_hip_{arch}_v4",
            cpp_sources="",
            cuda_sources=_build_hip_source(),
            extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
            build_directory=cache_dir,
            verbose=False,
        )
    except Exception as exc:
        print(f"[prime_qwen4_hip] fallback to Triton ({exc})", flush=True)
        _EXT = None
    return _EXT
