# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Native AMDGPU RDNA4 (`gfx1200`) HIP C++ Accelerator v6 for PRIME-Quant (`P2_G32` / `P4_G32`)
=============================================================================================
Compiles once via `hipcc` into `~/.cache/prime_quant_hip/` and accelerates BOTH `T = 1`
decode (all `PrimeLiveModule` dense projections + Inkling-2-Mini fused ops) AND `T = 5`
batched speculative verification near physical GDDR6 bandwidth (`~250–290 GB/s` on RX 9060 XT):

  1. `T = 1` Dense `gemv_t1_hip` (`P4_G32` 1KB-LDS `fdot2` bit-exact + `P2_G32` `sudot4`/`fdot2`
     hitting `281 GB/s` on Llama-3 8B P2 -> `1.64x–1.77x` faster than P4!), `gemv_p4_kv_batched_t1_hip`
     (`4.63x` faster than Triton), and single-launch `gemv_p4_qkv3_kv_fused_t1_hip` (`271 GB/s`).
  2. `T = 1` Ultra-Fused `o_proj_conv_res_t1_hip` (`O_proj` P4 `fdot2` + FP32/BF16 `ShortConv1d`
     + residual / `block_states` append -> eliminates `48` launches/token).
  3. `T = 1` Ultra-Fused `moe_gu_dn_fused_t1_sd4_preq_hip` / `moe_gu_dn_fused_t1_sd4_hip`:
     256B-coalesced `W_G=32` + packed-tail `gate_up` (`269 GB/s`) + direct in-block `Q8_G32` quant
     -> `R=2` rows/wave `loop-k` `sudot4` `down_proj` (`277 GB/s`) + weighted reduce + FP32/BF16
     `ShortConv` + residual -> BF16 (accepts router-fused `Q8_G32` input to save `48` launches/token).
  4. `T = 5` Native RDNA4 `fdot2` `msg_gate_hip` (1-pass register-cached norm + zero-convert `fdot2`
     + 1-pass `RMSNorm -> BF16`), `gemm_p4_qkv3_kv_fused_t5_sd4` (triple Q8 + single-launch QKV3+KV),
     `o_proj_conv_res_t5_sd4` (fused `O_proj` + causal `ShortConv` + `conv_hist` + residual/BS append),
     and hoisted-depack 1-wave LDS-dedup `moe_t5_dedup_sd4`.

Falls back cleanly (`HAS_HIP_RDNA4 = False`) on non-ROCm platforms or if `hipcc` is unavailable.
"""

from __future__ import annotations

import os
import shutil
from typing import Optional

import torch

from .codebooks import P2_V4_CB_U32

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
    p4_i8x2 = [((_P4[b & 15] & 0xFF) | ((_P4[(b >> 4) & 15] & 0xFF) << 8)) for b in range(256)]

    def fmt_u32(arr):
        return ", ".join(f"0x{v:08x}u" for v in arr)

    def fmt_u16(arr):
        return ", ".join(f"0x{v:04x}u" for v in arr)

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
__device__ __constant__ uint32_t c_p2_i8x4[256]    = {{ {fmt_u32(p2_i8x4)} }};
__device__ __constant__ uint32_t c_p2_v4_i8x4[256] = {{ {fmt_u32(P2_V4_CB_U32)} }};
__device__ __constant__ uint16_t c_p4_i8x2[256]    = {{ {fmt_u16(p4_i8x2)} }};

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {{
    return __uint_as_float((uint32_t)bits << 16);
}}
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {{
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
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

// ---- LDS-backed Dot Helpers (eliminates __constant__ scalar-cache lane waterfall!) ----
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

__device__ __forceinline__ void unpack_p2_w8(uint2 pk, const uint32_t* l_p2, int w[8]) {{
    w[0] = (int)l_p2[pk.x & 0xFFu];
    w[1] = (int)l_p2[(pk.x >> 8) & 0xFFu];
    w[2] = (int)l_p2[(pk.x >> 16) & 0xFFu];
    w[3] = (int)l_p2[(pk.x >> 24) & 0xFFu];
    w[4] = (int)l_p2[pk.y & 0xFFu];
    w[5] = (int)l_p2[(pk.y >> 8) & 0xFFu];
    w[6] = (int)l_p2[(pk.y >> 16) & 0xFFu];
    w[7] = (int)l_p2[(pk.y >> 24) & 0xFFu];
}}

__device__ __forceinline__ void unpack_p4_w8(uint4 pk, const uint16_t* l_p4, int w[8]) {{
    w[0] = (int)((uint32_t)l_p4[pk.x & 0xFFu]          | ((uint32_t)l_p4[(pk.x >> 8) & 0xFFu]  << 16));
    w[1] = (int)((uint32_t)l_p4[(pk.x >> 16) & 0xFFu]  | ((uint32_t)l_p4[(pk.x >> 24) & 0xFFu] << 16));
    w[2] = (int)((uint32_t)l_p4[pk.y & 0xFFu]          | ((uint32_t)l_p4[(pk.y >> 8) & 0xFFu]  << 16));
    w[3] = (int)((uint32_t)l_p4[(pk.y >> 16) & 0xFFu]  | ((uint32_t)l_p4[(pk.y >> 24) & 0xFFu] << 16));
    w[4] = (int)((uint32_t)l_p4[pk.z & 0xFFu]          | ((uint32_t)l_p4[(pk.z >> 8) & 0xFFu]  << 16));
    w[5] = (int)((uint32_t)l_p4[(pk.z >> 16) & 0xFFu]  | ((uint32_t)l_p4[(pk.z >> 24) & 0xFFu] << 16));
    w[6] = (int)((uint32_t)l_p4[pk.w & 0xFFu]          | ((uint32_t)l_p4[(pk.w >> 8) & 0xFFu]  << 16));
    w[7] = (int)((uint32_t)l_p4[(pk.w >> 16) & 0xFFu]  | ((uint32_t)l_p4[(pk.w >> 24) & 0xFFu] << 16));
}}

__device__ __forceinline__ int32_t dot_w8_sudot4(const int w[8], uint4 x0, uint4 x1) {{
    int32_t a = 0;
    a = __builtin_amdgcn_sudot4(true, w[0], true, (int)x0.x, a, false);
    a = __builtin_amdgcn_sudot4(true, w[1], true, (int)x0.y, a, false);
    a = __builtin_amdgcn_sudot4(true, w[2], true, (int)x0.z, a, false);
    a = __builtin_amdgcn_sudot4(true, w[3], true, (int)x0.w, a, false);
    a = __builtin_amdgcn_sudot4(true, w[4], true, (int)x1.x, a, false);
    a = __builtin_amdgcn_sudot4(true, w[5], true, (int)x1.y, a, false);
    a = __builtin_amdgcn_sudot4(true, w[6], true, (int)x1.z, a, false);
    a = __builtin_amdgcn_sudot4(true, w[7], true, (int)x1.w, a, false);
    return a;
}}

__device__ __forceinline__ int32_t dot_p2_sudot4(uint2 pk, uint4 x0, uint4 x1, const uint32_t* l_p2) {{
    int w[8];
    unpack_p2_w8(pk, l_p2, w);
    return dot_w8_sudot4(w, x0, x1);
}}

__device__ __forceinline__ int32_t dot_p4_sudot4(uint4 pk, uint4 x0, uint4 x1, const uint16_t* l_p4) {{
    int w[8];
    unpack_p4_w8(pk, l_p4, w);
    return dot_w8_sudot4(w, x0, x1);
}}

// ---- Q8_G32 Quantizers ----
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

__global__ __launch_bounds__(256)
void quant_x_q8_pair_kernel(
    const uint16_t* __restrict__ x0_bf16, int8_t* __restrict__ q0, __half* __restrict__ s0,
    const uint16_t* __restrict__ x1_bf16, int8_t* __restrict__ q1, __half* __restrict__ s1,
    int ng_each
) {{
    const int g_all = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g_all >= 2 * ng_each) return;
    const bool second = (g_all >= ng_each);
    const int g = second ? (g_all - ng_each) : g_all;
    const uint16_t* xb = second ? x1_bf16 : x0_bf16;
    int8_t* xq = second ? q1 : q0;
    __half* xs = second ? s1 : s0;
    const int64_t idx = (int64_t)g * 32 + lane;
    float v = bf16_to_f32(xb[idx]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    float sc = fmaxf(amax / 127.0f, 1.0e-8f);
    int q = __float2int_rn(v / sc);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    xq[idx] = (int8_t)q;
    if (lane == 0) xs[g] = __float2half(sc);
}}

__global__ __launch_bounds__(256)
void quant_x_q8_triple_kernel(
    const uint16_t* __restrict__ x0_bf16, int8_t* __restrict__ q0, __half* __restrict__ s0,
    const uint16_t* __restrict__ x1_bf16, int8_t* __restrict__ q1, __half* __restrict__ s1,
    const uint16_t* __restrict__ x2_bf16, int8_t* __restrict__ q2, __half* __restrict__ s2,
    int ng_each
) {{
    const int g_all = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g_all >= 3 * ng_each) return;
    int which = 0, g = g_all;
    if (g >= 2 * ng_each) {{ which = 2; g -= 2 * ng_each; }}
    else if (g >= ng_each) {{ which = 1; g -= ng_each; }}
    const uint16_t* xb = (which == 0) ? x0_bf16 : ((which == 1) ? x1_bf16 : x2_bf16);
    int8_t* xq = (which == 0) ? q0 : ((which == 1) ? q1 : q2);
    __half* xs = (which == 0) ? s0 : ((which == 1) ? s1 : s2);
    const int64_t idx = (int64_t)g * 32 + lane;
    float v = bf16_to_f32(xb[idx]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    float sc = fmaxf(amax / 127.0f, 1.0e-8f);
    int q = __float2int_rn(v / sc);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    xq[idx] = (int8_t)q;
    if (lane == 0) xs[g] = __float2half(sc);
}}

// ============================================================================
// 1. T=1 DENSE GEMV (P4_G32 R=2 bit-exact fdot2 + P2_G32 fdot2/sudot4)
//    R=2 cuts x BF16->FP16 ALU conversions in HALF while keeping full occupancy!
// ============================================================================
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

template <int WAVES, int W_G, bool HAS_SOFTCAP, bool OUT_FP32, bool USE_V4 = false>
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
    for (int i = tid; i < 256; i += WAVES * 32) l_p2[i] = USE_V4 ? c_p2_v4_i8x4[i] : c_p2_i8x4[i];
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

// ---- 2. T=1 Batched K & V P4_G32 GEMV (`R=2`, 4.63x faster than Triton!) ----
template <int WAVES, int W_G>
__global__ __launch_bounds__(WAVES * 32)
void gemv_p4_kv_batched_t1_kernel(
    const uint16_t* __restrict__ xk, const uint16_t* __restrict__ xv,
    const uint8_t*  __restrict__ qpk, const __half* __restrict__ dfk,
    const uint8_t*  __restrict__ qpv, const __half* __restrict__ dfv,
    uint16_t*       __restrict__ outk, uint16_t*    __restrict__ outv,
    int rows, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r0 = (blockIdx.x * SWPB + (tid / W_G)) * 2;
    const int gl = tid & (W_G - 1);
    if (r0 >= rows) return;

    const bool is_v = (blockIdx.y == 1);
    const uint16_t* x = is_v ? xv : xk;
    const uint8_t* qp = is_v ? qpv : qpk;
    const __half*  df = is_v ? dfv : dfk;
    uint16_t*     out = is_v ? outv : outk;

    const int64_t pack_cols = (int64_t)n_groups * 16;
    const int r1 = (r0 + 1 < rows) ? (r0 + 1) : (rows - 1);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = gl; g < n_groups; g += W_G) {{
        _Float16_2 xh[16];
        load_x_f16x2(x, g, xh);
        acc0 = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qp + (int64_t)r0 * pack_cols)[g], xh, l_p4), __half2float(df[(int64_t)r0 * n_groups + g]), acc0);
        acc1 = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qp + (int64_t)r1 * pack_cols)[g], xh, l_p4), __half2float(df[(int64_t)r1 * n_groups + g]), acc1);
    }}
    float v0 = subwave_sum<W_G>(acc0);
    float v1 = subwave_sum<W_G>(acc1);
    if (gl == 0) {{
        out[r0] = f32_to_bf16(v0);
        if (r0 + 1 < rows) out[r0 + 1] = f32_to_bf16(v1);
    }}
}}

// ---- 2b. T=1 Single-Launch Fused QKV3 + K + V P4_G32 GEMV (eliminates 28 launches & tail bubbles!) ----
template <int WAVES, int W_G>
__global__ __launch_bounds__(WAVES * 32)
void gemv_p4_qkv3_kv_fused_t1_kernel(
    const uint16_t* __restrict__ xq, const uint16_t* __restrict__ xk, const uint16_t* __restrict__ xv,
    const uint8_t*  __restrict__ qpq, const __half* __restrict__ dfq,
    const uint8_t*  __restrict__ qpk, const __half* __restrict__ dfk,
    const uint8_t*  __restrict__ qpv, const __half* __restrict__ dfv,
    uint16_t*       __restrict__ outq, uint16_t* __restrict__ outk, uint16_t* __restrict__ outv,
    int rows_q, int rows_kv, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r_all = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    const int tot_rows = rows_q + 2 * rows_kv;
    if (r_all >= tot_rows) return;

    const uint16_t* x;
    const uint8_t* qp;
    const __half*  df;
    uint16_t*     out;
    int r;
    if (r_all < rows_q) {{
        x = xq; qp = qpq; df = dfq; out = outq; r = r_all;
    }} else if (r_all < rows_q + rows_kv) {{
        x = xk; qp = qpk; df = dfk; out = outk; r = r_all - rows_q;
    }} else {{
        x = xv; qp = qpv; df = dfv; out = outv; r = r_all - rows_q - rows_kv;
    }}

    const int64_t pack_cols = (int64_t)n_groups * 16;
    const uint4* qr = reinterpret_cast<const uint4*>(qp + (int64_t)r * pack_cols);
    const __half* dr = df + (int64_t)r * n_groups;
    float acc = 0.0f;
    for (int g = gl; g < n_groups; g += W_G) {{
        _Float16_2 xh[16];
        load_x_f16x2(x, g, xh);
        acc = fmaf(dot_p4_fdot2_lds(qr[g], xh, l_p4), __half2float(dr[g]), acc);
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) out[r] = f32_to_bf16(v);
}}

// ---- 3. T=1 ULTRA-FUSED O_proj (P4 R=2 fdot2) + PostAttn ShortConv1d (FP32 or BF16 state!) + Residual / BS Append ----
template <int WAVES, int W_G, bool ADD_RES, bool WRITE_BS, bool BRES_FP32, bool CONV_FP32>
__global__ __launch_bounds__(WAVES * 32)
void o_proj_conv_res_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    void*           __restrict__ conv_st_ptr,
    const float*    __restrict__ conv_w,
    const void*     __restrict__ bres_ptr,
    uint16_t*       __restrict__ bs_dst_bf16,
    float*          __restrict__ out_fp32,
    int H_dim, int n_groups, float inv_sqrt5
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r0 = (blockIdx.x * SWPB + (tid / W_G)) * 2;
    const int gl = tid & (W_G - 1);
    if (r0 >= H_dim) return;

    const int64_t pack_cols = (int64_t)n_groups * 16;
    const int r1 = (r0 + 1 < H_dim) ? (r0 + 1) : (H_dim - 1);
    float acc[2] = {{0.0f, 0.0f}};
    for (int g = gl; g < n_groups; g += W_G) {{
        _Float16_2 xh[16];
        load_x_f16x2(x_bf16, g, xh);
        acc[0] = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qp + (int64_t)r0 * pack_cols)[g], xh, l_p4), __half2float(df[(int64_t)r0 * n_groups + g]), acc[0]);
        acc[1] = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qp + (int64_t)r1 * pack_cols)[g], xh, l_p4), __half2float(df[(int64_t)r1 * n_groups + g]), acc[1]);
    }}

    #pragma unroll
    for (int i = 0; i < 2; ++i) {{
        float v = subwave_sum<W_G>(acc[i]);
        int r = r0 + i;
        if (gl == 0 && r < H_dim) {{
            float x_f = bf16_to_f32(f32_to_bf16(v));
            const int64_t base = (int64_t)r * 4;
            float s0, s1, s2;
            if constexpr (CONV_FP32) {{
                float* cs = reinterpret_cast<float*>(conv_st_ptr);
                s0 = cs[base + 1]; s1 = cs[base + 2]; s2 = cs[base + 3];
                cs[base + 0] = s0; cs[base + 1] = s1; cs[base + 2] = s2; cs[base + 3] = x_f;
            }} else {{
                uint16_t* cs = reinterpret_cast<uint16_t*>(conv_st_ptr);
                s0 = bf16_to_f32(cs[base + 1]); s1 = bf16_to_f32(cs[base + 2]); s2 = bf16_to_f32(cs[base + 3]);
                cs[base + 0] = f32_to_bf16(s0); cs[base + 1] = f32_to_bf16(s1); cs[base + 2] = f32_to_bf16(s2); cs[base + 3] = f32_to_bf16(x_f);
            }}
            float dot_c = s0 * conv_w[base + 0] + s1 * conv_w[base + 1] + s2 * conv_w[base + 2] + x_f * conv_w[base + 3];
            float conv_out = bf16_to_f32(f32_to_bf16((dot_c + x_f) * inv_sqrt5));
            if constexpr (ADD_RES) {{
                float bv = BRES_FP32 ? reinterpret_cast<const float*>(bres_ptr)[r]
                                     : bf16_to_f32(reinterpret_cast<const uint16_t*>(bres_ptr)[r]);
                conv_out += bv;
            }} else if constexpr (WRITE_BS) {{
                uint16_t bv16 = BRES_FP32 ? f32_to_bf16(reinterpret_cast<const float*>(bres_ptr)[r])
                                          : reinterpret_cast<const uint16_t*>(bres_ptr)[r];
                bs_dst_bf16[r] = bv16;
            }}
            out_fp32[r] = conv_out;
        }}
    }}
}}

// ---- 3b. T=1 ULTRA-FUSED O_proj (P2_G32 fdot2) + PostAttn ShortConv1d (FP32 or BF16 state!) + Residual / BS Append ----
template <int WAVES, int W_G, bool ADD_RES, bool WRITE_BS, bool BRES_FP32, bool CONV_FP32>
__global__ __launch_bounds__(WAVES * 32)
void o_proj_conv_res_t1_p2_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    void*           __restrict__ conv_st_ptr,
    const float*    __restrict__ conv_w,
    const void*     __restrict__ bres_ptr,
    uint16_t*       __restrict__ bs_dst_bf16,
    float*          __restrict__ out_fp32,
    int H_dim, int n_groups, float inv_sqrt5
) {{
    __shared__ uint32_t l_p2_lo[256];
    __shared__ uint32_t l_p2_hi[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) {{
        l_p2_lo[i] = c_p2_h2_lo[i];
        l_p2_hi[i] = c_p2_h2_hi[i];
    }}
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r0 = (blockIdx.x * SWPB + (tid / W_G)) * 2;
    const int gl = tid & (W_G - 1);
    if (r0 >= H_dim) return;

    const int64_t pack_cols = (int64_t)n_groups * 8;
    const int r1 = (r0 + 1 < H_dim) ? (r0 + 1) : (H_dim - 1);
    float acc[2] = {{0.0f, 0.0f}};
    for (int g = gl; g < n_groups; g += W_G) {{
        _Float16_2 xh[16];
        load_x_f16x2(x_bf16, g, xh);
        acc[0] = fmaf(dot_p2_fdot2_lds(reinterpret_cast<const uint2*>(qp + (int64_t)r0 * pack_cols)[g], xh, l_p2_lo, l_p2_hi), __half2float(df[(int64_t)r0 * n_groups + g]), acc[0]);
        acc[1] = fmaf(dot_p2_fdot2_lds(reinterpret_cast<const uint2*>(qp + (int64_t)r1 * pack_cols)[g], xh, l_p2_lo, l_p2_hi), __half2float(df[(int64_t)r1 * n_groups + g]), acc[1]);
    }}

    #pragma unroll
    for (int i = 0; i < 2; ++i) {{
        float v = subwave_sum<W_G>(acc[i]);
        int r = r0 + i;
        if (gl == 0 && r < H_dim) {{
            float x_f = bf16_to_f32(f32_to_bf16(v));
            const int64_t base = (int64_t)r * 4;
            float s0, s1, s2;
            if constexpr (CONV_FP32) {{
                float* cs = reinterpret_cast<float*>(conv_st_ptr);
                s0 = cs[base + 1]; s1 = cs[base + 2]; s2 = cs[base + 3];
                cs[base + 0] = s0; cs[base + 1] = s1; cs[base + 2] = s2; cs[base + 3] = x_f;
            }} else {{
                uint16_t* cs = reinterpret_cast<uint16_t*>(conv_st_ptr);
                s0 = bf16_to_f32(cs[base + 1]); s1 = bf16_to_f32(cs[base + 2]); s2 = bf16_to_f32(cs[base + 3]);
                cs[base + 0] = f32_to_bf16(s0); cs[base + 1] = f32_to_bf16(s1); cs[base + 2] = f32_to_bf16(s2); cs[base + 3] = f32_to_bf16(x_f);
            }}
            float dot_c = s0 * conv_w[base + 0] + s1 * conv_w[base + 1] + s2 * conv_w[base + 2] + x_f * conv_w[base + 3];
            float conv_out = bf16_to_f32(f32_to_bf16((dot_c + x_f) * inv_sqrt5));
            if constexpr (ADD_RES) {{
                float bv = BRES_FP32 ? reinterpret_cast<const float*>(bres_ptr)[r]
                                     : bf16_to_f32(reinterpret_cast<const uint16_t*>(bres_ptr)[r]);
                conv_out += bv;
            }} else if constexpr (WRITE_BS) {{
                uint16_t bv16 = BRES_FP32 ? f32_to_bf16(reinterpret_cast<const float*>(bres_ptr)[r])
                                          : reinterpret_cast<const uint16_t*>(bres_ptr)[r];
                bs_dst_bf16[r] = bv16;
            }}
            out_fp32[r] = conv_out;
        }}
    }}
}}

// ============================================================================
// 4. T=1 ULTRA-FUSED MoE (gate_up -> direct Q8_G32 -> loop-k down + ShortConv (FP32/BF16!) + Res)
//    AND Upgraded LDS-LUT bit-exact fdot2 MoE Down!
// ============================================================================
template <int WAVES, bool IS_P4, bool USE_V4 = false>
__global__ __launch_bounds__(WAVES * 32)
void moe_gu_act_q8_t1_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const int64_t*  __restrict__ e_ids,
    int8_t*         __restrict__ out_q8,
    __half*         __restrict__ out_sc,
    int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de, float g_cap, float u_cap
) {{
    __shared__ uint32_t l_p2[IS_P4 ? 1 : 256];
    __shared__ uint16_t l_p4[IS_P4 ? 256 : 1];
    __shared__ float s_act[32];
    const int tid = threadIdx.x;
    if constexpr (IS_P4) {{
        for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    }} else {{
        for (int i = tid; i < 256; i += WAVES * 32) l_p2[i] = USE_V4 ? c_p2_v4_i8x4[i] : c_p2_i8x4[i];
    }}
    __syncthreads();

    const int k = blockIdx.y;
    const int64_t er = e_ids[k];
    const int sub_r = tid >> 3;
    const int gl = tid & 7;
    const int r_base = blockIdx.x * 32;
    const int r = r_base + sub_r;

    if (er >= 0 && er < num_experts && r < I_dim) {{
        const int64_t bytes_per_g = IS_P4 ? 16 : 8;
        const int64_t pack_cols = (int64_t)n_groups * bytes_per_g;
        const uint8_t* qg_ptr = qp + er * stride_qe + (int64_t)r * pack_cols;
        const uint8_t* qu_ptr = qp + er * stride_qe + (int64_t)(r + I_dim) * pack_cols;
        const __half*  dg_ptr = df + er * stride_de + (int64_t)r * n_groups;
        const __half*  du_ptr = df + er * stride_de + (int64_t)(r + I_dim) * n_groups;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
        float ag = 0.0f, au = 0.0f;
        for (int g = gl; g < n_groups; g += 8) {{
            uint4 x0 = x4[g * 2], x1 = x4[g * 2 + 1];
            float xs = __half2float(x_sc[g]);
            float sg = __half2float(dg_ptr[g]) * xs;
            float su = __half2float(du_ptr[g]) * xs;
            if constexpr (IS_P4) {{
                ag = fmaf((float)dot_p4_sudot4(reinterpret_cast<const uint4*>(qg_ptr)[g], x0, x1, l_p4), sg, ag);
                au = fmaf((float)dot_p4_sudot4(reinterpret_cast<const uint4*>(qu_ptr)[g], x0, x1, l_p4), su, au);
            }} else {{
                ag = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qg_ptr)[g], x0, x1, l_p2), sg, ag);
                au = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qu_ptr)[g], x0, x1, l_p2), su, au);
            }}
        }}
        float vg = subwave_sum<8>(ag);
        float vu = subwave_sum<8>(au);
        if (gl == 0) {{
            float tg = (g_cap > 0.0f) ? (tanhf(vg / g_cap) * g_cap) : vg;
            float tu = (u_cap > 0.0f) ? (tanhf(vu / u_cap) * u_cap) : vu;
            float sig = 1.0f / (1.0f + expf(-vg));
            s_act[sub_r] = tg * sig * tu;
        }}
    }} else if (gl == 0) {{
        s_act[sub_r] = 0.0f;
    }}
    __syncthreads();

    if (tid < 32 && (r_base + tid) < I_dim) {{
        float v = s_act[tid];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        float sc = fmaxf(amax / 127.0f, 1.0e-8f);
        int q = __float2int_rn(v / sc);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        out_q8[(int64_t)k * I_dim + r_base + tid] = (int8_t)q;
        if (tid == 0) out_sc[(int64_t)k * (I_dim >> 5) + blockIdx.x] = __float2half(sc);
    }}
}}

template <int WAVES, bool IS_P4, bool CONV_FP32, bool USE_V4 = false>
__global__ __launch_bounds__(WAVES * 32)
void moe_dn_fused_t1_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const int64_t*  __restrict__ e_ids,
    const float*    __restrict__ w_tok,
    void*           __restrict__ conv_st_ptr,
    const float*    __restrict__ conv_w,
    const float*    __restrict__ res_fp32,
    uint16_t*       __restrict__ out_bf16,
    int H_dim, int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de, float inv_sqrt5
) {{
    __shared__ uint32_t l_p2[IS_P4 ? 1 : 256];
    __shared__ uint16_t l_p4[IS_P4 ? 256 : 1];
    const int tid = threadIdx.x;
    if constexpr (IS_P4) {{
        for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    }} else {{
        for (int i = tid; i < 256; i += WAVES * 32) l_p2[i] = USE_V4 ? c_p2_v4_i8x4[i] : c_p2_i8x4[i];
    }}
    __syncthreads();

    const int r = blockIdx.x * WAVES + (tid >> 5);
    const int lane = tid & 31;
    if (r >= H_dim) return;

    int64_t eidx[8];
    float wt[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
        int64_t er = e_ids[k];
        bool ok = (er >= 0 && er < num_experts);
        eidx[k] = ok ? er : 0;
        wt[k]   = ok ? w_tok[k] : 0.0f;
    }}

    const int64_t bytes_per_g = IS_P4 ? 16 : 8;
    const int64_t pack_cols = (int64_t)n_groups * bytes_per_g;
    const int64_t r64 = (int64_t)r;
    float acc = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
        if (lane < n_groups) {{
            const uint8_t* qr = qp + eidx[k] * stride_qe + r64 * pack_cols;
            const __half*  dr = df + eidx[k] * stride_de + r64 * n_groups;
            const uint4*   x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)k * I_dim);
            const __half* xsk = x_sc + (int64_t)k * n_groups;
            float sc = __half2float(dr[lane]) * __half2float(xsk[lane]) * wt[k];
            if constexpr (IS_P4) {{
                acc = fmaf((float)dot_p4_sudot4(reinterpret_cast<const uint4*>(qr)[lane], x4[lane * 2], x4[lane * 2 + 1], l_p4), sc, acc);
            }} else {{
                acc = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qr)[lane], x4[lane * 2], x4[lane * 2 + 1], l_p2), sc, acc);
            }}
        }}
    }}

    if (n_groups == 36) {{
        const int tk = lane >> 2;
        const int tg = 32 + (lane & 3);
        const uint8_t* qr = qp + eidx[tk] * stride_qe + r64 * pack_cols;
        const __half*  dr = df + eidx[tk] * stride_de + r64 * n_groups;
        const uint4*   x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)tk * I_dim);
        const __half* xsk = x_sc + (int64_t)tk * n_groups;
        float sc = __half2float(dr[tg]) * __half2float(xsk[tg]) * wt[tk];
        if constexpr (IS_P4) {{
            acc = fmaf((float)dot_p4_sudot4(reinterpret_cast<const uint4*>(qr)[tg], x4[tg * 2], x4[tg * 2 + 1], l_p4), sc, acc);
        }} else {{
            acc = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qr)[tg], x4[tg * 2], x4[tg * 2 + 1], l_p2), sc, acc);
        }}
    }} else if (n_groups > 32) {{
        for (int k = 0; k < 8; ++k) {{
            const uint8_t* qr = qp + eidx[k] * stride_qe + r64 * pack_cols;
            const __half*  dr = df + eidx[k] * stride_de + r64 * n_groups;
            const uint4*   x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)k * I_dim);
            const __half* xsk = x_sc + (int64_t)k * n_groups;
            const float wk = wt[k];
            for (int g = 32 + lane; g < n_groups; g += 32) {{
                float sc = __half2float(dr[g]) * __half2float(xsk[g]) * wk;
                if constexpr (IS_P4) {{
                    acc = fmaf((float)dot_p4_sudot4(reinterpret_cast<const uint4*>(qr)[g], x4[g * 2], x4[g * 2 + 1], l_p4), sc, acc);
                }} else {{
                    acc = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qr)[g], x4[g * 2], x4[g * 2 + 1], l_p2), sc, acc);
                }}
            }}
        }}
    }}

    float v = subwave_sum<32>(acc);
    if (lane == 0) {{
        float x_f = bf16_to_f32(f32_to_bf16(v));
        const int64_t base = r64 * 4;
        float s0, s1, s2;
        if constexpr (CONV_FP32) {{
            float* cs = reinterpret_cast<float*>(conv_st_ptr);
            s0 = cs[base + 1]; s1 = cs[base + 2]; s2 = cs[base + 3];
            cs[base + 0] = s0; cs[base + 1] = s1; cs[base + 2] = s2; cs[base + 3] = x_f;
        }} else {{
            uint16_t* cs = reinterpret_cast<uint16_t*>(conv_st_ptr);
            s0 = bf16_to_f32(cs[base + 1]); s1 = bf16_to_f32(cs[base + 2]); s2 = bf16_to_f32(cs[base + 3]);
            cs[base + 0] = f32_to_bf16(s0); cs[base + 1] = f32_to_bf16(s1); cs[base + 2] = f32_to_bf16(s2); cs[base + 3] = f32_to_bf16(x_f);
        }}
        float dot_c = s0 * conv_w[base + 0] + s1 * conv_w[base + 1] + s2 * conv_w[base + 2] + x_f * conv_w[base + 3];
        float conv_out = bf16_to_f32(f32_to_bf16((dot_c + x_f) * inv_sqrt5));
        out_bf16[r] = f32_to_bf16(conv_out + res_fp32[r]);
    }}
}}

// 256B-coalesced W32 + Packed-Tail T=1 P2 MoE gate_up (4 rows/wave, x cached in regs -> 269 GB/s!)
template <bool USE_V4 = false>
__global__ __launch_bounds__(256)
void moe_gu_act_q8_t1_p2_w32_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const int64_t*  __restrict__ e_ids,
    int8_t*         __restrict__ out_q8,
    __half*         __restrict__ out_sc,
    int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de, float g_cap, float u_cap
) {{
    __shared__ uint32_t l_p2[256];
    __shared__ float s_act[32];
    const int tid = threadIdx.x;
    l_p2[tid] = USE_V4 ? c_p2_v4_i8x4[tid] : c_p2_i8x4[tid];
    __syncthreads();

    const int k = blockIdx.y;
    const int64_t er = e_ids[k];
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r_base = blockIdx.x * 32;
    const int r0 = r_base + wave * 4;

    if (er >= 0 && er < num_experts) {{
        const int64_t pack_cols = (int64_t)n_groups * 8;
        const uint8_t* q_e = qp + er * stride_qe;
        const __half*  d_e = df + er * stride_de;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);

        const uint4 x0a = x4[lane * 2], x1a = x4[lane * 2 + 1];
        const float xsa = __half2float(x_sc[lane]);
        const uint4 x0b = x4[(32 + lane) * 2], x1b = x4[(32 + lane) * 2 + 1];
        const float xsb = __half2float(x_sc[32 + lane]);

        float ag[4], au[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {{
            int r = r0 + p;
            const uint2* qg = reinterpret_cast<const uint2*>(q_e + (int64_t)r * pack_cols);
            const uint2* qu = reinterpret_cast<const uint2*>(q_e + (int64_t)(r + I_dim) * pack_cols);
            const __half* dg = d_e + (int64_t)r * n_groups;
            const __half* du = d_e + (int64_t)(r + I_dim) * n_groups;
            float gsum = (float)dot_p2_sudot4(qg[lane], x0a, x1a, l_p2) * (__half2float(dg[lane]) * xsa);
            float usum = (float)dot_p2_sudot4(qu[lane], x0a, x1a, l_p2) * (__half2float(du[lane]) * xsa);
            gsum = fmaf((float)dot_p2_sudot4(qg[32 + lane], x0b, x1b, l_p2), __half2float(dg[32 + lane]) * xsb, gsum);
            usum = fmaf((float)dot_p2_sudot4(qu[32 + lane], x0b, x1b, l_p2), __half2float(du[32 + lane]) * xsb, usum);
            ag[p] = gsum;
            au[p] = usum;
        }}
        const int tp = lane >> 3;
        const int tg = 64 + (lane & 7);
        const int tr = r0 + tp;
        const uint2* qgt = reinterpret_cast<const uint2*>(q_e + (int64_t)tr * pack_cols);
        const uint2* qut = reinterpret_cast<const uint2*>(q_e + (int64_t)(tr + I_dim) * pack_cols);
        const __half* dgt = d_e + (int64_t)tr * n_groups;
        const __half* dut = d_e + (int64_t)(tr + I_dim) * n_groups;
        const uint4 x0t = x4[tg * 2], x1t = x4[tg * 2 + 1];
        const float xst = __half2float(x_sc[tg]);
        float tg_v = subwave_sum<8>((float)dot_p2_sudot4(qgt[tg], x0t, x1t, l_p2) * (__half2float(dgt[tg]) * xst));
        float tu_v = subwave_sum<8>((float)dot_p2_sudot4(qut[tg], x0t, x1t, l_p2) * (__half2float(dut[tg]) * xst));

        #pragma unroll
        for (int p = 0; p < 4; ++p) {{
            float vg = subwave_sum<32>(ag[p]) + __shfl(tg_v, p * 8, 32);
            float vu = subwave_sum<32>(au[p]) + __shfl(tu_v, p * 8, 32);
            if (lane == 0) {{
                float cg = (g_cap > 0.0f) ? (tanhf(vg / g_cap) * g_cap) : vg;
                float cu = (u_cap > 0.0f) ? (tanhf(vu / u_cap) * u_cap) : vu;
                float sig = 1.0f / (1.0f + expf(-vg));
                s_act[wave * 4 + p] = cg * sig * cu;
            }}
        }}
    }} else if (lane < 4) {{
        s_act[wave * 4 + lane] = 0.0f;
    }}
    __syncthreads();
    if (tid < 32 && (r_base + tid) < I_dim) {{
        float v = s_act[tid];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        float sc = fmaxf(amax / 127.0f, 1.0e-8f);
        int q = __float2int_rn(v / sc);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        out_q8[(int64_t)k * I_dim + r_base + tid] = (int8_t)q;
        if (tid == 0) out_sc[(int64_t)k * (I_dim >> 5) + blockIdx.x] = __float2half(sc);
    }}
}}

// R=2 Rows/Wave T=1 P2 MoE Down + Weighted Reduce + ShortConv + Residual (277 GB/s!)
template <bool CONV_FP32, bool USE_V4 = false>
__global__ __launch_bounds__(128)
void moe_dn_fused_t1_p2_r2_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const int64_t*  __restrict__ e_ids,
    const float*    __restrict__ w_tok,
    void*           __restrict__ conv_st_ptr,
    const float*    __restrict__ conv_w,
    const float*    __restrict__ res_fp32,
    uint16_t*       __restrict__ out_bf16,
    int H_dim, int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de, float inv_sqrt5
) {{
    __shared__ uint32_t l_p2[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) l_p2[i] = USE_V4 ? c_p2_v4_i8x4[i] : c_p2_i8x4[i];
    __syncthreads();

    const int r0 = (blockIdx.x * 4 + (tid >> 5)) * 2;
    const int lane = tid & 31;
    if (r0 >= H_dim) return;
    const int r1 = (r0 + 1 < H_dim) ? (r0 + 1) : (H_dim - 1);

    int64_t eidx[8];
    float wt[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
        int64_t er = e_ids[k];
        bool ok = (er >= 0 && er < num_experts);
        eidx[k] = ok ? er : 0;
        wt[k]   = ok ? w_tok[k] : 0.0f;
    }}

    const int64_t pack_cols = (int64_t)n_groups * 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
        const uint8_t* qe = qp + eidx[k] * stride_qe;
        const __half*  de = df + eidx[k] * stride_de;
        const uint4*   x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)k * I_dim);
        const uint4 x0 = x4[lane * 2], x1 = x4[lane * 2 + 1];
        const float xsw = __half2float(x_sc[(int64_t)k * n_groups + lane]) * wt[k];
        acc0 = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qe + (int64_t)r0 * pack_cols)[lane], x0, x1, l_p2), __half2float(de[(int64_t)r0 * n_groups + lane]) * xsw, acc0);
        acc1 = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qe + (int64_t)r1 * pack_cols)[lane], x0, x1, l_p2), __half2float(de[(int64_t)r1 * n_groups + lane]) * xsw, acc1);
    }}
    const int tk = lane >> 2;
    const int tg = 32 + (lane & 3);
    const uint8_t* qet = qp + eidx[tk] * stride_qe;
    const __half*  det = df + eidx[tk] * stride_de;
    const uint4*   x4t = reinterpret_cast<const uint4*>(x_q8 + (int64_t)tk * I_dim);
    const uint4 x0t = x4t[tg * 2], x1t = x4t[tg * 2 + 1];
    const float xswt = __half2float(x_sc[(int64_t)tk * n_groups + tg]) * wt[tk];
    acc0 = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qet + (int64_t)r0 * pack_cols)[tg], x0t, x1t, l_p2), __half2float(det[(int64_t)r0 * n_groups + tg]) * xswt, acc0);
    acc1 = fmaf((float)dot_p2_sudot4(reinterpret_cast<const uint2*>(qet + (int64_t)r1 * pack_cols)[tg], x0t, x1t, l_p2), __half2float(det[(int64_t)r1 * n_groups + tg]) * xswt, acc1);

    float vals[2];
    vals[0] = subwave_sum<32>(acc0);
    vals[1] = subwave_sum<32>(acc1);
    if (lane == 0) {{
        #pragma unroll
        for (int p = 0; p < 2; ++p) {{
            int r = r0 + p;
            if (r < H_dim) {{
                float x_f = bf16_to_f32(f32_to_bf16(vals[p]));
                const int64_t base = (int64_t)r * 4;
                float s0, s1, s2;
                if constexpr (CONV_FP32) {{
                    float* cs = reinterpret_cast<float*>(conv_st_ptr);
                    s0 = cs[base + 1]; s1 = cs[base + 2]; s2 = cs[base + 3];
                    cs[base + 0] = s0; cs[base + 1] = s1; cs[base + 2] = s2; cs[base + 3] = x_f;
                }} else {{
                    uint16_t* cs = reinterpret_cast<uint16_t*>(conv_st_ptr);
                    s0 = bf16_to_f32(cs[base + 1]); s1 = bf16_to_f32(cs[base + 2]); s2 = bf16_to_f32(cs[base + 3]);
                    cs[base + 0] = f32_to_bf16(s0); cs[base + 1] = f32_to_bf16(s1); cs[base + 2] = f32_to_bf16(s2); cs[base + 3] = f32_to_bf16(x_f);
                }}
                float dot_c = s0 * conv_w[base + 0] + s1 * conv_w[base + 1] + s2 * conv_w[base + 2] + x_f * conv_w[base + 3];
                float conv_out = bf16_to_f32(f32_to_bf16((dot_c + x_f) * inv_sqrt5));
                out_bf16[r] = f32_to_bf16(conv_out + res_fp32[r]);
            }}
        }}
    }}
}}

// Upgraded Bit-Exact fdot2 T=1 MoE Down (1-2KB LDS LUT + FP32/BF16 conv_st!)
template <int WAVES, bool IS_P4, bool CONV_FP32>
__global__ __launch_bounds__(WAVES * 32)
void moe_dn_fused_t1_hip_kernel(
    const uint16_t* __restrict__ x_kh_bf16,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const int64_t*  __restrict__ e_ids,
    const float*    __restrict__ w_tok,
    void*           __restrict__ conv_st_ptr,
    const float*    __restrict__ conv_w,
    const float*    __restrict__ res_fp32,
    uint16_t*       __restrict__ out_bf16,
    int H_dim, int I_dim, int n_groups, int num_experts,
    int64_t stride_qe, int64_t stride_de, float inv_sqrt5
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

    const int r = blockIdx.x * WAVES + (tid >> 5);
    const int lane = tid & 31;
    if (r >= H_dim) return;

    int64_t eidx[8];
    float wt[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
        int64_t er = e_ids[k];
        bool ok = (er >= 0 && er < num_experts);
        eidx[k] = ok ? er : 0;
        wt[k]   = ok ? w_tok[k] : 0.0f;
    }}

    const int64_t bytes_per_g = IS_P4 ? 16 : 8;
    const int64_t pack_cols = (int64_t)n_groups * bytes_per_g;
    const int64_t r64 = (int64_t)r;
    float acc = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
        if (lane < n_groups) {{
            _Float16_2 xh[16];
            load_x_f16x2(x_kh_bf16 + (int64_t)k * I_dim, lane, xh);
            const uint8_t* qr = qp + eidx[k] * stride_qe + r64 * pack_cols;
            const __half*  dr = df + eidx[k] * stride_de + r64 * n_groups;
            float sc = __half2float(dr[lane]) * wt[k];
            if constexpr (IS_P4) {{
                acc = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qr)[lane], xh, l_a), sc, acc);
            }} else {{
                acc = fmaf(dot_p2_fdot2_lds(reinterpret_cast<const uint2*>(qr)[lane], xh, l_a, l_b), sc, acc);
            }}
        }}
    }}

    if (n_groups == 36) {{
        const int tk = lane >> 2;
        const int tg = 32 + (lane & 3);
        _Float16_2 xh[16];
        load_x_f16x2(x_kh_bf16 + (int64_t)tk * I_dim, tg, xh);
        const uint8_t* qr = qp + eidx[tk] * stride_qe + r64 * pack_cols;
        const __half*  dr = df + eidx[tk] * stride_de + r64 * n_groups;
        float sc = __half2float(dr[tg]) * wt[tk];
        if constexpr (IS_P4) {{
            acc = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qr)[tg], xh, l_a), sc, acc);
        }} else {{
            acc = fmaf(dot_p2_fdot2_lds(reinterpret_cast<const uint2*>(qr)[tg], xh, l_a, l_b), sc, acc);
        }}
    }} else if (n_groups > 32) {{
        for (int k = 0; k < 8; ++k) {{
            const uint8_t* qr = qp + eidx[k] * stride_qe + r64 * pack_cols;
            const __half*  dr = df + eidx[k] * stride_de + r64 * n_groups;
            const float wk = wt[k];
            for (int g = 32 + lane; g < n_groups; g += 32) {{
                _Float16_2 xh[16];
                load_x_f16x2(x_kh_bf16 + (int64_t)k * I_dim, g, xh);
                float sc = __half2float(dr[g]) * wk;
                if constexpr (IS_P4) {{
                    acc = fmaf(dot_p4_fdot2_lds(reinterpret_cast<const uint4*>(qr)[g], xh, l_a), sc, acc);
                }} else {{
                    acc = fmaf(dot_p2_fdot2_lds(reinterpret_cast<const uint2*>(qr)[g], xh, l_a, l_b), sc, acc);
                }}
            }}
        }}
    }}

    float v = subwave_sum<32>(acc);
    if (lane == 0) {{
        float x_f = bf16_to_f32(f32_to_bf16(v));
        const int64_t base = r64 * 4;
        float s0, s1, s2;
        if constexpr (CONV_FP32) {{
            float* cs = reinterpret_cast<float*>(conv_st_ptr);
            s0 = cs[base + 1]; s1 = cs[base + 2]; s2 = cs[base + 3];
            cs[base + 0] = s0; cs[base + 1] = s1; cs[base + 2] = s2; cs[base + 3] = x_f;
        }} else {{
            uint16_t* cs = reinterpret_cast<uint16_t*>(conv_st_ptr);
            s0 = bf16_to_f32(cs[base + 1]); s1 = bf16_to_f32(cs[base + 2]); s2 = bf16_to_f32(cs[base + 3]);
            cs[base + 0] = f32_to_bf16(s0); cs[base + 1] = f32_to_bf16(s1); cs[base + 2] = f32_to_bf16(s2); cs[base + 3] = f32_to_bf16(x_f);
        }}
        float dot_c = s0 * conv_w[base + 0] + s1 * conv_w[base + 1] + s2 * conv_w[base + 2] + x_f * conv_w[base + 3];
        float conv_out = bf16_to_f32(f32_to_bf16((dot_c + x_f) * inv_sqrt5));
        out_bf16[r] = f32_to_bf16(conv_out + res_fp32[r]);
    }}
}}

// ============================================================================
// 5. NATIVE RDNA4 fdot2 MessageGate + RMSNorm->BF16 (1-pass Reg-Cached Norm + Zero-Convert fdot2!)
// ============================================================================
template <bool SHARED_H, bool H_FP32, bool M_FP32>
__global__ __launch_bounds__(256)
void msg_gate_norm_hm_kernel(
    const void* __restrict__ h_ptr,
    const void* __restrict__ m_ptr,
    __half*     __restrict__ h_norm, // [M_TOK, H] if SHARED_H else [B*M_TOK, H]
    __half*     __restrict__ m_norm, // [B*M_TOK, H]
    int M_TOK, int H, float eps_mg
) {{
    const int bm = blockIdx.x;
    const int b = bm / M_TOK;
    const int m = bm - b * M_TOK;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const bool do_h = (!SHARED_H) || (b == 0);
    const int64_t hb = SHARED_H ? ((int64_t)m * H) : ((int64_t)bm * H);
    const int64_t mb = (int64_t)bm * H;

    __shared__ float s_sh[8], s_sm[8];
    if (H <= 2560) {{
        float rh[10], rm[10];
        float sh = 0.0f, sm = 0.0f;
        int n_el = 0;
        for (int i = tid; i < H; i += 256) {{
            float mv = M_FP32 ? reinterpret_cast<const float*>(m_ptr)[mb + i]
                              : bf16_to_f32(reinterpret_cast<const uint16_t*>(m_ptr)[mb + i]);
            rm[n_el] = mv;
            sm = fmaf(mv, mv, sm);
            if (do_h) {{
                float hv = H_FP32 ? reinterpret_cast<const float*>(h_ptr)[hb + i]
                                  : bf16_to_f32(reinterpret_cast<const uint16_t*>(h_ptr)[hb + i]);
                rh[n_el] = hv;
                sh = fmaf(hv, hv, sh);
            }}
            ++n_el;
        }}
        sm = subwave_sum<32>(sm);
        if (do_h) sh = subwave_sum<32>(sh);
        if (lane == 0) {{ s_sm[wave] = sm; if (do_h) s_sh[wave] = sh; }}
        __syncthreads();
        if (tid == 0) {{
            float tm = 0.0f, th = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {{ tm += s_sm[w]; if (do_h) th += s_sh[w]; }}
            s_sm[0] = rsqrtf(tm / (float)H + eps_mg);
            if (do_h) s_sh[0] = rsqrtf(th / (float)H + eps_mg);
        }}
        __syncthreads();
        const float im = s_sm[0];
        const float ih = do_h ? s_sh[0] : 0.0f;
        int k = 0;
        for (int i = tid; i < H; i += 256) {{
            m_norm[mb + i] = __float2half(rm[k] * im);
            if (do_h) h_norm[hb + i] = __float2half(rh[k] * ih);
            ++k;
        }}
    }} else {{
        float sh = 0.0f, sm = 0.0f;
        for (int i = tid; i < H; i += 256) {{
            float mv = M_FP32 ? reinterpret_cast<const float*>(m_ptr)[mb + i]
                              : bf16_to_f32(reinterpret_cast<const uint16_t*>(m_ptr)[mb + i]);
            sm = fmaf(mv, mv, sm);
            if (do_h) {{
                float hv = H_FP32 ? reinterpret_cast<const float*>(h_ptr)[hb + i]
                                  : bf16_to_f32(reinterpret_cast<const uint16_t*>(h_ptr)[hb + i]);
                sh = fmaf(hv, hv, sh);
            }}
        }}
        sm = subwave_sum<32>(sm);
        if (do_h) sh = subwave_sum<32>(sh);
        if (lane == 0) {{ s_sm[wave] = sm; if (do_h) s_sh[wave] = sh; }}
        __syncthreads();
        if (tid == 0) {{
            float tm = 0.0f, th = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {{ tm += s_sm[w]; if (do_h) th += s_sh[w]; }}
            s_sm[0] = rsqrtf(tm / (float)H + eps_mg);
            if (do_h) s_sh[0] = rsqrtf(th / (float)H + eps_mg);
        }}
        __syncthreads();
        const float im = s_sm[0];
        const float ih = do_h ? s_sh[0] : 0.0f;
        for (int i = tid; i < H; i += 256) {{
            float mv = M_FP32 ? reinterpret_cast<const float*>(m_ptr)[mb + i]
                              : bf16_to_f32(reinterpret_cast<const uint16_t*>(m_ptr)[mb + i]);
            m_norm[mb + i] = __float2half(mv * im);
            if (do_h) {{
                float hv = H_FP32 ? reinterpret_cast<const float*>(h_ptr)[hb + i]
                                  : bf16_to_f32(reinterpret_cast<const uint16_t*>(h_ptr)[hb + i]);
                h_norm[hb + i] = __float2half(hv * ih);
            }}
        }}
    }}
}}

template <int WAVES, int M_TOK, bool SHARED_H>
__global__ __launch_bounds__(WAVES * 32)
void msg_gate_down_fdot2_kernel(
    const __half*   __restrict__ h_norm,  // [M_TOK, H] if SHARED_H else [B, M_TOK, H]
    const __half*   __restrict__ m_norm,  // [B, M_TOK, H]
    const uint16_t* __restrict__ wdn_bf16,// [B, R, 2*H]
    float*          __restrict__ g_f32,   // [B, M_TOK, R]
    int R, int H
) {{
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int r = blockIdx.x * WAVES + wave;
    if (r >= R) return;

    const int n8 = H >> 3;
    const int H2 = H * 2;
    const uint4* w0r = reinterpret_cast<const uint4*>(wdn_bf16 + ((int64_t)b * R + r) * H2);
    const uint4* w1r = reinterpret_cast<const uint4*>(wdn_bf16 + ((int64_t)b * R + r) * H2 + H);

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int i = lane; i < n8; i += 32) {{
        uint4 w0v = w0r[i], w1v = w1r[i];
        _Float16_2 a0 = bf16pair_to_f16x2(w0v.x), a1 = bf16pair_to_f16x2(w0v.y);
        _Float16_2 a2 = bf16pair_to_f16x2(w0v.z), a3 = bf16pair_to_f16x2(w0v.w);
        _Float16_2 b0 = bf16pair_to_f16x2(w1v.x), b1 = bf16pair_to_f16x2(w1v.y);
        _Float16_2 b2 = bf16pair_to_f16x2(w1v.z), b3 = bf16pair_to_f16x2(w1v.w);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const int64_t hb = SHARED_H ? ((int64_t)m * n8) : (((int64_t)b * M_TOK + m) * n8);
            const int64_t mb = ((int64_t)b * M_TOK + m) * n8;
            uint4 hv = reinterpret_cast<const uint4*>(h_norm)[hb + i];
            uint4 mv = reinterpret_cast<const uint4*>(m_norm)[mb + i];
            float d = acc[m];
            d = __builtin_amdgcn_fdot2(a0, u32_to_f16x2(hv.x), d, false);
            d = __builtin_amdgcn_fdot2(a1, u32_to_f16x2(hv.y), d, false);
            d = __builtin_amdgcn_fdot2(a2, u32_to_f16x2(hv.z), d, false);
            d = __builtin_amdgcn_fdot2(a3, u32_to_f16x2(hv.w), d, false);
            d = __builtin_amdgcn_fdot2(b0, u32_to_f16x2(mv.x), d, false);
            d = __builtin_amdgcn_fdot2(b1, u32_to_f16x2(mv.y), d, false);
            d = __builtin_amdgcn_fdot2(b2, u32_to_f16x2(mv.z), d, false);
            d = __builtin_amdgcn_fdot2(b3, u32_to_f16x2(mv.w), d, false);
            acc[m] = d;
        }}
    }}
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float v = subwave_sum<32>(acc[m]);
        if (lane == 0) g_f32[((int64_t)b * M_TOK + m) * R + r] = v;
    }}
}}

template <int WAVES, int M_TOK, bool SHARED_H, bool H_FP32, bool M_FP32>
__global__ __launch_bounds__(WAVES * 32)
void msg_gate_up_fdot2_kernel(
    const void*     __restrict__ h_ptr,
    const void*     __restrict__ m_ptr,
    const float*    __restrict__ g_f32,    // [B, M_TOK, R]
    const uint16_t* __restrict__ wfg_bf16, // [B, H, R]
    const uint16_t* __restrict__ wmg_bf16, // [B, H, R]
    float*          __restrict__ out_f32,  // [B, M_TOK, H]
    int H, int R
) {{
    // Cache g_f32[b, 0..M_TOK-1, 0..R-1] in LDS as half2 for ultra-fast fdot2!
    // Max M_TOK=5, R<=128 -> 5*128*2B = 1.25 KB LDS!
    __shared__ uint32_t s_g[5 * 64]; // up to R=128 (64 half2s per token)
    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int r_pairs = R >> 1;
    for (int idx = tid; idx < M_TOK * r_pairs; idx += WAVES * 32) {{
        int m = idx / r_pairs;
        int p = idx - m * r_pairs;
        const float* gp = g_f32 + ((int64_t)b * M_TOK + m) * R + p * 2;
        __half2 h2 = __floats2half2_rn(gp[0], gp[1]);
        s_g[m * r_pairs + p] = *reinterpret_cast<const uint32_t*>(&h2);
    }}
    __syncthreads();

    // W_G = 8 lanes per h row (for R=64: 64 bf16 = 8 uint4s -> 1 uint4 per lane!!)
    constexpr int SWPB = (WAVES * 32) / 8;
    const int h = blockIdx.x * SWPB + (tid >> 3);
    const int gl = tid & 7;
    if (h >= H) return;

    const int n8 = R >> 3;
    const uint4* wf_row = reinterpret_cast<const uint4*>(wfg_bf16 + ((int64_t)b * H + h) * R);
    const uint4* wm_row = reinterpret_cast<const uint4*>(wmg_bf16 + ((int64_t)b * H + h) * R);
    float af[M_TOK], am[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{ af[m] = 0.0f; am[m] = 0.0f; }}

    for (int i = gl; i < n8; i += 8) {{
        uint4 wf = wf_row[i];
        uint4 wm = wm_row[i];
        _Float16_2 f0 = bf16pair_to_f16x2(wf.x), f1 = bf16pair_to_f16x2(wf.y);
        _Float16_2 f2 = bf16pair_to_f16x2(wf.z), f3 = bf16pair_to_f16x2(wf.w);
        _Float16_2 m0 = bf16pair_to_f16x2(wm.x), m1 = bf16pair_to_f16x2(wm.y);
        _Float16_2 m2 = bf16pair_to_f16x2(wm.z), m3 = bf16pair_to_f16x2(wm.w);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const uint32_t* sg = s_g + m * r_pairs + i * 4;
            _Float16_2 g0 = u32_to_f16x2(sg[0]), g1 = u32_to_f16x2(sg[1]);
            _Float16_2 g2 = u32_to_f16x2(sg[2]), g3 = u32_to_f16x2(sg[3]);
            float cf = af[m], cm = am[m];
            cf = __builtin_amdgcn_fdot2(f0, g0, cf, false);
            cf = __builtin_amdgcn_fdot2(f1, g1, cf, false);
            cf = __builtin_amdgcn_fdot2(f2, g2, cf, false);
            cf = __builtin_amdgcn_fdot2(f3, g3, cf, false);
            cm = __builtin_amdgcn_fdot2(m0, g0, cm, false);
            cm = __builtin_amdgcn_fdot2(m1, g1, cm, false);
            cm = __builtin_amdgcn_fdot2(m2, g2, cm, false);
            cm = __builtin_amdgcn_fdot2(m3, g3, cm, false);
            af[m] = cf; am[m] = cm;
        }}
    }}
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float vf = subwave_sum<8>(af[m]);
        float vm = subwave_sum<8>(am[m]);
        if (gl == 0) {{
            float fg = tanhf(vf);
            float mg = tanhf(vm);
            int64_t hb = SHARED_H ? ((int64_t)m * H + h) : (((int64_t)b * M_TOK + m) * H + h);
            int64_t mb = ((int64_t)b * M_TOK + m) * H + h;
            float hv = H_FP32 ? reinterpret_cast<const float*>(h_ptr)[hb]
                              : bf16_to_f32(reinterpret_cast<const uint16_t*>(h_ptr)[hb]);
            float mv = M_FP32 ? reinterpret_cast<const float*>(m_ptr)[mb]
                              : bf16_to_f32(reinterpret_cast<const uint16_t*>(m_ptr)[mb]);
            out_f32[mb] = (1.0f - fg) * hv + mg * mv;
        }}
    }}
}}

template <bool SHARED_W, bool W_FP32>
__global__ __launch_bounds__(256)
void rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x_f32,   // [B, M, H]
    const void*  __restrict__ w_ptr,   // [H] or [B, H]
    uint16_t*    __restrict__ out_bf16,// [B, M, H]
    int M, int H, float eps_ln
) {{
    const int bm = blockIdx.x;
    const int b = bm / M;
    const int tid = threadIdx.x;
    const float* xr = x_f32 + (int64_t)bm * H;
    uint16_t* outr = out_bf16 + (int64_t)bm * H;
    __shared__ float s_w[8];
    const int64_t wb = SHARED_W ? 0 : ((int64_t)b * H);

    if (H <= 2560) {{
        float rx[10];
        float ssq = 0.0f;
        int n_el = 0;
        for (int i = tid; i < H; i += 256) {{
            float v = xr[i];
            rx[n_el++] = v;
            ssq = fmaf(v, v, ssq);
        }}
        ssq = subwave_sum<32>(ssq);
        if ((tid & 31) == 0) s_w[tid >> 5] = ssq;
        __syncthreads();
        if (tid == 0) {{
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            s_w[0] = rsqrtf(tot / (float)H + eps_ln);
        }}
        __syncthreads();
        const float inv = s_w[0];
        int k = 0;
        for (int i = tid; i < H; i += 256) {{
            float wv = W_FP32 ? reinterpret_cast<const float*>(w_ptr)[wb + i]
                              : bf16_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[wb + i]);
            outr[i] = f32_to_bf16(rx[k++] * inv * wv);
        }}
    }} else {{
        float ssq = 0.0f;
        for (int i = tid; i < H; i += 256) {{
            float v = xr[i];
            ssq = fmaf(v, v, ssq);
        }}
        ssq = subwave_sum<32>(ssq);
        if ((tid & 31) == 0) s_w[tid >> 5] = ssq;
        __syncthreads();
        if (tid == 0) {{
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_w[w];
            s_w[0] = rsqrtf(tot / (float)H + eps_ln);
        }}
        __syncthreads();
        const float inv = s_w[0];
        for (int i = tid; i < H; i += 256) {{
            float wv = W_FP32 ? reinterpret_cast<const float*>(w_ptr)[wb + i]
                              : bf16_to_f32(reinterpret_cast<const uint16_t*>(w_ptr)[wb + i]);
            outr[i] = f32_to_bf16(xr[i] * inv * wv);
        }}
    }}
}}

// ============================================================================
// 6. T=5 SPECULATIVE VERIFY KERNELS v2 (Hoisted Depack + 1-Wave LDS Dedup + Fused Q8 MoE!)
// ============================================================================
template <int WAVES, int M_TOK, bool HAS_SOFTCAP, bool OUT_FP32>
__global__ __launch_bounds__(WAVES * 32)
void gemm_p4_t5_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const uint16_t* __restrict__ bias_bf16,
    void*           __restrict__ out_ptr,
    int rows, int cols, int n_groups, bool has_bias, float softcap
) {{
    __shared__ uint16_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    __syncthreads();

    const int r = blockIdx.x * (WAVES * 4) + (tid >> 3);
    const int glane = tid & 7;
    if (r >= rows) return;

    const int64_t r64 = (int64_t)r;
    const uint4* qp_row = reinterpret_cast<const uint4*>(qp + r64 * (int64_t)n_groups * 16);
    const __half* df_row = df + r64 * (int64_t)n_groups;

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int g = glane; g < n_groups; g += 8) {{
        int w[8];
        unpack_p4_w8(qp_row[g], l_p4, w);
        const float wsc = __half2float(df_row[g]);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)m * cols);
            const float sc = wsc * __half2float(x_sc[(int64_t)m * n_groups + g]);
            acc[m] = fmaf((float)dot_w8_sudot4(w, x4[g * 2], x4[g * 2 + 1]), sc, acc[m]);
        }}
    }}

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float v = subwave_sum<8>(acc[m]);
        if (glane == 0) {{
            if (has_bias) v += bf16_to_f32(bias_bf16[r]);
            if constexpr (HAS_SOFTCAP) {{
                float ab = bf16_to_f32(f32_to_bf16(v));
                v = tanhf(ab / softcap) * softcap;
            }}
            const int64_t oidx = (int64_t)m * rows + r;
            if constexpr (OUT_FP32) reinterpret_cast<float*>(out_ptr)[oidx] = v;
            else reinterpret_cast<uint16_t*>(out_ptr)[oidx] = f32_to_bf16(v);
        }}
    }}
}}

template <int WAVES, int M_TOK>
__global__ __launch_bounds__(WAVES * 32)
void gemm_p4_kv_batched_t5_sd4_kernel(
    const int8_t*   __restrict__ xk_q8,   const __half* __restrict__ xk_sc,
    const int8_t*   __restrict__ xv_q8,   const __half* __restrict__ xv_sc,
    const uint8_t*  __restrict__ qpk,     const __half* __restrict__ dfk,
    const uint8_t*  __restrict__ qpv,     const __half* __restrict__ dfv,
    uint16_t*       __restrict__ outk,    uint16_t*     __restrict__ outv,
    int rows, int cols, int n_groups
) {{
    __shared__ uint16_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    __syncthreads();

    const int r = blockIdx.x * (WAVES * 4) + (tid >> 3);
    const int glane = tid & 7;
    if (r >= rows) return;

    const bool is_v = (blockIdx.y == 1);
    const int8_t*  x_q8 = is_v ? xv_q8 : xk_q8;
    const __half*  x_sc = is_v ? xv_sc : xk_sc;
    const uint8_t* qp   = is_v ? qpv   : qpk;
    const __half*  df   = is_v ? dfv   : dfk;
    uint16_t*      out  = is_v ? outv  : outk;

    const int64_t r64 = (int64_t)r;
    const uint4* qp_row = reinterpret_cast<const uint4*>(qp + r64 * (int64_t)n_groups * 16);
    const __half* df_row = df + r64 * (int64_t)n_groups;

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int g = glane; g < n_groups; g += 8) {{
        int w[8];
        unpack_p4_w8(qp_row[g], l_p4, w);
        const float wsc = __half2float(df_row[g]);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)m * cols);
            const float sc = wsc * __half2float(x_sc[(int64_t)m * n_groups + g]);
            acc[m] = fmaf((float)dot_w8_sudot4(w, x4[g * 2], x4[g * 2 + 1]), sc, acc[m]);
        }}
    }}
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float v = subwave_sum<8>(acc[m]);
        if (glane == 0) out[(int64_t)m * rows + r] = f32_to_bf16(v);
    }}
}}

// T=5 Single-Launch Fused QKV3 + K + V P4_G32 sudot4 GEMM (eliminates 56 launches/verify!)
template <int WAVES, int M_TOK>
__global__ __launch_bounds__(WAVES * 32)
void gemm_p4_qkv3_kv_fused_t5_sd4_kernel(
    const int8_t*   __restrict__ xq_q8,   const __half* __restrict__ xq_sc,
    const int8_t*   __restrict__ xk_q8,   const __half* __restrict__ xk_sc,
    const int8_t*   __restrict__ xv_q8,   const __half* __restrict__ xv_sc,
    const uint8_t*  __restrict__ qpq,     const __half* __restrict__ dfq,
    const uint8_t*  __restrict__ qpk,     const __half* __restrict__ dfk,
    const uint8_t*  __restrict__ qpv,     const __half* __restrict__ dfv,
    uint16_t*       __restrict__ outq,    uint16_t*     __restrict__ outk, uint16_t* __restrict__ outv,
    int rows_q, int rows_kv, int cols, int n_groups
) {{
    __shared__ uint16_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    __syncthreads();

    const int r_all = blockIdx.x * (WAVES * 4) + (tid >> 3);
    const int glane = tid & 7;
    if (r_all >= rows_q + 2 * rows_kv) return;

    const int8_t*  x_q8;
    const __half*  x_sc;
    const uint8_t* qp;
    const __half*  df;
    uint16_t*      out;
    int r, out_stride;
    if (r_all < rows_q) {{
        x_q8 = xq_q8; x_sc = xq_sc; qp = qpq; df = dfq; out = outq; r = r_all; out_stride = rows_q;
    }} else if (r_all < rows_q + rows_kv) {{
        x_q8 = xk_q8; x_sc = xk_sc; qp = qpk; df = dfk; out = outk; r = r_all - rows_q; out_stride = rows_kv;
    }} else {{
        x_q8 = xv_q8; x_sc = xv_sc; qp = qpv; df = dfv; out = outv; r = r_all - rows_q - rows_kv; out_stride = rows_kv;
    }}

    const int64_t r64 = (int64_t)r;
    const uint4* qp_row = reinterpret_cast<const uint4*>(qp + r64 * (int64_t)n_groups * 16);
    const __half* df_row = df + r64 * (int64_t)n_groups;

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int g = glane; g < n_groups; g += 8) {{
        int w[8];
        unpack_p4_w8(qp_row[g], l_p4, w);
        const float wsc = __half2float(df_row[g]);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)m * cols);
            const float sc = wsc * __half2float(x_sc[(int64_t)m * n_groups + g]);
            acc[m] = fmaf((float)dot_w8_sudot4(w, x4[g * 2], x4[g * 2 + 1]), sc, acc[m]);
        }}
    }}
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float v = subwave_sum<8>(acc[m]);
        if (glane == 0) out[(int64_t)m * out_stride + r] = f32_to_bf16(v);
    }}
}}

// T=5 Ultra-Fused O_proj (P4 sudot4) + Non-Mutating ShortConv1d + conv_hist + Residual / BS Append!
template <int WAVES, int M_TOK, bool ADD_RES, bool WRITE_BS, bool BRES_FP32, bool CONV_FP32>
__global__ __launch_bounds__(WAVES * 32)
void o_proj_conv_res_t5_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const void*     __restrict__ conv_st_ptr,
    uint16_t*       __restrict__ conv_hist_bf16,
    const float*    __restrict__ conv_w,
    const void*     __restrict__ bres_ptr,
    uint16_t*       __restrict__ bs_dst_bf16,
    float*          __restrict__ out_fp32,
    int H_dim, int cols, int n_groups, int S_max, int s_dst, float inv_sqrt5
) {{
    __shared__ uint16_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    __syncthreads();

    const int r = blockIdx.x * (WAVES * 4) + (tid >> 3);
    const int glane = tid & 7;
    if (r >= H_dim) return;

    const int64_t r64 = (int64_t)r;
    const uint4* qp_row = reinterpret_cast<const uint4*>(qp + r64 * (int64_t)n_groups * 16);
    const __half* df_row = df + r64 * (int64_t)n_groups;

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int g = glane; g < n_groups; g += 8) {{
        int w[8];
        unpack_p4_w8(qp_row[g], l_p4, w);
        const float wsc = __half2float(df_row[g]);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)m * cols);
            const float sc = wsc * __half2float(x_sc[(int64_t)m * n_groups + g]);
            acc[m] = fmaf((float)dot_w8_sudot4(w, x4[g * 2], x4[g * 2 + 1]), sc, acc[m]);
        }}
    }}

    float vals[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) vals[m] = subwave_sum<8>(acc[m]);

    if (glane == 0) {{
        const int64_t b4 = r64 * 4;
        const int64_t bH = r64 * (4 + M_TOK);
        float s0, s1, s2, s3;
        if constexpr (CONV_FP32) {{
            const float* cs = reinterpret_cast<const float*>(conv_st_ptr);
            s0 = cs[b4 + 0]; s1 = cs[b4 + 1]; s2 = cs[b4 + 2]; s3 = cs[b4 + 3];
        }} else {{
            const uint16_t* cs = reinterpret_cast<const uint16_t*>(conv_st_ptr);
            s0 = bf16_to_f32(cs[b4 + 0]); s1 = bf16_to_f32(cs[b4 + 1]);
            s2 = bf16_to_f32(cs[b4 + 2]); s3 = bf16_to_f32(cs[b4 + 3]);
        }}
        conv_hist_bf16[bH + 0] = f32_to_bf16(s0);
        conv_hist_bf16[bH + 1] = f32_to_bf16(s1);
        conv_hist_bf16[bH + 2] = f32_to_bf16(s2);
        conv_hist_bf16[bH + 3] = f32_to_bf16(s3);

        const float w0 = conv_w[b4 + 0], w1 = conv_w[b4 + 1], w2 = conv_w[b4 + 2], w3 = conv_w[b4 + 3];
        float p0 = s1, p1 = s2, p2 = s3;
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const int64_t mh = (int64_t)m * H_dim + r64;
            float x_f = bf16_to_f32(f32_to_bf16(vals[m]));
            conv_hist_bf16[bH + 4 + m] = f32_to_bf16(x_f);
            float conv = bf16_to_f32(f32_to_bf16((p0 * w0 + p1 * w1 + p2 * w2 + x_f * w3 + x_f) * inv_sqrt5));
            if constexpr (ADD_RES) {{
                float bv = BRES_FP32 ? reinterpret_cast<const float*>(bres_ptr)[mh]
                                     : bf16_to_f32(reinterpret_cast<const uint16_t*>(bres_ptr)[mh]);
                conv += bv;
            }} else if constexpr (WRITE_BS) {{
                float bv = BRES_FP32 ? reinterpret_cast<const float*>(bres_ptr)[mh]
                                     : bf16_to_f32(reinterpret_cast<const uint16_t*>(bres_ptr)[mh]);
                bs_dst_bf16[((int64_t)m * S_max + s_dst) * H_dim + r64] = f32_to_bf16(bv);
            }}
            out_fp32[mh] = conv;
            p0 = p1; p1 = p2; p2 = x_f;
        }}
    }}
}}

// 1-Wave LDS-direct MoE Dedup (replaces slow global-mem O(40^2) serial loop!)
template <int M_TOK, int K_EXP>
__global__ __launch_bounds__(32)
void moe_dedup_fast_kernel(
    const int64_t* __restrict__ e_ids,
    int32_t*       __restrict__ uniq_e,
    uint32_t*      __restrict__ tok_mask,
    int8_t*        __restrict__ tok_kpos,
    int32_t*       __restrict__ n_uniq,
    int num_experts
) {{
    constexpr int MAX_U = M_TOK * K_EXP;
    __shared__ int16_t  e2u[256];
    __shared__ int32_t  s_ue[MAX_U];
    __shared__ uint32_t s_tm[MAX_U];
    __shared__ int8_t   s_kp[MAX_U * M_TOK];
    const int lane = threadIdx.x;
    for (int i = lane; i < num_experts && i < 256; i += 32) e2u[i] = -1;
    for (int i = lane; i < MAX_U; i += 32) {{ s_ue[i] = -1; s_tm[i] = 0u; }}
    for (int i = lane; i < MAX_U * M_TOK; i += 32) s_kp[i] = -1;
    __syncthreads();
    if (lane == 0) {{
        int cnt = 0;
        for (int m = 0; m < M_TOK; ++m) {{
            for (int k = 0; k < K_EXP; ++k) {{
                int e = (int)e_ids[m * K_EXP + k];
                if (e < 0 || e >= num_experts) continue;
                int u = -1;
                if (e < 256) {{
                    u = (int)e2u[e];
                }} else {{
                    for (int j = 0; j < cnt; ++j) {{
                        if (s_ue[j] == e) {{ u = j; break; }}
                    }}
                }}
                if (u < 0) {{
                    u = cnt++;
                    if (e < 256) e2u[e] = (int16_t)u;
                    s_ue[u] = e;
                }}
                s_tm[u] |= (1u << m);
                s_kp[u * M_TOK + m] = (int8_t)k;
            }}
        }}
        n_uniq[0] = cnt;
    }}
    __syncthreads();
    for (int i = lane; i < MAX_U; i += 32) {{ uniq_e[i] = s_ue[i]; tok_mask[i] = s_tm[i]; }}
    for (int i = lane; i < MAX_U * M_TOK; i += 32) tok_kpos[i] = s_kp[i];
}}

// Hoisted-Depack + Fused In-Block Q8_G32 Output T=5 MoE gate_up (eliminates 48 quant_x_q8 launches!)
template <int M_TOK, int K_EXP, bool IS_P4, bool USE_V4 = false>
__global__ __launch_bounds__(256)
void moe_gu_dedup_t5_sd4_q8out_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const int32_t*  __restrict__ uniq_e,
    const uint32_t* __restrict__ tok_mask,
    const int8_t*   __restrict__ tok_kpos,
    const int32_t*  __restrict__ n_uniq,
    int8_t*         __restrict__ out_q8,
    __half*         __restrict__ out_sc,
    int I_dim, int cols, int n_groups,
    int64_t stride_qe, int64_t stride_de, float g_cap, float u_cap
) {{
    const int u = blockIdx.y;
    if (u >= n_uniq[0]) return;

    __shared__ uint32_t l_p2[IS_P4 ? 1 : 256];
    __shared__ uint16_t l_p4[IS_P4 ? 256 : 1];
    __shared__ float s_act[32];
    const int tid = threadIdx.x;
    if constexpr (IS_P4) {{
        l_p4[tid] = c_p4_i8x2[tid];
    }} else {{
        l_p2[tid] = USE_V4 ? c_p2_v4_i8x4[tid] : c_p2_i8x4[tid];
    }}
    __syncthreads();

    const int sub_r = tid >> 3;  // 0..31
    const int glane = tid & 7;
    const int r_base = blockIdx.x * 32;
    const int r = r_base + sub_r;

    const int64_t e_idx = (int64_t)uniq_e[u];
    const uint32_t mask = tok_mask[u];
    float acc_g[M_TOK], acc_u[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{ acc_g[m] = 0.0f; acc_u[m] = 0.0f; }}

    if (r < I_dim) {{
        const int64_t bytes_per_g = IS_P4 ? 16 : 8;
        const int64_t pack_cols = (int64_t)n_groups * bytes_per_g;
        const uint8_t* qg_ptr = qp + e_idx * stride_qe + (int64_t)r * pack_cols;
        const uint8_t* qu_ptr = qp + e_idx * stride_qe + (int64_t)(r + I_dim) * pack_cols;
        const __half*  dg_ptr = df + e_idx * stride_de + (int64_t)r * n_groups;
        const __half*  du_ptr = df + e_idx * stride_de + (int64_t)(r + I_dim) * n_groups;

        for (int g = glane; g < n_groups; g += 8) {{
            int wg[8], wu[8];
            if constexpr (IS_P4) {{
                unpack_p4_w8(reinterpret_cast<const uint4*>(qg_ptr)[g], l_p4, wg);
                unpack_p4_w8(reinterpret_cast<const uint4*>(qu_ptr)[g], l_p4, wu);
            }} else {{
                unpack_p2_w8(reinterpret_cast<const uint2*>(qg_ptr)[g], l_p2, wg);
                unpack_p2_w8(reinterpret_cast<const uint2*>(qu_ptr)[g], l_p2, wu);
            }}
            const float sg0 = __half2float(dg_ptr[g]);
            const float su0 = __half2float(du_ptr[g]);
            uint32_t mm = mask;
            while (mm) {{
                int m = __ffs(mm) - 1; mm &= (mm - 1u);
                const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)m * cols);
                const uint4 x0 = x4[g * 2], x1 = x4[g * 2 + 1];
                const float xs = __half2float(x_sc[(int64_t)m * n_groups + g]);
                acc_g[m] = fmaf((float)dot_w8_sudot4(wg, x0, x1), sg0 * xs, acc_g[m]);
                acc_u[m] = fmaf((float)dot_w8_sudot4(wu, x0, x1), su0 * xs, acc_u[m]);
            }}
        }}
    }}

    uint32_t mm = mask;
    while (mm) {{
        int m = __ffs(mm) - 1; mm &= (mm - 1u);
        float vg = subwave_sum<8>(acc_g[m]);
        float vu = subwave_sum<8>(acc_u[m]);
        if (glane == 0) {{
            if (r < I_dim) {{
                float tg = (g_cap > 0.0f) ? (tanhf(vg / g_cap) * g_cap) : vg;
                float tu = (u_cap > 0.0f) ? (tanhf(vu / u_cap) * u_cap) : vu;
                float sig = 1.0f / (1.0f + expf(-vg));
                s_act[sub_r] = tg * sig * tu;
            }} else {{
                s_act[sub_r] = 0.0f;
            }}
        }}
        __syncthreads();
        if (tid < 32 && (r_base + tid) < I_dim) {{
            float v = s_act[tid];
            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            float sc = fmaxf(amax / 127.0f, 1.0e-8f);
            int q = __float2int_rn(v / sc);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            int k = (int)tok_kpos[u * M_TOK + m];
            int64_t mk = (int64_t)m * K_EXP + k;
            out_q8[mk * I_dim + r_base + tid] = (int8_t)q;
            if (tid == 0) out_sc[mk * (I_dim >> 5) + blockIdx.x] = __float2half(sc);
        }}
        __syncthreads();
    }}
}}

// Hoisted-Depack T=5 MoE down_proj
template <int WAVES, int M_TOK, int K_EXP, bool IS_P4, bool USE_V4 = false>
__global__ __launch_bounds__(WAVES * 32)
void moe_dn_dedup_t5_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    const int32_t*  __restrict__ uniq_e,
    const uint32_t* __restrict__ tok_mask,
    const int8_t*   __restrict__ tok_kpos,
    const int32_t*  __restrict__ n_uniq,
    float*          __restrict__ out_f32,
    int H_dim, int I_dim, int n_groups,
    int64_t stride_qe, int64_t stride_de
) {{
    const int u = blockIdx.y;
    if (u >= n_uniq[0]) return;

    __shared__ uint32_t l_p2[IS_P4 ? 1 : 256];
    __shared__ uint16_t l_p4[IS_P4 ? 256 : 1];
    const int tid = threadIdx.x;
    if constexpr (IS_P4) {{
        for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    }} else {{
        for (int i = tid; i < 256; i += WAVES * 32) l_p2[i] = USE_V4 ? c_p2_v4_i8x4[i] : c_p2_i8x4[i];
    }}
    __syncthreads();

    const int r = blockIdx.x * (WAVES * 8) + (tid >> 2);
    const int glane = tid & 3;
    if (r >= H_dim) return;

    const int64_t e_idx = (int64_t)uniq_e[u];
    const uint32_t mask = tok_mask[u];
    const int64_t bytes_per_g = IS_P4 ? 16 : 8;
    const int64_t pack_cols = (int64_t)n_groups * bytes_per_g;
    const uint8_t* qr = qp + e_idx * stride_qe + (int64_t)r * pack_cols;
    const __half*  dr = df + e_idx * stride_de + (int64_t)r * n_groups;

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int g = glane; g < n_groups; g += 4) {{
        int w[8];
        if constexpr (IS_P4) {{
            unpack_p4_w8(reinterpret_cast<const uint4*>(qr)[g], l_p4, w);
        }} else {{
            unpack_p2_w8(reinterpret_cast<const uint2*>(qr)[g], l_p2, w);
        }}
        const float wsc = __half2float(dr[g]);
        uint32_t mm = mask;
        while (mm) {{
            int m = __ffs(mm) - 1; mm &= (mm - 1u);
            int k = (int)tok_kpos[u * M_TOK + m];
            int64_t mk = (int64_t)m * K_EXP + k;
            const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + mk * I_dim);
            const float xs = __half2float(x_sc[mk * n_groups + g]);
            acc[m] = fmaf((float)dot_w8_sudot4(w, x4[g * 2], x4[g * 2 + 1]), wsc * xs, acc[m]);
        }}
    }}

    uint32_t mm = mask;
    while (mm) {{
        int m = __ffs(mm) - 1; mm &= (mm - 1u);
        float v = subwave_sum<4>(acc[m]);
        if (glane == 0) {{
            int k = (int)tok_kpos[u * M_TOK + m];
            out_f32[((int64_t)m * K_EXP + k) * H_dim + r] = v;
        }}
    }}
}}

// ============================================================================
// PyBind11 C++ Wrappers
// ============================================================================
template <bool USE_V4>
static inline void _launch_gemv_t1_p2_sd4(
    hipStream_t st,
    const int8_t* xq, const __half* xs, const uint8_t* qp, const __half* df,
    const uint16_t* b16, const float* b32, void* out_ptr,
    int rows, int ng, int bias_kind, float softcap, bool has_sc, bool out_fp32
) {{
    if ((ng & 31) == 0 && rows >= 1024) {{
        dim3 grid((rows + 3) / 4), block(128);
        if (has_sc && out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 32, true, true, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
        else if (out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 32, false, true, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
        else {{ gemv_t1_p2_sd4_kernel<4, 32, false, false, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
    }} else if ((ng & 15) == 0) {{
        dim3 grid((rows + 7) / 8), block(128);
        if (has_sc && out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 16, true, true, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
        else if (out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 16, false, true, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
        else {{ gemv_t1_p2_sd4_kernel<4, 16, false, false, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
    }} else {{
        dim3 grid((rows + 15) / 16), block(128);
        if (has_sc && out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 8, true, true, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
        else if (out_fp32) {{ gemv_t1_p2_sd4_kernel<4, 8, false, true, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
        else {{ gemv_t1_p2_sd4_kernel<4, 8, false, false, USE_V4><<<grid, block, 0, st>>>(xq, xs, qp, df, b16, b32, out_ptr, rows, ng, bias_kind, softcap); }}
    }}
}}

torch::Tensor gemv_t1_hip(
    torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df,
    c10::optional<torch::Tensor> bias, bool is_p4, float softcap, bool out_fp32, bool use_sd4_p2, bool use_v4 = false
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

    if (!is_p4 && (use_sd4_p2 || use_v4)) {{
        auto xq = torch::empty({{cols}}, x_bf16.options().dtype(torch::kInt8));
        auto xs = torch::empty({{ng}}, x_bf16.options().dtype(torch::kFloat16));
        quant_x_q8_g32_kernel<<<(ng + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), ng);
        if (use_v4) {{
            _launch_gemv_t1_p2_sd4<true>(st, xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap, has_sc, out_fp32);
        }} else {{
            _launch_gemv_t1_p2_sd4<false>(st, xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap, has_sc, out_fp32);
        }}
        return out;
    }}

    if (is_p4) {{
        if ((ng & 15) == 0) {{
            dim3 grid((rows + 15) / 16), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, true, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, true, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 16, 2, true, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }} else if (rows <= 16384) {{
            dim3 grid((rows + 15) / 16), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 1, true, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 1, true, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 8, 1, true, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }} else {{
            dim3 grid((rows + 31) / 32), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 2, true, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 2, true, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 8, 2, true, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }}
    }} else {{
        if ((ng & 31) == 0 && rows >= 1024) {{
            dim3 grid((rows + 7) / 8), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 32, 2, false, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 32, 2, false, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 32, 2, false, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }} else if ((ng & 15) == 0) {{
            dim3 grid((rows + 15) / 16), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, false, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 16, 2, false, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 16, 2, false, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }} else {{
            dim3 grid((rows + 31) / 32), block(128);
            if (has_sc && out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 2, false, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else if (out_fp32) {{ gemv_t1_fdot2_kernel<4, 8, 2, false, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
            else {{ gemv_t1_fdot2_kernel<4, 8, 2, false, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), b16, b32, out.data_ptr(), rows, ng, bias_kind, softcap); }}
        }}
    }}
    return out;
}}

std::vector<torch::Tensor> gemv_p4_kv_batched_t1_hip(
    torch::Tensor xk, torch::Tensor xv,
    torch::Tensor qpk, torch::Tensor dfk, torch::Tensor qpv, torch::Tensor dfv
) {{
    const int rows = qpk.size(0), ng = dfk.size(1);
    auto outk = torch::empty({{rows}}, xk.options());
    auto outv = torch::empty({{rows}}, xv.options());
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    if ((ng & 15) == 0) {{
        dim3 grid((rows + 15) / 16, 2), block(128);
        gemv_p4_kv_batched_t1_kernel<4, 16><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint16_t*>(xk.data_ptr()), reinterpret_cast<const uint16_t*>(xv.data_ptr()),
            qpk.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfk.data_ptr()),
            qpv.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfv.data_ptr()),
            reinterpret_cast<uint16_t*>(outk.data_ptr()), reinterpret_cast<uint16_t*>(outv.data_ptr()), rows, ng);
    }} else {{
        dim3 grid((rows + 31) / 32, 2), block(128);
        gemv_p4_kv_batched_t1_kernel<4, 8><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint16_t*>(xk.data_ptr()), reinterpret_cast<const uint16_t*>(xv.data_ptr()),
            qpk.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfk.data_ptr()),
            qpv.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfv.data_ptr()),
            reinterpret_cast<uint16_t*>(outk.data_ptr()), reinterpret_cast<uint16_t*>(outv.data_ptr()), rows, ng);
    }}
    return {{outk, outv}};
}}

std::vector<torch::Tensor> gemv_p4_qkv3_kv_fused_t1_hip(
    torch::Tensor xq, torch::Tensor xk, torch::Tensor xv,
    torch::Tensor qpq, torch::Tensor dfq,
    torch::Tensor qpk, torch::Tensor dfk,
    torch::Tensor qpv, torch::Tensor dfv
) {{
    const int rows_q = qpq.size(0), rows_kv = qpk.size(0), ng = dfq.size(1);
    const int tot = rows_q + 2 * rows_kv;
    auto outq = torch::empty({{rows_q}}, xq.options());
    auto outk = torch::empty({{rows_kv}}, xk.options());
    auto outv = torch::empty({{rows_kv}}, xv.options());
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    if ((ng & 15) == 0) {{
        dim3 grid((tot + 7) / 8), block(128);
        gemv_p4_qkv3_kv_fused_t1_kernel<4, 16><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint16_t*>(xq.data_ptr()), reinterpret_cast<const uint16_t*>(xk.data_ptr()), reinterpret_cast<const uint16_t*>(xv.data_ptr()),
            qpq.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfq.data_ptr()),
            qpk.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfk.data_ptr()),
            qpv.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfv.data_ptr()),
            reinterpret_cast<uint16_t*>(outq.data_ptr()), reinterpret_cast<uint16_t*>(outk.data_ptr()), reinterpret_cast<uint16_t*>(outv.data_ptr()),
            rows_q, rows_kv, ng);
    }} else {{
        dim3 grid((tot + 15) / 16), block(128);
        gemv_p4_qkv3_kv_fused_t1_kernel<4, 8><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint16_t*>(xq.data_ptr()), reinterpret_cast<const uint16_t*>(xk.data_ptr()), reinterpret_cast<const uint16_t*>(xv.data_ptr()),
            qpq.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfq.data_ptr()),
            qpk.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfk.data_ptr()),
            qpv.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfv.data_ptr()),
            reinterpret_cast<uint16_t*>(outq.data_ptr()), reinterpret_cast<uint16_t*>(outk.data_ptr()), reinterpret_cast<uint16_t*>(outv.data_ptr()),
            rows_q, rows_kv, ng);
    }}
    return {{outq, outk, outv}};
}}

template <int W_G, bool CONV_FP32>
static inline void launch_o_proj_conv_res(
    hipStream_t st, const uint16_t* x, const uint8_t* qp, const __half* df,
    void* conv_st, const float* conv_w, const void* bptr, uint16_t* bs_ptr, float* out,
    int H, int ng, float inv_s5, bool add_res, bool write_bs, bool bres_f32
) {{
    constexpr int R_BLK = ((4 * 32) / W_G) * 2;
    dim3 grid((H + R_BLK - 1) / R_BLK), block(128);
    if (add_res && !bres_f32) {{
        o_proj_conv_res_t1_kernel<4, W_G, true, false, false, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else if (add_res && bres_f32) {{
        o_proj_conv_res_t1_kernel<4, W_G, true, false, true, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else if (write_bs && !bres_f32) {{
        o_proj_conv_res_t1_kernel<4, W_G, false, true, false, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else if (write_bs && bres_f32) {{
        o_proj_conv_res_t1_kernel<4, W_G, false, true, true, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else {{
        o_proj_conv_res_t1_kernel<4, W_G, false, false, false, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }}
}}

torch::Tensor o_proj_conv_res_t1_hip(
    torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df,
    torch::Tensor conv_st, torch::Tensor conv_w,
    c10::optional<torch::Tensor> block_residual, c10::optional<torch::Tensor> bs_dst_slot
) {{
    auto x_c = x_bf16.contiguous();
    const int H = qp.size(0), ng = df.size(1);
    auto out = torch::empty({{1, 1, H}}, x_c.options().dtype(torch::kFloat32));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const bool write_bs = bs_dst_slot.has_value() && block_residual.has_value();
    const bool add_res  = block_residual.has_value() && (!write_bs);
    const bool bres_f32 = block_residual.has_value() && (block_residual->scalar_type() == torch::kFloat32);
    const bool conv_f32 = (conv_st.scalar_type() == torch::kFloat32);
    const void* bptr    = block_residual.has_value() ? block_residual->data_ptr() : nullptr;
    uint16_t* bs_ptr    = write_bs ? reinterpret_cast<uint16_t*>(bs_dst_slot->data_ptr()) : nullptr;
    const float inv_s5  = 1.0f / sqrtf(5.0f);

    if ((ng & 15) == 0) {{
        if (conv_f32) {{ launch_o_proj_conv_res<16, true>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
        else {{ launch_o_proj_conv_res<16, false>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
    }} else {{
        if (conv_f32) {{ launch_o_proj_conv_res<8, true>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
        else {{ launch_o_proj_conv_res<8, false>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
    }}
    return out;
}}

template <int W_G, bool CONV_FP32>
static inline void launch_o_proj_conv_res_p2(
    hipStream_t st, const uint16_t* x, const uint8_t* qp, const __half* df,
    void* conv_st, const float* conv_w, const void* bptr, uint16_t* bs_ptr, float* out,
    int H, int ng, float inv_s5, bool add_res, bool write_bs, bool bres_f32
) {{
    constexpr int R_BLK = ((4 * 32) / W_G) * 2;
    dim3 grid((H + R_BLK - 1) / R_BLK), block(128);
    if (add_res && !bres_f32) {{
        o_proj_conv_res_t1_p2_kernel<4, W_G, true, false, false, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else if (add_res && bres_f32) {{
        o_proj_conv_res_t1_p2_kernel<4, W_G, true, false, true, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else if (write_bs && !bres_f32) {{
        o_proj_conv_res_t1_p2_kernel<4, W_G, false, true, false, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else if (write_bs && bres_f32) {{
        o_proj_conv_res_t1_p2_kernel<4, W_G, false, true, true, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }} else {{
        o_proj_conv_res_t1_p2_kernel<4, W_G, false, false, false, CONV_FP32><<<grid, block, 0, st>>>(x, qp, df, conv_st, conv_w, bptr, bs_ptr, out, H, ng, inv_s5);
    }}
}}

torch::Tensor o_proj_conv_res_t1_p2_hip(
    torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df,
    torch::Tensor conv_st, torch::Tensor conv_w,
    c10::optional<torch::Tensor> block_residual, c10::optional<torch::Tensor> bs_dst_slot
) {{
    auto x_c = x_bf16.contiguous();
    const int H = qp.size(0), ng = df.size(1);
    auto out = torch::empty({{1, 1, H}}, x_c.options().dtype(torch::kFloat32));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const bool write_bs = bs_dst_slot.has_value() && block_residual.has_value();
    const bool add_res  = block_residual.has_value() && (!write_bs);
    const bool bres_f32 = block_residual.has_value() && (block_residual->scalar_type() == torch::kFloat32);
    const bool conv_f32 = (conv_st.scalar_type() == torch::kFloat32);
    const void* bptr    = block_residual.has_value() ? block_residual->data_ptr() : nullptr;
    uint16_t* bs_ptr    = write_bs ? reinterpret_cast<uint16_t*>(bs_dst_slot->data_ptr()) : nullptr;
    const float inv_s5  = 1.0f / sqrtf(5.0f);

    if ((ng & 15) == 0) {{
        if (conv_f32) {{ launch_o_proj_conv_res_p2<16, true>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
        else {{ launch_o_proj_conv_res_p2<16, false>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
    }} else {{
        if (conv_f32) {{ launch_o_proj_conv_res_p2<8, true>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
        else {{ launch_o_proj_conv_res_p2<8, false>(st, reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), conv_w.data_ptr<float>(), bptr, bs_ptr, out.data_ptr<float>(), H, ng, inv_s5, add_res, write_bs, bres_f32); }}
    }}
    return out;
}}

template <bool GU_V4>
static inline void _launch_moe_gu_p2_t1(
    hipStream_t st, dim3 g_gu,
    const int8_t* xq_ptr, const __half* xs_ptr, const uint8_t* gu_q, const __half* gu_d,
    const int64_t* e_ids, int8_t* hq, __half* hs,
    int I_dim, int ng_gu, int ne, int64_t stride_qe, int64_t stride_de, float g_cap, float u_cap
) {{
    if (ng_gu == 72 && (I_dim & 31) == 0) {{
        moe_gu_act_q8_t1_p2_w32_kernel<GU_V4><<<g_gu, 256, 0, st>>>(
            xq_ptr, xs_ptr, gu_q, gu_d, e_ids, hq, hs, I_dim, ng_gu, ne, stride_qe, stride_de, g_cap, u_cap);
    }} else {{
        moe_gu_act_q8_t1_sd4_kernel<8, false, GU_V4><<<g_gu, 256, 0, st>>>(
            xq_ptr, xs_ptr, gu_q, gu_d, e_ids, hq, hs, I_dim, ng_gu, ne, stride_qe, stride_de, g_cap, u_cap);
    }}
}}

template <bool CONV_FP32, bool DN_V4>
static inline void _launch_moe_dn_p2_t1(
    hipStream_t st,
    const int8_t* hq, const __half* hs, const uint8_t* dn_q, const __half* dn_d,
    const int64_t* e_ids, const float* w_tok, void* conv_st, const float* conv_w, const float* res_fp32, uint16_t* out,
    int H_dim, int I_dim, int ng_dn, int ne, int64_t stride_qe, int64_t stride_de, float inv_s5
) {{
    if (ng_dn == 36) {{
        dim3 g_dn2((H_dim + 7) / 8);
        moe_dn_fused_t1_p2_r2_kernel<CONV_FP32, DN_V4><<<g_dn2, 128, 0, st>>>(
            hq, hs, dn_q, dn_d, e_ids, w_tok, conv_st, conv_w, res_fp32, out, H_dim, I_dim, ng_dn, ne, stride_qe, stride_de, inv_s5);
    }} else {{
        dim3 g_dn((H_dim + 3) / 4);
        moe_dn_fused_t1_sd4_kernel<4, false, CONV_FP32, DN_V4><<<g_dn, 128, 0, st>>>(
            hq, hs, dn_q, dn_d, e_ids, w_tok, conv_st, conv_w, res_fp32, out, H_dim, I_dim, ng_dn, ne, stride_qe, stride_de, inv_s5);
    }}
}}

static inline torch::Tensor _launch_moe_gu_dn_t1_sd4_core(
    const int8_t* xq_ptr, const __half* xs_ptr, const torch::TensorOptions& bf16_opts,
    torch::Tensor gu_q, torch::Tensor gu_d, torch::Tensor dn_q, torch::Tensor dn_d,
    torch::Tensor e_ids, torch::Tensor w_tok,
    torch::Tensor conv_st, torch::Tensor conv_w, torch::Tensor res_fp32,
    int I_dim, float g_cap, float u_cap, bool gu_p4, bool dn_p4, bool gu_v4 = false, bool dn_v4 = false
) {{
    auto e_c = e_ids.contiguous();
    auto w_c = w_tok.contiguous();
    const int H_dim = dn_q.size(1), K = e_c.size(0), ne = gu_q.size(0);
    const int ng_gu = gu_d.size(2), ng_dn = dn_d.size(2);
    const bool conv_f32 = (conv_st.scalar_type() == torch::kFloat32);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();

    auto hq = torch::empty({{K, I_dim}}, bf16_opts.dtype(torch::kInt8));
    auto hs = torch::empty({{K, ng_dn}}, bf16_opts.dtype(torch::kFloat16));
    dim3 g_gu((I_dim + 31) / 32, K);
    if (gu_p4) {{
        moe_gu_act_q8_t1_sd4_kernel<8, true><<<g_gu, 256, 0, st>>>(
            xq_ptr, xs_ptr,
            gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            e_c.data_ptr<int64_t>(), hq.data_ptr<int8_t>(), reinterpret_cast<__half*>(hs.data_ptr()),
            I_dim, ng_gu, ne, gu_q.stride(0), gu_d.stride(0), g_cap, u_cap);
    }} else if (gu_v4) {{
        _launch_moe_gu_p2_t1<true>(
            st, g_gu, xq_ptr, xs_ptr, gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            e_c.data_ptr<int64_t>(), hq.data_ptr<int8_t>(), reinterpret_cast<__half*>(hs.data_ptr()),
            I_dim, ng_gu, ne, gu_q.stride(0), gu_d.stride(0), g_cap, u_cap);
    }} else {{
        _launch_moe_gu_p2_t1<false>(
            st, g_gu, xq_ptr, xs_ptr, gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            e_c.data_ptr<int64_t>(), hq.data_ptr<int8_t>(), reinterpret_cast<__half*>(hs.data_ptr()),
            I_dim, ng_gu, ne, gu_q.stride(0), gu_d.stride(0), g_cap, u_cap);
    }}

    auto out = torch::empty({{1, 1, H_dim}}, bf16_opts.dtype(torch::kBFloat16));
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    if (dn_p4) {{
        dim3 g_dn((H_dim + 3) / 4);
        if (conv_f32) {{
            moe_dn_fused_t1_sd4_kernel<4, true, true><<<g_dn, 128, 0, st>>>(hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()), dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng_dn, ne, dn_q.stride(0), dn_d.stride(0), inv_s5);
        }} else {{
            moe_dn_fused_t1_sd4_kernel<4, true, false><<<g_dn, 128, 0, st>>>(hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()), dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng_dn, ne, dn_q.stride(0), dn_d.stride(0), inv_s5);
        }}
    }} else if (conv_f32 && dn_v4) {{
        _launch_moe_dn_p2_t1<true, true>(st, hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()), dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng_dn, ne, dn_q.stride(0), dn_d.stride(0), inv_s5);
    }} else if (conv_f32 && !dn_v4) {{
        _launch_moe_dn_p2_t1<true, false>(st, hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()), dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng_dn, ne, dn_q.stride(0), dn_d.stride(0), inv_s5);
    }} else if (!conv_f32 && dn_v4) {{
        _launch_moe_dn_p2_t1<false, true>(st, hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()), dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng_dn, ne, dn_q.stride(0), dn_d.stride(0), inv_s5);
    }} else {{
        _launch_moe_dn_p2_t1<false, false>(st, hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()), dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng_dn, ne, dn_q.stride(0), dn_d.stride(0), inv_s5);
    }}
    return out;
}}

torch::Tensor moe_gu_dn_fused_t1_sd4_preq_hip(
    torch::Tensor x_q8, torch::Tensor x_sc, torch::Tensor gu_q, torch::Tensor gu_d,
    torch::Tensor dn_q, torch::Tensor dn_d,
    torch::Tensor e_ids, torch::Tensor w_tok,
    torch::Tensor conv_st, torch::Tensor conv_w, torch::Tensor res_fp32,
    int I_dim, float g_cap, float u_cap, bool gu_p4, bool dn_p4, bool gu_v4 = false, bool dn_v4 = false
) {{
    return _launch_moe_gu_dn_t1_sd4_core(
        x_q8.data_ptr<int8_t>(), reinterpret_cast<const __half*>(x_sc.data_ptr()), x_q8.options(),
        gu_q, gu_d, dn_q, dn_d, e_ids, w_tok, conv_st, conv_w, res_fp32, I_dim, g_cap, u_cap, gu_p4, dn_p4, gu_v4, dn_v4);
}}

torch::Tensor moe_gu_dn_fused_t1_sd4_hip(
    torch::Tensor x_bf16, torch::Tensor gu_q, torch::Tensor gu_d,
    torch::Tensor dn_q, torch::Tensor dn_d,
    torch::Tensor e_ids, torch::Tensor w_tok,
    torch::Tensor conv_st, torch::Tensor conv_w, torch::Tensor res_fp32,
    int I_dim, float g_cap, float u_cap, bool gu_p4, bool dn_p4, bool gu_v4 = false, bool dn_v4 = false
) {{
    auto x_c = x_bf16.contiguous();
    const int H_dim = dn_q.size(1), ng_gu = gu_d.size(2);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    auto xq = torch::empty({{H_dim}}, x_c.options().dtype(torch::kInt8));
    auto xs = torch::empty({{ng_gu}}, x_c.options().dtype(torch::kFloat16));
    quant_x_q8_g32_kernel<<<(ng_gu + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), ng_gu);
    return _launch_moe_gu_dn_t1_sd4_core(
        xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), x_c.options(),
        gu_q, gu_d, dn_q, dn_d, e_ids, w_tok, conv_st, conv_w, res_fp32, I_dim, g_cap, u_cap, gu_p4, dn_p4, gu_v4, dn_v4);
}}

torch::Tensor moe_dn_fused_t1_hip(
    torch::Tensor x_kh, torch::Tensor qp, torch::Tensor df,
    torch::Tensor e_ids, torch::Tensor w_tok,
    torch::Tensor conv_st, torch::Tensor conv_w, torch::Tensor res_fp32, bool is_p4
) {{
    auto x_c = x_kh.contiguous();
    auto e_c = e_ids.contiguous();
    auto w_c = w_tok.contiguous();
    const int H_dim = qp.size(1), I_dim = x_c.size(1), ng = df.size(2), ne = qp.size(0);
    const bool conv_f32 = (conv_st.scalar_type() == torch::kFloat32);
    auto out = torch::empty({{1, 1, H_dim}}, x_c.options());
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((H_dim + 3) / 4), block(128);
    const float inv_s5 = 1.0f / sqrtf(5.0f);
    if (is_p4 && conv_f32) {{
        moe_dn_fused_t1_hip_kernel<4, true, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng, ne, qp.stride(0), df.stride(0), inv_s5);
    }} else if (is_p4 && !conv_f32) {{
        moe_dn_fused_t1_hip_kernel<4, true, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng, ne, qp.stride(0), df.stride(0), inv_s5);
    }} else if (!is_p4 && conv_f32) {{
        moe_dn_fused_t1_hip_kernel<4, false, true><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng, ne, qp.stride(0), df.stride(0), inv_s5);
    }} else {{
        moe_dn_fused_t1_hip_kernel<4, false, false><<<grid, block, 0, st>>>(reinterpret_cast<const uint16_t*>(x_c.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), conv_st.data_ptr(), conv_w.data_ptr<float>(), res_fp32.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), H_dim, I_dim, ng, ne, qp.stride(0), df.stride(0), inv_s5);
    }}
    return out;
}}

template <int M_TOK, bool SH, bool HF, bool MF>
static inline void launch_msg_gate_stages(
    hipStream_t st, const void* hp, const void* mp,
    __half* h_norm, __half* m_norm,
    const uint16_t* wdn, const uint16_t* wfg, const uint16_t* wmg,
    float* g, float* out_f32, int B, int R, int H, float eps_mg
) {{
    msg_gate_norm_hm_kernel<SH, HF, MF><<<B * M_TOK, 256, 0, st>>>(hp, mp, h_norm, m_norm, M_TOK, H, eps_mg);
    msg_gate_down_fdot2_kernel<4, M_TOK, SH><<<dim3((R + 3) / 4, B), 128, 0, st>>>(h_norm, m_norm, wdn, g, R, H);
    msg_gate_up_fdot2_kernel<4, M_TOK, SH, HF, MF><<<dim3((H + 15) / 16, B), 128, 0, st>>>(hp, mp, g, wfg, wmg, out_f32, H, R);
}}

torch::Tensor msg_gate_hip(
    torch::Tensor h_in, torch::Tensor m_in_arg,
    torch::Tensor w_dn, torch::Tensor w_fg, torch::Tensor w_mg,
    torch::Tensor ln_w_in, float eps_mg, float eps_ln,
    bool shared_h, bool shared_ln_w, int M_tok
) {{
    auto h = h_in.contiguous();
    auto m_in = m_in_arg.contiguous();
    auto ln_w = ln_w_in.contiguous();
    const int B = w_dn.size(0), R = w_dn.size(1), H = w_dn.size(2) / 2;
    TORCH_CHECK(M_tok == 1 || M_tok == 5, "msg_gate_hip supports M=1 or M=5");
    TORCH_CHECK(R <= 128 && (R & 7) == 0 && (H & 7) == 0, "msg_gate_hip expects R<=128, R%8==0, H%8==0");
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const bool h_f32 = (h.scalar_type() == torch::kFloat32);
    const bool m_f32 = (m_in.scalar_type() == torch::kFloat32);
    const bool w_f32 = (ln_w.scalar_type() == torch::kFloat32);

    auto h_norm = torch::empty({{shared_h ? M_tok : (B * M_tok), H}}, w_dn.options().dtype(torch::kFloat16));
    auto m_norm = torch::empty({{B * M_tok, H}}, w_dn.options().dtype(torch::kFloat16));
    auto g = torch::empty({{B, M_tok, R}}, w_dn.options().dtype(torch::kFloat32));
    auto out_f32 = torch::empty({{B, M_tok, H}}, w_dn.options().dtype(torch::kFloat32));
    __half* hn_p = reinterpret_cast<__half*>(h_norm.data_ptr());
    __half* mn_p = reinterpret_cast<__half*>(m_norm.data_ptr());
    const uint16_t* wdn_p = reinterpret_cast<const uint16_t*>(w_dn.data_ptr());
    const uint16_t* wfg_p = reinterpret_cast<const uint16_t*>(w_fg.data_ptr());
    const uint16_t* wmg_p = reinterpret_cast<const uint16_t*>(w_mg.data_ptr());

    if (M_tok == 5) {{
        if (shared_h && h_f32 && m_f32) {{ launch_msg_gate_stages<5, true, true, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (shared_h && h_f32 && !m_f32) {{ launch_msg_gate_stages<5, true, true, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (shared_h && !h_f32 && m_f32) {{ launch_msg_gate_stages<5, true, false, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (shared_h && !h_f32 && !m_f32) {{ launch_msg_gate_stages<5, true, false, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (!shared_h && h_f32 && m_f32) {{ launch_msg_gate_stages<5, false, true, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (!shared_h && h_f32 && !m_f32) {{ launch_msg_gate_stages<5, false, true, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (!shared_h && !h_f32 && m_f32) {{ launch_msg_gate_stages<5, false, false, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else {{ launch_msg_gate_stages<5, false, false, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
    }} else {{
        if (shared_h && h_f32 && m_f32) {{ launch_msg_gate_stages<1, true, true, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (shared_h && h_f32 && !m_f32) {{ launch_msg_gate_stages<1, true, true, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (shared_h && !h_f32 && m_f32) {{ launch_msg_gate_stages<1, true, false, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (shared_h && !h_f32 && !m_f32) {{ launch_msg_gate_stages<1, true, false, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (!shared_h && h_f32 && m_f32) {{ launch_msg_gate_stages<1, false, true, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (!shared_h && h_f32 && !m_f32) {{ launch_msg_gate_stages<1, false, true, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else if (!shared_h && !h_f32 && m_f32) {{ launch_msg_gate_stages<1, false, false, true>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
        else {{ launch_msg_gate_stages<1, false, false, false>(st, h.data_ptr(), m_in.data_ptr(), hn_p, mn_p, wdn_p, wfg_p, wmg_p, g.data_ptr<float>(), out_f32.data_ptr<float>(), B, R, H, eps_mg); }}
    }}

    auto out_bf16 = torch::empty({{B, M_tok, H}}, w_dn.options().dtype(torch::kBFloat16));
    if (shared_ln_w && w_f32) {{ rmsnorm_f32_to_bf16_kernel<true, true><<<B * M_tok, 256, 0, st>>>(out_f32.data_ptr<float>(), ln_w.data_ptr(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), M_tok, H, eps_ln); }}
    else if (shared_ln_w && !w_f32) {{ rmsnorm_f32_to_bf16_kernel<true, false><<<B * M_tok, 256, 0, st>>>(out_f32.data_ptr<float>(), ln_w.data_ptr(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), M_tok, H, eps_ln); }}
    else if (!shared_ln_w && w_f32) {{ rmsnorm_f32_to_bf16_kernel<false, true><<<B * M_tok, 256, 0, st>>>(out_f32.data_ptr<float>(), ln_w.data_ptr(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), M_tok, H, eps_ln); }}
    else {{ rmsnorm_f32_to_bf16_kernel<false, false><<<B * M_tok, 256, 0, st>>>(out_f32.data_ptr<float>(), ln_w.data_ptr(), reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), M_tok, H, eps_ln); }}
    return out_bf16;
}}

std::vector<torch::Tensor> quant_x_q8(torch::Tensor x) {{
    auto x_c = x.contiguous();
    const int ng = x_c.numel() / 32;
    auto xq = torch::empty_like(x_c, x_c.options().dtype(torch::kInt8));
    std::vector<int64_t> sc_shape(x_c.sizes().begin(), x_c.sizes().end());
    sc_shape.back() /= 32;
    auto xs = torch::empty(sc_shape, x_c.options().dtype(torch::kFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    quant_x_q8_g32_kernel<<<(ng + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()), xq.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(xs.data_ptr()), ng);
    return {{xq, xs}};
}}

torch::Tensor gemm_p4_t5_sd4(
    torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df,
    c10::optional<torch::Tensor> bias, float softcap, bool out_fp32
) {{
    auto x_c = x_bf16.contiguous();
    const int M = x_c.size(0), cols = x_c.size(1), rows = qp.size(0), ng = df.size(1);
    TORCH_CHECK(M == 5, "gemm_p4_t5_sd4 expects M=5");
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    auto xq = torch::empty({{M, cols}}, x_c.options().dtype(torch::kInt8));
    auto xs = torch::empty({{M, ng}}, x_c.options().dtype(torch::kFloat16));
    quant_x_q8_g32_kernel<<<(M * ng + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()), xq.data_ptr<int8_t>(),
        reinterpret_cast<__half*>(xs.data_ptr()), M * ng);

    auto out = torch::empty({{M, rows}}, x_c.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
    const uint16_t* bptr = bias.has_value() ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
    dim3 grid((rows + 15) / 16), block(128);
    if (softcap > 0.0f && out_fp32) {{
        gemm_p4_t5_sd4_kernel<4, 5, true, true><<<grid, block, 0, st>>>(
            xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
            qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()),
            bptr, out.data_ptr(), rows, cols, ng, bias.has_value(), softcap);
    }} else if (out_fp32) {{
        gemm_p4_t5_sd4_kernel<4, 5, false, true><<<grid, block, 0, st>>>(
            xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
            qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()),
            bptr, out.data_ptr(), rows, cols, ng, bias.has_value(), softcap);
    }} else {{
        gemm_p4_t5_sd4_kernel<4, 5, false, false><<<grid, block, 0, st>>>(
            xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
            qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()),
            bptr, out.data_ptr(), rows, cols, ng, bias.has_value(), softcap);
    }}
    return out;
}}

std::vector<torch::Tensor> gemm_p4_kv_batched_t5_sd4(
    torch::Tensor xk_bf16, torch::Tensor xv_bf16,
    torch::Tensor qpk, torch::Tensor dfk, torch::Tensor qpv, torch::Tensor dfv
) {{
    auto xk_c = xk_bf16.contiguous();
    auto xv_c = xv_bf16.contiguous();
    const int M = xk_c.size(0), cols = xk_c.size(1), rows = qpk.size(0), ng = dfk.size(1);
    TORCH_CHECK(M == 5, "gemm_p4_kv_batched_t5_sd4 expects M=5");
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    auto xkq = torch::empty({{M, cols}}, xk_c.options().dtype(torch::kInt8));
    auto xks = torch::empty({{M, ng}}, xk_c.options().dtype(torch::kFloat16));
    auto xvq = torch::empty({{M, cols}}, xv_c.options().dtype(torch::kInt8));
    auto xvs = torch::empty({{M, ng}}, xv_c.options().dtype(torch::kFloat16));
    quant_x_q8_pair_kernel<<<(2 * M * ng + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(xk_c.data_ptr()), xkq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xks.data_ptr()),
        reinterpret_cast<const uint16_t*>(xv_c.data_ptr()), xvq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xvs.data_ptr()),
        M * ng);
    auto outk = torch::empty({{M, rows}}, xk_c.options());
    auto outv = torch::empty({{M, rows}}, xv_c.options());
    dim3 grid((rows + 15) / 16, 2), block(128);
    gemm_p4_kv_batched_t5_sd4_kernel<4, 5><<<grid, block, 0, st>>>(
        xkq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xks.data_ptr()),
        xvq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xvs.data_ptr()),
        qpk.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfk.data_ptr()),
        qpv.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfv.data_ptr()),
        reinterpret_cast<uint16_t*>(outk.data_ptr()), reinterpret_cast<uint16_t*>(outv.data_ptr()),
        rows, cols, ng);
    return {{outk, outv}};
}}

torch::Tensor moe_t5_dedup_sd4(
    torch::Tensor x_bf16, torch::Tensor gu_q, torch::Tensor gu_d,
    torch::Tensor dn_q, torch::Tensor dn_d, torch::Tensor e_ids,
    int I_dim, float g_cap, float u_cap, bool gu_p4, bool dn_p4, bool gu_v4 = false, bool dn_v4 = false
) {{
    auto x_c = x_bf16.contiguous();
    auto e_c = e_ids.contiguous();
    const int M = 5, K = 8, H = x_c.size(1), ne = gu_q.size(0);
    const int ng_gu = gu_d.size(2), ng_dn = dn_d.size(2);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();

    auto uniq_e = torch::empty({{M * K}}, e_c.options().dtype(torch::kInt32));
    auto tok_mask = torch::empty({{M * K}}, e_c.options().dtype(torch::kInt32));
    auto tok_kpos = torch::empty({{M * K, M}}, e_c.options().dtype(torch::kInt8));
    auto n_uniq = torch::empty({{1}}, e_c.options().dtype(torch::kInt32));
    moe_dedup_fast_kernel<5, 8><<<1, 32, 0, st>>>(
        e_c.data_ptr<int64_t>(), uniq_e.data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(tok_mask.data_ptr()), tok_kpos.data_ptr<int8_t>(), n_uniq.data_ptr<int32_t>(), ne);

    auto xq = torch::empty({{M, H}}, x_c.options().dtype(torch::kInt8));
    auto xs = torch::empty({{M, ng_gu}}, x_c.options().dtype(torch::kFloat16));
    quant_x_q8_g32_kernel<<<(M * ng_gu + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), M * ng_gu);

    auto hq = torch::empty({{M, K, I_dim}}, x_c.options().dtype(torch::kInt8));
    auto hs = torch::empty({{M, K, ng_dn}}, x_c.options().dtype(torch::kFloat16));
    if (gu_p4) {{
        moe_gu_dedup_t5_sd4_q8out_kernel<5, 8, true, false><<<dim3((I_dim + 31) / 32, M * K), 256, 0, st>>>(
            xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
            gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            uniq_e.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(tok_mask.data_ptr()),
            tok_kpos.data_ptr<int8_t>(), n_uniq.data_ptr<int32_t>(),
            hq.data_ptr<int8_t>(), reinterpret_cast<__half*>(hs.data_ptr()),
            I_dim, H, ng_gu, gu_q.stride(0), gu_d.stride(0), g_cap, u_cap);
    }} else if (gu_v4) {{
        moe_gu_dedup_t5_sd4_q8out_kernel<5, 8, false, true><<<dim3((I_dim + 31) / 32, M * K), 256, 0, st>>>(
            xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
            gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            uniq_e.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(tok_mask.data_ptr()),
            tok_kpos.data_ptr<int8_t>(), n_uniq.data_ptr<int32_t>(),
            hq.data_ptr<int8_t>(), reinterpret_cast<__half*>(hs.data_ptr()),
            I_dim, H, ng_gu, gu_q.stride(0), gu_d.stride(0), g_cap, u_cap);
    }} else {{
        moe_gu_dedup_t5_sd4_q8out_kernel<5, 8, false, false><<<dim3((I_dim + 31) / 32, M * K), 256, 0, st>>>(
            xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
            gu_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gu_d.data_ptr()),
            uniq_e.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(tok_mask.data_ptr()),
            tok_kpos.data_ptr<int8_t>(), n_uniq.data_ptr<int32_t>(),
            hq.data_ptr<int8_t>(), reinterpret_cast<__half*>(hs.data_ptr()),
            I_dim, H, ng_gu, gu_q.stride(0), gu_d.stride(0), g_cap, u_cap);
    }}

    auto out = torch::empty({{M, K, H}}, x_c.options().dtype(torch::kFloat32));
    if (dn_p4) {{
        moe_dn_dedup_t5_sd4_kernel<4, 5, 8, true, false><<<dim3((H + 31) / 32, M * K), 128, 0, st>>>(
            hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()),
            dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()),
            uniq_e.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(tok_mask.data_ptr()),
            tok_kpos.data_ptr<int8_t>(), n_uniq.data_ptr<int32_t>(),
            out.data_ptr<float>(), H, I_dim, ng_dn, dn_q.stride(0), dn_d.stride(0));
    }} else if (dn_v4) {{
        moe_dn_dedup_t5_sd4_kernel<4, 5, 8, false, true><<<dim3((H + 31) / 32, M * K), 128, 0, st>>>(
            hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()),
            dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()),
            uniq_e.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(tok_mask.data_ptr()),
            tok_kpos.data_ptr<int8_t>(), n_uniq.data_ptr<int32_t>(),
            out.data_ptr<float>(), H, I_dim, ng_dn, dn_q.stride(0), dn_d.stride(0));
    }} else {{
        moe_dn_dedup_t5_sd4_kernel<4, 5, 8, false, false><<<dim3((H + 31) / 32, M * K), 128, 0, st>>>(
            hq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(hs.data_ptr()),
            dn_q.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dn_d.data_ptr()),
            uniq_e.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(tok_mask.data_ptr()),
            tok_kpos.data_ptr<int8_t>(), n_uniq.data_ptr<int32_t>(),
            out.data_ptr<float>(), H, I_dim, ng_dn, dn_q.stride(0), dn_d.stride(0));
    }}
    return out;
}}

std::vector<torch::Tensor> gemm_p4_qkv3_kv_fused_t5_sd4(
    torch::Tensor xq_bf16, torch::Tensor xk_bf16, torch::Tensor xv_bf16,
    torch::Tensor qpq, torch::Tensor dfq,
    torch::Tensor qpk, torch::Tensor dfk,
    torch::Tensor qpv, torch::Tensor dfv
) {{
    auto xq_c = xq_bf16.contiguous();
    auto xk_c = xk_bf16.contiguous();
    auto xv_c = xv_bf16.contiguous();
    const int M = xq_c.size(0), cols = xq_c.size(1), rows_q = qpq.size(0), rows_kv = qpk.size(0), ng = dfq.size(1);
    TORCH_CHECK(M == 5, "gemm_p4_qkv3_kv_fused_t5_sd4 expects M=5");
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    auto xqq = torch::empty({{M, cols}}, xq_c.options().dtype(torch::kInt8));
    auto xqs = torch::empty({{M, ng}}, xq_c.options().dtype(torch::kFloat16));
    auto xkq = torch::empty({{M, cols}}, xk_c.options().dtype(torch::kInt8));
    auto xks = torch::empty({{M, ng}}, xk_c.options().dtype(torch::kFloat16));
    auto xvq = torch::empty({{M, cols}}, xv_c.options().dtype(torch::kInt8));
    auto xvs = torch::empty({{M, ng}}, xv_c.options().dtype(torch::kFloat16));
    quant_x_q8_triple_kernel<<<(3 * M * ng + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(xq_c.data_ptr()), xqq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xqs.data_ptr()),
        reinterpret_cast<const uint16_t*>(xk_c.data_ptr()), xkq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xks.data_ptr()),
        reinterpret_cast<const uint16_t*>(xv_c.data_ptr()), xvq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xvs.data_ptr()),
        M * ng);
    auto outq = torch::empty({{M, rows_q}}, xq_c.options());
    auto outk = torch::empty({{M, rows_kv}}, xk_c.options());
    auto outv = torch::empty({{M, rows_kv}}, xv_c.options());
    const int tot = rows_q + 2 * rows_kv;
    dim3 grid((tot + 15) / 16), block(128);
    gemm_p4_qkv3_kv_fused_t5_sd4_kernel<4, 5><<<grid, block, 0, st>>>(
        xqq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xqs.data_ptr()),
        xkq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xks.data_ptr()),
        xvq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xvs.data_ptr()),
        qpq.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfq.data_ptr()),
        qpk.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfk.data_ptr()),
        qpv.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(dfv.data_ptr()),
        reinterpret_cast<uint16_t*>(outq.data_ptr()), reinterpret_cast<uint16_t*>(outk.data_ptr()), reinterpret_cast<uint16_t*>(outv.data_ptr()),
        rows_q, rows_kv, cols, ng);
    return {{outq, outk, outv}};
}}

template <bool CONV_FP32>
static inline void launch_o_proj_conv_res_t5(
    hipStream_t st, const int8_t* xq, const __half* xs, const uint8_t* qp, const __half* df,
    const void* conv_st, uint16_t* conv_hist, const float* conv_w, const void* bptr, uint16_t* bs_ptr,
    float* out, int H, int cols, int ng, int s_max, int s_dst, float inv_s5,
    bool add_res, bool write_bs, bool bres_f32
) {{
    dim3 grid((H + 15) / 16), block(128);
    if (add_res && !bres_f32) {{
        o_proj_conv_res_t5_sd4_kernel<4, 5, true, false, false, CONV_FP32><<<grid, block, 0, st>>>(xq, xs, qp, df, conv_st, conv_hist, conv_w, bptr, bs_ptr, out, H, cols, ng, s_max, s_dst, inv_s5);
    }} else if (add_res && bres_f32) {{
        o_proj_conv_res_t5_sd4_kernel<4, 5, true, false, true, CONV_FP32><<<grid, block, 0, st>>>(xq, xs, qp, df, conv_st, conv_hist, conv_w, bptr, bs_ptr, out, H, cols, ng, s_max, s_dst, inv_s5);
    }} else if (write_bs && !bres_f32) {{
        o_proj_conv_res_t5_sd4_kernel<4, 5, false, true, false, CONV_FP32><<<grid, block, 0, st>>>(xq, xs, qp, df, conv_st, conv_hist, conv_w, bptr, bs_ptr, out, H, cols, ng, s_max, s_dst, inv_s5);
    }} else {{
        o_proj_conv_res_t5_sd4_kernel<4, 5, false, true, true, CONV_FP32><<<grid, block, 0, st>>>(xq, xs, qp, df, conv_st, conv_hist, conv_w, bptr, bs_ptr, out, H, cols, ng, s_max, s_dst, inv_s5);
    }}
}}

torch::Tensor o_proj_conv_res_t5_sd4(
    torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df,
    torch::Tensor conv_st, torch::Tensor conv_hist, torch::Tensor conv_w,
    torch::Tensor block_residual, c10::optional<torch::Tensor> bs_dst_buf, int s_dst
) {{
    auto x_c = x_bf16.contiguous();
    auto bres_c = block_residual.contiguous();
    const int M = x_c.size(0), cols = x_c.size(1), H = qp.size(0), ng = df.size(1);
    TORCH_CHECK(M == 5, "o_proj_conv_res_t5_sd4 expects M=5");
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();

    auto xq = torch::empty({{M, cols}}, x_c.options().dtype(torch::kInt8));
    auto xs = torch::empty({{M, ng}}, x_c.options().dtype(torch::kFloat16));
    quant_x_q8_g32_kernel<<<(M * ng + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), M * ng);

    auto out = torch::empty({{M, H}}, x_c.options().dtype(torch::kFloat32));
    const bool write_bs = bs_dst_buf.has_value();
    const bool add_res  = !write_bs;
    const bool bres_f32 = (bres_c.scalar_type() == torch::kFloat32);
    const bool conv_f32 = (conv_st.scalar_type() == torch::kFloat32);
    const int s_max     = write_bs ? (int)bs_dst_buf->size(1) : 1;
    uint16_t* bs_ptr    = write_bs ? reinterpret_cast<uint16_t*>(bs_dst_buf->data_ptr()) : nullptr;
    const float inv_s5  = 1.0f / sqrtf(5.0f);

    if (conv_f32) {{
        launch_o_proj_conv_res_t5<true>(st, xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), reinterpret_cast<uint16_t*>(conv_hist.data_ptr()), conv_w.data_ptr<float>(), bres_c.data_ptr(), bs_ptr, out.data_ptr<float>(), H, cols, ng, s_max, s_dst, inv_s5, add_res, write_bs, bres_f32);
    }} else {{
        launch_o_proj_conv_res_t5<false>(st, xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), conv_st.data_ptr(), reinterpret_cast<uint16_t*>(conv_hist.data_ptr()), conv_w.data_ptr<float>(), bres_c.data_ptr(), bs_ptr, out.data_ptr<float>(), H, cols, ng, s_max, s_dst, inv_s5, add_res, write_bs, bres_f32);
    }}
    return out;
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("gemv_t1_hip", &gemv_t1_hip,
          pybind11::arg("x_bf16"), pybind11::arg("qp"), pybind11::arg("df"),
          pybind11::arg("bias"), pybind11::arg("is_p4"), pybind11::arg("softcap"),
          pybind11::arg("out_fp32"), pybind11::arg("use_sd4_p2"), pybind11::arg("use_v4") = false);
    m.def("gemv_p4_kv_batched_t1_hip", &gemv_p4_kv_batched_t1_hip);
    m.def("gemv_p4_qkv3_kv_fused_t1_hip", &gemv_p4_qkv3_kv_fused_t1_hip);
    m.def("o_proj_conv_res_t1_hip", &o_proj_conv_res_t1_hip);
    m.def("o_proj_conv_res_t1_p2_hip", &o_proj_conv_res_t1_p2_hip);
    m.def("moe_gu_dn_fused_t1_sd4_hip", &moe_gu_dn_fused_t1_sd4_hip,
          pybind11::arg("x_bf16"), pybind11::arg("gu_q"), pybind11::arg("gu_d"),
          pybind11::arg("dn_q"), pybind11::arg("dn_d"), pybind11::arg("e_ids"),
          pybind11::arg("w_tok"), pybind11::arg("conv_st"), pybind11::arg("conv_w"),
          pybind11::arg("res_fp32"), pybind11::arg("I_dim"), pybind11::arg("g_cap"),
          pybind11::arg("u_cap"), pybind11::arg("gu_p4"), pybind11::arg("dn_p4"),
          pybind11::arg("gu_v4") = false, pybind11::arg("dn_v4") = false);
    m.def("moe_gu_dn_fused_t1_sd4_preq_hip", &moe_gu_dn_fused_t1_sd4_preq_hip,
          pybind11::arg("x_q8"), pybind11::arg("x_sc"), pybind11::arg("gu_q"),
          pybind11::arg("gu_d"), pybind11::arg("dn_q"), pybind11::arg("dn_d"),
          pybind11::arg("e_ids"), pybind11::arg("w_tok"), pybind11::arg("conv_st"),
          pybind11::arg("conv_w"), pybind11::arg("res_fp32"), pybind11::arg("I_dim"),
          pybind11::arg("g_cap"), pybind11::arg("u_cap"), pybind11::arg("gu_p4"),
          pybind11::arg("dn_p4"), pybind11::arg("gu_v4") = false, pybind11::arg("dn_v4") = false);
    m.def("moe_dn_fused_t1_hip", &moe_dn_fused_t1_hip);
    m.def("msg_gate_hip", &msg_gate_hip);
    m.def("quant_x_q8", &quant_x_q8);
    m.def("gemm_p4_t5_sd4", &gemm_p4_t5_sd4);
    m.def("gemm_p4_kv_batched_t5_sd4", &gemm_p4_kv_batched_t5_sd4);
    m.def("gemm_p4_qkv3_kv_fused_t5_sd4", &gemm_p4_qkv3_kv_fused_t5_sd4);
    m.def("o_proj_conv_res_t5_sd4", &o_proj_conv_res_t5_sd4);
    m.def("moe_t5_dedup_sd4", &moe_t5_dedup_sd4,
          pybind11::arg("x_bf16"), pybind11::arg("gu_q"), pybind11::arg("gu_d"),
          pybind11::arg("dn_q"), pybind11::arg("dn_d"), pybind11::arg("e_ids"),
          pybind11::arg("I_dim"), pybind11::arg("g_cap"), pybind11::arg("u_cap"),
          pybind11::arg("gu_p4"), pybind11::arg("dn_p4"),
          pybind11::arg("gu_v4") = false, pybind11::arg("dn_v4") = false);
}}
"""


_EXT = None
_EXT_TRIED = False


def get_hip_rdna4_ext():
    """Lazy-compiles (once into `~/.cache/prime_quant_hip`) and returns the native RDNA4 HIP C++ v8 extension."""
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

        cache_dir = os.path.expanduser("~/.cache/prime_quant_hip/rdna4")
        os.makedirs(cache_dir, exist_ok=True)
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "gfx1200").split(":")[0] or "gfx1200"
        _EXT = load_inline(
            name=f"prime_quant_hip_rdna4_{arch}_v8",
            cpp_sources="",
            cuda_sources=_build_hip_source(),
            extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
            build_directory=cache_dir,
            verbose=False,
        )
    except Exception as exc:
        print(f"[prime_quant.hip_rdna4] fallback to Triton ({exc})", flush=True)
        _EXT = None
    return _EXT


def has_hip_rdna4() -> bool:
    return get_hip_rdna4_ext() is not None
