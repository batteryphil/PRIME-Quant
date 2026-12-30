# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Specialized Fused RDNA4 (gfx1200) HIP C++ Kernels for Nanbeige4.3-3B-PRIME-VAULT.

Designed for 100% HIP-Graph (torch.cuda.CUDAGraph) safety & zero-allocation T=1 / T=M execution:
  1. `embed_p4_t1_hip`            : GPU-pointer P4_G32 embedding lookup (1 launch)
  2. `rmsnorm_bf16_hip`           : Single-block FP32-variance RMSNorm matching NanbeigeRMSNorm
  3. `add_rmsnorm_bf16_hip`       : Fused residual add + RMSNorm
  4. `gemv_p4_t1_out_hip`         : Zero-alloc P4_G32 fdot2 GEMV (with LDS-x option & shape tuning)
  5. `gemv_p4_add_t1_hip`         : Fused P4_G32 fdot2 GEMV + in-place BF16 residual add
  6. `gemv_p4_gate_up_silu_t1_hip`: Single-launch LDS-x fused gate + up + SiLU * up -> BF16
  7. `rope_kv_write_t1_hip`       : Fused Q/K RoPE + KV cache write (BF16 or INT8) + GPU VAULT salience
  8. `gqa_decode_splitkv_hip`     : Graph-safe Split-KV GQA decode reading GPU cur_len_ptr (BF16/INT8)
  9. `argmax_f32_bf16_hip`        : Graph-safe 1-launch argmax -> int64 scalar tensor
 10. `gemm_p4_tm_fdot2_hip`        : M-batched (M=2..8) register-hoisted P4_G32 fdot2 GEMM (T=5 & batch)
 11. `gemm_p4_tm_add_fdot2_hip`    : M-batched P4_G32 fdot2 GEMM + in-place residual add
 12. `gemm_p4_tm_gate_up_silu_hip` : M-batched fused gate + up + SiLU * up
 13. `rope_kv_write_tm_hip`        : M-batched Q/K RoPE + KV write (for T=5 speculative verify)
 14. `gqa_verify_tm_splitkv_hip`   : Graph-safe causal M-query Split-KV GQA attention (reads cur_len_ptr)

Compiles once via `hipcc` into `~/.cache/prime_quant_hip/nanbeige/`.
"""
from __future__ import annotations

import os
import shutil
from typing import Optional

import torch

_P4 = [-127, -101, -80, -62, -46, -33, -21, -10, 0, 10, 21, 33, 46, 62, 80, 101]


def _f16_bits(v: float) -> int:
    return int(torch.tensor(float(v), dtype=torch.float16).view(torch.uint16).item())


def _build_nanbeige_hip_source() -> str:
    p4_h2 = [(_f16_bits(_P4[b & 15]) | (_f16_bits(_P4[(b >> 4) & 15]) << 16)) for b in range(256)]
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

__device__ __constant__ uint32_t c_p4_h2[256] = {{ {fmt_u32(p4_h2)} }};
__device__ __constant__ uint16_t c_p4_i8x2[256] = {{ {fmt_u16(p4_i8x2)} }};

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

__device__ __forceinline__ void load_x_lds_f16x2(const uint32_t* __restrict__ s_x, int g, _Float16_2 xh[16]) {{
    const uint4* xp = reinterpret_cast<const uint4*>(s_x + (g << 4));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
        uint4 v = xp[i];
        xh[i * 4 + 0] = u32_to_f16x2(v.x);
        xh[i * 4 + 1] = u32_to_f16x2(v.y);
        xh[i * 4 + 2] = u32_to_f16x2(v.z);
        xh[i * 4 + 3] = u32_to_f16x2(v.w);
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

__device__ __forceinline__ float warp_xor_sum(float v) {{
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}}

__device__ __forceinline__ float warp_xor_max(float v) {{
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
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

__global__ __launch_bounds__(256)
void quant_x_q8_g32_nb_kernel(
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
    float amax = warp_xor_max(fabsf(v));
    float sc = fmaxf(amax / 127.0f, 1.0e-8f);
    int q = __float2int_rn(v / sc);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    x_q8[idx] = (int8_t)q;
    if (lane == 0) x_sc[g] = __float2half(sc);
}}

// ============================================================================
// 1. P4_G32 Embedding Lookup (T=1 GPU scalar or T=M GPU vector)
// ============================================================================
__global__ __launch_bounds__(256)
void embed_p4_tm_kernel(
    const int64_t*  __restrict__ tok_ids,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    uint16_t*       __restrict__ out_bf16,
    int pack_cols, int n_groups, int cols
) {{
    const int m = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pack_cols) return;
    const int64_t row = tok_ids[m];
    const int g = tid >> 4;
    const uint8_t byte_val = qp[row * (int64_t)pack_cols + tid];
    const float sc = __half2float(df[row * (int64_t)n_groups + g]);
    const uint32_t h2u = c_p4_h2[byte_val];
    const _Float16_2 h2 = u32_to_f16x2(h2u);
    const __half2* hh = reinterpret_cast<const __half2*>(&h2);
    float2 f2 = __half22float2(*hh);
    const int c0 = tid * 2;
    uint16_t* out_m = out_bf16 + (int64_t)m * cols;
    if (c0 < cols)     out_m[c0]     = f32_to_bf16(f2.x * sc);
    if (c0 + 1 < cols) out_m[c0 + 1] = f32_to_bf16(f2.y * sc);
}}

// ============================================================================
// 2. RMSNorm & Fused Add+RMSNorm (matches NanbeigeRMSNorm bf16 cast before weight)
// ============================================================================
template <bool DO_ADD>
__global__ __launch_bounds__(256)
void rmsnorm_bf16_kernel(
    uint16_t*       __restrict__ h_inout,
    const uint16_t* __restrict__ delta_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int H, float eps
) {{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t off = (int64_t)m * H;

    float rv[16];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = tid; i < H; i += 256) {{
        float v = bf16_to_f32(h_inout[off + i]);
        if constexpr (DO_ADD) {{
            v = bf16_to_f32(f32_to_bf16(v + bf16_to_f32(delta_bf16[off + i])));
            h_inout[off + i] = f32_to_bf16(v);
        }}
        rv[k++] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }}
    sum_sq = subwave_sum<32>(sum_sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wave] = sum_sq;
    __syncthreads();
    if (tid == 0) {{
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / (float)H + eps);
    }}
    __syncthreads();
    const float inv_rms = s_w[0];
    k = 0;
    for (int i = tid; i < H; i += 256) {{
        float normed = bf16_to_f32(f32_to_bf16(rv[k++] * inv_rms));
        float res = normed * bf16_to_f32(w_bf16[i]);
        out_bf16[off + i] = f32_to_bf16(res);
    }}
}}

// ============================================================================
// 3. T=1 P4_G32 fdot2 GEMV (Direct + LDS-X + In-place Residual Add)
// ============================================================================
template <int WAVES, int W_G, int R_SW, bool LDS_X, bool ADD_RES, bool OUT_FP32>
__global__ __launch_bounds__(WAVES * 32)
void gemv_p4_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    void*           __restrict__ out_ptr,
    int rows, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    // For LDS_X: max K=10752 -> 336*16 = 5376 uint32_t (~21.5 KB)
    __shared__ uint32_t s_x[LDS_X ? 5376 : 1];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_h2[i];
    if constexpr (LDS_X) {{
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_bf16);
        const int n_pairs = n_groups << 4;
        for (int i = tid; i < n_pairs; i += WAVES * 32) {{
            _Float16_2 h2 = bf16pair_to_f16x2(x32[i]);
            s_x[i] = *reinterpret_cast<const uint32_t*>(&h2);
        }}
    }}
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r0 = (blockIdx.x * SWPB + (tid / W_G)) * R_SW;
    const int gl = tid & (W_G - 1);
    if (r0 >= rows) return;

    float acc[R_SW];
    #pragma unroll
    for (int i = 0; i < R_SW; ++i) acc[i] = 0.0f;

    const int64_t pack_cols = (int64_t)n_groups * 16;
    for (int g = gl; g < n_groups; g += W_G) {{
        _Float16_2 xh[16];
        if constexpr (LDS_X) {{
            load_x_lds_f16x2(s_x, g, xh);
        }} else {{
            load_x_f16x2(x_bf16, g, xh);
        }}
        #pragma unroll
        for (int i = 0; i < R_SW; ++i) {{
            int ri = (r0 + i < rows) ? (r0 + i) : (rows - 1);
            uint4 pk = reinterpret_cast<const uint4*>(qp + (int64_t)ri * pack_cols)[g];
            acc[i] = fmaf(dot_p4_fdot2_lds(pk, xh, l_p4), __half2float(df[(int64_t)ri * n_groups + g]), acc[i]);
        }}
    }}

    #pragma unroll
    for (int i = 0; i < R_SW; ++i) {{
        float v = subwave_sum<W_G>(acc[i]);
        int ri = r0 + i;
        if (gl == 0 && ri < rows) {{
            if constexpr (ADD_RES) {{
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr);
                dst[ri] = f32_to_bf16(bf16_to_f32(dst[ri]) + bf16_to_f32(f32_to_bf16(v)));
            }} else if constexpr (OUT_FP32) {{
                reinterpret_cast<float*>(out_ptr)[ri] = v;
            }} else {{
                reinterpret_cast<uint16_t*>(out_ptr)[ri] = f32_to_bf16(v);
            }}
        }}
    }}
}}

// ============================================================================
// 4. T=1 Fused Gate + Up + SiLU * Up (LDS-cached X loaded ONCE for both!)
// ============================================================================
template <int WAVES, int W_G, int R_SW, bool LDS_X>
__global__ __launch_bounds__(WAVES * 32)
void gemv_p4_gate_up_silu_t1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ g_qp,
    const __half*   __restrict__ g_df,
    const uint8_t*  __restrict__ u_qp,
    const __half*   __restrict__ u_df,
    uint16_t*       __restrict__ out_bf16,
    int rows, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    __shared__ uint32_t s_x[LDS_X ? 1536 : 1]; // K=3072 -> 96*16 = 1536 uint32_t (6 KB)
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_h2[i];
    if constexpr (LDS_X) {{
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_bf16);
        const int n_pairs = n_groups << 4;
        for (int i = tid; i < n_pairs; i += WAVES * 32) {{
            _Float16_2 h2 = bf16pair_to_f16x2(x32[i]);
            s_x[i] = *reinterpret_cast<const uint32_t*>(&h2);
        }}
    }}
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r0 = (blockIdx.x * SWPB + (tid / W_G)) * R_SW;
    const int gl = tid & (W_G - 1);
    if (r0 >= rows) return;

    float g_acc[R_SW], u_acc[R_SW];
    #pragma unroll
    for (int i = 0; i < R_SW; ++i) {{ g_acc[i] = 0.0f; u_acc[i] = 0.0f; }}

    const int64_t pack_cols = (int64_t)n_groups * 16;
    for (int g = gl; g < n_groups; g += W_G) {{
        _Float16_2 xh[16];
        if constexpr (LDS_X) {{
            load_x_lds_f16x2(s_x, g, xh);
        }} else {{
            load_x_f16x2(x_bf16, g, xh);
        }}
        #pragma unroll
        for (int i = 0; i < R_SW; ++i) {{
            int ri = (r0 + i < rows) ? (r0 + i) : (rows - 1);
            uint4 pk_g = reinterpret_cast<const uint4*>(g_qp + (int64_t)ri * pack_cols)[g];
            uint4 pk_u = reinterpret_cast<const uint4*>(u_qp + (int64_t)ri * pack_cols)[g];
            g_acc[i] = fmaf(dot_p4_fdot2_lds(pk_g, xh, l_p4), __half2float(g_df[(int64_t)ri * n_groups + g]), g_acc[i]);
            u_acc[i] = fmaf(dot_p4_fdot2_lds(pk_u, xh, l_p4), __half2float(u_df[(int64_t)ri * n_groups + g]), u_acc[i]);
        }}
    }}

    #pragma unroll
    for (int i = 0; i < R_SW; ++i) {{
        float gv = subwave_sum<W_G>(g_acc[i]);
        float uv = subwave_sum<W_G>(u_acc[i]);
        int ri = r0 + i;
        if (gl == 0 && ri < rows) {{
            // Match PyTorch: gate_bf -> silu(gate_bf) -> bf16 * up_bf
            float gb = bf16_to_f32(f32_to_bf16(gv));
            float ub = bf16_to_f32(f32_to_bf16(uv));
            float sg = bf16_to_f32(f32_to_bf16(gb / (1.0f + expf(-gb))));
            out_bf16[ri] = f32_to_bf16(sg * ub);
        }}
    }}
}}

// ============================================================================
// 5. Fused Q/K RoPE + KV Write (BF16 or INT8) + GPU Salience (T=1 or T=M)
//    Grid: x = H_q + H_kv + H_kv (for T=1) or x = H_q + H_kv + H_kv, y = M
//    Actually: blockIdx.x in [0, H_q): Q RoPE (64 threads)
//              blockIdx.x == H_q: ALL H_kv K heads RoPE + KV write + salience (512 threads, 64/head)
//              blockIdx.x in [H_q+1, H_q+1+H_kv): V heads write (64 threads)
// ============================================================================
template <bool KV_INT8, bool RECORD_SAL>
__global__ __launch_bounds__(512)
void rope_kv_write_tm_kernel(
    const uint16_t* __restrict__ qkv_bf16,   // [M, (H_q + 2*H_kv)*D]
    const uint16_t* __restrict__ cos_table,  // [max_rope, D]
    const uint16_t* __restrict__ sin_table,  // [max_rope, D]
    const int64_t*  __restrict__ pos_ptr,    // [M]
    const int64_t*  __restrict__ slot_ptr,   // [M]
    uint16_t*       __restrict__ q_out_bf16, // [M, H_q, D]
    void*           __restrict__ k_buf,      // [H_kv, cap, D]
    void*           __restrict__ v_buf,      // [H_kv, cap, D]
    __half*         __restrict__ k_scale,    // [H_kv, cap, 1]
    __half*         __restrict__ v_scale,    // [H_kv, cap, 1]
    float*          __restrict__ sal_gpu,    // [cap]
    int H_q, int H_kv, int D, int cap
) {{
    const int m = blockIdx.y;
    const int bx = blockIdx.x;
    const int tid = threadIdx.x;
    const int half_d = D >> 1; // 64
    const int q_dim = H_q * D;
    const int kv_dim = H_kv * D;
    const int tot_dim = q_dim + 2 * kv_dim;
    const uint16_t* qkv_m = qkv_bf16 + (int64_t)m * tot_dim;
    const int64_t pos = pos_ptr[m];
    const int64_t slot = slot_ptr[m];
    const uint16_t* cos_p = cos_table + pos * D;
    const uint16_t* sin_p = sin_table + pos * D;

    if (bx < H_q) {{
        // Q head bx
        if (tid >= half_d) return;
        const int64_t off = (int64_t)bx * D;
        const int d0 = tid, d1 = tid + half_d;
        float x0 = bf16_to_f32(qkv_m[off + d0]);
        float x1 = bf16_to_f32(qkv_m[off + d1]);
        float c0 = bf16_to_f32(cos_p[d0]), c1 = bf16_to_f32(cos_p[d1]);
        float s0 = bf16_to_f32(sin_p[d0]), s1 = bf16_to_f32(sin_p[d1]);
        uint16_t* qo = q_out_bf16 + (int64_t)m * q_dim + off;
        qo[d0] = f32_to_bf16(x0 * c0 - x1 * s0);
        qo[d1] = f32_to_bf16(x1 * c1 + x0 * s1);
    }} else if (bx == H_q) {{
        // All H_kv K heads: 64 threads per head (8 * 64 = 512)
        const int h = tid / half_d;
        const int d = tid & (half_d - 1);
        if (h >= H_kv) return;
        const int d0 = d, d1 = d + half_d;
        const int64_t src_off = (int64_t)q_dim + (int64_t)h * D;
        float x0 = bf16_to_f32(qkv_m[src_off + d0]);
        float x1 = bf16_to_f32(qkv_m[src_off + d1]);
        float c0 = bf16_to_f32(cos_p[d0]), c1 = bf16_to_f32(cos_p[d1]);
        float s0 = bf16_to_f32(sin_p[d0]), s1 = bf16_to_f32(sin_p[d1]);
        float k0 = bf16_to_f32(f32_to_bf16(x0 * c0 - x1 * s0));
        float k1 = bf16_to_f32(f32_to_bf16(x1 * c1 + x0 * s1));

        const int64_t dst_base = ((int64_t)h * cap + slot) * D;
        if constexpr (KV_INT8) {{
            // Reduce amax across 64 threads (2 waves of 32)
            float local_max = fmaxf(fabsf(k0), fabsf(k1));
            local_max = warp_xor_max(local_max);
            __shared__ float s_amax[16];
            const int w = tid >> 5;
            if ((tid & 31) == 0) s_amax[w] = local_max;
            __syncthreads();
            float amax = fmaxf(s_amax[h * 2], s_amax[h * 2 + 1]);
            float sc = __half2float(__float2half(fmaxf(amax, 1.0e-6f) / 127.0f));
            int q0 = __float2int_rn(k0 / sc); if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            int q1 = __float2int_rn(k1 / sc); if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            int8_t* kd = reinterpret_cast<int8_t*>(k_buf) + dst_base;
            kd[d0] = (int8_t)q0;
            kd[d1] = (int8_t)q1;
            if (d == 0) k_scale[(int64_t)h * cap + slot] = __float2half(sc);
        }} else {{
            uint16_t* kd = reinterpret_cast<uint16_t*>(k_buf) + dst_base;
            kd[d0] = f32_to_bf16(k0);
            kd[d1] = f32_to_bf16(k1);
        }}

        if constexpr (RECORD_SAL) {{
            float sq = k0 * k0 + k1 * k1;
            sq = warp_xor_sum(sq);
            __shared__ float s_nrm[16];
            const int w = tid >> 5;
            if ((tid & 31) == 0) s_nrm[w] = sq;
            __syncthreads();
            if (tid == 0) {{
                float sum_h = 0.0f;
                for (int hi = 0; hi < H_kv; ++hi) {{
                    sum_h += sqrtf(s_nrm[hi * 2] + s_nrm[hi * 2 + 1]);
                }}
                sal_gpu[slot] = sum_h / (float)H_kv;
            }}
        }}
    }} else {{
        // V head: h = bx - (H_q + 1)
        const int h = bx - (H_q + 1);
        if (h >= H_kv || tid >= half_d) return;
        const int d0 = tid, d1 = tid + half_d;
        const int64_t src_off = (int64_t)(q_dim + kv_dim) + (int64_t)h * D;
        float v0 = bf16_to_f32(qkv_m[src_off + d0]);
        float v1 = bf16_to_f32(qkv_m[src_off + d1]);
        const int64_t dst_base = ((int64_t)h * cap + slot) * D;
        if constexpr (KV_INT8) {{
            float local_max = fmaxf(fabsf(v0), fabsf(v1));
            local_max = warp_xor_max(local_max);
            __shared__ float s_vmax[2];
            const int w = tid >> 5;
            if ((tid & 31) == 0) s_vmax[w] = local_max;
            __syncthreads();
            float amax = fmaxf(s_vmax[0], s_vmax[1]);
            float sc = __half2float(__float2half(fmaxf(amax, 1.0e-6f) / 127.0f));
            int q0 = __float2int_rn(v0 / sc); if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            int q1 = __float2int_rn(v1 / sc); if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            int8_t* vd = reinterpret_cast<int8_t*>(v_buf) + dst_base;
            vd[d0] = (int8_t)q0;
            vd[d1] = (int8_t)q1;
            if (tid == 0) v_scale[(int64_t)h * cap + slot] = __float2half(sc);
        }} else {{
            uint16_t* vd = reinterpret_cast<uint16_t*>(v_buf) + dst_base;
            vd[d0] = qkv_m[src_off + d0];
            vd[d1] = qkv_m[src_off + d1];
        }}
    }}
}}

// ============================================================================
// 6. HIP-Graph-Safe Split-KV GQA Decode Attention (D=128, n_rep=6)
//    Reads cur_len = cur_len_ptr[0] directly on GPU!
//    Supports both BF16 KV and on-the-fly INT8 KV dequant.
//    Stage 1 grid: (H_kv=8, num_splits), block: 128 threads (4 waves of 32)
// ============================================================================
template <bool KV_INT8, int N_REP>
__global__ __launch_bounds__(128)
void gqa_decode_splitkv_s1_kernel(
    const uint16_t* __restrict__ q_bf16,      // [H_q, 128]
    const void*     __restrict__ k_buf,       // [H_kv, cap, 128]
    const void*     __restrict__ v_buf,       // [H_kv, cap, 128]
    const __half*   __restrict__ k_scale,     // [H_kv, cap, 1]
    const __half*   __restrict__ v_scale,     // [H_kv, cap, 1]
    const int64_t*  __restrict__ cur_len_ptr, // [1]
    float*          __restrict__ p_out,       // [num_splits, H_q, 128]
    float*          __restrict__ p_m,         // [num_splits, H_q]
    float*          __restrict__ p_l,         // [num_splits, H_q]
    int H_q, int H_kv, int cap, int num_splits, float attn_scale
) {{
    const int kv_h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 -> 4 dims: lane*4 .. lane*4+3
    const int cur_len = (int)cur_len_ptr[0];

    const int chunk = (cur_len + num_splits - 1) / num_splits;
    const int t0 = split_id * chunk;
    const int t1 = min(cur_len, t0 + chunk);

    const int q_base = kv_h * N_REP;
    if (t0 >= t1) {{
        if (tid < N_REP) {{
            const int qh = q_base + tid;
            p_m[(int64_t)split_id * H_q + qh] = -INFINITY;
            p_l[(int64_t)split_id * H_q + qh] = 0.0f;
        }}
        return;
    }}

    // Load N_REP Q vectors into registers (each lane holds 4 dims)
    float q_reg[N_REP][4];
    #pragma unroll
    for (int h = 0; h < N_REP; ++h) {{
        const uint16_t* qp = q_bf16 + (int64_t)(q_base + h) * 128 + lane * 4;
        q_reg[h][0] = bf16_to_f32(qp[0]);
        q_reg[h][1] = bf16_to_f32(qp[1]);
        q_reg[h][2] = bf16_to_f32(qp[2]);
        q_reg[h][3] = bf16_to_f32(qp[3]);
    }}

    float m_w[N_REP], l_w[N_REP], acc[N_REP][4];
    #pragma unroll
    for (int h = 0; h < N_REP; ++h) {{
        m_w[h] = -INFINITY;
        l_w[h] = 0.0f;
        acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f;
    }}

    const int64_t kv_head_off = (int64_t)kv_h * cap * 128;
    const int64_t sc_head_off = (int64_t)kv_h * cap;

    for (int t = t0 + wave; t < t1; t += 4) {{
        const int64_t tok_off = kv_head_off + (int64_t)t * 128 + lane * 4;
        float k_v[4];
        if constexpr (KV_INT8) {{
            const float ks = __half2float(k_scale[sc_head_off + t]);
            const int8_t* kp = reinterpret_cast<const int8_t*>(k_buf) + tok_off;
            k_v[0] = (float)kp[0] * ks;
            k_v[1] = (float)kp[1] * ks;
            k_v[2] = (float)kp[2] * ks;
            k_v[3] = (float)kp[3] * ks;
        }} else {{
            const uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(k_buf) + tok_off);
            k_v[0] = bf16_to_f32((uint16_t)(ku.x & 0xFFFFu));
            k_v[1] = bf16_to_f32((uint16_t)(ku.x >> 16));
            k_v[2] = bf16_to_f32((uint16_t)(ku.y & 0xFFFFu));
            k_v[3] = bf16_to_f32((uint16_t)(ku.y >> 16));
        }}

        float v_v[4];
        if constexpr (KV_INT8) {{
            const float vs = __half2float(v_scale[sc_head_off + t]);
            const int8_t* vp = reinterpret_cast<const int8_t*>(v_buf) + tok_off;
            v_v[0] = (float)vp[0] * vs;
            v_v[1] = (float)vp[1] * vs;
            v_v[2] = (float)vp[2] * vs;
            v_v[3] = (float)vp[3] * vs;
        }} else {{
            const uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(v_buf) + tok_off);
            v_v[0] = bf16_to_f32((uint16_t)(vu.x & 0xFFFFu));
            v_v[1] = bf16_to_f32((uint16_t)(vu.x >> 16));
            v_v[2] = bf16_to_f32((uint16_t)(vu.y & 0xFFFFu));
            v_v[3] = bf16_to_f32((uint16_t)(vu.y >> 16));
        }}

        #pragma unroll
        for (int h = 0; h < N_REP; ++h) {{
            float qk = q_reg[h][0] * k_v[0] + q_reg[h][1] * k_v[1]
                     + q_reg[h][2] * k_v[2] + q_reg[h][3] * k_v[3];
            qk = warp_xor_sum(qk) * attn_scale;
            float m_new = fmaxf(m_w[h], qk);
            float alpha = (l_w[h] > 0.0f) ? expf(m_w[h] - m_new) : 0.0f;
            float p = expf(qk - m_new);
            l_w[h] = l_w[h] * alpha + p;
            m_w[h] = m_new;
            acc[h][0] = acc[h][0] * alpha + p * v_v[0];
            acc[h][1] = acc[h][1] * alpha + p * v_v[1];
            acc[h][2] = acc[h][2] * alpha + p * v_v[2];
            acc[h][3] = acc[h][3] * alpha + p * v_v[3];
        }}
    }}

    // Merge 4 waves in shared memory
    __shared__ float s_m[4][N_REP];
    __shared__ float s_l[4][N_REP];
    __shared__ float s_acc[4][N_REP][128];
    #pragma unroll
    for (int h = 0; h < N_REP; ++h) {{
        if (lane == 0) {{
            s_m[wave][h] = m_w[h];
            s_l[wave][h] = l_w[h];
        }}
        s_acc[wave][h][lane * 4 + 0] = acc[h][0];
        s_acc[wave][h][lane * 4 + 1] = acc[h][1];
        s_acc[wave][h][lane * 4 + 2] = acc[h][2];
        s_acc[wave][h][lane * 4 + 3] = acc[h][3];
    }}
    __syncthreads();

    // Wave 0 reduces across the 4 waves for each h
    if (wave == 0) {{
        #pragma unroll
        for (int h = 0; h < N_REP; ++h) {{
            float mg = -INFINITY;
            #pragma unroll
            for (int w = 0; w < 4; ++w) mg = fmaxf(mg, s_m[w][h]);
            float lg = 0.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (mg > -INFINITY) {{
                #pragma unroll
                for (int w = 0; w < 4; ++w) {{
                    float lw = s_l[w][h];
                    if (lw > 0.0f) {{
                        float sc = expf(s_m[w][h] - mg);
                        lg += lw * sc;
                        a0 += s_acc[w][h][lane * 4 + 0] * sc;
                        a1 += s_acc[w][h][lane * 4 + 1] * sc;
                        a2 += s_acc[w][h][lane * 4 + 2] * sc;
                        a3 += s_acc[w][h][lane * 4 + 3] * sc;
                    }}
                }}
            }}
            const int qh = q_base + h;
            if (lane == 0) {{
                p_m[(int64_t)split_id * H_q + qh] = mg;
                p_l[(int64_t)split_id * H_q + qh] = lg;
            }}
            float* dst = p_out + ((int64_t)split_id * H_q + qh) * 128 + lane * 4;
            dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
        }}
    }}
}}

__global__ __launch_bounds__(32)
void gqa_decode_splitkv_s2_kernel(
    const float* __restrict__ p_out, // [num_splits, H_q, 128]
    const float* __restrict__ p_m,   // [num_splits, H_q]
    const float* __restrict__ p_l,   // [num_splits, H_q]
    uint16_t*    __restrict__ out,   // [H_q, 128]
    int H_q, int num_splits
) {{
    const int qh = blockIdx.x;
    const int lane = threadIdx.x;
    float mg = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {{
        float ms = p_m[(int64_t)s * H_q + qh];
        if (ms > mg) mg = ms;
    }}
    float lg = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {{
        float ls = p_l[(int64_t)s * H_q + qh];
        if (ls > 0.0f) {{
            float sc = expf(p_m[(int64_t)s * H_q + qh] - mg);
            lg += ls * sc;
            const float* src = p_out + ((int64_t)s * H_q + qh) * 128 + lane * 4;
            a0 += src[0] * sc;
            a1 += src[1] * sc;
            a2 += src[2] * sc;
            a3 += src[3] * sc;
        }}
    }}
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    uint16_t* dst = out + (int64_t)qh * 128 + lane * 4;
    dst[0] = f32_to_bf16(a0 * inv_l);
    dst[1] = f32_to_bf16(a1 * inv_l);
    dst[2] = f32_to_bf16(a2 * inv_l);
    dst[3] = f32_to_bf16(a3 * inv_l);
}}

// ============================================================================
// 7. Graph-Safe Argmax (FP32 logits -> int64 scalar tensor)
// ============================================================================
__global__ __launch_bounds__(256)
void argmax_f32_s1_kernel(
    const float* __restrict__ logits,
    float*       __restrict__ blk_val,
    int64_t*     __restrict__ blk_idx,
    int V
) {{
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * 256;
    float best_v = -INFINITY;
    int64_t best_i = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += stride) {{
        float v = logits[i];
        if (v > best_v) {{ best_v = v; best_i = i; }}
    }}
    for (int off = 16; off > 0; off >>= 1) {{
        float ov = __shfl_down(best_v, off, 32);
        int64_t oi = __shfl_down(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {{ best_v = ov; best_i = oi; }}
    }}
    __shared__ float sv[8];
    __shared__ int64_t si[8];
    if (lane == 0) {{ sv[wave] = best_v; si[wave] = best_i; }}
    __syncthreads();
    if (tid == 0) {{
        float bv = sv[0];
        int64_t bi = si[0];
        for (int w = 1; w < 8; ++w) {{
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {{ bv = sv[w]; bi = si[w]; }}
        }}
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }}
}}

__global__ __launch_bounds__(128)
void argmax_f32_s2_kernel(
    const float*   __restrict__ blk_val,
    const int64_t* __restrict__ blk_idx,
    int64_t*       __restrict__ out_tok,
    int n_blk
) {{
    const int tid = threadIdx.x;
    float bv = (tid < n_blk) ? blk_val[tid] : -INFINITY;
    int64_t bi = (tid < n_blk) ? blk_idx[tid] : 0;
    for (int off = 16; off > 0; off >>= 1) {{
        float ov = __shfl_down(bv, off, 32);
        int64_t oi = __shfl_down(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
    }}
    __shared__ float sv[4];
    __shared__ int64_t si[4];
    if ((tid & 31) == 0) {{ sv[tid >> 5] = bv; si[tid >> 5] = bi; }}
    __syncthreads();
    if (tid == 0) {{
        float fbv = sv[0];
        int64_t fbi = si[0];
        for (int w = 1; w < 4; ++w) {{
            if (sv[w] > fbv || (sv[w] == fbv && si[w] < fbi)) {{ fbv = sv[w]; fbi = si[w]; }}
        }}
        out_tok[0] = fbi;
    }}
}}

// ============================================================================
// 8. M-Batched (M=2..8) P4_G32 Register-Hoisted fdot2 GEMM
//    Reads packed P4 weights ONCE across all M tokens!
// ============================================================================
template <int M_TOK, int WAVES, int W_G, bool ADD_RES, bool OUT_FP32>
__global__ __launch_bounds__(WAVES * 32)
void gemm_p4_tm_fdot2_kernel(
    const uint16_t* __restrict__ x_bf16, // [M_TOK, K]
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    void*           __restrict__ out_ptr, // [M_TOK, rows]
    int rows, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    const int64_t cols = (int64_t)n_groups * 32;
    const int64_t pack_cols = (int64_t)n_groups * 16;
    const uint4* qr = reinterpret_cast<const uint4*>(qp + (int64_t)r * pack_cols);
    const __half* dr = df + (int64_t)r * n_groups;

    for (int g = gl; g < n_groups; g += W_G) {{
        uint4 pk = qr[g];
        float sc = __half2float(dr[g]);
        _Float16_2 wh[16];
        const uint32_t wv[4] = {{pk.x, pk.y, pk.z, pk.w}};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {{
            uint32_t u = wv[w];
            wh[w * 4 + 0] = u32_to_f16x2(l_p4[u & 0xFFu]);
            wh[w * 4 + 1] = u32_to_f16x2(l_p4[(u >> 8) & 0xFFu]);
            wh[w * 4 + 2] = u32_to_f16x2(l_p4[(u >> 16) & 0xFFu]);
            wh[w * 4 + 3] = u32_to_f16x2(l_p4[(u >> 24) & 0xFFu]);
        }}
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            _Float16_2 xh[16];
            load_x_f16x2(x_bf16 + (int64_t)m * cols, g, xh);
            float d = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) d = __builtin_amdgcn_fdot2(wh[k], xh[k], d, false);
            acc[m] = fmaf(d, sc, acc[m]);
        }}
    }}

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float v = subwave_sum<W_G>(acc[m]);
        if (gl == 0) {{
            int64_t idx = (int64_t)m * rows + r;
            if constexpr (ADD_RES) {{
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr);
                dst[idx] = f32_to_bf16(bf16_to_f32(dst[idx]) + bf16_to_f32(f32_to_bf16(v)));
            }} else if constexpr (OUT_FP32) {{
                reinterpret_cast<float*>(out_ptr)[idx] = v;
            }} else {{
                reinterpret_cast<uint16_t*>(out_ptr)[idx] = f32_to_bf16(v);
            }}
        }}
    }}
}}

// ============================================================================
// 9. M-Batched (M=2..8) Fused Gate + Up + SiLU * Up
// ============================================================================
template <int M_TOK, int WAVES, int W_G>
__global__ __launch_bounds__(WAVES * 32)
void gemm_p4_tm_gate_up_silu_kernel(
    const uint16_t* __restrict__ x_bf16, // [M_TOK, K]
    const uint8_t*  __restrict__ g_qp,
    const __half*   __restrict__ g_df,
    const uint8_t*  __restrict__ u_qp,
    const __half*   __restrict__ u_df,
    uint16_t*       __restrict__ out_bf16, // [M_TOK, rows]
    int rows, int n_groups
) {{
    __shared__ uint32_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_h2[i];
    __syncthreads();

    constexpr int SWPB = (WAVES * 32) / W_G;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    float ga[M_TOK], ua[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{ ga[m] = 0.0f; ua[m] = 0.0f; }}

    const int64_t cols = (int64_t)n_groups * 32;
    const int64_t pack_cols = (int64_t)n_groups * 16;
    const uint4* gqr = reinterpret_cast<const uint4*>(g_qp + (int64_t)r * pack_cols);
    const __half* gdr = g_df + (int64_t)r * n_groups;
    const uint4* uqr = reinterpret_cast<const uint4*>(u_qp + (int64_t)r * pack_cols);
    const __half* udr = u_df + (int64_t)r * n_groups;

    for (int g = gl; g < n_groups; g += W_G) {{
        uint4 gpk = gqr[g];
        uint4 upk = uqr[g];
        float gsc = __half2float(gdr[g]);
        float usc = __half2float(udr[g]);
        _Float16_2 gw[16], uw[16];
        const uint32_t gwv[4] = {{gpk.x, gpk.y, gpk.z, gpk.w}};
        const uint32_t uwv[4] = {{upk.x, upk.y, upk.z, upk.w}};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {{
            uint32_t ug = gwv[w], uu = uwv[w];
            gw[w * 4 + 0] = u32_to_f16x2(l_p4[ug & 0xFFu]);
            gw[w * 4 + 1] = u32_to_f16x2(l_p4[(ug >> 8) & 0xFFu]);
            gw[w * 4 + 2] = u32_to_f16x2(l_p4[(ug >> 16) & 0xFFu]);
            gw[w * 4 + 3] = u32_to_f16x2(l_p4[(ug >> 24) & 0xFFu]);
            uw[w * 4 + 0] = u32_to_f16x2(l_p4[uu & 0xFFu]);
            uw[w * 4 + 1] = u32_to_f16x2(l_p4[(uu >> 8) & 0xFFu]);
            uw[w * 4 + 2] = u32_to_f16x2(l_p4[(uu >> 16) & 0xFFu]);
            uw[w * 4 + 3] = u32_to_f16x2(l_p4[(uu >> 24) & 0xFFu]);
        }}
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            _Float16_2 xh[16];
            load_x_f16x2(x_bf16 + (int64_t)m * cols, g, xh);
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {{
                dg = __builtin_amdgcn_fdot2(gw[k], xh[k], dg, false);
                du = __builtin_amdgcn_fdot2(uw[k], xh[k], du, false);
            }}
            ga[m] = fmaf(dg, gsc, ga[m]);
            ua[m] = fmaf(du, usc, ua[m]);
        }}
    }}

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float gv = subwave_sum<W_G>(ga[m]);
        float uv = subwave_sum<W_G>(ua[m]);
        if (gl == 0) {{
            float gb = bf16_to_f32(f32_to_bf16(gv));
            float ub = bf16_to_f32(f32_to_bf16(uv));
            float sg = bf16_to_f32(f32_to_bf16(gb / (1.0f + expf(-gb))));
            out_bf16[(int64_t)m * rows + r] = f32_to_bf16(sg * ub);
        }}
    }}
}}

// ============================================================================
// 10. Graph-Safe M-Query Causal Split-KV GQA Verify Attention (D=128, n_rep=6)
//     Queries q_bf16[m, H_q, 128] attend causally to KV[0 .. base_len + m]
//     where base_len = base_len_ptr[0].
//     Stage 1 grid: (H_kv=8, num_splits, M_TOK), block: 128 threads
// ============================================================================
template <bool KV_INT8, int N_REP>
__global__ __launch_bounds__(128)
void gqa_verify_tm_splitkv_s1_kernel(
    const uint16_t* __restrict__ q_bf16,       // [M, H_q, 128]
    const void*     __restrict__ k_buf,        // [H_kv, cap, 128]
    const void*     __restrict__ v_buf,        // [H_kv, cap, 128]
    const __half*   __restrict__ k_scale,
    const __half*   __restrict__ v_scale,
    const int64_t*  __restrict__ base_len_ptr, // [1] (cur_len BEFORE appending M tokens)
    float*          __restrict__ p_out,        // [M, num_splits, H_q, 128]
    float*          __restrict__ p_m,          // [M, num_splits, H_q]
    float*          __restrict__ p_l,          // [M, num_splits, H_q]
    int H_q, int H_kv, int cap, int num_splits, float attn_scale
) {{
    const int kv_h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int m = blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int valid_len = (int)base_len_ptr[0] + m + 1;

    const int chunk = (valid_len + num_splits - 1) / num_splits;
    const int t0 = split_id * chunk;
    const int t1 = min(valid_len, t0 + chunk);

    const int q_base = kv_h * N_REP;
    const int64_t ms_off = ((int64_t)m * num_splits + split_id) * H_q;
    if (t0 >= t1) {{
        if (tid < N_REP) {{
            const int qh = q_base + tid;
            p_m[ms_off + qh] = -INFINITY;
            p_l[ms_off + qh] = 0.0f;
        }}
        return;
    }}

    float q_reg[N_REP][4];
    const uint16_t* q_m_ptr = q_bf16 + (int64_t)m * H_q * 128;
    #pragma unroll
    for (int h = 0; h < N_REP; ++h) {{
        const uint16_t* qp = q_m_ptr + (int64_t)(q_base + h) * 128 + lane * 4;
        q_reg[h][0] = bf16_to_f32(qp[0]);
        q_reg[h][1] = bf16_to_f32(qp[1]);
        q_reg[h][2] = bf16_to_f32(qp[2]);
        q_reg[h][3] = bf16_to_f32(qp[3]);
    }}

    float m_w[N_REP], l_w[N_REP], acc[N_REP][4];
    #pragma unroll
    for (int h = 0; h < N_REP; ++h) {{
        m_w[h] = -INFINITY;
        l_w[h] = 0.0f;
        acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f;
    }}

    const int64_t kv_head_off = (int64_t)kv_h * cap * 128;
    const int64_t sc_head_off = (int64_t)kv_h * cap;

    for (int t = t0 + wave; t < t1; t += 4) {{
        const int64_t tok_off = kv_head_off + (int64_t)t * 128 + lane * 4;
        float k_v[4], v_v[4];
        if constexpr (KV_INT8) {{
            const float ks = __half2float(k_scale[sc_head_off + t]);
            const int8_t* kp = reinterpret_cast<const int8_t*>(k_buf) + tok_off;
            k_v[0] = (float)kp[0] * ks; k_v[1] = (float)kp[1] * ks;
            k_v[2] = (float)kp[2] * ks; k_v[3] = (float)kp[3] * ks;
            const float vs = __half2float(v_scale[sc_head_off + t]);
            const int8_t* vp = reinterpret_cast<const int8_t*>(v_buf) + tok_off;
            v_v[0] = (float)vp[0] * vs; v_v[1] = (float)vp[1] * vs;
            v_v[2] = (float)vp[2] * vs; v_v[3] = (float)vp[3] * vs;
        }} else {{
            const uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(k_buf) + tok_off);
            k_v[0] = bf16_to_f32((uint16_t)(ku.x & 0xFFFFu)); k_v[1] = bf16_to_f32((uint16_t)(ku.x >> 16));
            k_v[2] = bf16_to_f32((uint16_t)(ku.y & 0xFFFFu)); k_v[3] = bf16_to_f32((uint16_t)(ku.y >> 16));
            const uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(v_buf) + tok_off);
            v_v[0] = bf16_to_f32((uint16_t)(vu.x & 0xFFFFu)); v_v[1] = bf16_to_f32((uint16_t)(vu.x >> 16));
            v_v[2] = bf16_to_f32((uint16_t)(vu.y & 0xFFFFu)); v_v[3] = bf16_to_f32((uint16_t)(vu.y >> 16));
        }}

        #pragma unroll
        for (int h = 0; h < N_REP; ++h) {{
            float qk = q_reg[h][0] * k_v[0] + q_reg[h][1] * k_v[1]
                     + q_reg[h][2] * k_v[2] + q_reg[h][3] * k_v[3];
            qk = warp_xor_sum(qk) * attn_scale;
            float m_new = fmaxf(m_w[h], qk);
            float alpha = (l_w[h] > 0.0f) ? expf(m_w[h] - m_new) : 0.0f;
            float p = expf(qk - m_new);
            l_w[h] = l_w[h] * alpha + p;
            m_w[h] = m_new;
            acc[h][0] = acc[h][0] * alpha + p * v_v[0];
            acc[h][1] = acc[h][1] * alpha + p * v_v[1];
            acc[h][2] = acc[h][2] * alpha + p * v_v[2];
            acc[h][3] = acc[h][3] * alpha + p * v_v[3];
        }}
    }}

    __shared__ float s_m[4][N_REP], s_l[4][N_REP], s_acc[4][N_REP][128];
    #pragma unroll
    for (int h = 0; h < N_REP; ++h) {{
        if (lane == 0) {{ s_m[wave][h] = m_w[h]; s_l[wave][h] = l_w[h]; }}
        s_acc[wave][h][lane * 4 + 0] = acc[h][0];
        s_acc[wave][h][lane * 4 + 1] = acc[h][1];
        s_acc[wave][h][lane * 4 + 2] = acc[h][2];
        s_acc[wave][h][lane * 4 + 3] = acc[h][3];
    }}
    __syncthreads();

    if (wave == 0) {{
        #pragma unroll
        for (int h = 0; h < N_REP; ++h) {{
            float mg = -INFINITY;
            #pragma unroll
            for (int w = 0; w < 4; ++w) mg = fmaxf(mg, s_m[w][h]);
            float lg = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (mg > -INFINITY) {{
                #pragma unroll
                for (int w = 0; w < 4; ++w) {{
                    float lw = s_l[w][h];
                    if (lw > 0.0f) {{
                        float sc = expf(s_m[w][h] - mg);
                        lg += lw * sc;
                        a0 += s_acc[w][h][lane * 4 + 0] * sc;
                        a1 += s_acc[w][h][lane * 4 + 1] * sc;
                        a2 += s_acc[w][h][lane * 4 + 2] * sc;
                        a3 += s_acc[w][h][lane * 4 + 3] * sc;
                    }}
                }}
            }}
            const int qh = q_base + h;
            if (lane == 0) {{ p_m[ms_off + qh] = mg; p_l[ms_off + qh] = lg; }}
            float* dst = p_out + (ms_off + qh) * 128 + lane * 4;
            dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
        }}
    }}
}}

__global__ __launch_bounds__(32)
void gqa_verify_tm_splitkv_s2_kernel(
    const float* __restrict__ p_out,
    const float* __restrict__ p_m,
    const float* __restrict__ p_l,
    uint16_t*    __restrict__ out,   // [M, H_q, 128]
    int H_q, int num_splits
) {{
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t m_off = (int64_t)m * num_splits * H_q;
    float mg = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {{
        float ms = p_m[m_off + (int64_t)s * H_q + qh];
        if (ms > mg) mg = ms;
    }}
    float lg = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {{
        float ls = p_l[m_off + (int64_t)s * H_q + qh];
        if (ls > 0.0f) {{
            float sc = expf(p_m[m_off + (int64_t)s * H_q + qh] - mg);
            lg += ls * sc;
            const float* src = p_out + (m_off + (int64_t)s * H_q + qh) * 128 + lane * 4;
            a0 += src[0] * sc; a1 += src[1] * sc; a2 += src[2] * sc; a3 += src[3] * sc;
        }}
    }}
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    uint16_t* dst = out + ((int64_t)m * H_q + qh) * 128 + lane * 4;
    dst[0] = f32_to_bf16(a0 * inv_l);
    dst[1] = f32_to_bf16(a1 * inv_l);
    dst[2] = f32_to_bf16(a2 * inv_l);
    dst[3] = f32_to_bf16(a3 * inv_l);
}}

// ============================================================================
// 11. Zero-Alloc M-Batched sudot4 GEMM & Fused Gate+Up+SiLU (T=2..8)
// ============================================================================
template <int M_TOK, int WAVES, bool ADD_RES, bool OUT_FP32>
__global__ __launch_bounds__(WAVES * 32)
void gemm_p4_tm_sd4_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ qp,
    const __half*   __restrict__ df,
    void*           __restrict__ out_ptr,
    int rows, int cols, int n_groups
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
            const int64_t oidx = (int64_t)m * rows + r;
            if constexpr (ADD_RES) {{
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr);
                dst[oidx] = f32_to_bf16(bf16_to_f32(dst[oidx]) + bf16_to_f32(f32_to_bf16(v)));
            }} else if constexpr (OUT_FP32) {{
                reinterpret_cast<float*>(out_ptr)[oidx] = v;
            }} else {{
                reinterpret_cast<uint16_t*>(out_ptr)[oidx] = f32_to_bf16(v);
            }}
        }}
    }}
}}

template <int M_TOK, int WAVES>
__global__ __launch_bounds__(WAVES * 32)
void gemm_p4_tm_sd4_gate_up_silu_kernel(
    const int8_t*   __restrict__ x_q8,
    const __half*   __restrict__ x_sc,
    const uint8_t*  __restrict__ g_qp,
    const __half*   __restrict__ g_df,
    const uint8_t*  __restrict__ u_qp,
    const __half*   __restrict__ u_df,
    uint16_t*       __restrict__ out_bf16,
    int rows, int cols, int n_groups
) {{
    __shared__ uint16_t l_p4[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += WAVES * 32) l_p4[i] = c_p4_i8x2[i];
    __syncthreads();

    const int r = blockIdx.x * (WAVES * 4) + (tid >> 3);
    const int glane = tid & 7;
    if (r >= rows) return;

    const int64_t r64 = (int64_t)r;
    const uint4* gqr = reinterpret_cast<const uint4*>(g_qp + r64 * (int64_t)n_groups * 16);
    const __half* gdr = g_df + r64 * (int64_t)n_groups;
    const uint4* uqr = reinterpret_cast<const uint4*>(u_qp + r64 * (int64_t)n_groups * 16);
    const __half* udr = u_df + r64 * (int64_t)n_groups;

    float ga[M_TOK], ua[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{ ga[m] = 0.0f; ua[m] = 0.0f; }}

    for (int g = glane; g < n_groups; g += 8) {{
        int gw[8], uw[8];
        unpack_p4_w8(gqr[g], l_p4, gw);
        unpack_p4_w8(uqr[g], l_p4, uw);
        const float gsc = __half2float(gdr[g]);
        const float usc = __half2float(udr[g]);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {{
            const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)m * cols);
            const float xsf = __half2float(x_sc[(int64_t)m * n_groups + g]);
            uint4 x0 = x4[g * 2], x1 = x4[g * 2 + 1];
            ga[m] = fmaf((float)dot_w8_sudot4(gw, x0, x1), gsc * xsf, ga[m]);
            ua[m] = fmaf((float)dot_w8_sudot4(uw, x0, x1), usc * xsf, ua[m]);
        }}
    }}

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {{
        float gv = subwave_sum<8>(ga[m]);
        float uv = subwave_sum<8>(ua[m]);
        if (glane == 0) {{
            float gb = bf16_to_f32(f32_to_bf16(gv));
            float ub = bf16_to_f32(f32_to_bf16(uv));
            float sg = bf16_to_f32(f32_to_bf16(gb / (1.0f + expf(-gb))));
            out_bf16[(int64_t)m * rows + r] = f32_to_bf16(sg * ub);
        }}
    }}
}}

// ============================================================================
// C++ Wrappers
// ============================================================================
void embed_p4_t1_hip(torch::Tensor tok_ptr, torch::Tensor qp, torch::Tensor df, torch::Tensor out_bf16) {{
    const int M = (int)tok_ptr.numel();
    const int pack_cols = (int)qp.size(1), ng = (int)df.size(1), cols = (int)out_bf16.size(-1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((pack_cols + 255) / 256, M);
    embed_p4_tm_kernel<<<grid, 256, 0, st>>>(
        tok_ptr.data_ptr<int64_t>(), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()),
        reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), pack_cols, ng, cols
    );
}}

void rmsnorm_bf16_hip(torch::Tensor x_bf16, torch::Tensor w_bf16, torch::Tensor out_bf16, double eps) {{
    const int H = (int)x_bf16.size(-1);
    const int M = (int)(x_bf16.numel() / H);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    rmsnorm_bf16_kernel<false><<<M, 256, 0, st>>>(
        reinterpret_cast<uint16_t*>(x_bf16.data_ptr()), nullptr,
        reinterpret_cast<const uint16_t*>(w_bf16.data_ptr()),
        reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), H, (float)eps
    );
}}

void add_rmsnorm_bf16_hip(torch::Tensor h_inout, torch::Tensor delta_bf16, torch::Tensor w_bf16, torch::Tensor out_bf16, double eps) {{
    const int H = (int)h_inout.size(-1);
    const int M = (int)(h_inout.numel() / H);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    rmsnorm_bf16_kernel<true><<<M, 256, 0, st>>>(
        reinterpret_cast<uint16_t*>(h_inout.data_ptr()),
        reinterpret_cast<const uint16_t*>(delta_bf16.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_bf16.data_ptr()),
        reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), H, (float)eps
    );
}}

void gemv_p4_t1_out_hip(torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df, torch::Tensor out_buf, bool out_fp32, bool use_lds_x) {{
    const int rows = (int)qp.size(0), ng = (int)df.size(1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
    const uint8_t*  qpp = qp.data_ptr<uint8_t>();
    const __half*   dfp = reinterpret_cast<const __half*>(df.data_ptr());
    void*           op = out_buf.data_ptr();

    if (use_lds_x && ng <= 336) {{
        if ((ng & 15) == 0) {{
            dim3 grid((rows + 15) / 16);
            if (out_fp32) gemv_p4_t1_kernel<4, 16, 2, true, false, true><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
            else          gemv_p4_t1_kernel<4, 16, 2, true, false, false><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
        }} else {{
            dim3 grid((rows + 31) / 32);
            if (out_fp32) gemv_p4_t1_kernel<4, 8, 2, true, false, true><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
            else          gemv_p4_t1_kernel<4, 8, 2, true, false, false><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
        }}
    }} else {{
        if ((ng & 15) == 0 && rows <= 16384) {{
            dim3 grid((rows + 15) / 16);
            if (out_fp32) gemv_p4_t1_kernel<4, 16, 2, false, false, true><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
            else          gemv_p4_t1_kernel<4, 16, 2, false, false, false><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
        }} else if ((ng & 15) == 0) {{
            dim3 grid((rows + 15) / 16);
            if (out_fp32) gemv_p4_t1_kernel<4, 16, 2, false, false, true><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
            else          gemv_p4_t1_kernel<4, 16, 2, false, false, false><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
        }} else {{
            dim3 grid((rows + 31) / 32);
            if (out_fp32) gemv_p4_t1_kernel<4, 8, 2, false, false, true><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
            else          gemv_p4_t1_kernel<4, 8, 2, false, false, false><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
        }}
    }}
}}

void gemv_p4_add_t1_hip(torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df, torch::Tensor res_inout_bf16, bool use_lds_x) {{
    const int rows = (int)qp.size(0), ng = (int)df.size(1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
    const uint8_t*  qpp = qp.data_ptr<uint8_t>();
    const __half*   dfp = reinterpret_cast<const __half*>(df.data_ptr());
    void*           op = res_inout_bf16.data_ptr();

    if (use_lds_x && ng <= 336) {{
        dim3 grid((rows + 15) / 16);
        gemv_p4_t1_kernel<4, 16, 2, true, true, false><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
    }} else {{
        dim3 grid((rows + 15) / 16);
        gemv_p4_t1_kernel<4, 16, 2, false, true, false><<<grid, 128, 0, st>>>(xp, qpp, dfp, op, rows, ng);
    }}
}}

void gemv_p4_gate_up_silu_t1_hip(
    torch::Tensor x_bf16, torch::Tensor gq, torch::Tensor gd,
    torch::Tensor uq, torch::Tensor ud, torch::Tensor out_bf16, bool use_lds_x
) {{
    const int rows = (int)gq.size(0), ng = (int)gd.size(1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((rows + 15) / 16);
    if (use_lds_x && ng <= 96) {{
        gemv_p4_gate_up_silu_t1_kernel<4, 16, 2, true><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
            gq.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gd.data_ptr()),
            uq.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ud.data_ptr()),
            reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), rows, ng
        );
    }} else {{
        gemv_p4_gate_up_silu_t1_kernel<4, 16, 2, false><<<grid, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
            gq.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(gd.data_ptr()),
            uq.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(ud.data_ptr()),
            reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), rows, ng
        );
    }}
}}

void rope_kv_write_tm_hip(
    torch::Tensor qkv_bf16, torch::Tensor cos_table, torch::Tensor sin_table,
    torch::Tensor pos_ptr, torch::Tensor slot_ptr, torch::Tensor q_out_bf16,
    torch::Tensor k_buf_layer, torch::Tensor v_buf_layer,
    c10::optional<torch::Tensor> k_scale_layer, c10::optional<torch::Tensor> v_scale_layer,
    c10::optional<torch::Tensor> sal_gpu,
    bool kv_int8, bool record_salience, int H_q, int H_kv, int D
) {{
    const int M = (int)pos_ptr.numel();
    const int cap = (int)k_buf_layer.size(2);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid(H_q + 1 + H_kv, M);
    const __half* ks = k_scale_layer.has_value() ? reinterpret_cast<const __half*>(k_scale_layer->data_ptr()) : nullptr;
    __half* ksw = k_scale_layer.has_value() ? reinterpret_cast<__half*>(k_scale_layer->data_ptr()) : nullptr;
    __half* vsw = v_scale_layer.has_value() ? reinterpret_cast<__half*>(v_scale_layer->data_ptr()) : nullptr;
    float* salp = sal_gpu.has_value() ? sal_gpu->data_ptr<float>() : nullptr;
    (void)ks;

    if (kv_int8 && record_salience) {{
        rope_kv_write_tm_kernel<true, true><<<grid, 512, 0, st>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16.data_ptr()),
            reinterpret_cast<const uint16_t*>(cos_table.data_ptr()),
            reinterpret_cast<const uint16_t*>(sin_table.data_ptr()),
            pos_ptr.data_ptr<int64_t>(), slot_ptr.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(q_out_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ksw, vsw, salp,
            H_q, H_kv, D, cap
        );
    }} else if (kv_int8) {{
        rope_kv_write_tm_kernel<true, false><<<grid, 512, 0, st>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16.data_ptr()),
            reinterpret_cast<const uint16_t*>(cos_table.data_ptr()),
            reinterpret_cast<const uint16_t*>(sin_table.data_ptr()),
            pos_ptr.data_ptr<int64_t>(), slot_ptr.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(q_out_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ksw, vsw, salp,
            H_q, H_kv, D, cap
        );
    }} else if (record_salience) {{
        rope_kv_write_tm_kernel<false, true><<<grid, 512, 0, st>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16.data_ptr()),
            reinterpret_cast<const uint16_t*>(cos_table.data_ptr()),
            reinterpret_cast<const uint16_t*>(sin_table.data_ptr()),
            pos_ptr.data_ptr<int64_t>(), slot_ptr.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(q_out_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ksw, vsw, salp,
            H_q, H_kv, D, cap
        );
    }} else {{
        rope_kv_write_tm_kernel<false, false><<<grid, 512, 0, st>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16.data_ptr()),
            reinterpret_cast<const uint16_t*>(cos_table.data_ptr()),
            reinterpret_cast<const uint16_t*>(sin_table.data_ptr()),
            pos_ptr.data_ptr<int64_t>(), slot_ptr.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(q_out_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ksw, vsw, salp,
            H_q, H_kv, D, cap
        );
    }}
}}

void gqa_decode_splitkv_hip(
    torch::Tensor q_bf16, torch::Tensor k_buf_layer, torch::Tensor v_buf_layer,
    c10::optional<torch::Tensor> k_scale_layer, c10::optional<torch::Tensor> v_scale_layer,
    torch::Tensor cur_len_ptr, torch::Tensor p_out, torch::Tensor p_m, torch::Tensor p_l,
    torch::Tensor out_bf16, bool kv_int8, int num_splits, double attn_scale
) {{
    const int H_q = (int)out_bf16.size(-2);
    const int H_kv = (int)k_buf_layer.size(1);
    const int cap = (int)k_buf_layer.size(2);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const __half* ks = k_scale_layer.has_value() ? reinterpret_cast<const __half*>(k_scale_layer->data_ptr()) : nullptr;
    const __half* vs = v_scale_layer.has_value() ? reinterpret_cast<const __half*>(v_scale_layer->data_ptr()) : nullptr;

    dim3 g1(H_kv, num_splits);
    if (kv_int8) {{
        gqa_decode_splitkv_s1_kernel<true, 6><<<g1, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(q_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ks, vs,
            cur_len_ptr.data_ptr<int64_t>(), p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
            H_q, H_kv, cap, num_splits, (float)attn_scale
        );
    }} else {{
        gqa_decode_splitkv_s1_kernel<false, 6><<<g1, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(q_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ks, vs,
            cur_len_ptr.data_ptr<int64_t>(), p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
            H_q, H_kv, cap, num_splits, (float)attn_scale
        );
    }}
    gqa_decode_splitkv_s2_kernel<<<H_q, 32, 0, st>>>(
        p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), H_q, num_splits
    );
}}

void argmax_f32_hip(torch::Tensor logits, torch::Tensor blk_val, torch::Tensor blk_idx, torch::Tensor out_tok) {{
    const int V = (int)logits.size(-1);
    const int n_blk = 128;
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    argmax_f32_s1_kernel<<<n_blk, 256, 0, st>>>(logits.data_ptr<float>(), blk_val.data_ptr<float>(), blk_idx.data_ptr<int64_t>(), V);
    argmax_f32_s2_kernel<<<1, 128, 0, st>>>(blk_val.data_ptr<float>(), blk_idx.data_ptr<int64_t>(), out_tok.data_ptr<int64_t>(), n_blk);
}}

template <int M_TOK>
static void _launch_gemm_tm(
    hipStream_t st, const uint16_t* xp, const uint8_t* qp, const __half* df, void* op,
    int rows, int ng, bool add_res, bool out_fp32
) {{
    if ((ng & 15) == 0) {{
        dim3 grid((rows + 7) / 8);
        if (add_res)       gemm_p4_tm_fdot2_kernel<M_TOK, 4, 16, true, false><<<grid, 128, 0, st>>>(xp, qp, df, op, rows, ng);
        else if (out_fp32) gemm_p4_tm_fdot2_kernel<M_TOK, 4, 16, false, true><<<grid, 128, 0, st>>>(xp, qp, df, op, rows, ng);
        else               gemm_p4_tm_fdot2_kernel<M_TOK, 4, 16, false, false><<<grid, 128, 0, st>>>(xp, qp, df, op, rows, ng);
    }} else {{
        dim3 grid((rows + 15) / 16);
        if (add_res)       gemm_p4_tm_fdot2_kernel<M_TOK, 4, 8, true, false><<<grid, 128, 0, st>>>(xp, qp, df, op, rows, ng);
        else if (out_fp32) gemm_p4_tm_fdot2_kernel<M_TOK, 4, 8, false, true><<<grid, 128, 0, st>>>(xp, qp, df, op, rows, ng);
        else               gemm_p4_tm_fdot2_kernel<M_TOK, 4, 8, false, false><<<grid, 128, 0, st>>>(xp, qp, df, op, rows, ng);
    }}
}}

void gemm_p4_tm_out_hip(torch::Tensor x_bf16, torch::Tensor qp, torch::Tensor df, torch::Tensor out_buf, bool add_res, bool out_fp32) {{
    const int M = (int)x_bf16.size(0), rows = (int)qp.size(0), ng = (int)df.size(1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
    const uint8_t* qpp = qp.data_ptr<uint8_t>();
    const __half* dfp = reinterpret_cast<const __half*>(df.data_ptr());
    void* op = out_buf.data_ptr();
    switch (M) {{
        case 2: _launch_gemm_tm<2>(st, xp, qpp, dfp, op, rows, ng, add_res, out_fp32); break;
        case 3: _launch_gemm_tm<3>(st, xp, qpp, dfp, op, rows, ng, add_res, out_fp32); break;
        case 4: _launch_gemm_tm<4>(st, xp, qpp, dfp, op, rows, ng, add_res, out_fp32); break;
        case 5: _launch_gemm_tm<5>(st, xp, qpp, dfp, op, rows, ng, add_res, out_fp32); break;
        case 6: _launch_gemm_tm<6>(st, xp, qpp, dfp, op, rows, ng, add_res, out_fp32); break;
        case 8: _launch_gemm_tm<8>(st, xp, qpp, dfp, op, rows, ng, add_res, out_fp32); break;
        default: TORCH_CHECK(false, "gemm_p4_tm_out_hip supports M in {{2,3,4,5,6,8}}");
    }}
}}

void gemm_p4_tm_gate_up_silu_hip(
    torch::Tensor x_bf16, torch::Tensor gq, torch::Tensor gd,
    torch::Tensor uq, torch::Tensor ud, torch::Tensor out_bf16
) {{
    const int M = (int)x_bf16.size(0), rows = (int)gq.size(0), ng = (int)gd.size(1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid((rows + 7) / 8);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16.data_ptr());
    const uint8_t* gqp = gq.data_ptr<uint8_t>(); const __half* gdp = reinterpret_cast<const __half*>(gd.data_ptr());
    const uint8_t* uqp = uq.data_ptr<uint8_t>(); const __half* udp = reinterpret_cast<const __half*>(ud.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16.data_ptr());
    switch (M) {{
        case 2: gemm_p4_tm_gate_up_silu_kernel<2, 4, 16><<<grid, 128, 0, st>>>(xp, gqp, gdp, uqp, udp, op, rows, ng); break;
        case 3: gemm_p4_tm_gate_up_silu_kernel<3, 4, 16><<<grid, 128, 0, st>>>(xp, gqp, gdp, uqp, udp, op, rows, ng); break;
        case 4: gemm_p4_tm_gate_up_silu_kernel<4, 4, 16><<<grid, 128, 0, st>>>(xp, gqp, gdp, uqp, udp, op, rows, ng); break;
        case 5: gemm_p4_tm_gate_up_silu_kernel<5, 4, 16><<<grid, 128, 0, st>>>(xp, gqp, gdp, uqp, udp, op, rows, ng); break;
        case 6: gemm_p4_tm_gate_up_silu_kernel<6, 4, 16><<<grid, 128, 0, st>>>(xp, gqp, gdp, uqp, udp, op, rows, ng); break;
        case 8: gemm_p4_tm_gate_up_silu_kernel<8, 4, 16><<<grid, 128, 0, st>>>(xp, gqp, gdp, uqp, udp, op, rows, ng); break;
        default: TORCH_CHECK(false, "gemm_p4_tm_gate_up_silu_hip supports M in {{2,3,4,5,6,8}}");
    }}
}}

void gqa_verify_tm_splitkv_hip(
    torch::Tensor q_bf16, torch::Tensor k_buf_layer, torch::Tensor v_buf_layer,
    c10::optional<torch::Tensor> k_scale_layer, c10::optional<torch::Tensor> v_scale_layer,
    torch::Tensor base_len_ptr, torch::Tensor p_out, torch::Tensor p_m, torch::Tensor p_l,
    torch::Tensor out_bf16, bool kv_int8, int num_splits, double attn_scale
) {{
    const int M = (int)q_bf16.size(0);
    const int H_q = (int)out_bf16.size(-2);
    const int H_kv = (int)k_buf_layer.size(1);
    const int cap = (int)k_buf_layer.size(2);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const __half* ks = k_scale_layer.has_value() ? reinterpret_cast<const __half*>(k_scale_layer->data_ptr()) : nullptr;
    const __half* vs = v_scale_layer.has_value() ? reinterpret_cast<const __half*>(v_scale_layer->data_ptr()) : nullptr;

    dim3 g1(H_kv, num_splits, M);
    if (kv_int8) {{
        gqa_verify_tm_splitkv_s1_kernel<true, 6><<<g1, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(q_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ks, vs,
            base_len_ptr.data_ptr<int64_t>(), p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
            H_q, H_kv, cap, num_splits, (float)attn_scale
        );
    }} else {{
        gqa_verify_tm_splitkv_s1_kernel<false, 6><<<g1, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(q_bf16.data_ptr()),
            k_buf_layer.data_ptr(), v_buf_layer.data_ptr(), ks, vs,
            base_len_ptr.data_ptr<int64_t>(), p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
            H_q, H_kv, cap, num_splits, (float)attn_scale
        );
    }}
    dim3 g2(H_q, M);
    gqa_verify_tm_splitkv_s2_kernel<<<g2, 32, 0, st>>>(
        p_out.data_ptr<float>(), p_m.data_ptr<float>(), p_l.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), H_q, num_splits
    );
}}

void quant_x_q8_out_hip(torch::Tensor x_bf16, torch::Tensor x_q8, torch::Tensor x_sc) {{
    const int ng_tot = (int)x_sc.numel();
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    quant_x_q8_g32_nb_kernel<<<(ng_tot + 7) / 8, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        x_q8.data_ptr<int8_t>(), reinterpret_cast<__half*>(x_sc.data_ptr()), ng_tot
    );
}}

template <int M_TOK>
static void _launch_gemm_tm_sd4(
    hipStream_t st, const int8_t* xq, const __half* xs, const uint8_t* qp, const __half* df, void* op,
    int rows, int cols, int ng, bool add_res, bool out_fp32
) {{
    dim3 grid((rows + 15) / 16);
    if (add_res)       gemm_p4_tm_sd4_kernel<M_TOK, 4, true, false><<<grid, 128, 0, st>>>(xq, xs, qp, df, op, rows, cols, ng);
    else if (out_fp32) gemm_p4_tm_sd4_kernel<M_TOK, 4, false, true><<<grid, 128, 0, st>>>(xq, xs, qp, df, op, rows, cols, ng);
    else               gemm_p4_tm_sd4_kernel<M_TOK, 4, false, false><<<grid, 128, 0, st>>>(xq, xs, qp, df, op, rows, cols, ng);
}}

void gemm_p4_tm_sd4_out_hip(
    torch::Tensor x_bf16, torch::Tensor x_q8, torch::Tensor x_sc,
    torch::Tensor qp, torch::Tensor df, torch::Tensor out_buf,
    bool add_res, bool out_fp32, bool skip_quant
) {{
    const int M = (int)x_bf16.size(0), cols = (int)x_bf16.size(1), rows = (int)qp.size(0), ng = (int)df.size(1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    if (!skip_quant) {{
        quant_x_q8_g32_nb_kernel<<<(M * ng + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
            x_q8.data_ptr<int8_t>(), reinterpret_cast<__half*>(x_sc.data_ptr()), M * ng
        );
    }}
    const int8_t* xqp = x_q8.data_ptr<int8_t>();
    const __half* xsp = reinterpret_cast<const __half*>(x_sc.data_ptr());
    const uint8_t* qpp = qp.data_ptr<uint8_t>();
    const __half* dfp = reinterpret_cast<const __half*>(df.data_ptr());
    void* op = out_buf.data_ptr();
    switch (M) {{
        case 2: _launch_gemm_tm_sd4<2>(st, xqp, xsp, qpp, dfp, op, rows, cols, ng, add_res, out_fp32); break;
        case 3: _launch_gemm_tm_sd4<3>(st, xqp, xsp, qpp, dfp, op, rows, cols, ng, add_res, out_fp32); break;
        case 4: _launch_gemm_tm_sd4<4>(st, xqp, xsp, qpp, dfp, op, rows, cols, ng, add_res, out_fp32); break;
        case 5: _launch_gemm_tm_sd4<5>(st, xqp, xsp, qpp, dfp, op, rows, cols, ng, add_res, out_fp32); break;
        case 6: _launch_gemm_tm_sd4<6>(st, xqp, xsp, qpp, dfp, op, rows, cols, ng, add_res, out_fp32); break;
        case 8: _launch_gemm_tm_sd4<8>(st, xqp, xsp, qpp, dfp, op, rows, cols, ng, add_res, out_fp32); break;
        default: TORCH_CHECK(false, "gemm_p4_tm_sd4_out_hip supports M in {{2,3,4,5,6,8}}");
    }}
}}

void gemm_p4_tm_sd4_gate_up_silu_hip(
    torch::Tensor x_bf16, torch::Tensor x_q8, torch::Tensor x_sc,
    torch::Tensor gq, torch::Tensor gd, torch::Tensor uq, torch::Tensor ud,
    torch::Tensor out_bf16, bool skip_quant
) {{
    const int M = (int)x_bf16.size(0), cols = (int)x_bf16.size(1), rows = (int)gq.size(0), ng = (int)gd.size(1);
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    if (!skip_quant) {{
        quant_x_q8_g32_nb_kernel<<<(M * ng + 7) / 8, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
            x_q8.data_ptr<int8_t>(), reinterpret_cast<__half*>(x_sc.data_ptr()), M * ng
        );
    }}
    dim3 grid((rows + 15) / 16);
    const int8_t* xqp = x_q8.data_ptr<int8_t>();
    const __half* xsp = reinterpret_cast<const __half*>(x_sc.data_ptr());
    const uint8_t* gqp = gq.data_ptr<uint8_t>(); const __half* gdp = reinterpret_cast<const __half*>(gd.data_ptr());
    const uint8_t* uqp = uq.data_ptr<uint8_t>(); const __half* udp = reinterpret_cast<const __half*>(ud.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16.data_ptr());
    switch (M) {{
        case 2: gemm_p4_tm_sd4_gate_up_silu_kernel<2, 4><<<grid, 128, 0, st>>>(xqp, xsp, gqp, gdp, uqp, udp, op, rows, cols, ng); break;
        case 3: gemm_p4_tm_sd4_gate_up_silu_kernel<3, 4><<<grid, 128, 0, st>>>(xqp, xsp, gqp, gdp, uqp, udp, op, rows, cols, ng); break;
        case 4: gemm_p4_tm_sd4_gate_up_silu_kernel<4, 4><<<grid, 128, 0, st>>>(xqp, xsp, gqp, gdp, uqp, udp, op, rows, cols, ng); break;
        case 5: gemm_p4_tm_sd4_gate_up_silu_kernel<5, 4><<<grid, 128, 0, st>>>(xqp, xsp, gqp, gdp, uqp, udp, op, rows, cols, ng); break;
        case 6: gemm_p4_tm_sd4_gate_up_silu_kernel<6, 4><<<grid, 128, 0, st>>>(xqp, xsp, gqp, gdp, uqp, udp, op, rows, cols, ng); break;
        case 8: gemm_p4_tm_sd4_gate_up_silu_kernel<8, 4><<<grid, 128, 0, st>>>(xqp, xsp, gqp, gdp, uqp, udp, op, rows, cols, ng); break;
        default: TORCH_CHECK(false, "gemm_p4_tm_sd4_gate_up_silu_hip supports M in {{2,3,4,5,6,8}}");
    }}
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("embed_p4_t1_hip", &embed_p4_t1_hip);
    m.def("rmsnorm_bf16_hip", &rmsnorm_bf16_hip);
    m.def("add_rmsnorm_bf16_hip", &add_rmsnorm_bf16_hip);
    m.def("gemv_p4_t1_out_hip", &gemv_p4_t1_out_hip);
    m.def("gemv_p4_add_t1_hip", &gemv_p4_add_t1_hip);
    m.def("gemv_p4_gate_up_silu_t1_hip", &gemv_p4_gate_up_silu_t1_hip);
    m.def("rope_kv_write_tm_hip", &rope_kv_write_tm_hip);
    m.def("gqa_decode_splitkv_hip", &gqa_decode_splitkv_hip);
    m.def("argmax_f32_hip", &argmax_f32_hip);
    m.def("gemm_p4_tm_out_hip", &gemm_p4_tm_out_hip);
    m.def("gemm_p4_tm_gate_up_silu_hip", &gemm_p4_tm_gate_up_silu_hip);
    m.def("gqa_verify_tm_splitkv_hip", &gqa_verify_tm_splitkv_hip);
    m.def("quant_x_q8_out_hip", &quant_x_q8_out_hip);
    m.def("gemm_p4_tm_sd4_out_hip", &gemm_p4_tm_sd4_out_hip);
    m.def("gemm_p4_tm_sd4_gate_up_silu_hip", &gemm_p4_tm_sd4_gate_up_silu_hip);
}}
"""


_EXT = None
_EXT_TRIED = False


def get_nanbeige_hip_ext():
    """Lazy-compiles once into ~/.cache/prime_quant_hip/nanbeige and returns the fused RDNA4 HIP module."""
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

        cache_dir = os.path.expanduser("~/.cache/prime_quant_hip/nanbeige")
        os.makedirs(cache_dir, exist_ok=True)
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "gfx1200").split(":")[0] or "gfx1200"
        _EXT = load_inline(
            name=f"nanbeige_rdna4_{arch}_v2",
            cpp_sources="",
            cuda_sources=_build_nanbeige_hip_source(),
            extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
            build_directory=cache_dir,
            verbose=False,
        )
    except Exception as exc:
        print(f"[nanbeige_hip_kernels] fallback disabled ({exc})", flush=True)
        _EXT = None
    return _EXT


def has_nanbeige_hip() -> bool:
    return get_nanbeige_hip_ext() is not None
