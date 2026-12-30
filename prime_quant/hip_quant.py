# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Native AMDGPU HIP C++ Quantization Accelerator for PRIME-Quant (`P2_G32`, `P4_G32`, `P4_G64`, `Q2_G32`)
========================================================================================================
Eliminates Python / eager-PyTorch overhead across ALL PRIME-Quant quantization paths by compiling
4 fused Wave32 HIP C++ kernels once into `~/.cache/prime_quant_hip/`:

  1. `prime_rtn_quant_unpacked_hip`:
     - Unified Wave32 multi-ratio signed-scale (`±d` FP16) 3-iteration Lloyd-Max encoder.
     - Runs all 28 (or 12 for `Q2`) candidate ratios 100% in VGPR registers with pure-ALU
       branchless quantization + exact FP16 fixed-point short-circuiting & deduplication
       (mathematically bit-identical to running all 28 x 4 passes, ~2-3x fewer iterations).
     - Supports `BF16` / `FP16` / `FP32` inputs directly, optional padded-column masking
       (`cols_real < pcols`), optional per-expert diagonal Hessian weighting (`h_diag`),
       and optional fused `FP32` dequantization output.

  2. `prime_rtn_quant_pack_snr_hip`:
     - End-to-end fused Quantize + Wave32 Shuffle Bit-Pack + Contention-Free FP64 SNR accumulator.
     - Reads `BF16` / `FP16` / `FP32` weights once, writes bit-packed `q_pack` (`4x` smaller for
       `P2`/`Q2`, `2x` smaller for `P4`) + `d_f16` directly, and computes exact `(sig_sq, err_sq)`
       without ever allocating unpacked `q` or `w_deq` tensors.

  3. `prime_gptq_sweep_hip`:
     - Runs the entire Schur-Metric Asymmetric Cholesky-GPTQ superblock/group loop in C++ + HIP:
       a) 28-candidate exact Schur-complement scale search (`U_gg^{-1}` triangular metric in LDS
          using scalar `__ballot` bit-masks to eliminate `ds_bpermute` DS-pipe bottlenecks +
          exact FP16 fixed-point early exit / deduplication)
       b) 32- or 64-step sequential Cholesky error-feedback sweep 100% in Wave32 registers
       c) Exact Pass-2 closed-form Schur scale polish + monotonic loss gate
       d) In-place rocBLAS `addmm_` inter-group & inter-superblock error propagation.
     - Replaces ~44,000 Python-dispatched kernel launches per `4096x4096` matrix with 128 fused
       HIP launches + 128 in-place GEMMs.

  4. `prime_dequant_unpacked_hip` & `prime_pack_u8_hip`:
     - Single-pass coalesced GPU dequantizer (eliminates `8x` `int64` `lut[q.long()]` allocations)
       and GPU bit-packer (`P2`/`Q2`/`P4`).

Falls back cleanly (`has_hip_quant() == False`) when ROCm / `hipcc` is unavailable.
"""

from __future__ import annotations

import os
import shutil
from typing import Optional, Tuple

import torch

FMT_TO_ID = {"p2_0": 0, "p4_0": 1, "q2_0": 2}

_HIP_QUANT_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include <vector>

// ---------------------------------------------------------------------------
// Candidate alpha tables (exact match to prime_quant/gptq.py & codebooks.py)
// ---------------------------------------------------------------------------
__device__ __constant__ float c_p2_alphas[28] = {
     0.62f/23.0f,  0.72f/23.0f,  0.81f/23.0f,  0.89f/23.0f,  0.96f/23.0f,  1.03f/23.0f,  1.10f/23.0f,
    -0.62f/23.0f, -0.72f/23.0f, -0.81f/23.0f, -0.89f/23.0f, -0.96f/23.0f, -1.03f/23.0f, -1.10f/23.0f,
     0.62f/17.0f,  0.72f/17.0f,  0.81f/17.0f,  0.89f/17.0f,  0.96f/17.0f,  1.03f/17.0f,  1.10f/17.0f,
    -0.62f/17.0f, -0.72f/17.0f, -0.81f/17.0f, -0.89f/17.0f, -0.96f/17.0f, -1.03f/17.0f, -1.10f/17.0f
};

__device__ __constant__ float c_p4_alphas[28] = {
     0.76f/127.0f,  0.83f/127.0f,  0.89f/127.0f,  0.94f/127.0f,  0.98f/127.0f,  1.02f/127.0f,  1.06f/127.0f,
    -0.76f/127.0f, -0.83f/127.0f, -0.89f/127.0f, -0.94f/127.0f, -0.98f/127.0f, -1.02f/127.0f, -1.06f/127.0f,
     0.76f/101.0f,  0.83f/101.0f,  0.89f/101.0f,  0.94f/101.0f,  0.98f/101.0f,  1.02f/101.0f,  1.06f/101.0f,
    -0.76f/101.0f, -0.83f/101.0f, -0.89f/101.0f, -0.94f/101.0f, -0.98f/101.0f, -1.02f/101.0f, -1.06f/101.0f
};

__device__ __constant__ float c_q2_alphas[12] = {
     0.68f/2.0f,  0.76f/2.0f,  0.84f/2.0f,  0.92f/2.0f,  1.00f/2.0f,  1.08f/2.0f,
    -0.68f,      -0.76f,      -0.84f,      -0.92f,      -1.00f,      -1.08f
};

template <int FMT>
__device__ __forceinline__ constexpr int num_cands() {
    return (FMT == 2) ? 12 : 28;
}

template <int FMT>
__device__ __forceinline__ constexpr int zero_index() {
    return (FMT == 1) ? 8 : 2;
}

template <int FMT>
__device__ __forceinline__ float get_alpha(int ci) {
    if constexpr (FMT == 0) return c_p2_alphas[ci];
    else if constexpr (FMT == 1) return c_p4_alphas[ci];
    else return c_q2_alphas[ci];
}

// ---------------------------------------------------------------------------
// Pure-ALU branchless codebook quantizers & decoders (0 memory / 0 waterfalls)
// Exact match to torch.searchsorted(mids, y, right=False)
// ---------------------------------------------------------------------------
template <int FMT>
__device__ __forceinline__ float decode_elem(int idx) {
    if constexpr (FMT == 0) {
        return (float)(int8_t)(0x1105F9E9u >> (idx << 3));
    } else if constexpr (FMT == 1) {
        int q = idx >> 2;
        uint32_t word = (q == 0) ? 0xC2B09B81u : ((q == 1) ? 0xF6EBDFD2u : ((q == 2) ? 0x21150A00u : 0x65503E2Eu));
        return (float)(int8_t)(word >> ((idx & 3) << 3));
    } else {
        return (float)(idx - 2);
    }
}

template <int FMT>
__device__ __forceinline__ int quant_elem(float y, float& qv) {
    if constexpr (FMT == 0) {
        int idx = (int)(y > -15.0f) + (int)(y > -1.0f) + (int)(y > 11.0f);
        qv = (float)(int8_t)(0x1105F9E9u >> (idx << 3));
        return idx;
    } else if constexpr (FMT == 1) {
        int b3 = (int)(y > -5.0f);
        float m2 = b3 ? 39.5f : -54.0f;
        int b2 = (int)(y > m2);
        float m1 = b3 ? (b2 ? 71.0f : 15.5f) : (b2 ? -27.0f : -90.5f);
        int b1 = (int)(y > m1);
        float m0 = b3
            ? (b2 ? (b1 ? 90.5f : 54.0f) : (b1 ? 27.0f : 5.0f))
            : (b2 ? (b1 ? -15.5f : -39.5f) : (b1 ? -71.0f : -114.0f));
        int b0 = (int)(y > m0);
        int idx = (b3 << 3) | (b2 << 2) | (b1 << 1) | b0;
        qv = decode_elem<1>(idx);
        return idx;
    } else {
        int idx = (int)(y > -1.5f) + (int)(y > -0.5f) + (int)(y > 0.5f);
        qv = (float)(idx - 2);
        return idx;
    }
}

// ---------------------------------------------------------------------------
// Fast scalar & Wave32 helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float round_f16(float x) {
    return __half2float(__float2half(x));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ uint32_t wave32_ballot(bool pred) {
    uint64_t mask = __ballot(pred);
    if (warpSize == 64) {
        return (uint32_t)(mask >> (threadIdx.x & 32));
    }
    return (uint32_t)mask;
}

__device__ __forceinline__ void atomicAdd_f64(double* addr, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
}

template <int W_DTYPE>
__device__ __forceinline__ float load_w(const void* __restrict__ ptr, int64_t idx) {
    if constexpr (W_DTYPE == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if constexpr (W_DTYPE == 1) {
        uint32_t u = ((uint32_t)reinterpret_cast<const uint16_t*>(ptr)[idx]) << 16;
        return __uint_as_float(u);
    } else {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
}

// Scalar-ballot triangular matvec q_u = qc @ U_inv (0 ds_bpermute in the 32-step loop!)
template <int FMT>
__device__ __forceinline__ float matvec_q_uinv_32(
    int ic,
    uint32_t valid_mask,
    const float s_uinv[32][33],
    int lane
) {
    const uint32_t m0 = wave32_ballot((ic & 1) != 0);
    const uint32_t m1 = wave32_ballot((ic & 2) != 0);
    uint32_t m2 = 0u, m3 = 0u;
    if constexpr (FMT == 1) {
        m2 = wave32_ballot((ic & 4) != 0);
        m3 = wave32_ballot((ic & 8) != 0);
    }
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        float qk = 0.0f;
        if ((valid_mask >> k) & 1u) {
            int ik = (int)((m0 >> k) & 1u) | ((int)((m1 >> k) & 1u) << 1);
            if constexpr (FMT == 1) {
                ik |= ((int)((m2 >> k) & 1u) << 2) | ((int)((m3 >> k) & 1u) << 3);
            }
            qk = decode_elem<FMT>(ik);
        }
        acc = fmaf(qk, s_uinv[k][lane], acc);
    }
    return acc;
}

template <int FMT>
__device__ __forceinline__ void matvec_q_uinv_64(
    int ic0,
    int ic1,
    uint32_t vm0,
    uint32_t vm1,
    const float s_uinv[64][65],
    int lane,
    float& out0,
    float& out1
) {
    const uint32_t a0 = wave32_ballot((ic0 & 1) != 0);
    const uint32_t a1 = wave32_ballot((ic0 & 2) != 0);
    const uint32_t b0 = wave32_ballot((ic1 & 1) != 0);
    const uint32_t b1 = wave32_ballot((ic1 & 2) != 0);
    uint32_t a2 = 0u, a3 = 0u, b2 = 0u, b3 = 0u;
    if constexpr (FMT == 1) {
        a2 = wave32_ballot((ic0 & 4) != 0);
        a3 = wave32_ballot((ic0 & 8) != 0);
        b2 = wave32_ballot((ic1 & 4) != 0);
        b3 = wave32_ballot((ic1 & 8) != 0);
    }
    float r0 = 0.0f, r1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        float qk0 = 0.0f;
        if ((vm0 >> k) & 1u) {
            int ik0 = (int)((a0 >> k) & 1u) | ((int)((a1 >> k) & 1u) << 1);
            if constexpr (FMT == 1) ik0 |= ((int)((a2 >> k) & 1u) << 2) | ((int)((a3 >> k) & 1u) << 3);
            qk0 = decode_elem<FMT>(ik0);
        }
        float qk1 = 0.0f;
        if ((vm1 >> k) & 1u) {
            int ik1 = (int)((b0 >> k) & 1u) | ((int)((b1 >> k) & 1u) << 1);
            if constexpr (FMT == 1) ik1 |= ((int)((b2 >> k) & 1u) << 2) | ((int)((b3 >> k) & 1u) << 3);
            qk1 = decode_elem<FMT>(ik1);
        }
        r0 = fmaf(qk0, s_uinv[k][lane], r0);
        r1 = fmaf(qk0, s_uinv[k][lane + 32], r1);
        r1 = fmaf(qk1, s_uinv[k + 32][lane + 32], r1);
    }
    out0 = r0;
    out1 = r1;
}

// ===========================================================================
// KERNEL 1: Unified Fused Multi-Ratio Lloyd-Max RTN Encoder
//   - Exact FP16 fixed-point early exit + 4-slot fixed-point cache (bit-exact!)
//   - PACK_OUT=0: writes unpacked q_out (+ optional w_deq)
//   - PACK_OUT=1: writes directly bit-packed q_pack + 64-bucket FP64 SNR
//   - HAS_H=1:    diagonal-Hessian weighted objective sum_j h_j (w_j - d q_j)^2
//   - G in {32, 64} (1 Wave32 per group; G=64 holds 2 elements/lane)
// ===========================================================================
template <int FMT, int G, int W_DTYPE, bool PACK_OUT, bool WRITE_DEQ, bool HAS_H, bool Q2_SIGNED>
__global__ void prime_rtn_quant_kernel(
    const void*   __restrict__ w_ptr,
    const float*  __restrict__ h_diag_ptr, // [n_experts, pcols] if HAS_H else nullptr
    uint8_t*      __restrict__ q_out,      // unpacked or bit-packed
    __half*       __restrict__ d_out,      // [rows, n_groups]
    float*        __restrict__ w_deq,      // [rows, pcols] if WRITE_DEQ else nullptr
    double*       __restrict__ snr_buckets,// [128] (64 pairs of sig_sq, err_sq) if PACK_OUT else nullptr
    int64_t rows,
    int pcols,
    int cols_real,
    int n_groups,
    int rows_per_expert
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t blk = (int64_t)blockIdx.x * 8 + wave;
    const int64_t total_blks = rows * (int64_t)n_groups;

    double wave_sig = 0.0;
    double wave_err = 0.0;

    if (blk < total_blks) {
        const int64_t r = blk / n_groups;
        const int gi = (int)(blk - r * n_groups);
        const int col0 = gi * G + lane;
        const int64_t base_idx = r * (int64_t)pcols + col0;

        const bool v0 = (col0 < cols_real);
        const float w0 = v0 ? load_w<W_DTYPE>(w_ptr, base_idx) : 0.0f;
        float h0 = 1.0f;
        if constexpr (HAS_H) {
            const int64_t e_idx = r / rows_per_expert;
            h0 = v0 ? h_diag_ptr[e_idx * (int64_t)pcols + col0] : 0.0f;
        }

        float w1 = 0.0f;
        float h1 = 1.0f;
        bool v1 = false;
        if constexpr (G == 64) {
            const int col1 = col0 + 32;
            v1 = (col1 < cols_real);
            w1 = v1 ? load_w<W_DTYPE>(w_ptr, base_idx + 32) : 0.0f;
            if constexpr (HAS_H) {
                const int64_t e_idx = r / rows_per_expert;
                h1 = v1 ? h_diag_ptr[e_idx * (int64_t)pcols + col1] : 0.0f;
            }
        }

        float mx_local = fabsf(w0);
        if constexpr (G == 64) {
            mx_local = fmaxf(mx_local, fabsf(w1));
        }
        const float mx = wave32_max(mx_local);
        const bool nz = (mx > 0.0f);

        float best_dc = 0.0f;
        int best_i0 = zero_index<FMT>();
        int best_i1 = zero_index<FMT>();
        float best_q0 = 0.0f;
        float best_q1 = 0.0f;

        if (nz) {
            const float mx_clamped = fmaxf(mx, 1e-8f);
            float best_err = 1e38f;
            // 4-slot fixed-point cache (scalar across wave; mathematically exact deduplication!)
            float fp0 = 0.0f, fp1 = 0.0f, fp2 = 0.0f, fp3 = 0.0f;
            constexpr int NC = num_cands<FMT>();

            #pragma unroll 1
            for (int ci = 0; ci < NC; ++ci) {
                const float alpha = get_alpha<FMT>(ci);
                const float s_cand = (alpha >= 0.0f) ? 1.0f : -1.0f;
                float dc = round_f16(mx_clamped * alpha);

                bool already_done = false;
                bool converged = false;
                int ic0 = zero_index<FMT>();
                int ic1 = zero_index<FMT>();
                float qc0 = 0.0f, qc1 = 0.0f;

                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    if (dc != 0.0f && (dc == fp0 || dc == fp1 || dc == fp2 || dc == fp3)) {
                        already_done = true;
                        break;
                    }
                    const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
                    qc0 = 0.0f;
                    ic0 = zero_index<FMT>();
                    if (v0) ic0 = quant_elem<FMT>(w0 * inv, qc0);
                    float nm_l = HAS_H ? (h0 * w0 * qc0) : (w0 * qc0);
                    float dn_l = HAS_H ? (h0 * qc0 * qc0) : (qc0 * qc0);
                    if constexpr (G == 64) {
                        qc1 = 0.0f;
                        ic1 = zero_index<FMT>();
                        if (v1) ic1 = quant_elem<FMT>(w1 * inv, qc1);
                        nm_l += HAS_H ? (h1 * w1 * qc1) : (w1 * qc1);
                        dn_l += HAS_H ? (h1 * qc1 * qc1) : (qc1 * qc1);
                    }
                    const float nm = wave32_sum(nm_l);
                    const float dn = fmaxf(wave32_sum(dn_l), 1e-8f);
                    const float dc_next = round_f16(s_cand * fmaxf((nm / dn) * s_cand, 1e-7f));
                    if (dc_next == dc) {
                        converged = true;
                        if (dc != 0.0f) {
                            fp3 = fp2; fp2 = fp1; fp1 = fp0; fp0 = dc;
                        }
                        break;
                    }
                    dc = dc_next;
                }

                if (already_done) continue;
                if (!converged) {
                    if (dc != 0.0f && (dc == fp0 || dc == fp1 || dc == fp2 || dc == fp3)) continue;
                    const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
                    qc0 = 0.0f;
                    ic0 = zero_index<FMT>();
                    if (v0) ic0 = quant_elem<FMT>(w0 * inv, qc0);
                    if constexpr (G == 64) {
                        qc1 = 0.0f;
                        ic1 = zero_index<FMT>();
                        if (v1) ic1 = quant_elem<FMT>(w1 * inv, qc1);
                    }
                }

                const float d0 = w0 - dc * qc0;
                float err_l = HAS_H ? (h0 * d0 * d0) : (d0 * d0);
                if constexpr (G == 64) {
                    const float d1 = w1 - dc * qc1;
                    err_l += HAS_H ? (h1 * d1 * d1) : (d1 * d1);
                }
                const float err = wave32_sum(err_l);
                if (err < best_err) {
                    best_err = err;
                    best_dc = dc;
                    best_i0 = ic0;
                    best_q0 = qc0;
                    if constexpr (G == 64) {
                        best_i1 = ic1;
                        best_q1 = qc1;
                    }
                }
            }
        }

        if (lane == 0) {
            d_out[blk] = __float2half(best_dc);
        }

        if constexpr (PACK_OUT) {
            const float deq0 = (nz && v0) ? (best_dc * best_q0) : 0.0f;
            float my_sig = v0 ? (w0 * w0) : 0.0f;
            float my_err = v0 ? ((w0 - deq0) * (w0 - deq0)) : 0.0f;
            if constexpr (G == 64) {
                const float deq1 = (nz && v1) ? (best_dc * best_q1) : 0.0f;
                my_sig += v1 ? (w1 * w1) : 0.0f;
                my_err += v1 ? ((w1 - deq1) * (w1 - deq1)) : 0.0f;
            }
            wave_sig = (double)wave32_sum(my_sig);
            wave_err = (double)wave32_sum(my_err);

            if constexpr (FMT == 0 || FMT == 2) {
                // 2-bit: 4 crumbs per byte -> 8 bytes per G=32 block
                const int b0 = best_i0 & 3;
                const int b1 = __shfl_down(b0, 1, 32);
                const int b2 = __shfl_down(b0, 2, 32);
                const int b3 = __shfl_down(b0, 3, 32);
                if ((lane & 3) == 0) {
                    q_out[blk * 8 + (lane >> 2)] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
                }
            } else {
                // 4-bit: 2 nibbles per byte -> 16 bytes (G=32) or 32 bytes (G=64)
                const int lo0 = best_i0 & 15;
                const int hi0 = __shfl_down(lo0, 1, 32);
                if ((lane & 1) == 0) {
                    q_out[blk * (G >> 1) + (lane >> 1)] = (uint8_t)(lo0 | (hi0 << 4));
                }
                if constexpr (G == 64) {
                    const int lo1 = best_i1 & 15;
                    const int hi1 = __shfl_down(lo1, 1, 32);
                    if ((lane & 1) == 0) {
                        q_out[blk * 32 + 16 + (lane >> 1)] = (uint8_t)(lo1 | (hi1 << 4));
                    }
                }
            }
        } else {
            if constexpr (FMT == 2 && Q2_SIGNED) {
                reinterpret_cast<int8_t*>(q_out)[base_idx] = (int8_t)(best_i0 - 2);
            } else {
                q_out[base_idx] = (uint8_t)best_i0;
            }
            if constexpr (G == 64) {
                q_out[base_idx + 32] = (uint8_t)best_i1;
            }
            if constexpr (WRITE_DEQ) {
                w_deq[base_idx] = (nz && v0) ? (best_dc * best_q0) : 0.0f;
                if constexpr (G == 64) {
                    w_deq[base_idx + 32] = (nz && v1) ? (best_dc * best_q1) : 0.0f;
                }
            }
        }
    }

    if constexpr (PACK_OUT) {
        __shared__ double s_sig[8];
        __shared__ double s_err[8];
        if (lane == 0) {
            s_sig[wave] = wave_sig;
            s_err[wave] = wave_err;
        }
        __syncthreads();
        if (tid == 0) {
            double bs = 0.0, be = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                bs += s_sig[w];
                be += s_err[w];
            }
            const int bucket = blockIdx.x & 63;
            atomicAdd_f64(&snr_buckets[bucket * 2 + 0], bs);
            atomicAdd_f64(&snr_buckets[bucket * 2 + 1], be);
        }
    }
}

// ===========================================================================
// KERNEL 2: Fused Schur-Metric Cholesky-GPTQ Group Solver (G=32 and G=64)
//   Replaces:
//     (A) 28-candidate Schur-complement metric scale search (ballot + FP cache)
//     (B) 32/64-step sequential Cholesky error-feedback sweep in registers
//     (C) Closed-form Pass-2 Schur scale polish + monotonic err2 < err1 gate
// ===========================================================================
template <int FMT, int G>
__global__ void prime_gptq_group_kernel(
    const float* __restrict__ w_sb,      // [rows, w_stride]
    const float* __restrict__ u_chol,    // [pcols, u_stride]
    const float* __restrict__ u_inv_g,   // [G, G] contiguous upper-triangular
    uint8_t*     __restrict__ q_out,     // [rows, pcols]
    __half*      __restrict__ d_out,     // [rows, n_groups]
    float*       __restrict__ err_sb,    // [rows, err_stride]
    int64_t rows,
    int pcols,
    int cols_real,
    int n_groups,
    int w_stride,
    int u_stride,
    int err_stride,
    int ga,
    int g0,
    int gi
) {
    __shared__ float s_u[G][G + 1];
    __shared__ float s_uinv[G][G + 1];

    const int tid = threadIdx.x;
    for (int idx = tid; idx < G * G; idx += blockDim.x) {
        const int r_u = idx / G;
        const int c_u = idx - r_u * G;
        s_u[r_u][c_u] = (r_u <= c_u) ? u_chol[(int64_t)(ga + r_u) * u_stride + (ga + c_u)] : 0.0f;
        s_uinv[r_u][c_u] = (r_u <= c_u) ? u_inv_g[r_u * G + c_u] : 0.0f;
    }
    __syncthreads();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t r = (int64_t)blockIdx.x * 8 + wave;
    if (r >= rows) return;

    const float* w_row = w_sb + r * (int64_t)w_stride + g0;

    if constexpr (G == 32) {
        const bool v0 = (ga + lane) < cols_real;
        const uint32_t valid_mask = wave32_ballot(v0);
        const float w0 = w_row[lane];
        const float mx = wave32_max(fabsf(w0));
        const bool nz = (mx > 0.0f);

        // Precompute w_u = w_g0 @ U_inv (exact upper-triangular row-matvec)
        float w_u = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float wk = __shfl(w0, k, 32);
            w_u = fmaf(wk, s_uinv[k][lane], w_u);
        }

        // Phase A: 28-candidate exact Schur-metric scale search (scalar ballot + exact FP cache)
        float d1_f = 0.0f;
        if (nz) {
            const float mx_clamped = fmaxf(mx, 1e-8f);
            float best_err = 1e38f;
            float fp0 = 0.0f, fp1 = 0.0f, fp2 = 0.0f, fp3 = 0.0f;
            constexpr int NC = num_cands<FMT>();

            #pragma unroll 1
            for (int ci = 0; ci < NC; ++ci) {
                const float alpha = get_alpha<FMT>(ci);
                const float s_cand = (alpha >= 0.0f) ? 1.0f : -1.0f;
                float dc = round_f16(mx_clamped * alpha);

                bool already_done = false;
                bool converged = false;
                float q_u = 0.0f;

                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    if (dc != 0.0f && (dc == fp0 || dc == fp1 || dc == fp2 || dc == fp3)) {
                        already_done = true;
                        break;
                    }
                    const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
                    float qc_unused = 0.0f;
                    int ic = zero_index<FMT>();
                    if (v0) ic = quant_elem<FMT>(w0 * inv, qc_unused);
                    q_u = matvec_q_uinv_32<FMT>(ic, valid_mask, s_uinv, lane);
                    const float num = wave32_sum(w_u * q_u);
                    const float den = fmaxf(wave32_sum(q_u * q_u), 1e-8f);
                    const float dc_next = round_f16(s_cand * fmaxf((num / den) * s_cand, 1e-7f));
                    if (dc_next == dc) {
                        converged = true;
                        if (dc != 0.0f) {
                            fp3 = fp2; fp2 = fp1; fp1 = fp0; fp0 = dc;
                        }
                        break;
                    }
                    dc = dc_next;
                }

                if (already_done) continue;
                if (!converged) {
                    if (dc != 0.0f && (dc == fp0 || dc == fp1 || dc == fp2 || dc == fp3)) continue;
                    const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
                    float qc_unused = 0.0f;
                    int ic = zero_index<FMT>();
                    if (v0) ic = quant_elem<FMT>(w0 * inv, qc_unused);
                    q_u = matvec_q_uinv_32<FMT>(ic, valid_mask, s_uinv, lane);
                }

                const float diff_u = w_u - dc * q_u;
                const float err_c = wave32_sum(diff_u * diff_u);
                if (err_c < best_err) {
                    best_err = err_c;
                    d1_f = dc;
                }
            }
        }

        // Phase B: 32-step sequential Cholesky column error-feedback sweep in registers
        float w_cur = w0;
        int my_idx = zero_index<FMT>();
        const float inv_d1 = (fabsf(d1_f) > 1e-8f) ? (1.0f / d1_f) : 0.0f;

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float col_j = __shfl(w_cur, j, 32);
            int ij = zero_index<FMT>();
            float qj = 0.0f;
            if ((ga + j) < cols_real && nz) {
                ij = quant_elem<FMT>(col_j * inv_d1, qj);
            }
            if (lane == j) {
                my_idx = ij;
            }
            if (j + 1 < 32) {
                const float ujj = fmaxf(s_u[j][j], 1e-7f);
                const float ej = (col_j - d1_f * qj) / ujj;
                if (lane > j) {
                    w_cur = fmaf(-ej, s_u[j][lane], w_cur);
                }
            }
        }

        // Phase C: Exact Pass-2 closed-form Schur scale polish + monotonic gate
        const uint32_t nz_valid_mask = nz ? valid_mask : 0u;
        const float q_u1 = matvec_q_uinv_32<FMT>(my_idx, nz_valid_mask, s_uinv, lane);
        const float num_p = wave32_sum(w_u * q_u1);
        const float den_p = wave32_sum(q_u1 * q_u1);
        float d2_f = d1_f;
        if (den_p > 1e-8f) {
            const float d_prop = num_p / den_p;
            if ((d_prop * d1_f) > 0.0f) {
                const float d1_safe = (fabsf(d1_f) > 1e-8f) ? d1_f : 1.0f;
                const float ratio = fminf(fmaxf(d_prop / d1_safe, 0.70f), 1.40f);
                d2_f = round_f16(d1_f * ratio);
            }
        }

        const float e1 = w_u - d1_f * q_u1;
        const float e2 = w_u - d2_f * q_u1;
        const float loss1 = wave32_sum(e1 * e1);
        const float loss2 = wave32_sum(e2 * e2);
        const bool use2 = (loss2 < loss1);
        const float d_best = use2 ? d2_f : d1_f;
        const float err_best = use2 ? e2 : e1;

        q_out[r * (int64_t)pcols + (ga + lane)] = (uint8_t)my_idx;
        if (lane == 0) {
            d_out[r * (int64_t)n_groups + gi] = __float2half(d_best);
        }
        err_sb[r * (int64_t)err_stride + (g0 + lane)] = err_best;
    } else {
        // G == 64: 2 elements per lane (lane, lane + 32), using fast register __shfl + exact FP cache
        const bool v0 = (ga + lane) < cols_real;
        const bool v1 = (ga + lane + 32) < cols_real;
        const float w0 = w_row[lane];
        const float w1 = w_row[lane + 32];
        const float mx = wave32_max(fmaxf(fabsf(w0), fabsf(w1)));
        const bool nz = (mx > 0.0f);

        float w_u0 = 0.0f, w_u1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float wk0 = __shfl(w0, k, 32);
            const float wk1 = __shfl(w1, k, 32);
            w_u0 = fmaf(wk0, s_uinv[k][lane], w_u0);
            w_u1 = fmaf(wk0, s_uinv[k][lane + 32], w_u1);
            w_u1 = fmaf(wk1, s_uinv[k + 32][lane + 32], w_u1);
        }

        float d1_f = 0.0f;
        if (nz) {
            const float mx_clamped = fmaxf(mx, 1e-8f);
            float best_err = 1e38f;
            float fp0 = 0.0f, fp1 = 0.0f, fp2 = 0.0f, fp3 = 0.0f;
            constexpr int NC = num_cands<FMT>();

            #pragma unroll 1
            for (int ci = 0; ci < NC; ++ci) {
                const float alpha = get_alpha<FMT>(ci);
                const float s_cand = (alpha >= 0.0f) ? 1.0f : -1.0f;
                float dc = round_f16(mx_clamped * alpha);

                bool already_done = false;
                bool converged = false;
                float qu0 = 0.0f, qu1 = 0.0f;

                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    if (dc != 0.0f && (dc == fp0 || dc == fp1 || dc == fp2 || dc == fp3)) {
                        already_done = true;
                        break;
                    }
                    const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
                    float qc0 = 0.0f, qc1 = 0.0f;
                    if (v0) quant_elem<FMT>(w0 * inv, qc0);
                    if (v1) quant_elem<FMT>(w1 * inv, qc1);
                    qu0 = 0.0f; qu1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        const float qk0 = __shfl(qc0, k, 32);
                        const float qk1 = __shfl(qc1, k, 32);
                        qu0 = fmaf(qk0, s_uinv[k][lane], qu0);
                        qu1 = fmaf(qk0, s_uinv[k][lane + 32], qu1);
                        qu1 = fmaf(qk1, s_uinv[k + 32][lane + 32], qu1);
                    }
                    const float num = wave32_sum(w_u0 * qu0 + w_u1 * qu1);
                    const float den = fmaxf(wave32_sum(qu0 * qu0 + qu1 * qu1), 1e-8f);
                    const float dc_next = round_f16(s_cand * fmaxf((num / den) * s_cand, 1e-7f));
                    if (dc_next == dc) {
                        converged = true;
                        if (dc != 0.0f) {
                            fp3 = fp2; fp2 = fp1; fp1 = fp0; fp0 = dc;
                        }
                        break;
                    }
                    dc = dc_next;
                }

                if (already_done) continue;
                if (!converged) {
                    if (dc != 0.0f && (dc == fp0 || dc == fp1 || dc == fp2 || dc == fp3)) continue;
                    const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
                    float qc0 = 0.0f, qc1 = 0.0f;
                    if (v0) quant_elem<FMT>(w0 * inv, qc0);
                    if (v1) quant_elem<FMT>(w1 * inv, qc1);
                    qu0 = 0.0f; qu1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        const float qk0 = __shfl(qc0, k, 32);
                        const float qk1 = __shfl(qc1, k, 32);
                        qu0 = fmaf(qk0, s_uinv[k][lane], qu0);
                        qu1 = fmaf(qk0, s_uinv[k][lane + 32], qu1);
                        qu1 = fmaf(qk1, s_uinv[k + 32][lane + 32], qu1);
                    }
                }

                const float du0 = w_u0 - dc * qu0;
                const float du1 = w_u1 - dc * qu1;
                const float err_c = wave32_sum(du0 * du0 + du1 * du1);
                if (err_c < best_err) {
                    best_err = err_c;
                    d1_f = dc;
                }
            }
        }

        float wc0 = w0, wc1 = w1;
        int mi0 = zero_index<FMT>(), mi1 = zero_index<FMT>();
        float mq0 = 0.0f, mq1 = 0.0f;
        const float inv_d1 = (fabsf(d1_f) > 1e-8f) ? (1.0f / d1_f) : 0.0f;

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float col_j = __shfl(wc0, j, 32);
            int ij = zero_index<FMT>();
            float qj = 0.0f;
            if ((ga + j) < cols_real && nz) {
                ij = quant_elem<FMT>(col_j * inv_d1, qj);
            }
            if (lane == j) { mi0 = ij; mq0 = qj; }
            const float ujj = fmaxf(s_u[j][j], 1e-7f);
            const float ej = (col_j - d1_f * qj) / ujj;
            if (lane > j) wc0 = fmaf(-ej, s_u[j][lane], wc0);
            wc1 = fmaf(-ej, s_u[j][lane + 32], wc1);
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int jg = j + 32;
            const float col_j = __shfl(wc1, j, 32);
            int ij = zero_index<FMT>();
            float qj = 0.0f;
            if ((ga + jg) < cols_real && nz) {
                ij = quant_elem<FMT>(col_j * inv_d1, qj);
            }
            if (lane == j) { mi1 = ij; mq1 = qj; }
            if (jg + 1 < 64) {
                const float ujj = fmaxf(s_u[jg][jg], 1e-7f);
                const float ej = (col_j - d1_f * qj) / ujj;
                if (lane > j) wc1 = fmaf(-ej, s_u[jg][lane + 32], wc1);
            }
        }

        float qu0 = 0.0f, qu1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float qk0 = __shfl(mq0, k, 32);
            const float qk1 = __shfl(mq1, k, 32);
            qu0 = fmaf(qk0, s_uinv[k][lane], qu0);
            qu1 = fmaf(qk0, s_uinv[k][lane + 32], qu1);
            qu1 = fmaf(qk1, s_uinv[k + 32][lane + 32], qu1);
        }
        const float num_p = wave32_sum(w_u0 * qu0 + w_u1 * qu1);
        const float den_p = wave32_sum(qu0 * qu0 + qu1 * qu1);
        float d2_f = d1_f;
        if (den_p > 1e-8f) {
            const float d_prop = num_p / den_p;
            if ((d_prop * d1_f) > 0.0f) {
                const float d1_safe = (fabsf(d1_f) > 1e-8f) ? d1_f : 1.0f;
                const float ratio = fminf(fmaxf(d_prop / d1_safe, 0.70f), 1.40f);
                d2_f = round_f16(d1_f * ratio);
            }
        }
        const float e1_0 = w_u0 - d1_f * qu0, e1_1 = w_u1 - d1_f * qu1;
        const float e2_0 = w_u0 - d2_f * qu0, e2_1 = w_u1 - d2_f * qu1;
        const float loss1 = wave32_sum(e1_0 * e1_0 + e1_1 * e1_1);
        const float loss2 = wave32_sum(e2_0 * e2_0 + e2_1 * e2_1);
        const bool use2 = (loss2 < loss1);
        const float d_best = use2 ? d2_f : d1_f;

        q_out[r * (int64_t)pcols + (ga + lane)]      = (uint8_t)mi0;
        q_out[r * (int64_t)pcols + (ga + lane + 32)] = (uint8_t)mi1;
        if (lane == 0) {
            d_out[r * (int64_t)n_groups + gi] = __float2half(d_best);
        }
        err_sb[r * (int64_t)err_stride + (g0 + lane)]      = use2 ? e2_0 : e1_0;
        err_sb[r * (int64_t)err_stride + (g0 + lane + 32)] = use2 ? e2_1 : e1_1;
    }
}

// ===========================================================================
// KERNEL 3: Fast Coalesced Unpacked Dequantizer (0 int64 index blowup)
// ===========================================================================
template <int FMT, int G, bool Q2_SIGNED>
__global__ void prime_dequant_unpacked_kernel(
    const uint8_t* __restrict__ q_in,
    const __half*  __restrict__ d_in,
    float*         __restrict__ w_out,
    int64_t rows,
    int pcols,
    int cols_real,
    int n_groups
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = rows * (int64_t)pcols;
    if (idx >= total) return;
    const int col = (int)(idx % pcols);
    if (col >= cols_real) {
        w_out[idx] = 0.0f;
        return;
    }
    const int64_t r = idx / pcols;
    const int gi = col / G;
    const float sc = __half2float(d_in[r * (int64_t)n_groups + gi]);
    float qv;
    if constexpr (FMT == 2 && Q2_SIGNED) {
        qv = (float)reinterpret_cast<const int8_t*>(q_in)[idx];
    } else {
        qv = decode_elem<FMT>((int)q_in[idx]);
    }
    w_out[idx] = sc * qv;
}

// ===========================================================================
// KERNEL 4: Fast Coalesced GPU Bit-Packer (P2/Q2 -> 4/byte, P4 -> 2/byte)
// ===========================================================================
template <int FMT, bool Q2_SIGNED>
__global__ void prime_pack_u8_kernel(
    const uint8_t* __restrict__ q_in,
    uint8_t*       __restrict__ q_pack,
    int64_t n_out_bytes
) {
    const int64_t oi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= n_out_bytes) return;
    if constexpr (FMT == 1) {
        const int64_t base = oi << 1;
        const uint8_t lo = q_in[base + 0] & 0x0Fu;
        const uint8_t hi = q_in[base + 1] & 0x0Fu;
        q_pack[oi] = (uint8_t)(lo | (hi << 4));
    } else if constexpr (FMT == 2 && Q2_SIGNED) {
        const int8_t* qi = reinterpret_cast<const int8_t*>(q_in);
        const int64_t base = oi << 2;
        const uint8_t b0 = (uint8_t)((qi[base + 0] + 2) & 3);
        const uint8_t b1 = (uint8_t)((qi[base + 1] + 2) & 3);
        const uint8_t b2 = (uint8_t)((qi[base + 2] + 2) & 3);
        const uint8_t b3 = (uint8_t)((qi[base + 3] + 2) & 3);
        q_pack[oi] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
    } else {
        const int64_t base = oi << 2;
        const uint8_t b0 = q_in[base + 0] & 3u;
        const uint8_t b1 = q_in[base + 1] & 3u;
        const uint8_t b2 = q_in[base + 2] & 3u;
        const uint8_t b3 = q_in[base + 3] & 3u;
        q_pack[oi] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
    }
}

// ===========================================================================
// KERNEL 5: Fused QAT-STE Live Quantizer (4-cand x 2-iter signed ±d in registers)
//   Replaces PrimeQATLinear._quant_ste eager PyTorch loop during QAT forward!
// ===========================================================================
template <int FMT, int G>
__global__ void prime_qat_ste_kernel(
    const float* __restrict__ w_in,
    float*       __restrict__ w_out,
    int64_t total_blks
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t blk = (int64_t)blockIdx.x * 8 + wave;
    if (blk >= total_blks) return;

    const int64_t base = blk * (int64_t)G + lane;
    const float w0 = w_in[base];
    float w1 = 0.0f;
    if constexpr (G == 64) w1 = w_in[base + 32];

    float mx_l = fabsf(w0);
    if constexpr (G == 64) mx_l = fmaxf(mx_l, fabsf(w1));
    const float mx = fmaxf(wave32_max(mx_l), 1e-8f);
    constexpr float INV_MAX_NEG = (FMT == 0) ? (1.0f / 23.0f) : ((FMT == 1) ? (1.0f / 127.0f) : 0.5f);
    const float init_alphas[4] = { INV_MAX_NEG, -INV_MAX_NEG, 0.88f * INV_MAX_NEG, -0.88f * INV_MAX_NEG };

    float best_err = 1e38f;
    float best_w0 = 0.0f, best_w1 = 0.0f;

    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const float s_c = (init_alphas[ci] >= 0.0f) ? 1.0f : -1.0f;
        float dc = round_f16(mx * init_alphas[ci]);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
            float qc0 = 0.0f;
            quant_elem<FMT>(w0 * inv, qc0);
            float nm_l = w0 * qc0;
            float dn_l = qc0 * qc0;
            if constexpr (G == 64) {
                float qc1 = 0.0f;
                quant_elem<FMT>(w1 * inv, qc1);
                nm_l += w1 * qc1;
                dn_l += qc1 * qc1;
            }
            const float nm = wave32_sum(nm_l);
            const float dn = fmaxf(wave32_sum(dn_l), 1e-8f);
            dc = round_f16(s_c * fmaxf((nm / dn) * s_c, 1e-7f));
        }
        const float inv = (fabsf(dc) > 1e-8f) ? (1.0f / dc) : 0.0f;
        float qc0 = 0.0f, qc1 = 0.0f;
        quant_elem<FMT>(w0 * inv, qc0);
        const float dq0 = dc * qc0;
        const float d0 = w0 - dq0;
        float err_l = d0 * d0;
        float dq1 = 0.0f;
        if constexpr (G == 64) {
            quant_elem<FMT>(w1 * inv, qc1);
            dq1 = dc * qc1;
            const float d1 = w1 - dq1;
            err_l += d1 * d1;
        }
        const float err = wave32_sum(err_l);
        if (err < best_err) {
            best_err = err;
            best_w0 = dq0;
            best_w1 = dq1;
        }
    }
    w_out[base] = best_w0;
    if constexpr (G == 64) w_out[base + 32] = best_w1;
}

// ===========================================================================
// KERNEL 6: Fused Group-128 Dynamic INT8 Activation Sim (`sim_x_int8_group128`)
//   1 Wave32 = 1 group of 128 floats (4 floats/lane) -> 1-pass coalesced HBM!
// ===========================================================================
__global__ void sim_x_int8_g128_kernel(
    const float* __restrict__ x_in,
    float*       __restrict__ x_out,
    int64_t n_groups
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int64_t g = (int64_t)blockIdx.x * 8 + wave;
    if (g >= n_groups) return;

    const int64_t base = g * 128 + lane;
    const float v0 = x_in[base + 0];
    const float v1 = x_in[base + 32];
    const float v2 = x_in[base + 64];
    const float v3 = x_in[base + 96];

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = wave32_max(am);
    const float scale = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;

    x_out[base + 0]  = fminf(fmaxf(rintf(v0 * inv), -127.0f), 127.0f) * scale;
    x_out[base + 32] = fminf(fmaxf(rintf(v1 * inv), -127.0f), 127.0f) * scale;
    x_out[base + 64] = fminf(fmaxf(rintf(v2 * inv), -127.0f), 127.0f) * scale;
    x_out[base + 96] = fminf(fmaxf(rintf(v3 * inv), -127.0f), 127.0f) * scale;
}

// ===========================================================================
// C++ / PyBind Dispatchers
// ===========================================================================
static int get_w_dtype_code(const torch::Tensor& w) {
    if (w.scalar_type() == torch::kFloat32) return 0;
    if (w.scalar_type() == torch::kBFloat16) return 1;
    if (w.scalar_type() == torch::kFloat16) return 2;
    TORCH_CHECK(false, "prime_quant hip_quant expects float32, bfloat16, or float16 weights");
}

template <int FMT, int G, bool PACK_OUT, bool WRITE_DEQ, bool HAS_H, bool Q2_SIGNED>
static void launch_rtn_dtype(
    const torch::Tensor& w,
    const float* h_ptr,
    uint8_t* q_ptr,
    __half* d_ptr,
    float* w_deq_ptr,
    double* snr_ptr,
    int64_t rows, int pcols, int cols_real, int n_groups, int rows_per_expert,
    hipStream_t st
) {
    const int64_t total_blks = rows * (int64_t)n_groups;
    const int grid = (int)((total_blks + 7) / 8);
    if (grid <= 0) return;
    const int wd = get_w_dtype_code(w);
    if (wd == 0) {
        prime_rtn_quant_kernel<FMT, G, 0, PACK_OUT, WRITE_DEQ, HAS_H, Q2_SIGNED><<<grid, 256, 0, st>>>(
            w.data_ptr(), h_ptr, q_ptr, d_ptr, w_deq_ptr, snr_ptr, rows, pcols, cols_real, n_groups, rows_per_expert);
    } else if (wd == 1) {
        prime_rtn_quant_kernel<FMT, G, 1, PACK_OUT, WRITE_DEQ, HAS_H, Q2_SIGNED><<<grid, 256, 0, st>>>(
            w.data_ptr(), h_ptr, q_ptr, d_ptr, w_deq_ptr, snr_ptr, rows, pcols, cols_real, n_groups, rows_per_expert);
    } else {
        prime_rtn_quant_kernel<FMT, G, 2, PACK_OUT, WRITE_DEQ, HAS_H, Q2_SIGNED><<<grid, 256, 0, st>>>(
            w.data_ptr(), h_ptr, q_ptr, d_ptr, w_deq_ptr, snr_ptr, rows, pcols, cols_real, n_groups, rows_per_expert);
    }
}

std::vector<torch::Tensor> prime_rtn_quant_unpacked_hip(
    torch::Tensor w_in,
    int64_t cols_real,
    int64_t fmt_id,
    int64_t group_size,
    bool return_deq,
    bool q2_signed,
    c10::optional<torch::Tensor> h_diag_opt,
    int64_t rows_per_expert
) {
    TORCH_CHECK(w_in.is_cuda() && w_in.dim() == 2, "w_in must be 2D CUDA/HIP tensor");
    auto w = w_in.contiguous();
    const int64_t rows = w.size(0);
    const int pcols = (int)w.size(1);
    TORCH_CHECK(group_size == 32 || (group_size == 64 && fmt_id == 1), "Unsupported group_size for fmt");
    TORCH_CHECK(pcols % group_size == 0, "pcols must be divisible by group_size");
    const int n_groups = pcols / (int)group_size;

    const auto q_dtype = (fmt_id == 0) ? torch::kUInt8 : torch::kInt8;
    auto q_out = torch::empty({rows, pcols}, w.options().dtype(q_dtype));
    auto d_out = torch::empty({rows, n_groups}, w.options().dtype(torch::kFloat16));
    auto w_deq = return_deq ? torch::empty({rows, pcols}, w.options().dtype(torch::kFloat32)) : torch::empty({0}, w.options().dtype(torch::kFloat32));

    const bool has_h = h_diag_opt.has_value() && h_diag_opt->numel() > 0;
    torch::Tensor h_c;
    const float* h_ptr = nullptr;
    if (has_h) {
        h_c = h_diag_opt->to(w.device(), torch::kFloat32).contiguous();
        h_ptr = h_c.data_ptr<float>();
        TORCH_CHECK(rows_per_expert > 0, "rows_per_expert must be > 0 when h_diag is provided");
    }

    hipStream_t st = at::cuda::getCurrentCUDAStream();
    uint8_t* qp = reinterpret_cast<uint8_t*>(q_out.data_ptr());
    __half* dp = reinterpret_cast<__half*>(d_out.data_ptr());
    float* wp = return_deq ? w_deq.data_ptr<float>() : nullptr;

    #define DISPATCH_RTN(F, G, WD, HH, QS) \
        launch_rtn_dtype<F, G, false, WD, HH, QS>(w, h_ptr, qp, dp, wp, nullptr, rows, pcols, (int)cols_real, n_groups, (int)rows_per_expert, st)

    if (fmt_id == 0) {
        if (return_deq) {
            if (has_h) DISPATCH_RTN(0, 32, true, true, false);
            else       DISPATCH_RTN(0, 32, true, false, false);
        } else {
            if (has_h) DISPATCH_RTN(0, 32, false, true, false);
            else       DISPATCH_RTN(0, 32, false, false, false);
        }
    } else if (fmt_id == 1) {
        if (group_size == 32) {
            if (return_deq) {
                if (has_h) DISPATCH_RTN(1, 32, true, true, false);
                else       DISPATCH_RTN(1, 32, true, false, false);
            } else {
                if (has_h) DISPATCH_RTN(1, 32, false, true, false);
                else       DISPATCH_RTN(1, 32, false, false, false);
            }
        } else {
            if (return_deq) {
                if (has_h) DISPATCH_RTN(1, 64, true, true, false);
                else       DISPATCH_RTN(1, 64, true, false, false);
            } else {
                if (has_h) DISPATCH_RTN(1, 64, false, true, false);
                else       DISPATCH_RTN(1, 64, false, false, false);
            }
        }
    } else {
        if (return_deq) {
            if (q2_signed) {
                if (has_h) DISPATCH_RTN(2, 32, true, true, true);
                else       DISPATCH_RTN(2, 32, true, false, true);
            } else {
                if (has_h) DISPATCH_RTN(2, 32, true, true, false);
                else       DISPATCH_RTN(2, 32, true, false, false);
            }
        } else {
            if (q2_signed) {
                if (has_h) DISPATCH_RTN(2, 32, false, true, true);
                else       DISPATCH_RTN(2, 32, false, false, true);
            } else {
                if (has_h) DISPATCH_RTN(2, 32, false, true, false);
                else       DISPATCH_RTN(2, 32, false, false, false);
            }
        }
    }
    #undef DISPATCH_RTN

    return {q_out, d_out, w_deq};
}

std::vector<torch::Tensor> prime_rtn_quant_pack_snr_hip(
    torch::Tensor w_in,
    int64_t cols_real,
    int64_t fmt_id,
    int64_t group_size
) {
    TORCH_CHECK(w_in.is_cuda() && w_in.dim() == 2, "w_in must be 2D CUDA/HIP tensor");
    auto w = w_in.contiguous();
    const int64_t rows = w.size(0);
    const int pcols = (int)w.size(1);
    TORCH_CHECK(group_size == 32 || (group_size == 64 && fmt_id == 1), "Unsupported group_size for fmt");
    TORCH_CHECK(pcols % group_size == 0, "pcols must be divisible by group_size");
    const int n_groups = pcols / (int)group_size;
    const int pack_div = (fmt_id == 1) ? 2 : 4;

    auto q_pack = torch::empty({rows, pcols / pack_div}, w.options().dtype(torch::kUInt8));
    auto d_out = torch::empty({rows, n_groups}, w.options().dtype(torch::kFloat16));
    auto snr_buckets = torch::zeros({64, 2}, w.options().dtype(torch::kFloat64));

    hipStream_t st = at::cuda::getCurrentCUDAStream();
    uint8_t* qp = q_pack.data_ptr<uint8_t>();
    __half* dp = reinterpret_cast<__half*>(d_out.data_ptr());
    double* sp = snr_buckets.data_ptr<double>();

    if (fmt_id == 0) {
        launch_rtn_dtype<0, 32, true, false, false, false>(w, nullptr, qp, dp, nullptr, sp, rows, pcols, (int)cols_real, n_groups, 1, st);
    } else if (fmt_id == 1 && group_size == 32) {
        launch_rtn_dtype<1, 32, true, false, false, false>(w, nullptr, qp, dp, nullptr, sp, rows, pcols, (int)cols_real, n_groups, 1, st);
    } else if (fmt_id == 1 && group_size == 64) {
        launch_rtn_dtype<1, 64, true, false, false, false>(w, nullptr, qp, dp, nullptr, sp, rows, pcols, (int)cols_real, n_groups, 1, st);
    } else {
        launch_rtn_dtype<2, 32, true, false, false, false>(w, nullptr, qp, dp, nullptr, sp, rows, pcols, (int)cols_real, n_groups, 1, st);
    }

    auto snr_sum = snr_buckets.sum(0); // [2] float64: [sig_sq, err_sq]
    return {q_pack, d_out, snr_sum};
}

std::vector<torch::Tensor> prime_gptq_sweep_hip(
    torch::Tensor w_work_in,   // [rows, pcols] float32 (modified in place!)
    torch::Tensor u_chol_in,   // [pcols, pcols] float32 contiguous
    torch::Tensor u_inv_all_in,// [n_groups, G, G] float32 contiguous
    int64_t cols_real,
    int64_t fmt_id,
    int64_t group_size
) {
    TORCH_CHECK(w_work_in.is_cuda() && u_chol_in.is_cuda() && u_inv_all_in.is_cuda(), "All GPTQ tensors must be on GPU");
    auto w_work = w_work_in.contiguous();
    auto u_chol = u_chol_in.contiguous();
    auto u_inv_all = u_inv_all_in.contiguous();

    const int64_t rows = w_work.size(0);
    const int pcols = (int)w_work.size(1);
    const int G = (int)group_size;
    TORCH_CHECK(G == 32 || (G == 64 && fmt_id == 1), "Unsupported group_size for GPTQ sweep");
    const int n_groups = pcols / G;
    const int sb = std::max(G, (512 / G) * G);

    const auto q_dtype = (fmt_id == 0) ? torch::kUInt8 : torch::kInt8;
    auto q_out = torch::empty({rows, pcols}, w_work.options().dtype(q_dtype));
    auto d_out = torch::empty({rows, n_groups}, w_work.options().dtype(torch::kFloat16));
    auto err_buf = torch::empty({rows, sb}, w_work.options().dtype(torch::kFloat32));

    hipStream_t st = at::cuda::getCurrentCUDAStream();
    const int grid = (int)((rows + 7) / 8);
    const int u_stride = (int)u_chol.stride(0);
    const float* u_ptr = u_chol.data_ptr<float>();
    const float* uinv_base = u_inv_all.data_ptr<float>();
    uint8_t* q_ptr = reinterpret_cast<uint8_t*>(q_out.data_ptr());
    __half* d_ptr = reinterpret_cast<__half*>(d_out.data_ptr());

    for (int b1 = 0; b1 < pcols; b1 += sb) {
        const int b2 = std::min(b1 + sb, pcols);
        const int sb_len = b2 - b1;
        auto w_sb = w_work.narrow(1, b1, sb_len).clone();
        auto err_sb = err_buf.narrow(1, 0, sb_len);
        auto u_sb = u_chol.narrow(0, b1, sb_len).narrow(1, b1, sb_len);

        const int w_stride = (int)w_sb.stride(0);
        const int err_stride = (int)err_sb.stride(0);
        const float* w_sb_ptr = w_sb.data_ptr<float>();
        float* err_sb_ptr = err_sb.data_ptr<float>();

        for (int g0 = 0; g0 < sb_len; g0 += G) {
            const int g1 = g0 + G;
            const int ga = b1 + g0;
            const int gi = ga / G;
            const float* u_inv_g = uinv_base + (int64_t)gi * (G * G);

            if (fmt_id == 0) {
                prime_gptq_group_kernel<0, 32><<<grid, 256, 0, st>>>(
                    w_sb_ptr, u_ptr, u_inv_g, q_ptr, d_ptr, err_sb_ptr,
                    rows, pcols, (int)cols_real, n_groups, w_stride, u_stride, err_stride, ga, g0, gi);
            } else if (fmt_id == 1 && G == 32) {
                prime_gptq_group_kernel<1, 32><<<grid, 256, 0, st>>>(
                    w_sb_ptr, u_ptr, u_inv_g, q_ptr, d_ptr, err_sb_ptr,
                    rows, pcols, (int)cols_real, n_groups, w_stride, u_stride, err_stride, ga, g0, gi);
            } else if (fmt_id == 1 && G == 64) {
                prime_gptq_group_kernel<1, 64><<<grid, 256, 0, st>>>(
                    w_sb_ptr, u_ptr, u_inv_g, q_ptr, d_ptr, err_sb_ptr,
                    rows, pcols, (int)cols_real, n_groups, w_stride, u_stride, err_stride, ga, g0, gi);
            } else {
                prime_gptq_group_kernel<2, 32><<<grid, 256, 0, st>>>(
                    w_sb_ptr, u_ptr, u_inv_g, q_ptr, d_ptr, err_sb_ptr,
                    rows, pcols, (int)cols_real, n_groups, w_stride, u_stride, err_stride, ga, g0, gi);
            }

            if (g1 < sb_len) {
                auto dst = w_sb.narrow(1, g1, sb_len - g1);
                dst.addmm_(err_sb.narrow(1, g0, G), u_sb.narrow(0, g0, G).narrow(1, g1, sb_len - g1), 1.0, -1.0);
            }
        }

        if (b2 < pcols) {
            auto dst = w_work.narrow(1, b2, pcols - b2);
            dst.addmm_(err_sb, u_chol.narrow(0, b1, sb_len).narrow(1, b2, pcols - b2), 1.0, -1.0);
        }
    }

    return {q_out, d_out};
}

torch::Tensor prime_dequant_unpacked_hip(
    torch::Tensor q_in,
    torch::Tensor d_in,
    int64_t cols_real,
    int64_t fmt_id,
    int64_t group_size,
    bool q2_signed
) {
    TORCH_CHECK(q_in.is_cuda() && d_in.is_cuda(), "Tensors must be on GPU");
    auto q = q_in.contiguous();
    auto d = d_in.to(torch::kFloat16).contiguous();
    const int64_t rows = q.size(0);
    const int pcols = (int)q.size(1);
    const int n_groups = (int)d.size(1);
    auto out = torch::empty({rows, pcols}, q.options().dtype(torch::kFloat32));
    const int64_t total = rows * (int64_t)pcols;
    const int grid = (int)((total + 255) / 256);
    hipStream_t st = at::cuda::getCurrentCUDAStream();

    const uint8_t* qp = reinterpret_cast<const uint8_t*>(q.data_ptr());
    const __half* dp = reinterpret_cast<const __half*>(d.data_ptr());
    float* op = out.data_ptr<float>();

    if (fmt_id == 0) {
        prime_dequant_unpacked_kernel<0, 32, false><<<grid, 256, 0, st>>>(qp, dp, op, rows, pcols, (int)cols_real, n_groups);
    } else if (fmt_id == 1 && group_size == 32) {
        prime_dequant_unpacked_kernel<1, 32, false><<<grid, 256, 0, st>>>(qp, dp, op, rows, pcols, (int)cols_real, n_groups);
    } else if (fmt_id == 1 && group_size == 64) {
        prime_dequant_unpacked_kernel<1, 64, false><<<grid, 256, 0, st>>>(qp, dp, op, rows, pcols, (int)cols_real, n_groups);
    } else if (q2_signed) {
        prime_dequant_unpacked_kernel<2, 32, true><<<grid, 256, 0, st>>>(qp, dp, op, rows, pcols, (int)cols_real, n_groups);
    } else {
        prime_dequant_unpacked_kernel<2, 32, false><<<grid, 256, 0, st>>>(qp, dp, op, rows, pcols, (int)cols_real, n_groups);
    }
    return out;
}

torch::Tensor prime_pack_u8_hip(
    torch::Tensor q_in,
    int64_t fmt_id,
    bool q2_signed
) {
    TORCH_CHECK(q_in.is_cuda() && q_in.dim() == 2, "q_in must be 2D GPU tensor");
    auto q = q_in.contiguous();
    const int64_t rows = q.size(0);
    const int64_t pcols = q.size(1);
    const int64_t pack_div = (fmt_id == 1) ? 2 : 4;
    TORCH_CHECK(pcols % pack_div == 0, "pcols must be divisible by pack_div");
    auto out = torch::empty({rows, pcols / pack_div}, q.options().dtype(torch::kUInt8));
    const int64_t n_bytes = rows * (pcols / pack_div);
    const int grid = (int)((n_bytes + 255) / 256);
    hipStream_t st = at::cuda::getCurrentCUDAStream();

    const uint8_t* qp = reinterpret_cast<const uint8_t*>(q.data_ptr());
    uint8_t* op = out.data_ptr<uint8_t>();

    if (fmt_id == 1) {
        prime_pack_u8_kernel<1, false><<<grid, 256, 0, st>>>(qp, op, n_bytes);
    } else if (fmt_id == 2 && q2_signed) {
        prime_pack_u8_kernel<2, true><<<grid, 256, 0, st>>>(qp, op, n_bytes);
    } else {
        prime_pack_u8_kernel<0, false><<<grid, 256, 0, st>>>(qp, op, n_bytes);
    }
    return out;
}

torch::Tensor prime_qat_ste_hip(
    torch::Tensor w_in,
    int64_t fmt_id,
    int64_t group_size
) {
    TORCH_CHECK(w_in.is_cuda(), "w_in must be GPU tensor");
    auto w = w_in.to(torch::kFloat32).contiguous();
    const int64_t total_elems = w.numel();
    TORCH_CHECK(group_size == 32 || (group_size == 64 && fmt_id == 1), "Unsupported QAT group_size");
    TORCH_CHECK(total_elems % group_size == 0, "numel must be divisible by group_size");
    const int64_t total_blks = total_elems / group_size;
    auto out = torch::empty_like(w);
    const int grid = (int)((total_blks + 7) / 8);
    hipStream_t st = at::cuda::getCurrentCUDAStream();

    const float* wp = w.data_ptr<float>();
    float* op = out.data_ptr<float>();
    if (fmt_id == 0) {
        prime_qat_ste_kernel<0, 32><<<grid, 256, 0, st>>>(wp, op, total_blks);
    } else if (fmt_id == 1 && group_size == 32) {
        prime_qat_ste_kernel<1, 32><<<grid, 256, 0, st>>>(wp, op, total_blks);
    } else if (fmt_id == 1 && group_size == 64) {
        prime_qat_ste_kernel<1, 64><<<grid, 256, 0, st>>>(wp, op, total_blks);
    } else {
        prime_qat_ste_kernel<2, 32><<<grid, 256, 0, st>>>(wp, op, total_blks);
    }
    return out.view(w_in.sizes());
}

torch::Tensor sim_x_int8_g128_hip(torch::Tensor x_in) {
    TORCH_CHECK(x_in.is_cuda(), "x_in must be GPU tensor");
    auto x = x_in.to(torch::kFloat32).contiguous();
    const int64_t total_elems = x.numel();
    TORCH_CHECK(total_elems % 128 == 0, "numel must be divisible by 128");
    const int64_t n_groups = total_elems / 128;
    auto out = torch::empty_like(x);
    const int grid = (int)((n_groups + 7) / 8);
    hipStream_t st = at::cuda::getCurrentCUDAStream();
    sim_x_int8_g128_kernel<<<grid, 256, 0, st>>>(x.data_ptr<float>(), out.data_ptr<float>(), n_groups);
    return out.view(x_in.sizes());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prime_rtn_quant_unpacked_hip", &prime_rtn_quant_unpacked_hip);
    m.def("prime_rtn_quant_pack_snr_hip", &prime_rtn_quant_pack_snr_hip);
    m.def("prime_gptq_sweep_hip", &prime_gptq_sweep_hip);
    m.def("prime_dequant_unpacked_hip", &prime_dequant_unpacked_hip);
    m.def("prime_pack_u8_hip", &prime_pack_u8_hip);
    m.def("prime_qat_ste_hip", &prime_qat_ste_hip);
    m.def("sim_x_int8_g128_hip", &sim_x_int8_g128_hip);
}
"""

_EXT = None
_EXT_TRIED = False


def get_hip_quant_ext():
    """Lazy-compiles (once into `~/.cache/prime_quant_hip`) and returns the native HIP quantization extension."""
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    if os.environ.get("PRIME_QUANT_DISABLE_HIP_QUANT", "0") == "1":
        return None
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None):
        return None
    if shutil.which("hipcc") is None:
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        cache_dir = os.path.expanduser("~/.cache/prime_quant_hip")
        os.makedirs(cache_dir, exist_ok=True)
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "gfx1200").split(":")[0] or "gfx1200"
        _EXT = load_inline(
            name=f"prime_quant_hip_quant_{arch}_v3",
            cpp_sources="",
            cuda_sources=_HIP_QUANT_SOURCE,
            extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
            build_directory=cache_dir,
            verbose=False,
        )
    except Exception as exc:
        print(f"[prime_quant.hip_quant] fallback to PyTorch ({exc})", flush=True)
        _EXT = None
    return _EXT


def has_hip_quant() -> bool:
    return get_hip_quant_ext() is not None


def _is_gpu_device(device) -> bool:
    return torch.cuda.is_available() and str(device).startswith("cuda")


@torch.no_grad()
def quantize_pack_prime_fast(
    w2_pad: torch.Tensor,
    cols_real: int,
    fmt: str = "p4_0",
    group_size: int = 32,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    Fused data-free Quantize + Bit-Pack + Exact FP64 `(sig_sq, err_sq)` fast path.

    Streams in VRAM-capped GPU chunks when input matrices are large, keeping BF16/FP16 transfers
    half-width and returning CPU-resident packed `(q_pack, d_f16, sig_sq, err_sq)`.
    """
    assert fmt in FMT_TO_ID
    rows, pcols = w2_pad.shape
    assert pcols % group_size == 0
    fmt_id = FMT_TO_ID[fmt]
    pack_div = 2 if fmt == "p4_0" else 4
    n_groups = pcols // group_size

    ext = get_hip_quant_ext() if (_is_gpu_device(device) and (group_size == 32 or (group_size == 64 and fmt == "p4_0"))) else None
    if ext is None:
        from .codebooks import pack_p2_u8, pack_p4_u8, pack_q2_g32
        from .gptq import gptq_quantize_prime

        q_pack_cpu = torch.empty((rows, pcols // pack_div), dtype=torch.uint8, device="cpu")
        d_cpu = torch.empty((rows, n_groups), dtype=torch.float16, device="cpu")
        sig_sq, err_sq = 0.0, 0.0
        chunk_rows = 16384
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            q_c, d_c, w_deq = gptq_quantize_prime(
                w2_pad[r0:r1], cols_real, fmt=fmt, group_size=group_size, H_in=None, device=device
            )
            if fmt == "p2_0":
                qp = pack_p2_u8(q_c)
            elif fmt == "q2_0":
                qp = pack_q2_g32(q_c)
            else:
                qp = pack_p4_u8(q_c)
            q_pack_cpu[r0:r1].copy_(qp)
            d_cpu[r0:r1].copy_(d_c)
            w_ref = w2_pad[r0:r1, :cols_real].to(device=w_deq.device, dtype=torch.float32)
            sig_sq += float(w_ref.pow(2).sum().item())
            err_sq += float((w_ref - w_deq[:, :cols_real].float()).pow(2).sum().item())
            del w_ref, w_deq
        return q_pack_cpu, d_cpu, sig_sq, err_sq

    # Stream in chunks if total input tensor > ~256 MB so VRAM stays lean on 16 GB GPUs
    elem_bytes = w2_pad.element_size()
    max_chunk_rows = max(4096, int((256 * 1024 * 1024) // max(1, pcols * elem_bytes)))
    target_dtype = w2_pad.dtype if w2_pad.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
    if rows <= max_chunk_rows:
        w_dev = w2_pad if (w2_pad.is_cuda and w2_pad.dtype == target_dtype) else w2_pad.to(device=device, dtype=target_dtype)
        qp_dev, d_dev, snr_dev = ext.prime_rtn_quant_pack_snr_hip(w_dev, int(cols_real), int(fmt_id), int(group_size))
        snr_cpu = snr_dev.cpu()
        return qp_dev.cpu(), d_dev.cpu(), float(snr_cpu[0].item()), float(snr_cpu[1].item())

    q_pack_cpu = torch.empty((rows, pcols // pack_div), dtype=torch.uint8, device="cpu")
    d_cpu = torch.empty((rows, n_groups), dtype=torch.float16, device="cpu")
    sig_sq = 0.0
    err_sq = 0.0
    for r0 in range(0, rows, max_chunk_rows):
        r1 = min(r0 + max_chunk_rows, rows)
        w_dev = w2_pad[r0:r1].to(device=device, dtype=target_dtype, non_blocking=False)
        qp_dev, d_dev, snr_dev = ext.prime_rtn_quant_pack_snr_hip(w_dev, int(cols_real), int(fmt_id), int(group_size))
        q_pack_cpu[r0:r1].copy_(qp_dev.cpu())
        d_cpu[r0:r1].copy_(d_dev.cpu())
        snr_cpu = snr_dev.cpu()
        sig_sq += float(snr_cpu[0].item())
        err_sq += float(snr_cpu[1].item())
        del w_dev, qp_dev, d_dev, snr_dev
    return q_pack_cpu, d_cpu, sig_sq, err_sq
