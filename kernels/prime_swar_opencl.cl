/*
 * Copyright (c) 2026 Philip Bartsch (batteryphil).
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 *
 * PRIME-Quant AMDGPU Wave32 OpenCL Compute Primitives (`gfx1200` RDNA4 & `gfx1013` RDNA2)
 * =======================================================================================
 * Hardware-native 1-cycle register bit-field extract (`amd_bfe`) + 4xINT8 dot product
 * (`__builtin_amdgcn_sudot4` / `v_dot4_i32_iu8` with automatic RDNA2 `mad24` fallback)
 * for non-uniform Prime-Harmonic grids:
 *
 *   1. `DT_P2_G32` (2.50 bpw, Pure-Prime Asymmetric 2-Bit `[-23, -7, +5, +17]` + signed FP16 `±d`):
 *      - Packed in a single 32-bit immediate register: `P2_PACKED = 0x1105F9E9u`
 *        (`0xE9 = -23`, `0xF9 = -7`, `0x05 = +5`, `0x11 = +17`).
 *      - Expanded once per workgroup into a 1 KB LDS `uint l_p2[256]` (`int8x4` per packed byte),
 *        enabling 16 weights/lane per `P2_DOT16_4R` across 4 output rows simultaneously!
 *
 *   2. `DT_P4_G64` (4.25 bpw, Prime-Harmonic 4-Bit `[-127,-101,-80,-62,-46,-33,-21,-10,0,10,21,33,46,62,80,101]`):
 *      - Packed in four 32-bit immediate registers `P4_C0..P4_C3` (`0xC2B09B81u`, `0xF6EBDFD2u`,
 *        `0x21150A00u`, `0x65503E2Eu`) + 512-byte LDS `uint l_p4[256]` (`int8x2` per byte).
 */

#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_amd_media_ops : enable
#pragma OPENCL EXTENSION cl_amd_media_ops2 : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define DT_Q8_G128 1u
#define DT_Q4_G128 2u
#define DT_P4_G64  3u
#define DT_P2_G32  4u
#define DT_P4_G32  5u

static inline __attribute__((always_inline)) int wave32_sum_i32(int x) {
    int s = sub_group_reduce_add(x);
    __asm__ volatile("" : "+v"(s));
    return s;
}

static inline __attribute__((always_inline)) float wave32_sum_f32(float x) {
    float s = sub_group_reduce_add(x);
    __asm__ volatile("" : "+v"(s));
    return s;
}

static inline __attribute__((always_inline)) float wave32_max_f32(float x) {
    float m = sub_group_reduce_max(x);
    __asm__ volatile("" : "+v"(m));
    return m;
}

/* RDNA4/3 (`v_dot4_i32_iu8` / sudot4), RDNA2 (`v_dot4_i32_i8` / sdot4), and `gfx1013` SWAR fallback */
static inline __attribute__((always_inline)) int swar_dot4_i8(uint w, uint x, int acc) {
#if defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    return __builtin_amdgcn_sudot4(true, (int)w, true, (int)x, acc, false);
#elif defined(__gfx1030__) || defined(__gfx1011__) || defined(__gfx1012__)
    return __builtin_amdgcn_sdot4((int)w, (int)x, acc, false);
#else
    acc = mad24(amd_bfe((int)w,  0u, 8u), amd_bfe((int)x,  0u, 8u), acc);
    acc = mad24(amd_bfe((int)w,  8u, 8u), amd_bfe((int)x,  8u, 8u), acc);
    acc = mad24(amd_bfe((int)w, 16u, 8u), amd_bfe((int)x, 16u, 8u), acc);
    acc = mad24(amd_bfe((int)w, 24u, 8u), amd_bfe((int)x, 24u, 8u), acc);
    return acc;
#endif
}

/* Pure-Prime Asymmetric 4-Level LUT [-23, -7, +5, +17] -> 0x1105F9E9u */
#define P2_PACKED ((int)0x1105F9E9u)
static inline __attribute__((always_inline)) uint p2_byte_to_i8x4(uint b) {
    uint b0 = (uint)amd_bfe(P2_PACKED, (b & 3u) << 3u, 8u) & 0xFFu;
    uint b1 = (uint)amd_bfe(P2_PACKED, ((b >> 2u) & 3u) << 3u, 8u) & 0xFFu;
    uint b2 = (uint)amd_bfe(P2_PACKED, ((b >> 4u) & 3u) << 3u, 8u) & 0xFFu;
    uint b3 = (uint)amd_bfe(P2_PACKED, ((b >> 6u) & 3u) << 3u, 8u) & 0xFFu;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

#define P2_DOT16_4R(wu0, wu1, wu2, wu3, xq4, lp2, a0, a1, a2, a3) do { \
    uint _x0 = (xq4).x, _x1 = (xq4).y, _x2 = (xq4).z, _x3 = (xq4).w; \
    a0 = swar_dot4_i8((lp2)[(wu0) & 0xFFu], _x0, a0); a1 = swar_dot4_i8((lp2)[(wu1) & 0xFFu], _x0, a1); \
    a2 = swar_dot4_i8((lp2)[(wu2) & 0xFFu], _x0, a2); a3 = swar_dot4_i8((lp2)[(wu3) & 0xFFu], _x0, a3); \
    a0 = swar_dot4_i8((lp2)[((wu0) >> 8u) & 0xFFu], _x1, a0); a1 = swar_dot4_i8((lp2)[((wu1) >> 8u) & 0xFFu], _x1, a1); \
    a2 = swar_dot4_i8((lp2)[((wu2) >> 8u) & 0xFFu], _x1, a2); a3 = swar_dot4_i8((lp2)[((wu3) >> 8u) & 0xFFu], _x1, a3); \
    a0 = swar_dot4_i8((lp2)[((wu0) >> 16u) & 0xFFu], _x2, a0); a1 = swar_dot4_i8((lp2)[((wu1) >> 16u) & 0xFFu], _x2, a1); \
    a2 = swar_dot4_i8((lp2)[((wu2) >> 16u) & 0xFFu], _x2, a2); a3 = swar_dot4_i8((lp2)[((wu3) >> 16u) & 0xFFu], _x2, a3); \
    a0 = swar_dot4_i8((lp2)[(wu0) >> 24u], _x3, a0); a1 = swar_dot4_i8((lp2)[(wu1) >> 24u], _x3, a1); \
    a2 = swar_dot4_i8((lp2)[(wu2) >> 24u], _x3, a2); a3 = swar_dot4_i8((lp2)[(wu3) >> 24u], _x3, a3); \
} while (0)

/* Prime-Harmonic 16-Level LUT [-127,-101,-80,-62,-46,-33,-21,-10, 0,10,21,33,46,62,80,101] */
#define P4_C0 ((int)0xC2B09B81u)
#define P4_C1 ((int)0xF6EBDFD2u)
#define P4_C2 ((int)0x21150A00u)
#define P4_C3 ((int)0x65503E2Eu)

static inline __attribute__((always_inline)) int p4_lut_val(uint nib) {
    int cw = (nib < 8u) ? ((nib < 4u) ? P4_C0 : P4_C1) : ((nib < 12u) ? P4_C2 : P4_C3);
    return amd_bfe(cw, (nib & 3u) << 3u, 8u);
}

static inline __attribute__((always_inline)) uint p4_byte_to_i8x2(uint b) {
    uint lo = (uint)p4_lut_val(b & 0xFu) & 0xFFu;
    uint hi = (uint)p4_lut_val(b >> 4u) & 0xFFu;
    return lo | (hi << 8u);
}

#define P4_DOT8_4R(wu0, wu1, wu2, wu3, xa, xb, lp4, a0, a1, a2, a3) do { \
    a0 = swar_dot4_i8((lp4)[(wu0) & 0xFFu] | ((lp4)[((wu0) >> 8u) & 0xFFu] << 16u), (xa), a0); \
    a1 = swar_dot4_i8((lp4)[(wu1) & 0xFFu] | ((lp4)[((wu1) >> 8u) & 0xFFu] << 16u), (xa), a1); \
    a2 = swar_dot4_i8((lp4)[(wu2) & 0xFFu] | ((lp4)[((wu2) >> 8u) & 0xFFu] << 16u), (xa), a2); \
    a3 = swar_dot4_i8((lp4)[(wu3) & 0xFFu] | ((lp4)[((wu3) >> 8u) & 0xFFu] << 16u), (xa), a3); \
    a0 = swar_dot4_i8((lp4)[((wu0) >> 16u) & 0xFFu] | ((lp4)[(wu0) >> 24u] << 16u), (xb), a0); \
    a1 = swar_dot4_i8((lp4)[((wu1) >> 16u) & 0xFFu] | ((lp4)[(wu1) >> 24u] << 16u), (xb), a1); \
    a2 = swar_dot4_i8((lp4)[((wu2) >> 16u) & 0xFFu] | ((lp4)[(wu2) >> 24u] << 16u), (xb), a2); \
    a3 = swar_dot4_i8((lp4)[((wu3) >> 16u) & 0xFFu] | ((lp4)[(wu3) >> 24u] << 16u), (xb), a3); \
} while (0)

/* Wave32 Group-128 Dynamic INT8 Quantization (1 Wave32 per 128-float group, 0 LDS barriers!) */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_quant_g128(
    __global const float4 * restrict d_in4,
    __global uint         * restrict d_xq_u32,
    __global float        * restrict d_x_sc,
    const int n_groups)
{
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int g    = (int)get_group_id(0) * 2 + sg;
    if (g >= n_groups) return;
    int idx4 = g * 32 + lane;
    float4 v = d_in4[idx4];
    float amax = fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w)));
    amax = wave32_max_f32(amax);
    float sc    = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp((int)rint(v.x * inv_s), -127, 127);
    int q1 = clamp((int)rint(v.y * inv_s), -127, 127);
    int q2 = clamp((int)rint(v.z * inv_s), -127, 127);
    int q3 = clamp((int)rint(v.w * inv_s), -127, 127);
    d_xq_u32[idx4] = ((uint)q0 & 0xFFu) | (((uint)q1 & 0xFFu) << 8u)
                   | (((uint)q2 & 0xFFu) << 16u) | (((uint)q3 & 0xFFu) << 24u);
    if (lane == 0) {
        d_x_sc[g] = sc;
    }
}

/* Standalone 4-Row Wave32 P2_G32 / P4_G64 / P4_G32 GEMV Kernel (`out[rows] = W @ x`) */
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void k_prime_gemv_4r(
    __global const uint4 * restrict w_u128,
    __global const half  * restrict w_s_h1,
    __global const uint4 * restrict x_q_u128,
    __global const float * restrict x_sc,
    __global float       * restrict y_out,
    const int rows,
    const int cols,
    const uint dtype_code)
{
    __local uint l_lut[256];
    int lid  = (int)get_local_id(0);
    int wid  = lid >> 5;   /* 0..7 Wave32 subgroups */
    int lane = lid & 31;

    l_lut[lid] = (dtype_code == DT_P2_G32) ? p2_byte_to_i8x4((uint)lid) : p4_byte_to_i8x2((uint)lid);
    barrier(CLK_LOCAL_MEM_FENCE);

    int r0 = ((int)get_group_id(0) * 8 + wid) * 4;
    if (r0 >= rows) return;
    int r1 = min(r0 + 1, rows - 1);
    int r2 = min(r0 + 2, rows - 1);
    int r3 = min(r0 + 3, rows - 1);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (dtype_code == DT_P2_G32) {
        ulong stride_u128 = (ulong)(cols >> 6);
        ulong stride_s    = (ulong)(cols >> 5);
        __global const uint4 *wr0 = w_u128 + (ulong)r0 * stride_u128;
        __global const uint4 *wr1 = w_u128 + (ulong)r1 * stride_u128;
        __global const uint4 *wr2 = w_u128 + (ulong)r2 * stride_u128;
        __global const uint4 *wr3 = w_u128 + (ulong)r3 * stride_u128;
        __global const half  *ws0 = w_s_h1 + (ulong)r0 * stride_s;
        __global const half  *ws1 = w_s_h1 + (ulong)r1 * stride_s;
        __global const half  *ws2 = w_s_h1 + (ulong)r2 * stride_s;
        __global const half  *ws3 = w_s_h1 + (ulong)r3 * stride_s;

        int n_c64 = cols >> 6;
        for (int c64 = lane; c64 < n_c64; c64 += 32) {
            uint4 v0 = wr0[c64], v1 = wr1[c64], v2 = wr2[c64], v3 = wr3[c64];
            float sx = x_sc[c64 >> 1];
            int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            uint4 xq = x_q_u128[c64 * 4 + 0];
            P2_DOT16_4R(v0.x, v1.x, v2.x, v3.x, xq, l_lut, a0, a1, a2, a3);
            xq = x_q_u128[c64 * 4 + 1];
            P2_DOT16_4R(v0.y, v1.y, v2.y, v3.y, xq, l_lut, a0, a1, a2, a3);
            float2 s0 = vload_half2(c64, ws0), s1 = vload_half2(c64, ws1);
            float2 s2 = vload_half2(c64, ws2), s3 = vload_half2(c64, ws3);
            int b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            xq = x_q_u128[c64 * 4 + 2];
            P2_DOT16_4R(v0.z, v1.z, v2.z, v3.z, xq, l_lut, b0, b1, b2, b3);
            xq = x_q_u128[c64 * 4 + 3];
            P2_DOT16_4R(v0.w, v1.w, v2.w, v3.w, xq, l_lut, b0, b1, b2, b3);
            f0 += sx * ((float)a0 * s0.x + (float)b0 * s0.y);
            f1 += sx * ((float)a1 * s1.x + (float)b1 * s1.y);
            f2 += sx * ((float)a2 * s2.x + (float)b2 * s2.y);
            f3 += sx * ((float)a3 * s3.x + (float)b3 * s3.y);
        }
    } else if (dtype_code == DT_P4_G64 || dtype_code == DT_P4_G32) {
        ulong stride_u128 = (ulong)(cols >> 5);
        ulong stride_s    = (dtype_code == DT_P4_G32) ? (ulong)(cols >> 5) : (ulong)(cols >> 6);
        __global const uint4 *wr0 = w_u128 + (ulong)r0 * stride_u128;
        __global const uint4 *wr1 = w_u128 + (ulong)r1 * stride_u128;
        __global const uint4 *wr2 = w_u128 + (ulong)r2 * stride_u128;
        __global const uint4 *wr3 = w_u128 + (ulong)r3 * stride_u128;
        __global const half  *ws0 = w_s_h1 + (ulong)r0 * stride_s;
        __global const half  *ws1 = w_s_h1 + (ulong)r1 * stride_s;
        __global const half  *ws2 = w_s_h1 + (ulong)r2 * stride_s;
        __global const half  *ws3 = w_s_h1 + (ulong)r3 * stride_s;

        int n_c32 = cols >> 5;
        int is_g32 = (dtype_code == DT_P4_G32);
        for (int c32 = lane; c32 < n_c32; c32 += 32) {
            int s_idx = is_g32 ? c32 : (c32 >> 1);
            uint4 v0 = wr0[c32], v1 = wr1[c32], v2 = wr2[c32], v3 = wr3[c32];
            int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            uint4 x_lo = x_q_u128[c32 * 2 + 0];
            P4_DOT8_4R(v0.x, v1.x, v2.x, v3.x, x_lo.x, x_lo.y, l_lut, a0, a1, a2, a3);
            P4_DOT8_4R(v0.y, v1.y, v2.y, v3.y, x_lo.z, x_lo.w, l_lut, a0, a1, a2, a3);
            uint4 x_hi = x_q_u128[c32 * 2 + 1];
            P4_DOT8_4R(v0.z, v1.z, v2.z, v3.z, x_hi.x, x_hi.y, l_lut, a0, a1, a2, a3);
            P4_DOT8_4R(v0.w, v1.w, v2.w, v3.w, x_hi.z, x_hi.w, l_lut, a0, a1, a2, a3);
            float sx = x_sc[c32 >> 2];
            f0 += (float)a0 * (sx * vload_half(s_idx, ws0));
            f1 += (float)a1 * (sx * vload_half(s_idx, ws1));
            f2 += (float)a2 * (sx * vload_half(s_idx, ws2));
            f3 += (float)a3 * (sx * vload_half(s_idx, ws3));
        }
    }

    f0 = wave32_sum_f32(f0);
    f1 = wave32_sum_f32(f1);
    f2 = wave32_sum_f32(f2);
    f3 = wave32_sum_f32(f3);
    if (lane == 0) {
        y_out[r0 + 0] = f0;
        if (r0 + 1 < rows) y_out[r0 + 1] = f1;
        if (r0 + 2 < rows) y_out[r0 + 2] = f2;
        if (r0 + 3 < rows) y_out[r0 + 3] = f3;
    }
}
