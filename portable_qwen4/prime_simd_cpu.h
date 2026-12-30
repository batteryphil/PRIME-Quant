/*
 * Copyright (c) 2026 Philip Bartsch (batteryphil).
 * Licensed under the Apache License, Version 2.0 (see LICENSE).
 *
 * PRIME-Quant Freestanding C99 SIMD CPU Kernels (`AVX-512BW INT8` + `AVX2` + `ARM64 NEON`)
 * =========================================================================================
 * 1-cycle register lookup (`_mm512_shuffle_epi8` / `_mm_shuffle_epi8` / `vqtbl1q_s8`) for
 * `P4_G32` (`[-127..+101]`), `P2_G32` (`[-23, -7, +5, +17]`), and `Q2_G32` (`[-2, -1, 0, +1]`).
 *
 * Includes BOTH:
 *   1. Exact FP32-activation dot products (`pq_dot_*_f32`) with hardware F16C scale conversion.
 *   2. Ultra-fast `Q8_G32` planar INT8 kernels (`pq_quant_x_q8_g32`, `pq_dot_p2_g32_q8`,
 *      `pq_dot_p4_g32_q8`, `pq_gemv_p2_g32_q8`, `pq_gemv_p4_g32_q8`) using AVX-512BW
 *      `_mm512_maddubs_epi16` + 4-row register blocking (`256` P2 weights per 64B cache-line load,
 *      zero int16 overflow via `P2 + 23 in [0..40]` and `|P4| in [0..127]` sign-masked negation).
 */

#ifndef PRIME_SIMD_CPU_H
#define PRIME_SIMD_CPU_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#if defined(__AVX2__) || defined(__AVX512F__) || defined(__F16C__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PQ_USE_NEON 1
#endif

static const int8_t PQ_P4_LUT[16] = {
    -127, -101, -80, -62, -46, -33, -21, -10, 0, 10, 21, 33, 46, 62, 80, 101
};

static const uint8_t PQ_P4_ABS_LUT[16] = {
    127, 101, 80, 62, 46, 33, 21, 10, 0, 10, 21, 33, 46, 62, 80, 101
};

static const int8_t PQ_P2_LUT[16] = {
    -23, -7, 5, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

/* Shifted unsigned P2 LUT (`P2 + 23`): max pair sum `2 * 40 * 127 = 10,160` -> 2 sums fit in int16 with ZERO overflow! */
static const uint8_t PQ_P2_U8_LUT[16] = {
    0, 16, 28, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static inline float pq_fp16_to_fp32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } v = { bits };
    return v.f;
#endif
}

#ifdef __AVX2__
#ifdef __FMA__
#define PQ_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define PQ_FMADD_PS(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#endif
static inline float pq_hsum256(__m256 v) {
    __m128 l = _mm256_castps256_ps128(v);
    __m128 h = _mm256_extractf128_ps(v, 1);
    l = _mm_add_ps(l, h);
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    return _mm_cvtss_f32(l);
}
static inline float pq_hsum128(__m128 v) {
    v = _mm_hadd_ps(v, v);
    v = _mm_hadd_ps(v, v);
    return _mm_cvtss_f32(v);
}
#endif

/* ============================================================================
 * 1. Exact FP32-Activation Dot Products (`P4_G32`, `P2_G32`, `Q2_G32`)
 * ============================================================================ */

static inline float pq_dot_p4_g32_f32(
    const uint8_t  *q_pack,
    const uint16_t *d_f16,
    const float    *x,
    uint32_t        cols)
{
    uint32_t n_blk = cols >> 5;
#ifdef __AVX2__
    __m256 sum = _mm256_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_loadu_si128((const __m128i *)(const void *)PQ_P4_LUT);
    for (uint32_t b = 0; b < n_blk; b++) {
        const float *xb = x + (b << 5);
        __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)(q_pack + (b << 4)));
        __m128i lo  = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
        __m128i hi  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
        __m128i p0  = _mm_unpacklo_epi8(lo, hi); /* weights  0..15 */
        __m128i p1  = _mm_unpackhi_epi8(lo, hi); /* weights 16..31 */
        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p0));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p0, 8)));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p1));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p1, 8)));
        __m256 bs = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        bs = PQ_FMADD_PS(q1, _mm256_loadu_ps(xb + 8), bs);
        bs = PQ_FMADD_PS(q2, _mm256_loadu_ps(xb + 16), bs);
        bs = PQ_FMADD_PS(q3, _mm256_loadu_ps(xb + 24), bs);
        sum = PQ_FMADD_PS(_mm256_set1_ps(pq_fp16_to_fp32(d_f16[b])), bs, sum);
    }
    return pq_hsum256(sum);
#elif defined(PQ_USE_NEON) && defined(__aarch64__)
    float32x4_t sum = vdupq_n_f32(0.0f);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const int8x16_t lut = vld1q_s8(PQ_P4_LUT);
    for (uint32_t b = 0; b < n_blk; b++) {
        const float *xb = x + (b << 5);
        uint8x16_t raw = vld1q_u8(q_pack + (b << 4));
        int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(raw, m0f));
        int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        int8x16x2_t zp = vzipq_s8(lo, hi);
        int16x8_t a0 = vmovl_s8(vget_low_s8(zp.val[0]));
        int16x8_t a1 = vmovl_s8(vget_high_s8(zp.val[0]));
        int16x8_t a2 = vmovl_s8(vget_low_s8(zp.val[1]));
        int16x8_t a3 = vmovl_s8(vget_high_s8(zp.val[1]));
        float32x4_t bs = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), vld1q_f32(xb + 0));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vld1q_f32(xb + 4));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), vld1q_f32(xb + 8));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vld1q_f32(xb + 12));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))), vld1q_f32(xb + 16));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a2))), vld1q_f32(xb + 20));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))), vld1q_f32(xb + 24));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a3))), vld1q_f32(xb + 28));
        sum = vfmaq_f32(sum, vdupq_n_f32(pq_fp16_to_fp32(d_f16[b])), bs);
    }
    return vaddvq_f32(sum);
#else
    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blk; b++) {
        const uint8_t *qp = q_pack + (b << 4);
        const float *xb = x + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 16u; j++) {
            s += (float)PQ_P4_LUT[qp[j] & 0x0Fu] * xb[2u * j + 0u];
            s += (float)PQ_P4_LUT[qp[j] >> 4]    * xb[2u * j + 1u];
        }
        acc += pq_fp16_to_fp32(d_f16[b]) * s;
    }
    return acc;
#endif
}

static inline float pq_dot_p2_g32_f32(
    const uint8_t  *q_pack,
    const uint16_t *d_f16,
    const float    *x,
    uint32_t        cols)
{
    uint32_t n_blk = cols >> 5;
#ifdef __AVX2__
    __m256 sum = _mm256_setzero_ps();
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m128i lut = _mm_loadu_si128((const __m128i *)(const void *)PQ_P2_LUT);
    for (uint32_t b = 0; b < n_blk; b++) {
        const float *xb = x + (b << 5);
        __m128i raw = _mm_loadl_epi64((const __m128i *)(const void *)(q_pack + (b << 3)));
        __m128i c0  = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m03));
        __m128i c1  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 2), m03));
        __m128i c2  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m03));
        __m128i c3  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 6), m03));
        __m128i p01 = _mm_unpacklo_epi8(c0, c1);
        __m128i p23 = _mm_unpacklo_epi8(c2, c3);
        __m128i w_lo = _mm_unpacklo_epi16(p01, p23);
        __m128i w_hi = _mm_unpackhi_epi16(p01, p23);
        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8)));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8)));
        __m256 bs = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        bs = PQ_FMADD_PS(q1, _mm256_loadu_ps(xb + 8), bs);
        bs = PQ_FMADD_PS(q2, _mm256_loadu_ps(xb + 16), bs);
        bs = PQ_FMADD_PS(q3, _mm256_loadu_ps(xb + 24), bs);
        sum = PQ_FMADD_PS(_mm256_set1_ps(pq_fp16_to_fp32(d_f16[b])), bs, sum);
    }
    return pq_hsum256(sum);
#elif defined(PQ_USE_NEON) && defined(__aarch64__)
    float32x4_t sum = vdupq_n_f32(0.0f);
    const uint8x8_t m03 = vdup_n_u8(0x03u);
    const int8x16_t lut = vld1q_s8(PQ_P2_LUT);
    for (uint32_t b = 0; b < n_blk; b++) {
        const float *xb = x + (b << 5);
        uint8x8_t raw = vld1_u8(q_pack + (b << 3));
        int8x8_t c0 = vqtbl1_s8(lut, vand_u8(raw, m03));
        int8x8_t c1 = vqtbl1_s8(lut, vand_u8(vshr_n_u8(raw, 2), m03));
        int8x8_t c2 = vqtbl1_s8(lut, vand_u8(vshr_n_u8(raw, 4), m03));
        int8x8_t c3 = vqtbl1_s8(lut, vshr_n_u8(raw, 6));
        int8x8x2_t z01 = vzip_s8(c0, c1);
        int8x8x2_t z23 = vzip_s8(c2, c3);
        int16x4x2_t w01 = vzip_s16(vreinterpret_s16_s8(z01.val[0]), vreinterpret_s16_s8(z23.val[0]));
        int16x4x2_t w23 = vzip_s16(vreinterpret_s16_s8(z01.val[1]), vreinterpret_s16_s8(z23.val[1]));
        int16x8_t a0 = vmovl_s8(vreinterpret_s8_s16(w01.val[0]));
        int16x8_t a1 = vmovl_s8(vreinterpret_s8_s16(w01.val[1]));
        int16x8_t a2 = vmovl_s8(vreinterpret_s8_s16(w23.val[0]));
        int16x8_t a3 = vmovl_s8(vreinterpret_s8_s16(w23.val[1]));
        float32x4_t bs = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), vld1q_f32(xb + 0));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vld1q_f32(xb + 4));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), vld1q_f32(xb + 8));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vld1q_f32(xb + 12));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))), vld1q_f32(xb + 16));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a2))), vld1q_f32(xb + 20));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))), vld1q_f32(xb + 24));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a3))), vld1q_f32(xb + 28));
        sum = vfmaq_f32(sum, vdupq_n_f32(pq_fp16_to_fp32(d_f16[b])), bs);
    }
    return vaddvq_f32(sum);
#else
    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blk; b++) {
        const uint8_t *qp = q_pack + (b << 3);
        const float *xb = x + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 8u; j++) {
            uint8_t pk = qp[j];
            s += (float)PQ_P2_LUT[pk & 3u]         * xb[4u * j + 0u];
            s += (float)PQ_P2_LUT[(pk >> 2) & 3u]  * xb[4u * j + 1u];
            s += (float)PQ_P2_LUT[(pk >> 4) & 3u]  * xb[4u * j + 2u];
            s += (float)PQ_P2_LUT[(pk >> 6) & 3u]  * xb[4u * j + 3u];
        }
        acc += pq_fp16_to_fp32(d_f16[b]) * s;
    }
    return acc;
#endif
}

static inline float pq_dot_q2_g32_f32(
    const uint8_t  *q_pack,
    const uint16_t *d_f16,
    const float    *x,
    uint32_t        cols)
{
    uint32_t n_blk = cols >> 5;
#ifdef __AVX2__
    __m256 sum = _mm256_setzero_ps();
    const __m128i m03 = _mm_set1_epi8(0x03);
    const __m128i two = _mm_set1_epi8(2);
    for (uint32_t b = 0; b < n_blk; b++) {
        const float *xb = x + (b << 5);
        __m128i raw = _mm_loadl_epi64((const __m128i *)(const void *)(q_pack + (b << 3)));
        __m128i c0  = _mm_sub_epi8(_mm_and_si128(raw, m03), two);
        __m128i c1  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), m03), two);
        __m128i c2  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m03), two);
        __m128i c3  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), m03), two);
        __m128i p01 = _mm_unpacklo_epi8(c0, c1);
        __m128i p23 = _mm_unpacklo_epi8(c2, c3);
        __m128i w_lo = _mm_unpacklo_epi16(p01, p23);
        __m128i w_hi = _mm_unpackhi_epi16(p01, p23);
        __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo));
        __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8)));
        __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi));
        __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8)));
        __m256 bs = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
        bs = PQ_FMADD_PS(q1, _mm256_loadu_ps(xb + 8), bs);
        bs = PQ_FMADD_PS(q2, _mm256_loadu_ps(xb + 16), bs);
        bs = PQ_FMADD_PS(q3, _mm256_loadu_ps(xb + 24), bs);
        sum = PQ_FMADD_PS(_mm256_set1_ps(pq_fp16_to_fp32(d_f16[b])), bs, sum);
    }
    return pq_hsum256(sum);
#elif defined(PQ_USE_NEON) && defined(__aarch64__)
    float32x4_t sum = vdupq_n_f32(0.0f);
    const uint8x8_t m03 = vdup_n_u8(0x03u);
    const int8x8_t two = vdup_n_s8(2);
    for (uint32_t b = 0; b < n_blk; b++) {
        const float *xb = x + (b << 5);
        uint8x8_t raw = vld1_u8(q_pack + (b << 3));
        int8x8_t c0 = vsub_s8(vreinterpret_s8_u8(vand_u8(raw, m03)), two);
        int8x8_t c1 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(raw, 2), m03)), two);
        int8x8_t c2 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(raw, 4), m03)), two);
        int8x8_t c3 = vsub_s8(vreinterpret_s8_u8(vshr_n_u8(raw, 6)), two);
        int8x8x2_t z01 = vzip_s8(c0, c1);
        int8x8x2_t z23 = vzip_s8(c2, c3);
        int16x4x2_t w01 = vzip_s16(vreinterpret_s16_s8(z01.val[0]), vreinterpret_s16_s8(z23.val[0]));
        int16x4x2_t w23 = vzip_s16(vreinterpret_s16_s8(z01.val[1]), vreinterpret_s16_s8(z23.val[1]));
        int16x8_t a0 = vmovl_s8(vreinterpret_s8_s16(w01.val[0]));
        int16x8_t a1 = vmovl_s8(vreinterpret_s8_s16(w01.val[1]));
        int16x8_t a2 = vmovl_s8(vreinterpret_s8_s16(w23.val[0]));
        int16x8_t a3 = vmovl_s8(vreinterpret_s8_s16(w23.val[1]));
        float32x4_t bs = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), vld1q_f32(xb + 0));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vld1q_f32(xb + 4));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), vld1q_f32(xb + 8));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vld1q_f32(xb + 12));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))), vld1q_f32(xb + 16));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a2))), vld1q_f32(xb + 20));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))), vld1q_f32(xb + 24));
        bs = vfmaq_f32(bs, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a3))), vld1q_f32(xb + 28));
        sum = vfmaq_f32(sum, vdupq_n_f32(pq_fp16_to_fp32(d_f16[b])), bs);
    }
    return vaddvq_f32(sum);
#else
    float acc = 0.0f;
    for (uint32_t b = 0; b < n_blk; b++) {
        const uint8_t *qp = q_pack + (b << 3);
        const float *xb = x + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 8u; j++) {
            uint8_t pk = qp[j];
            s += (float)((int)(pk & 3u) - 2)        * xb[4u * j + 0u];
            s += (float)((int)((pk >> 2) & 3u) - 2) * xb[4u * j + 1u];
            s += (float)((int)((pk >> 4) & 3u) - 2) * xb[4u * j + 2u];
            s += (float)((int)((pk >> 6) & 3u) - 2) * xb[4u * j + 3u];
        }
        acc += pq_fp16_to_fp32(d_f16[b]) * s;
    }
    return acc;
#endif
}

/* ============================================================================
 * 2. High-Throughput Planar Q8_G32 INT8 Kernels (`AVX-512BW` + `AVX2` + Scalar)
 *    Quantize `x` ONCE per token (`O(K)`), then stream 64B cachelines of P2/P4
 *    weights at memory-bus saturation with zero byte-interleaving and 4-row
 *    register blocking!
 * ============================================================================ */

/* Pre-quantized activation buffer (caller provides aligned arrays sized for `cols`):
 *   - `xp2[cols]`       : 4-plane layout per 8-block (256-weight) chunk for zero-shuffle P2
 *   - `xp4[cols]`       : 2-plane layout per 4-block (128-weight) chunk for zero-shuffle P4
 *   - `x_sc[cols/32]`   : per-group FP32 scale (`amax / 127.0f`)
 *   - `x_sum23[cols/32]`: `23 * sum(xq[b, 0..31])` for zero-overflow unsigned P2 shift undo
 */
typedef struct {
    int8_t   *xp2;
    int8_t   *xp4;
    float    *x_sc;
    int32_t  *x_sum23;
    uint32_t  cols;
} pq_q8_g32_t;

/* Quantize `x[cols]` (`cols % 256 == 0` for planar AVX-512 chunks, or any multiple of 32) */
static inline void pq_quant_x_q8_g32(const float *x, uint32_t cols, pq_q8_g32_t *out) {
    uint32_t n_blk = cols >> 5;
    out->cols = cols;
    int8_t q_tmp[32];

    for (uint32_t b = 0; b < n_blk; b++) {
        const float *xb = x + (b << 5);
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1e-8f;
        float inv = 1.0f / sc;
        int32_t s = 0;
        for (uint32_t j = 0; j < 32u; j++) {
            int q = (int)lrintf(xb[j] * inv);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            q_tmp[j] = (int8_t)q;
            s += q;
        }
        out->x_sc[b] = sc;
        out->x_sum23[b] = 23 * s;

        /* Fill P2 planar buffer (8-block = 256-weight ZMM chunks when aligned, else per-block) */
        if (out->xp2 != NULL) {
            uint32_t c8 = b >> 3;
            uint32_t k8 = b & 7u;
            if (((c8 + 1u) << 3) <= n_blk) {
                int8_t *dst = out->xp2 + (c8 << 8);
                for (uint32_t j = 0; j < 8u; j++) {
                    dst[0u * 64u + k8 * 8u + j] = q_tmp[4u * j + 0u];
                    dst[1u * 64u + k8 * 8u + j] = q_tmp[4u * j + 1u];
                    dst[2u * 64u + k8 * 8u + j] = q_tmp[4u * j + 2u];
                    dst[3u * 64u + k8 * 8u + j] = q_tmp[4u * j + 3u];
                }
            } else {
                int8_t *dst = out->xp2 + (b << 5);
                for (uint32_t j = 0; j < 32u; j++) dst[j] = q_tmp[j];
            }
        }

        /* Fill P4 planar buffer (4-block = 128-weight ZMM chunks when aligned, else per-block) */
        if (out->xp4 != NULL) {
            uint32_t c4 = b >> 2;
            uint32_t k4 = b & 3u;
            if (((c4 + 1u) << 2) <= n_blk) {
                int8_t *dst = out->xp4 + (c4 << 7);
                for (uint32_t j = 0; j < 16u; j++) {
                    dst[0u * 64u + k4 * 16u + j] = q_tmp[2u * j + 0u];
                    dst[1u * 64u + k4 * 16u + j] = q_tmp[2u * j + 1u];
                }
            } else {
                int8_t *dst = out->xp4 + (b << 5);
                for (uint32_t j = 0; j < 32u; j++) dst[j] = q_tmp[j];
            }
        }
    }
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
/* Helper: reduce 16 int32s `[g0a,g0b, g1a,g1b, ..., g7a,g7b]` -> 8 int32s `[g0..g7]` in exact order */
static inline __m256i pq_avx512_pair_hsum_16to8(__m512i s32) {
    __m256i lo = _mm512_castsi512_si256(s32);
    __m256i hi = _mm512_extracti64x4_epi64(s32, 1);
    __m256i h  = _mm256_hadd_epi32(lo, hi);           /* [g0, g1, g4, g5 | g2, g3, g6, g7] */
    return _mm256_permute4x64_epi64(h, 0xD8);         /* [g0, g1, g2, g3 | g4, g5, g6, g7] */
}

/* Helper: reduce 16 int32s `[g0*4 | g1*4 | g2*4 | g3*4]` -> 4 int32s `[g0, g1, g2, g3]` in exact order */
static inline __m128i pq_avx512_quad_hsum_16to4(__m512i s32) {
    __m256i lo = _mm512_castsi512_si256(s32);
    __m256i hi = _mm512_extracti64x4_epi64(s32, 1);
    __m256i h1 = _mm256_hadd_epi32(lo, hi);
    __m256i h2 = _mm256_hadd_epi32(h1, h1);
    __m128i a0 = _mm256_castsi256_si128(h2);          /* [g0, g2, g0, g2] */
    __m128i a1 = _mm256_extracti128_si256(h2, 1);     /* [g1, g3, g1, g3] */
    return _mm_unpacklo_epi32(a0, a1);                /* [g0, g1, g2, g3] */
}

static inline __m256 pq_load8_f16_to_f32(const uint16_t *p) {
#ifdef __F16C__
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)p));
#else
    float tmp[8];
    for (int i = 0; i < 8; i++) tmp[i] = pq_fp16_to_fp32(p[i]);
    return _mm256_loadu_ps(tmp);
#endif
}

static inline __m128 pq_load4_f16_to_f32(const uint16_t *p) {
#ifdef __F16C__
    return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(const void *)p));
#else
    float tmp[4];
    for (int i = 0; i < 4; i++) tmp[i] = pq_fp16_to_fp32(p[i]);
    return _mm_loadu_ps(tmp);
#endif
}

/* 4-row register-blocked AVX-512BW INT8 `P2_G32` GEMV step (256 weights = 1 cache line per row!) */
static inline void pq_dot4_p2_g32_q8_avx512(
    const uint8_t  *q0, const uint16_t *d0,
    const uint8_t  *q1, const uint16_t *d1,
    const uint8_t  *q2, const uint16_t *d2,
    const uint8_t  *q3, const uint16_t *d3,
    const pq_q8_g32_t *xq,
    float out4[4])
{
    const uint32_t n_blk = xq->cols >> 5;
    const uint32_t n_c8  = n_blk >> 3;
    const __m512i m03    = _mm512_set1_epi8(0x03);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i lut    = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(const void *)PQ_P2_U8_LUT));

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    for (uint32_t c = 0; c < n_c8; c++) {
        const uint32_t b = c << 3;
        const int8_t *xp = xq->xp2 + (c << 8);
        const __m512i x0 = _mm512_loadu_si512((const void *)(xp + 0));
        const __m512i x1 = _mm512_loadu_si512((const void *)(xp + 64));
        const __m512i x2 = _mm512_loadu_si512((const void *)(xp + 128));
        const __m512i x3 = _mm512_loadu_si512((const void *)(xp + 192));
        const __m256i s23 = _mm256_loadu_si256((const __m256i *)(const void *)(xq->x_sum23 + b));
        const __m256  xsc = _mm256_loadu_ps(xq->x_sc + b);

        #define PQ_P2_ROW_STEP(qptr, dptr, acc_reg) do { \
            __m512i raw = _mm512_loadu_si512((const void *)((qptr) + (c << 6))); \
            __m512i w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, m03)); \
            __m512i w1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 2), m03)); \
            __m512i w2 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m03)); \
            __m512i w3 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 6), m03)); \
            __m512i p01 = _mm512_add_epi16(_mm512_maddubs_epi16(w0, x0), _mm512_maddubs_epi16(w1, x1)); \
            __m512i p23 = _mm512_add_epi16(_mm512_maddubs_epi16(w2, x2), _mm512_maddubs_epi16(w3, x3)); \
            __m512i s32 = _mm512_add_epi32(_mm512_madd_epi16(p01, ones16), _mm512_madd_epi16(p23, ones16)); \
            __m256i dot8 = _mm256_sub_epi32(pq_avx512_pair_hsum_16to8(s32), s23); \
            __m256  sc8  = _mm256_mul_ps(pq_load8_f16_to_f32((dptr) + b), xsc); \
            (acc_reg) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), sc8, (acc_reg)); \
        } while (0)

        PQ_P2_ROW_STEP(q0, d0, a0);
        PQ_P2_ROW_STEP(q1, d1, a1);
        PQ_P2_ROW_STEP(q2, d2, a2);
        PQ_P2_ROW_STEP(q3, d3, a3);
        #undef PQ_P2_ROW_STEP
    }

    out4[0] = pq_hsum256(a0);
    out4[1] = pq_hsum256(a1);
    out4[2] = pq_hsum256(a2);
    out4[3] = pq_hsum256(a3);

    /* Scalar tail if cols is not a multiple of 256 */
    const uint8_t  *qs[4] = {q0, q1, q2, q3};
    const uint16_t *ds[4] = {d0, d1, d2, d3};
    for (uint32_t b = n_c8 << 3; b < n_blk; b++) {
        const int8_t *xb = xq->xp2 + (b << 5);
        float xsc = xq->x_sc[b];
        for (int r = 0; r < 4; r++) {
            const uint8_t *qp = qs[r] + (b << 3);
            int32_t s = 0;
            for (uint32_t j = 0; j < 8u; j++) {
                uint8_t pk = qp[j];
                s += (int32_t)PQ_P2_LUT[pk & 3u]        * (int32_t)xb[4u * j + 0u];
                s += (int32_t)PQ_P2_LUT[(pk >> 2) & 3u] * (int32_t)xb[4u * j + 1u];
                s += (int32_t)PQ_P2_LUT[(pk >> 4) & 3u] * (int32_t)xb[4u * j + 2u];
                s += (int32_t)PQ_P2_LUT[(pk >> 6) & 3u] * (int32_t)xb[4u * j + 3u];
            }
            out4[r] += pq_fp16_to_fp32(ds[r][b]) * xsc * (float)s;
        }
    }
}

/* 4-row register-blocked AVX-512BW INT8 `P4_G32` GEMV step (128 weights = 1 cache line per row!) */
static inline void pq_dot4_p4_g32_q8_avx512(
    const uint8_t  *q0, const uint16_t *d0,
    const uint8_t  *q1, const uint16_t *d1,
    const uint8_t  *q2, const uint16_t *d2,
    const uint8_t  *q3, const uint16_t *d3,
    const pq_q8_g32_t *xq,
    float out4[4])
{
    const uint32_t n_blk = xq->cols >> 5;
    const uint32_t n_c4  = n_blk >> 2;
    const __m512i m0f    = _mm512_set1_epi8(0x0F);
    const __m512i eight  = _mm512_set1_epi8(8);
    const __m512i zero   = _mm512_setzero_si512();
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i lut_a  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(const void *)PQ_P4_ABS_LUT));

    __m128 a0 = _mm_setzero_ps();
    __m128 a1 = _mm_setzero_ps();
    __m128 a2 = _mm_setzero_ps();
    __m128 a3 = _mm_setzero_ps();

    for (uint32_t c = 0; c < n_c4; c++) {
        const uint32_t b = c << 2;
        const int8_t *xp = xq->xp4 + (c << 7);
        const __m512i x_lo = _mm512_loadu_si512((const void *)(xp + 0));
        const __m512i x_hi = _mm512_loadu_si512((const void *)(xp + 64));
        const __m128  xsc  = _mm_loadu_ps(xq->x_sc + b);

        #define PQ_P4_ROW_STEP(qptr, dptr, acc_reg) do { \
            __m512i raw  = _mm512_loadu_si512((const void *)((qptr) + (c << 6))); \
            __m512i ilo  = _mm512_and_si512(raw, m0f); \
            __m512i ihi  = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f); \
            __m512i alo  = _mm512_shuffle_epi8(lut_a, ilo); \
            __m512i ahi  = _mm512_shuffle_epi8(lut_a, ihi); \
            __mmask64 nlo = _mm512_cmplt_epu8_mask(ilo, eight); \
            __mmask64 nhi = _mm512_cmplt_epu8_mask(ihi, eight); \
            __m512i sxlo = _mm512_mask_sub_epi8(x_lo, nlo, zero, x_lo); \
            __m512i sxhi = _mm512_mask_sub_epi8(x_hi, nhi, zero, x_hi); \
            __m512i p0   = _mm512_maddubs_epi16(alo, sxlo); \
            __m512i p1   = _mm512_maddubs_epi16(ahi, sxhi); \
            __m512i s32  = _mm512_add_epi32(_mm512_madd_epi16(p0, ones16), _mm512_madd_epi16(p1, ones16)); \
            __m128i dot4 = pq_avx512_quad_hsum_16to4(s32); \
            __m128  sc4  = _mm_mul_ps(pq_load4_f16_to_f32((dptr) + b), xsc); \
            (acc_reg) = _mm_fmadd_ps(_mm_cvtepi32_ps(dot4), sc4, (acc_reg)); \
        } while (0)

        PQ_P4_ROW_STEP(q0, d0, a0);
        PQ_P4_ROW_STEP(q1, d1, a1);
        PQ_P4_ROW_STEP(q2, d2, a2);
        PQ_P4_ROW_STEP(q3, d3, a3);
        #undef PQ_P4_ROW_STEP
    }

    out4[0] = pq_hsum128(a0);
    out4[1] = pq_hsum128(a1);
    out4[2] = pq_hsum128(a2);
    out4[3] = pq_hsum128(a3);

    const uint8_t  *qs[4] = {q0, q1, q2, q3};
    const uint16_t *ds[4] = {d0, d1, d2, d3};
    for (uint32_t b = n_c4 << 2; b < n_blk; b++) {
        const int8_t *xb = xq->xp4 + (b << 5);
        float xsc = xq->x_sc[b];
        for (int r = 0; r < 4; r++) {
            const uint8_t *qp = qs[r] + (b << 4);
            int32_t s = 0;
            for (uint32_t j = 0; j < 16u; j++) {
                s += (int32_t)PQ_P4_LUT[qp[j] & 0x0Fu] * (int32_t)xb[2u * j + 0u];
                s += (int32_t)PQ_P4_LUT[qp[j] >> 4]    * (int32_t)xb[2u * j + 1u];
            }
            out4[r] += pq_fp16_to_fp32(ds[r][b]) * xsc * (float)s;
        }
    }
}
#endif /* AVX-512BW */

/* Single-row `P2_G32` Q8 dot (uses AVX-512BW when available, else portable scalar) */
static inline float pq_dot_p2_g32_q8(
    const uint8_t *q_pack, const uint16_t *d_f16, const pq_q8_g32_t *xq)
{
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const uint32_t n_blk = xq->cols >> 5;
    const uint32_t n_c8  = n_blk >> 3;
    const __m512i m03    = _mm512_set1_epi8(0x03);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i lut    = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(const void *)PQ_P2_U8_LUT));
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t c = 0; c < n_c8; c++) {
        const uint32_t b = c << 3;
        const int8_t *xp = xq->xp2 + (c << 8);
        __m512i raw = _mm512_loadu_si512((const void *)(q_pack + (c << 6)));
        __m512i w0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, m03));
        __m512i w1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 2), m03));
        __m512i w2 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m03));
        __m512i w3 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(raw, 6), m03));
        __m512i p01 = _mm512_add_epi16(_mm512_maddubs_epi16(w0, _mm512_loadu_si512((const void *)(xp + 0))),
                                       _mm512_maddubs_epi16(w1, _mm512_loadu_si512((const void *)(xp + 64))));
        __m512i p23 = _mm512_add_epi16(_mm512_maddubs_epi16(w2, _mm512_loadu_si512((const void *)(xp + 128))),
                                       _mm512_maddubs_epi16(w3, _mm512_loadu_si512((const void *)(xp + 192))));
        __m512i s32 = _mm512_add_epi32(_mm512_madd_epi16(p01, ones16), _mm512_madd_epi16(p23, ones16));
        __m256i dot8 = _mm256_sub_epi32(pq_avx512_pair_hsum_16to8(s32),
                                        _mm256_loadu_si256((const __m256i *)(const void *)(xq->x_sum23 + b)));
        __m256 sc8 = _mm256_mul_ps(pq_load8_f16_to_f32(d_f16 + b), _mm256_loadu_ps(xq->x_sc + b));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot8), sc8, acc);
    }
    float res = pq_hsum256(acc);
    for (uint32_t b = n_c8 << 3; b < n_blk; b++) {
        const uint8_t *qp = q_pack + (b << 3);
        const int8_t *xb = xq->xp2 + (b << 5);
        int32_t s = 0;
        for (uint32_t j = 0; j < 8u; j++) {
            uint8_t pk = qp[j];
            s += (int32_t)PQ_P2_LUT[pk & 3u]        * (int32_t)xb[4u * j + 0u];
            s += (int32_t)PQ_P2_LUT[(pk >> 2) & 3u] * (int32_t)xb[4u * j + 1u];
            s += (int32_t)PQ_P2_LUT[(pk >> 4) & 3u] * (int32_t)xb[4u * j + 2u];
            s += (int32_t)PQ_P2_LUT[(pk >> 6) & 3u] * (int32_t)xb[4u * j + 3u];
        }
        res += pq_fp16_to_fp32(d_f16[b]) * xq->x_sc[b] * (float)s;
    }
    return res;
#else
    float res = 0.0f;
    uint32_t n_blk = xq->cols >> 5;
    uint32_t n_c8 = n_blk >> 3;
    for (uint32_t c = 0; c < n_c8; c++) {
        const int8_t *xp = xq->xp2 + (c << 8);
        for (uint32_t k8 = 0; k8 < 8u; k8++) {
            uint32_t b = (c << 3) + k8;
            const uint8_t *qp = q_pack + (b << 3);
            int32_t s = 0;
            for (uint32_t j = 0; j < 8u; j++) {
                uint8_t pk = qp[j];
                s += (int32_t)PQ_P2_LUT[pk & 3u]        * (int32_t)xp[0u * 64u + k8 * 8u + j];
                s += (int32_t)PQ_P2_LUT[(pk >> 2) & 3u] * (int32_t)xp[1u * 64u + k8 * 8u + j];
                s += (int32_t)PQ_P2_LUT[(pk >> 4) & 3u] * (int32_t)xp[2u * 64u + k8 * 8u + j];
                s += (int32_t)PQ_P2_LUT[(pk >> 6) & 3u] * (int32_t)xp[3u * 64u + k8 * 8u + j];
            }
            res += pq_fp16_to_fp32(d_f16[b]) * xq->x_sc[b] * (float)s;
        }
    }
    for (uint32_t b = n_c8 << 3; b < n_blk; b++) {
        const uint8_t *qp = q_pack + (b << 3);
        const int8_t *xb = xq->xp2 + (b << 5);
        int32_t s = 0;
        for (uint32_t j = 0; j < 8u; j++) {
            uint8_t pk = qp[j];
            s += (int32_t)PQ_P2_LUT[pk & 3u]        * (int32_t)xb[4u * j + 0u];
            s += (int32_t)PQ_P2_LUT[(pk >> 2) & 3u] * (int32_t)xb[4u * j + 1u];
            s += (int32_t)PQ_P2_LUT[(pk >> 4) & 3u] * (int32_t)xb[4u * j + 2u];
            s += (int32_t)PQ_P2_LUT[(pk >> 6) & 3u] * (int32_t)xb[4u * j + 3u];
        }
        res += pq_fp16_to_fp32(d_f16[b]) * xq->x_sc[b] * (float)s;
    }
    return res;
#endif
}

/* Single-row `P4_G32` Q8 dot (uses AVX-512BW when available, else portable scalar) */
static inline float pq_dot_p4_g32_q8(
    const uint8_t *q_pack, const uint16_t *d_f16, const pq_q8_g32_t *xq)
{
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const uint32_t n_blk = xq->cols >> 5;
    const uint32_t n_c4  = n_blk >> 2;
    const __m512i m0f    = _mm512_set1_epi8(0x0F);
    const __m512i eight  = _mm512_set1_epi8(8);
    const __m512i zero   = _mm512_setzero_si512();
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i lut_a  = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(const void *)PQ_P4_ABS_LUT));
    __m128 acc = _mm_setzero_ps();
    for (uint32_t c = 0; c < n_c4; c++) {
        const uint32_t b = c << 2;
        const int8_t *xp = xq->xp4 + (c << 7);
        __m512i x_lo = _mm512_loadu_si512((const void *)(xp + 0));
        __m512i x_hi = _mm512_loadu_si512((const void *)(xp + 64));
        __m512i raw  = _mm512_loadu_si512((const void *)(q_pack + (c << 6)));
        __m512i ilo  = _mm512_and_si512(raw, m0f);
        __m512i ihi  = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
        __m512i sxlo = _mm512_mask_sub_epi8(x_lo, _mm512_cmplt_epu8_mask(ilo, eight), zero, x_lo);
        __m512i sxhi = _mm512_mask_sub_epi8(x_hi, _mm512_cmplt_epu8_mask(ihi, eight), zero, x_hi);
        __m512i p0   = _mm512_maddubs_epi16(_mm512_shuffle_epi8(lut_a, ilo), sxlo);
        __m512i p1   = _mm512_maddubs_epi16(_mm512_shuffle_epi8(lut_a, ihi), sxhi);
        __m512i s32  = _mm512_add_epi32(_mm512_madd_epi16(p0, ones16), _mm512_madd_epi16(p1, ones16));
        __m128  sc4  = _mm_mul_ps(pq_load4_f16_to_f32(d_f16 + b), _mm_loadu_ps(xq->x_sc + b));
        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(pq_avx512_quad_hsum_16to4(s32)), sc4, acc);
    }
    float res = pq_hsum128(acc);
    for (uint32_t b = n_c4 << 2; b < n_blk; b++) {
        const uint8_t *qp = q_pack + (b << 4);
        const int8_t *xb = xq->xp4 + (b << 5);
        int32_t s = 0;
        for (uint32_t j = 0; j < 16u; j++) {
            s += (int32_t)PQ_P4_LUT[qp[j] & 0x0Fu] * (int32_t)xb[2u * j + 0u];
            s += (int32_t)PQ_P4_LUT[qp[j] >> 4]    * (int32_t)xb[2u * j + 1u];
        }
        res += pq_fp16_to_fp32(d_f16[b]) * xq->x_sc[b] * (float)s;
    }
    return res;
#else
    float res = 0.0f;
    uint32_t n_blk = xq->cols >> 5;
    uint32_t n_c4 = n_blk >> 2;
    for (uint32_t c = 0; c < n_c4; c++) {
        const int8_t *xp = xq->xp4 + (c << 7);
        for (uint32_t k4 = 0; k4 < 4u; k4++) {
            uint32_t b = (c << 2) + k4;
            const uint8_t *qp = q_pack + (b << 4);
            int32_t s = 0;
            for (uint32_t j = 0; j < 16u; j++) {
                s += (int32_t)PQ_P4_LUT[qp[j] & 0x0Fu] * (int32_t)xp[0u * 64u + k4 * 16u + j];
                s += (int32_t)PQ_P4_LUT[qp[j] >> 4]    * (int32_t)xp[1u * 64u + k4 * 16u + j];
            }
            res += pq_fp16_to_fp32(d_f16[b]) * xq->x_sc[b] * (float)s;
        }
    }
    for (uint32_t b = n_c4 << 2; b < n_blk; b++) {
        const uint8_t *qp = q_pack + (b << 4);
        const int8_t *xb = xq->xp4 + (b << 5);
        int32_t s = 0;
        for (uint32_t j = 0; j < 16u; j++) {
            s += (int32_t)PQ_P4_LUT[qp[j] & 0x0Fu] * (int32_t)xb[2u * j + 0u];
            s += (int32_t)PQ_P4_LUT[qp[j] >> 4]    * (int32_t)xb[2u * j + 1u];
        }
        res += pq_fp16_to_fp32(d_f16[b]) * xq->x_sc[b] * (float)s;
    }
    return res;
#endif
}

/* Full matrix-vector `y = W @ x` for `P2_G32` (uses 4-row AVX-512BW blocking + optional OpenMP!) */
static inline void pq_gemv_p2_g32_q8(
    const uint8_t *q_pack, const uint16_t *d_f16, const pq_q8_g32_t *xq,
    float *y, uint32_t rows)
{
    const size_t q_stride = (size_t)(xq->cols >> 2);
    const size_t d_stride = (size_t)(xq->cols >> 5);
    const uint32_t r4 = rows & ~3u;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (uint32_t r = 0; r < r4; r += 4) {
        float o4[4];
        pq_dot4_p2_g32_q8_avx512(
            q_pack + (size_t)(r + 0) * q_stride, d_f16 + (size_t)(r + 0) * d_stride,
            q_pack + (size_t)(r + 1) * q_stride, d_f16 + (size_t)(r + 1) * d_stride,
            q_pack + (size_t)(r + 2) * q_stride, d_f16 + (size_t)(r + 2) * d_stride,
            q_pack + (size_t)(r + 3) * q_stride, d_f16 + (size_t)(r + 3) * d_stride,
            xq, o4);
        y[r + 0] = o4[0]; y[r + 1] = o4[1]; y[r + 2] = o4[2]; y[r + 3] = o4[3];
    }
    for (uint32_t r = r4; r < rows; r++) {
        y[r] = pq_dot_p2_g32_q8(q_pack + (size_t)r * q_stride, d_f16 + (size_t)r * d_stride, xq);
    }
#else
    (void)r4;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (uint32_t r = 0; r < rows; r++) {
        y[r] = pq_dot_p2_g32_q8(q_pack + (size_t)r * q_stride, d_f16 + (size_t)r * d_stride, xq);
    }
#endif
}

/* Full matrix-vector `y = W @ x` for `P4_G32` (uses 4-row AVX-512BW blocking + optional OpenMP!) */
static inline void pq_gemv_p4_g32_q8(
    const uint8_t *q_pack, const uint16_t *d_f16, const pq_q8_g32_t *xq,
    float *y, uint32_t rows)
{
    const size_t q_stride = (size_t)(xq->cols >> 1);
    const size_t d_stride = (size_t)(xq->cols >> 5);
    const uint32_t r4 = rows & ~3u;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (uint32_t r = 0; r < r4; r += 4) {
        float o4[4];
        pq_dot4_p4_g32_q8_avx512(
            q_pack + (size_t)(r + 0) * q_stride, d_f16 + (size_t)(r + 0) * d_stride,
            q_pack + (size_t)(r + 1) * q_stride, d_f16 + (size_t)(r + 1) * d_stride,
            q_pack + (size_t)(r + 2) * q_stride, d_f16 + (size_t)(r + 2) * d_stride,
            q_pack + (size_t)(r + 3) * q_stride, d_f16 + (size_t)(r + 3) * d_stride,
            xq, o4);
        y[r + 0] = o4[0]; y[r + 1] = o4[1]; y[r + 2] = o4[2]; y[r + 3] = o4[3];
    }
    for (uint32_t r = r4; r < rows; r++) {
        y[r] = pq_dot_p4_g32_q8(q_pack + (size_t)r * q_stride, d_f16 + (size_t)r * d_stride, xq);
    }
#else
    (void)r4;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (uint32_t r = 0; r < rows; r++) {
        y[r] = pq_dot_p4_g32_q8(q_pack + (size_t)r * q_stride, d_f16 + (size_t)r * d_stride, xq);
    }
#endif
}

#endif /* PRIME_SIMD_CPU_H */
