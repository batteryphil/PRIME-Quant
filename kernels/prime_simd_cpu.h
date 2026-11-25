/*
 * Copyright (c) 2026 Philip Bartsch (batteryphil). All Rights Reserved.
 *
 * PRIME-Quant Freestanding C99 SIMD CPU Kernels (`x86_64 AVX2` + `ARM64 NEON`)
 * ============================================================================
 * 1-cycle register lookup (`_mm_shuffle_epi8` / `pshufb` on x86_64, `vqtbl1q_s8` / `tbl`
 * on ARM64 NEON) for `P4_G32` (`[-127..+101]`) and `P2_G32` (`[-23, -7, +5, +17]`).
 */

#ifndef PRIME_SIMD_CPU_H
#define PRIME_SIMD_CPU_H

#include <stdint.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define PQ_USE_NEON 1
#endif

static const int8_t PQ_P4_LUT[16] = {
    -127, -101, -80, -62, -46, -33, -21, -10, 0, 10, 21, 33, 46, 62, 80, 101
};

static const int8_t PQ_P2_LUT[16] = {
    -23, -7, 5, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static inline float pq_fp16_to_fp32(uint16_t h) {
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
#endif

/* Dot product of one `P4_G32` row (`q_pack[cols/2]` interleaved `lo|hi<<4` + `d_f16[cols/32]`) with `x[cols]` */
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

/* Dot product of one `P2_G32` row (`[-23, -7, +5, +17]`, `q_pack[cols/4]` `c0|c1<<2|c2<<4|c3<<6` + `d_f16[cols/32]`) */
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
        /* Load 8 packed bytes (32 2-bit crumbs) into lower 64 bits of 128-bit XMM */
        __m128i raw = _mm_loadl_epi64((const __m128i *)(const void *)(q_pack + (b << 3)));
        __m128i c0  = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m03));
        __m128i c1  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 2), m03));
        __m128i c2  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m03));
        __m128i c3  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 6), m03));
        /* Interleave [c0, c1] and [c2, c3] -> [c0, c1, c2, c3] in exact lane order 0..31 */
        __m128i p01 = _mm_unpacklo_epi8(c0, c1); /* 16 bytes: b0_c0, b0_c1, b1_c0, b1_c1, ... */
        __m128i p23 = _mm_unpacklo_epi8(c2, c3); /* 16 bytes: b0_c2, b0_c3, b1_c2, b1_c3, ... */
        __m128i w_lo = _mm_unpacklo_epi16(p01, p23); /* weights  0..15 */
        __m128i w_hi = _mm_unpackhi_epi16(p01, p23); /* weights 16..31 */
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

/* Dot product of one `Q2_G32` row (`[-2, -1, 0, +1]`, `q_pack[cols/4]` + `d_f16[cols/32]`) */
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

#endif /* PRIME_SIMD_CPU_H */
