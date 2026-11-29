#pragma once

#include "ggml-quants.h"
#include <stdint.h>
#include <stddef.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static inline float ggml_q8_gemv_scale(ggml_fp16_t d) {
#ifdef GGML_FP16_TO_FP32
    return GGML_FP16_TO_FP32(d);
#else
    return ggml_fp16_to_fp32(d);
#endif
}

#if defined(__ARM_FEATURE_SVE)
static inline svfloat32_t ggml_q8_gemv_acc_sve(svfloat32_t sum, svint8_t y, const block_q8_0 * x, float dy) {
    const svint32_t dot = svdot_s32(svdup_n_s32(0), svld1_s8(svptrue_b8(), x->qs), y);
    return svmla_n_f32_x(svptrue_b32(), sum, svcvt_f32_s32_x(svptrue_b32(), dot), ggml_q8_gemv_scale(x->d) * dy);
}
#elif defined(__ARM_FEATURE_DOTPROD)
static inline float32x4_t ggml_q8_gemv_acc_neon(float32x4_t sum, int8x16_t yl, int8x16_t yh, const block_q8_0 * x, float dy) {
    int32x4_t dot = vdotq_s32(vdupq_n_s32(0), vld1q_s8(x->qs), yl);
    dot = vdotq_s32(dot, vld1q_s8(x->qs + 16), yh);
    return vfmaq_n_f32(sum, vcvtq_f32_s32(dot), ggml_q8_gemv_scale(x->d) * dy);
}
#endif

// Each output keeps the original two-block accumulation order.
static inline bool ggml_q8_gemv4(int n, float * out, const void * weights, size_t stride, const void * activation) {
    if (n < 64 || n % 64) return false;
    const size_t bytes = (size_t) (n / 32) * sizeof(block_q8_0);
    if (stride < bytes || stride > (SIZE_MAX - bytes) / 3) return false;
    const block_q8_0 * x0 = (const block_q8_0 *) weights;
    const block_q8_0 * x1 = (const block_q8_0 *) ((const uint8_t *) weights + stride);
    const block_q8_0 * x2 = (const block_q8_0 *) ((const uint8_t *) weights + 2 * stride);
    const block_q8_0 * x3 = (const block_q8_0 *) ((const uint8_t *) weights + 3 * stride);
    const block_q8_0 * y = (const block_q8_0 *) activation;
#if defined(__ARM_FEATURE_SVE)
    if (svcntb() != 32) return false;
    svfloat32_t a0 = svdup_n_f32(0), a1 = svdup_n_f32(0), b0 = svdup_n_f32(0), b1 = svdup_n_f32(0);
    svfloat32_t c0 = svdup_n_f32(0), c1 = svdup_n_f32(0), d0 = svdup_n_f32(0), d1 = svdup_n_f32(0);
    for (int i = 0; i < n / 32; i += 2) {
        const svint8_t y0 = svld1_s8(svptrue_b8(), y[i].qs), y1 = svld1_s8(svptrue_b8(), y[i + 1].qs);
        const float s0 = ggml_q8_gemv_scale(y[i].d), s1 = ggml_q8_gemv_scale(y[i + 1].d);
        a0 = ggml_q8_gemv_acc_sve(a0, y0, x0 + i, s0);
        a1 = ggml_q8_gemv_acc_sve(a1, y1, x0 + i + 1, s1);
        b0 = ggml_q8_gemv_acc_sve(b0, y0, x1 + i, s0);
        b1 = ggml_q8_gemv_acc_sve(b1, y1, x1 + i + 1, s1);
        c0 = ggml_q8_gemv_acc_sve(c0, y0, x2 + i, s0);
        c1 = ggml_q8_gemv_acc_sve(c1, y1, x2 + i + 1, s1);
        d0 = ggml_q8_gemv_acc_sve(d0, y0, x3 + i, s0);
        d1 = ggml_q8_gemv_acc_sve(d1, y1, x3 + i + 1, s1);
    }
    out[0] = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), a0, a1));
    out[1] = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), b0, b1));
    out[2] = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), c0, c1));
    out[3] = svaddv_f32(svptrue_b32(), svadd_f32_x(svptrue_b32(), d0, d1));
    return true;
#elif defined(__ARM_FEATURE_DOTPROD)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0);
    float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), d0 = vdupq_n_f32(0), d1 = vdupq_n_f32(0);
    for (int i = 0; i < n / 32; i += 2) {
        const int8x16_t y0l = vld1q_s8(y[i].qs), y0h = vld1q_s8(y[i].qs + 16);
        const int8x16_t y1l = vld1q_s8(y[i + 1].qs), y1h = vld1q_s8(y[i + 1].qs + 16);
        const float s0 = ggml_q8_gemv_scale(y[i].d), s1 = ggml_q8_gemv_scale(y[i + 1].d);
        a0 = ggml_q8_gemv_acc_neon(a0, y0l, y0h, x0 + i, s0);
        a1 = ggml_q8_gemv_acc_neon(a1, y1l, y1h, x0 + i + 1, s1);
        b0 = ggml_q8_gemv_acc_neon(b0, y0l, y0h, x1 + i, s0);
        b1 = ggml_q8_gemv_acc_neon(b1, y1l, y1h, x1 + i + 1, s1);
        c0 = ggml_q8_gemv_acc_neon(c0, y0l, y0h, x2 + i, s0);
        c1 = ggml_q8_gemv_acc_neon(c1, y1l, y1h, x2 + i + 1, s1);
        d0 = ggml_q8_gemv_acc_neon(d0, y0l, y0h, x3 + i, s0);
        d1 = ggml_q8_gemv_acc_neon(d1, y1l, y1h, x3 + i + 1, s1);
    }
    out[0] = vaddvq_f32(vaddq_f32(a0, a1));
    out[1] = vaddvq_f32(vaddq_f32(b0, b1));
    out[2] = vaddvq_f32(vaddq_f32(c0, c1));
    out[3] = vaddvq_f32(vaddq_f32(d0, d1));
    return true;
#else
    (void) out; (void) x0; (void) x1; (void) x2; (void) x3; (void) y;
    return false;
#endif
}
