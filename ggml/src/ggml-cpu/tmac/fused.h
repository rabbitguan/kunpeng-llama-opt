#pragma once

#include <arm_neon.h>
#include <cstdint>
#include <cstring>

extern "C" {
int32_t partial_max_reset(void * scales);
int32_t partial_max_g4_int8_k8(void * scales, void * input);
}
int32_t lut_ctor_g4_int8_k0_b4(int32_t k, int8_t * lut, void * input, void * scales, void * biases);

#if defined(__clang__)
#define GGML_TMAC_UNROLL_ROWS _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define GGML_TMAC_UNROLL_ROWS _Pragma("GCC unroll 2")
#else
#define GGML_TMAC_UNROLL_ROWS
#endif

namespace ggml_tmac {

struct row {
    const int8_t * lut;
    const float16_t * scales;
    const float16_t * biases;
    float * output;
};

inline int16x8_t add_low(int16x8_t sum, int8x16_t values) {
#if defined(__GNUC__) && !defined(__clang__)
    // GCC 10 copies the low half before the equivalent intrinsic.
    int16x8_t result;
    __asm__("saddw %0.8h, %1.8h, %2.8b" : "=w"(result) : "w"(sum), "w"(values));
    return result;
#else
    return vaddw_s8(sum, vget_low_s8(values));
#endif
}

inline int16x8_t add_pair_low(int8x16_t a, int8x16_t b) {
#if defined(__GNUC__) && !defined(__clang__)
    int16x8_t result;
    __asm__("saddl %0.8h, %1.8b, %2.8b" : "=w"(result) : "w"(a), "w"(b));
    return result;
#else
    return vaddl_s8(vget_low_s8(a), vget_low_s8(b));
#endif
}

inline void pack(int k, const uint8_t * weights, const float16_t * scales, uint8_t * packed, float16_t * packed_scales) {
    const int groups = k / 32;
    for (int block = 0; block < 8; ++block) {
        for (int group = 0; group < groups; ++group) {
            const size_t from = size_t(group) * 8 + block;
            const size_t to = size_t(block) * groups + group;
            std::memcpy(packed + to * 128, weights + from * 128, 128);
            std::memcpy(packed_scales + to * 8, scales + from * 8, 8 * sizeof(float16_t));
        }
    }
}

template<int Groups>
inline void pack_k_blocked(int k, const uint8_t * weights, const float16_t * scales, uint8_t * packed, float16_t * packed_scales) {
    static_assert(Groups == 16 || Groups == 32 || Groups == 64, "unsupported K block");
    const int groups = k / 32;
    for (int first = 0; first < groups; first += Groups) {
        const int count = groups - first < Groups ? groups - first : Groups;
        for (int block = 0; block < 8; ++block) {
            for (int offset = 0; offset < count; ++offset) {
                const size_t from = size_t(first + offset) * 8 + block;
                const size_t to = size_t(first) * 8 + block * count + offset;
                std::memcpy(packed + to * 128, weights + from * 128, 128);
                std::memcpy(packed_scales + to * 8, scales + from * 8, 8 * sizeof(float16_t));
            }
        }
    }
}

inline void prepare(int groups, float16_t * input, int8_t * lut, float16_t * scales, float16_t * biases) {
    for (int group = 0; group < groups; ++group) {
        partial_max_reset(scales + group);
        partial_max_g4_int8_k8(scales + group, input + group * 32);
    }
    for (int group = 0; group < groups; ++group) {
        lut_ctor_g4_int8_k0_b4(32, lut + group * 128, input + group * 32, scales + group, biases + group);
    }
}

struct group_range {
    int first;
    int last;
    float16_t * state;
};

// The frozen layout has 256 bit-plane entries for 64 output channels.
template<int Rows, int PrefetchGroups = 0, bool GroupRange = false, bool PackedGroups = false>
inline void fused(int k, const uint8_t * weights, const float16_t * scales, const row (&input)[Rows], int block_begin = 0, int block_end = 8, const group_range * range = nullptr) {
    static_assert(Rows == 1 || Rows == 2, "unsupported T-MAC row count");
    static_assert(PrefetchGroups >= 0 && PrefetchGroups <= 32, "unsupported prefetch distance");
    static_assert(!PackedGroups || (GroupRange && PrefetchGroups == 0), "packed K blocks require a range without prefetch");
    const uint8x16_t mask = vdupq_n_u8(15);
    for (int block = block_begin; block < block_end; ++block) {
        float16x8_t partial[Rows][4];
        GGML_TMAC_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            for (int plane = 0; plane < 4; ++plane) {
                if constexpr (GroupRange) {
                    partial[r][plane] = range->first ? vld1q_f16(range->state + ((block * Rows + r) * 4 + plane) * 8) : vdupq_n_f16(0);
                } else {
                    partial[r][plane] = vdupq_n_f16(0);
                }
            }
        }
        for (int group = GroupRange ? range->first : 0; group < (GroupRange ? range->last : k / 32); ++group) {
            int16x8_t sums[Rows][4];
            const size_t index = PackedGroups ? size_t(range->first) * 8 + block * (range->last - range->first) + group - range->first : size_t(block) * (k / 32) + group;
            const uint8_t * group_weights = weights + index * 128;
#if defined(__GNUC__) || defined(__clang__)
            if constexpr (PrefetchGroups > 0) {
                if (group + PrefetchGroups < k / 32) {
                    __builtin_prefetch(group_weights + PrefetchGroups * 128, 0, 2);
                    __builtin_prefetch(group_weights + PrefetchGroups * 128 + 64, 0, 2);
                    __builtin_prefetch(scales + (size_t(block) * (k / 32) + group + PrefetchGroups) * 8, 0, 2);
                }
            }
#else
            static_assert(PrefetchGroups == 0, "prefetch requires GCC or Clang");
#endif
            const uint8x16_t packed0 = vld1q_u8(group_weights);
            const uint8x16_t packed1 = vld1q_u8(group_weights + 16);
            const uint8x16_t low0 = vandq_u8(packed0, mask), high0 = vshrq_n_u8(packed0, 4);
            const uint8x16_t low1 = vandq_u8(packed1, mask), high1 = vshrq_n_u8(packed1, 4);
            GGML_TMAC_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
                const int8x16_t table0 = vld1q_s8(input[r].lut + group * 128);
                const int8x16_t table1 = vld1q_s8(input[r].lut + group * 128 + 16);
                const int8x16_t bottom0 = vqtbl1q_s8(table0, low0), top0 = vqtbl1q_s8(table0, high0);
                const int8x16_t bottom1 = vqtbl1q_s8(table1, low1), top1 = vqtbl1q_s8(table1, high1);
                sums[r][0] = add_pair_low(bottom0, bottom1);
                sums[r][1] = vaddl_high_s8(bottom0, bottom1);
                sums[r][2] = add_pair_low(top0, top1);
                sums[r][3] = vaddl_high_s8(top0, top1);
            }
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
// Limit live lookup temporaries on GCC 10.
#pragma GCC unroll 2
#endif
            for (int j = 2; j < 8; ++j) {
                const uint8x16_t packed = vld1q_u8(group_weights + j * 16);
                const uint8x16_t low = vandq_u8(packed, mask);
                const uint8x16_t high = vshrq_n_u8(packed, 4);
                GGML_TMAC_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    const int8x16_t table = vld1q_s8(input[r].lut + group * 128 + j * 16);
                    const int8x16_t bottom = vqtbl1q_s8(table, low);
                    const int8x16_t top = vqtbl1q_s8(table, high);
                    sums[r][0] = add_low(sums[r][0], bottom);
                    sums[r][1] = vaddw_high_s8(sums[r][1], bottom);
                    sums[r][2] = add_low(sums[r][2], top);
                    sums[r][3] = vaddw_high_s8(sums[r][3], top);
                }
            }
            const float16x8_t scale = vld1q_f16(scales + index * 8);
            GGML_TMAC_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
                const float16x8_t lut_scale = vdupq_n_f16(input[r].scales[group]);
                const float16x8_t bias = vdupq_n_f16(input[r].biases[group]);
                const float16x8_t v0 = vcvtq_f16_s16(sums[r][0]) * lut_scale + bias;
                const float16x8_t v1 = vcvtq_f16_s16(sums[r][1]) * lut_scale;
                const float16x8_t v2 = vcvtq_f16_s16(sums[r][2]) * lut_scale;
                const float16x8_t v3 = vcvtq_f16_s16(sums[r][3]) * lut_scale;
                partial[r][0] = partial[r][0] + v0 * scale;
                partial[r][1] = partial[r][1] + v1 * scale;
                partial[r][2] = partial[r][2] + v2 * scale;
                partial[r][3] = partial[r][3] + v3 * scale;
            }
        }
        if constexpr (GroupRange) {
            if (range->last < k / 32) {
                GGML_TMAC_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    for (int plane = 0; plane < 4; ++plane) {
                        vst1q_f16(range->state + ((block * Rows + r) * 4 + plane) * 8, partial[r][plane]);
                    }
                }
                continue;
            }
        }
        GGML_TMAC_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
#if defined(TMAC_HALF_STORAGE_FALLBACK)
            const float32x4_t low = ((vcvt_f32_f16(vget_low_f16(partial[r][0])) * 0.5f + vcvt_f32_f16(vget_low_f16(partial[r][1]))) + vcvt_f32_f16(vget_low_f16(partial[r][2])) * 2.0f) + vcvt_f32_f16(vget_low_f16(partial[r][3])) * 4.0f;
            const float32x4_t high = ((vcvt_high_f32_f16(partial[r][0]) * 0.5f + vcvt_high_f32_f16(partial[r][1])) + vcvt_high_f32_f16(partial[r][2]) * 2.0f) + vcvt_high_f32_f16(partial[r][3]) * 4.0f;
            // Keep the original final FP16 rounding before writing FP32 output.
            vst1q_f32(input[r].output + block * 8, vcvt_f32_f16(vcvt_f16_f32(low)));
            vst1q_f32(input[r].output + block * 8 + 4, vcvt_f32_f16(vcvt_f16_f32(high)));
#else
            const float16x8_t merged = ((partial[r][0] * vdupq_n_f16(0.5f) + partial[r][1]) + partial[r][2] * vdupq_n_f16(2.0f)) + partial[r][3] * vdupq_n_f16(4.0f);
            vst1q_f32(input[r].output + block * 8, vcvt_f32_f16(vget_low_f16(merged)));
            vst1q_f32(input[r].output + block * 8 + 4, vcvt_high_f32_f16(merged));
#endif
        }
    }
}

template<int PrefetchGroups, int Rows>
inline void fused_prefetched(int k, const uint8_t * weights, const float16_t * scales, const row (&input)[Rows], int block_begin = 0, int block_end = 8) {
    fused<Rows, PrefetchGroups>(k, weights, scales, input, block_begin, block_end);
}

template<int Groups, bool PackedGroups = false, int Rows>
inline void fused_k_blocked(int k, const uint8_t * weights, const float16_t * scales, const row (&input)[Rows], int block_begin = 0, int block_end = 8) {
    static_assert(Groups == 16 || Groups == 32 || Groups == 64, "unsupported K block");
    alignas(64) float16_t state[8 * Rows * 4 * 8];
    // Save FP16 state between chunks without changing each output's group order.
    for (int first = 0; first < k / 32; first += Groups) {
        const int last = first + Groups < k / 32 ? first + Groups : k / 32;
        const group_range range = {first, last, state};
        fused<Rows, 0, true, PackedGroups>(k, weights, scales, input, block_begin, block_end, &range);
    }
}

template<int Groups, int Rows>
inline void fused_k_packed(int k, const uint8_t * weights, const float16_t * scales, const row (&input)[Rows], int block_begin = 0, int block_end = 8) {
    fused_k_blocked<Groups, true>(k, weights, scales, input, block_begin, block_end);
}

} // namespace ggml_tmac

#undef GGML_TMAC_UNROLL_ROWS
