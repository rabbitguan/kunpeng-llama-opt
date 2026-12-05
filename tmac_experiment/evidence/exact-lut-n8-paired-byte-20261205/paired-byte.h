#include <arm_neon.h>

namespace q8_lut {
struct group {
    int8_t lo[8][16];
    int8_t hi[8][16];
    float scale;
    int bias;
    bool single;
    int wide_index;
    bool pairable;
};

static void prepare(int k, const float * x, block_q8_0 * scratch, group * table) {
    static const bool paired_byte = std::getenv("TMAC_EXACT_N8_PAIRED_BYTE") != nullptr;
    static const bool sparse = std::getenv("TMAC_EXACT_N8_SPARSE_WIDE") != nullptr;
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x, scratch, k);
    for (int g = 0; g < k / 32; ++g) {
        const auto & q = scratch[g];
        table[g].scale = ggml_fp16_to_fp32(q.d);
        auto & dst = table[g];
        int sum = 0;
        int offset_sum = 0;
        int offsets[8];
        int spans[8];
        int wide_count = 0;
        int last_wide = -1;
        for (int j = 0; j < 8; ++j) {
            int low = 0, high = 0;
            for (int i = 0; i < 4; ++i) {
                const int v = q.qs[4*j+i];
                low += v < 0 ? v : 0;
                high += v > 0 ? v : 0;
                sum += v;
            }
            if (high - low > 255) {
                ++wide_count;
                last_wide = j;
            }
            spans[j] = high - low;
            offsets[j] = low;
            offset_sum += low;
        }
        dst.pairable = paired_byte && wide_count == 0;
        if (dst.pairable) {
            for (int j = 0; j < 8; j += 2) {
                dst.pairable &= (spans[j]+1)/2 + (spans[j+1]+1)/2 <= 127;
            }
        }
        for (int j = 0; j < 8; ++j) {
            const int center = dst.pairable ? spans[j]/2 : 128;
            offsets[j] += center;
            offset_sum += center;
        }
        dst.single = wide_count == 0;
        dst.wide_index = sparse && wide_count == 1 ? last_wide : -1;
        if (dst.wide_index >= 0) {
            offset_sum -= offsets[dst.wide_index];
        }
        dst.bias = ((dst.single || dst.wide_index >= 0) ? 15 * offset_sum : 0) - 8 * sum;
        for (int j = 0; j < 8; ++j) {
            int sums[16] = {};
            for (int bit = 0; bit < 4; ++bit) {
                const int v = q.qs[4*j+bit];
                for (int i = 0; i < (1 << bit); ++i) {
                    sums[i+(1 << bit)] = sums[i] + v;
                }
            }
            if (dst.single || (dst.wide_index >= 0 && j != dst.wide_index)) {
                for (int i = 0; i < 16; ++i) {
                    dst.lo[j][i] = sums[i] - offsets[j];
                    if (dst.wide_index >= 0) dst.hi[j][i] = 0;
                }
            } else {
                for (int i = 0; i < 16; ++i) {
                    const int lo = unsigned(sums[i]) & 63;
                    dst.lo[j][i] = lo;
                    dst.hi[j][i] = (sums[i] - lo) / 64;
                }
            }
        }
    }
}

static int16x8_t join(int16x8_t lo, int16x8_t hi) {
    return vaddq_s16(lo, vshlq_n_s16(hi, 6));
}

static void tile(int k, int channels, const uint8_t * packed, const group * table, float * dst) {
    const uint8x16_t mask = vdupq_n_u8(15);
    for (int col = 0; col < channels; col += 8) {
        float32x4_t acc0 = vdupq_n_f32(0);
        float32x4_t acc1 = vdupq_n_f32(0);
        for (int g = 0; g < k / 32; ++g) {
            const auto * a = packed + ((col / 8) * (k / 32) + g) * 144;
            int16x8_t l[4] = {};
            if (table[g].single) {
                for (int j = 0; j < 8; ++j) {
                    const auto weight = vld1q_u8(a + 16*j);
                    const auto lut = vld1q_s8(table[g].lo[j]);
                    const auto ll = vqtbl1q_s8(lut, vandq_u8(weight, mask));
                    const auto lh = vqtbl1q_s8(lut, vshrq_n_u8(weight, 4));
                    l[0] = vaddw_s8(l[0], vget_low_s8(ll));
                    l[1] = vaddw_high_s8(l[1], ll);
                    l[2] = vaddw_s8(l[2], vget_low_s8(lh));
                    l[3] = vaddw_high_s8(l[3], lh);
                }
            } else {
                int16x8_t h[4] = {};
                for (int j = 0; j < 8; ++j) {
                    const uint8x16_t weight = vld1q_u8(a + 16*j);
                    const uint8x16_t il = vandq_u8(weight, mask);
                    const uint8x16_t ih = vshrq_n_u8(weight, 4);
                    const int8x16_t lo = vld1q_s8(table[g].lo[j]);
                    const int8x16_t hi = vld1q_s8(table[g].hi[j]);
                    const int8x16_t ll = vqtbl1q_s8(lo, il), lh = vqtbl1q_s8(lo, ih);
                    const int8x16_t hl = vqtbl1q_s8(hi, il), hh = vqtbl1q_s8(hi, ih);
                    l[0] = vaddw_s8(l[0], vget_low_s8(ll));
                    l[1] = vaddw_high_s8(l[1], ll);
                    l[2] = vaddw_s8(l[2], vget_low_s8(lh));
                    l[3] = vaddw_high_s8(l[3], lh);
                    h[0] = vaddw_s8(h[0], vget_low_s8(hl));
                    h[1] = vaddw_high_s8(h[1], hl);
                    h[2] = vaddw_s8(h[2], vget_low_s8(hh));
                    h[3] = vaddw_high_s8(h[3], hh);
                }
                for (int j = 0; j < 4; ++j) l[j] = join(l[j], h[j]);
            }
            const auto b0 = l[0], b1 = l[1], b2 = l[2], b3 = l[3];
            auto dot = vaddq_s16(b0, vshlq_n_s16(b1, 1));
            dot = vaddq_s16(dot, vshlq_n_s16(b2, 2));
            dot = vaddq_s16(dot, vshlq_n_s16(b3, 3));
            dot = vaddq_s16(dot, vdupq_n_s16(table[g].bias));
            const auto sd = vld1q_f16(reinterpret_cast<const half *>(a + 128));
            const auto s0 = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(sd)), table[g].scale);
            const auto s1 = vmulq_n_f32(vcvt_high_f32_f16(sd), table[g].scale);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot))), s0);
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_high_s16(dot)), s1);
        }
        vst1q_f32(dst + col, acc0);
        vst1q_f32(dst + col + 4, acc1);
    }
}

static void tile8(int k, int channels, const uint8_t * packed,
                  const group * const tables[8], float * const dst[8]) {
    const uint8x16_t mask = vdupq_n_u8(15);
    for (int col = 0; col < channels; col += 8) {
        float32x4_t acc0[8] = {}, acc1[8] = {};
        for (int g = 0; g < k / 32; ++g) {
            const auto * a = packed + ((col / 8) * (k / 32) + g) * 144;
            uint8x16_t il[8], ih[8];
            for (int j = 0; j < 8; ++j) {
                const auto packed_indices = vld1q_u8(a + 16*j);
                il[j] = vandq_u8(packed_indices, mask);
                ih[j] = vshrq_n_u8(packed_indices, 4);
            }
            const auto sd = vld1q_f16(reinterpret_cast<const half *>(a + 128));
            const auto sd0 = vcvt_f32_f16(vget_low_f16(sd));
            const auto sd1 = vcvt_high_f32_f16(sd);
            for (int row = 0; row < 8; ++row) {
                const auto & t = tables[row][g];
                int16x8_t l[4] = {};
                if (t.single) {
                    for (int j = 0; j < 8; ++j) {
                        const auto lut = vld1q_s8(t.lo[j]);
                        const auto ll = vqtbl1q_s8(lut, il[j]);
                        const auto lh = vqtbl1q_s8(lut, ih[j]);
                        l[0] = vaddw_s8(l[0], vget_low_s8(ll));
                        l[1] = vaddw_high_s8(l[1], ll);
                        l[2] = vaddw_s8(l[2], vget_low_s8(lh));
                        l[3] = vaddw_high_s8(l[3], lh);
                    }
                } else {
                    int16x8_t h[4] = {};
                    for (int j = 0; j < 8; ++j) {
                        const int8x16_t lo = vld1q_s8(t.lo[j]);
                        const int8x16_t hi = vld1q_s8(t.hi[j]);
                        const int8x16_t ll = vqtbl1q_s8(lo, il[j]), lh = vqtbl1q_s8(lo, ih[j]);
                        const int8x16_t hl = vqtbl1q_s8(hi, il[j]), hh = vqtbl1q_s8(hi, ih[j]);
                        l[0] = vaddw_s8(l[0], vget_low_s8(ll));
                        l[1] = vaddw_high_s8(l[1], ll);
                        l[2] = vaddw_s8(l[2], vget_low_s8(lh));
                        l[3] = vaddw_high_s8(l[3], lh);
                        h[0] = vaddw_s8(h[0], vget_low_s8(hl));
                        h[1] = vaddw_high_s8(h[1], hl);
                        h[2] = vaddw_s8(h[2], vget_low_s8(hh));
                        h[3] = vaddw_high_s8(h[3], hh);
                    }
                    for (int j = 0; j < 4; ++j) l[j] = join(l[j], h[j]);
                }
                const auto b0 = l[0], b1 = l[1], b2 = l[2], b3 = l[3];
                auto dot = vaddq_s16(b0, vshlq_n_s16(b1, 1));
                dot = vaddq_s16(dot, vshlq_n_s16(b2, 2));
                dot = vaddq_s16(dot, vshlq_n_s16(b3, 3));
                dot = vaddq_s16(dot, vdupq_n_s16(t.bias));
                const auto s0 = vmulq_n_f32(sd0, t.scale);
                const auto s1 = vmulq_n_f32(sd1, t.scale);
                acc0[row] = vfmaq_f32(acc0[row], vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot))), s0);
                acc1[row] = vfmaq_f32(acc1[row], vcvtq_f32_s32(vmovl_high_s16(dot)), s1);
            }
        }
        for (int row = 0; row < 8; ++row) {
            vst1q_f32(dst[row] + col, acc0[row]);
            vst1q_f32(dst[row] + col + 4, acc1[row]);
        }
    }
}

static void tile_pair(int k, int channels, const uint8_t * packed,
                      const group * const tables[2], float * const dst[2]) {
    const auto mask = vdupq_n_u8(15);
    for (int col = 0; col < channels; col += 8) {
        float32x4_t acc0[2] = {}, acc1[2] = {};
        for (int g = 0; g < k / 32; ++g) {
            const auto * a = packed + ((col / 8) * (k / 32) + g) * 144;
            int16x8_t lo[2][4] = {};
            const bool narrow = tables[0][g].single && tables[1][g].single;
            if (narrow) {
                for (int j = 0; j < 8; ++j) {
                    const auto weight = vld1q_u8(a + 16*j);
                    const auto il = vandq_u8(weight, mask);
                    const auto ih = vshrq_n_u8(weight, 4);
                    for (int row = 0; row < 2; ++row) {
                        const auto lut = vld1q_s8(tables[row][g].lo[j]);
                        const auto a0 = vqtbl1q_s8(lut, il);
                        const auto a1 = vqtbl1q_s8(lut, ih);
                        lo[row][0] = vaddw_s8(lo[row][0], vget_low_s8(a0));
                        lo[row][1] = vaddw_high_s8(lo[row][1], a0);
                        lo[row][2] = vaddw_s8(lo[row][2], vget_low_s8(a1));
                        lo[row][3] = vaddw_high_s8(lo[row][3], a1);
                    }
                }
            } else {
                int16x8_t hi[2][4] = {};
                for (int j = 0; j < 8; ++j) {
                    const auto weight = vld1q_u8(a + 16*j);
                    const auto il = vandq_u8(weight, mask);
                    const auto ih = vshrq_n_u8(weight, 4);
                    for (int row = 0; row < 2; ++row) {
                        const auto & t = tables[row][g];
                        const auto lut = vld1q_s8(t.lo[j]);
                        const auto a0 = vqtbl1q_s8(lut, il);
                        const auto a1 = vqtbl1q_s8(lut, ih);
                        lo[row][0] = vaddw_s8(lo[row][0], vget_low_s8(a0));
                        lo[row][1] = vaddw_high_s8(lo[row][1], a0);
                        lo[row][2] = vaddw_s8(lo[row][2], vget_low_s8(a1));
                        lo[row][3] = vaddw_high_s8(lo[row][3], a1);
                        if (!t.single) {
                            const auto upper = vld1q_s8(t.hi[j]);
                            const auto b0 = vqtbl1q_s8(upper, il);
                            const auto b1 = vqtbl1q_s8(upper, ih);
                            hi[row][0] = vaddw_s8(hi[row][0], vget_low_s8(b0));
                            hi[row][1] = vaddw_high_s8(hi[row][1], b0);
                            hi[row][2] = vaddw_s8(hi[row][2], vget_low_s8(b1));
                            hi[row][3] = vaddw_high_s8(hi[row][3], b1);
                        }
                    }
                }
                for (int row = 0; row < 2; ++row) {
                    for (int j = 0; j < 4; ++j) lo[row][j] = join(lo[row][j], hi[row][j]);
                }
            }
            const auto sd = vld1q_f16(reinterpret_cast<const half *>(a + 128));
            const auto s0 = vcvt_f32_f16(vget_low_f16(sd));
            const auto s1 = vcvt_high_f32_f16(sd);
            for (int row = 0; row < 2; ++row) {
                const auto & t = tables[row][g];
                auto dot = vaddq_s16(lo[row][0], vshlq_n_s16(lo[row][1], 1));
                dot = vaddq_s16(dot, vshlq_n_s16(lo[row][2], 2));
                dot = vaddq_s16(dot, vshlq_n_s16(lo[row][3], 3));
                dot = vaddq_s16(dot, vdupq_n_s16(t.bias));
                acc0[row] = vfmaq_f32(acc0[row], vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot))), vmulq_n_f32(s0, t.scale));
                acc1[row] = vfmaq_f32(acc1[row], vcvtq_f32_s32(vmovl_high_s16(dot)), vmulq_n_f32(s1, t.scale));
            }
        }
        for (int row = 0; row < 2; ++row) {
            vst1q_f32(dst[row] + col, acc0[row]);
            vst1q_f32(dst[row] + col + 4, acc1[row]);
        }
    }
}

static inline void accumulate_lookup(int16x8_t (&sum)[4], const int8_t * table,
                                     uint8x16_t lo, uint8x16_t hi) {
    const auto lut = vld1q_s8(table);
    const auto low = vqtbl1q_s8(lut, lo);
    const auto high = vqtbl1q_s8(lut, hi);
    sum[0] = vaddw_s8(sum[0], vget_low_s8(low));
    sum[1] = vaddw_high_s8(sum[1], low);
    sum[2] = vaddw_s8(sum[2], vget_low_s8(high));
    sum[3] = vaddw_high_s8(sum[3], high);
}

template<bool Wide0, bool Wide1>
static inline void pair_sums(const uint8_t * a, const group & t0, const group & t1, int16x8_t (&sum)[2][4]) {
    int16x8_t high0[4] = {}, high1[4] = {};
    const auto mask = vdupq_n_u8(15);
    for (int j = 0; j < 8; ++j) {
        const auto weights = vld1q_u8(a + j*16);
        const auto lo = vandq_u8(weights, mask);
        const auto hi = vshrq_n_u8(weights, 4);
        accumulate_lookup(sum[0], t0.lo[j], lo, hi);
        accumulate_lookup(sum[1], t1.lo[j], lo, hi);
        if constexpr (Wide0) accumulate_lookup(high0, t0.hi[j], lo, hi);
        if constexpr (Wide1) accumulate_lookup(high1, t1.hi[j], lo, hi);
    }
    for (int j = 0; j < 4; ++j) {
        if constexpr (Wide0) sum[0][j] = join(sum[0][j], high0[j]);
        if constexpr (Wide1) sum[1][j] = join(sum[1][j], high1[j]);
    }
}
static inline void add_sparse_high(const uint8_t * a, const group & t, int16x8_t (&sum)[4]) {
    if (t.wide_index < 0) return;
    const auto weight = vld1q_u8(a + t.wide_index * 16);
    const auto mask = vdupq_n_u8(15);
    int16x8_t high[4] = {};
    accumulate_lookup(high, t.hi[t.wide_index], vandq_u8(weight, mask), vshrq_n_u8(weight, 4));
    for (int j = 0; j < 4; ++j) sum[j] = join(sum[j], high[j]);
}


template<bool Byte>
static inline void accumulate_pair(int16x8_t (&sum)[4], const group & table, int j,
                                   uint8x16_t lo0, uint8x16_t hi0, uint8x16_t lo1, uint8x16_t hi1) {
    if constexpr (Byte) {
        const auto t0 = vld1q_s8(table.lo[j]);
        const auto t1 = vld1q_s8(table.lo[j+1]);
        const auto lower = vaddq_s8(vqtbl1q_s8(t0,lo0),vqtbl1q_s8(t1,lo1));
        const auto upper = vaddq_s8(vqtbl1q_s8(t0,hi0),vqtbl1q_s8(t1,hi1));
        sum[0] = vaddw_s8(sum[0], vget_low_s8(lower));
        sum[1] = vaddw_high_s8(sum[1], lower);
        sum[2] = vaddw_s8(sum[2], vget_low_s8(upper));
        sum[3] = vaddw_high_s8(sum[3], upper);
    } else {
        accumulate_lookup(sum,table.lo[j],lo0,hi0);
        accumulate_lookup(sum,table.lo[j+1],lo1,hi1);
    }
}

template<bool Byte0, bool Byte1>
static inline void pair_byte_sums(const uint8_t * a, const group & t0, const group & t1, int16x8_t (&sum)[2][4]) {
    const auto mask = vdupq_n_u8(15);
    for (int j = 0; j < 8; j += 2) {
        const auto w0 = vld1q_u8(a + 16*j);
        const auto w1 = vld1q_u8(a + 16*(j+1));
        const auto lo0 = vandq_u8(w0,mask), hi0 = vshrq_n_u8(w0,4);
        const auto lo1 = vandq_u8(w1,mask), hi1 = vshrq_n_u8(w1,4);
        accumulate_pair<Byte0>(sum[0],t0,j,lo0,hi0,lo1,hi1);
        accumulate_pair<Byte1>(sum[1],t1,j,lo0,hi0,lo1,hi1);
    }
}
static void tile_pair_specialized(int k, int channels, const uint8_t * packed,
                      const group * const tables[2], float * const dst[2]) {
    for (int col = 0; col < channels; col += 8) {
        float32x4_t acc0[2] = {}, acc1[2] = {};
        for (int g = 0; g < k / 32; ++g) {
            const auto * a = packed + ((col / 8) * (k / 32) + g) * 144;
            int16x8_t lo[2][4] = {};
            const auto & t0 = tables[0][g], & t1 = tables[1][g];
            const bool narrow0 = t0.single || t0.wide_index >= 0;
            const bool narrow1 = t1.single || t1.wide_index >= 0;
            if (t0.single && t1.single && (t0.pairable || t1.pairable)) {
                if (t0.pairable) {
                    if (t1.pairable) pair_byte_sums<true, true>(a, t0, t1, lo);
                    else             pair_byte_sums<true, false>(a, t0, t1, lo);
                } else {
                    pair_byte_sums<false, true>(a, t0, t1, lo);
                }
            } else if (narrow0) {
                if (narrow1) pair_sums<false, false>(a, t0, t1, lo);
                else         pair_sums<false, true >(a, t0, t1, lo);
            } else {
                if (narrow1) pair_sums<true, false>(a, t0, t1, lo);
                else         pair_sums<true, true >(a, t0, t1, lo);
            }
            add_sparse_high(a, t0, lo[0]);
            add_sparse_high(a, t1, lo[1]);
            const auto sd = vld1q_f16(reinterpret_cast<const half *>(a + 128));
            const auto s0 = vcvt_f32_f16(vget_low_f16(sd));
            const auto s1 = vcvt_high_f32_f16(sd);
            for (int row = 0; row < 2; ++row) {
                const auto & t = tables[row][g];
                auto dot = vaddq_s16(lo[row][0], vshlq_n_s16(lo[row][1], 1));
                dot = vaddq_s16(dot, vshlq_n_s16(lo[row][2], 2));
                dot = vaddq_s16(dot, vshlq_n_s16(lo[row][3], 3));
                dot = vaddq_s16(dot, vdupq_n_s16(t.bias));
                acc0[row] = vfmaq_f32(acc0[row], vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot))), vmulq_n_f32(s0, t.scale));
                acc1[row] = vfmaq_f32(acc1[row], vcvtq_f32_s32(vmovl_high_s16(dot)), vmulq_n_f32(s1, t.scale));
            }
        }
        for (int row = 0; row < 2; ++row) {
            vst1q_f32(dst[row] + col, acc0[row]);
            vst1q_f32(dst[row] + col + 4, acc1[row]);
        }
    }
}
}
