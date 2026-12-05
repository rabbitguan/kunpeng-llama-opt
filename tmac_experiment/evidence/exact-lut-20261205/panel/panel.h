#include <arm_neon.h>

namespace q8_lut {
struct group {
    int8_t lo[8][16];
    int8_t hi[8][16];
    float scale;
    int bias;
    bool single;
};

static void prepare(int k, const float * x, block_q8_0 * scratch, group * table) {
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x, scratch, k);
    for (int g = 0; g < k / 32; ++g) {
        const auto & q = scratch[g];
        table[g].scale = ggml_fp16_to_fp32(q.d);
        auto & dst = table[g];
        int sum = 0;
        int offset_sum = 0;
        int offsets[8];
        dst.single = true;
        for (int j = 0; j < 8; ++j) {
            int low = 0, high = 0;
            for (int i = 0; i < 4; ++i) {
                const int v = q.qs[4*j+i];
                low += v < 0 ? v : 0;
                high += v > 0 ? v : 0;
                sum += v;
            }
            dst.single &= high - low <= 255;
            offsets[j] = low + 128;
            offset_sum += offsets[j];
        }
        dst.bias = (dst.single ? 15 * offset_sum : 0) - 8 * sum;
        for (int j = 0; j < 8; ++j) {
            int sums[16] = {};
            for (int bit = 0; bit < 4; ++bit) {
                const int v = q.qs[4*j+bit];
                for (int i = 0; i < (1 << bit); ++i) {
                    sums[i+(1 << bit)] = sums[i] + v;
                }
            }
            if (dst.single) {
                for (int i = 0; i < 16; ++i) {
                    dst.lo[j][i] = sums[i] - offsets[j];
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

template<int Panels>
static void panel(int k, int channels, int col, const uint8_t * packed, const half * scales,
                  const group * table, float * dst) {
    const uint8x16_t mask = vdupq_n_u8(15);
    float32x4_t acc[Panels][2] = {};
    for (int g = 0; g < k / 32; ++g) {
        const auto * a = packed + (g * channels + col) * 16;
        int16x8_t l[Panels][4] = {};
        if (table[g].single) {
            for (int j = 0; j < 8; ++j) {
                const auto lut = vld1q_s8(table[g].lo[j]);
                for (int p = 0; p < Panels; ++p) {
                    const auto weight = vld1q_u8(a + p * 128 + j * 16);
                    const auto ll = vqtbl1q_s8(lut, vandq_u8(weight, mask));
                    const auto lh = vqtbl1q_s8(lut, vshrq_n_u8(weight, 4));
                    l[p][0] = vaddw_s8(l[p][0], vget_low_s8(ll));
                    l[p][1] = vaddw_high_s8(l[p][1], ll);
                    l[p][2] = vaddw_s8(l[p][2], vget_low_s8(lh));
                    l[p][3] = vaddw_high_s8(l[p][3], lh);
                }
            }
        } else {
            int16x8_t h[Panels][4] = {};
            for (int j = 0; j < 8; ++j) {
                const auto lo = vld1q_s8(table[g].lo[j]);
                const auto hi = vld1q_s8(table[g].hi[j]);
                for (int p = 0; p < Panels; ++p) {
                    const auto weight = vld1q_u8(a + p * 128 + j * 16);
                    const auto il = vandq_u8(weight, mask), ih = vshrq_n_u8(weight, 4);
                    const auto ll = vqtbl1q_s8(lo, il), lh = vqtbl1q_s8(lo, ih);
                    const auto hl = vqtbl1q_s8(hi, il), hh = vqtbl1q_s8(hi, ih);
                    l[p][0] = vaddw_s8(l[p][0], vget_low_s8(ll));
                    l[p][1] = vaddw_high_s8(l[p][1], ll);
                    l[p][2] = vaddw_s8(l[p][2], vget_low_s8(lh));
                    l[p][3] = vaddw_high_s8(l[p][3], lh);
                    h[p][0] = vaddw_s8(h[p][0], vget_low_s8(hl));
                    h[p][1] = vaddw_high_s8(h[p][1], hl);
                    h[p][2] = vaddw_s8(h[p][2], vget_low_s8(hh));
                    h[p][3] = vaddw_high_s8(h[p][3], hh);
                }
            }
            for (int p = 0; p < Panels; ++p) {
                for (int j = 0; j < 4; ++j) l[p][j] = join(l[p][j],h[p][j]);
            }
        }
        const auto bias = vdupq_n_s16(table[g].bias);
        const float scale = table[g].scale;
        for (int p = 0; p < Panels; ++p) {
            auto dot = vaddq_s16(l[p][0], vshlq_n_s16(l[p][1], 1));
            dot = vaddq_s16(dot, vshlq_n_s16(l[p][2], 2));
            dot = vaddq_s16(dot, vshlq_n_s16(l[p][3], 3));
            dot = vaddq_s16(dot, bias);
            const auto sd = vld1q_f16(scales + g * channels + col + p * 8);
            const auto s0 = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(sd)), scale);
            const auto s1 = vmulq_n_f32(vcvt_high_f32_f16(sd), scale);
            acc[p][0] = vfmaq_f32(acc[p][0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot))), s0);
            acc[p][1] = vfmaq_f32(acc[p][1], vcvtq_f32_s32(vmovl_high_s16(dot)), s1);
        }
    }
    for (int p = 0; p < Panels; ++p) {
        vst1q_f32(dst + col + 8*p, acc[p][0]);
        vst1q_f32(dst + col + 8*p + 4, acc[p][1]);
    }
}

static void tile(int k, int channels, const uint8_t * packed, const half * scales, const group * table, float * dst) {
    int col = 0;
    for (; col + 16 <= channels; col += 16) panel<2>(k, channels, col, packed, scales, table, dst);
    if (col < channels) panel<1>(k, channels, col, packed, scales, table, dst);
}
}
