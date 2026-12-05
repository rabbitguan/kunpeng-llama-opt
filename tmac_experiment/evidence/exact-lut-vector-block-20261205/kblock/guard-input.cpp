#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using half = __fp16;
#include "q8-lut.h"

static size_t pack_offset(int groups, int panels, int g, int panel) {
    size_t offset = 0;
    for (int start = 0; start < groups; start += 32) {
        const int count = std::min(32, groups - start);
        if (g >= start && g < start + count) {
            return (offset + panel * count + g - start) * 144;
        }
        offset += count * panels;
    }
    std::abort();
}

int main() {
    constexpr int k = 1088, cols = 24;
    constexpr float sentinel = 123456.0f;
    const auto floats = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    int single = 0;
    int dual = 0;
    for (int trial = 0; trial < 128; ++trial) {
        float x[k];
        uint8_t packed[(k / 32) * (cols / 8) * 144] = {};
        half scales[cols * (k / 32)];
        int8_t q4[cols][k];
        for (int i = 0; i < k; ++i) {
            x[i] = trial % 5 == 0 ? (i % 4 < 2 ? (i % 2 == 0 ? 1.0f : -1.0f) : 0.0f) : trial % 7 == 0 ? -1.f : float((trial * 19 + i * 23) % 255 - 127);
        }
        for (int c = 0; c < cols; ++c) {
            for (int group = 0; group < k / 32; ++group) {
                scales[group * cols + c] = (c + group) % 2 ? -0.03125f : 0.25f;
            }
            for (int i = 0; i < k; ++i) {
                q4[c][i] = (trial == 1 ? 0 : (i * 7 + c * 3 + trial) % 16) - 8;
                const int code = q4[c][i] + 8;
                for (int plane = 0; plane < 4; ++plane) {
                    packed[pack_offset(k / 32, cols / 8, i / 32, c / 8) + (i % 32 / 4) * 16 + (plane % 2) * 8 + c % 8] |= ((code >> plane) & 1) << (i % 4 + (plane / 2) * 4);
                }
            }
        }
        for (int group = 0; group < k / 32; ++group) {
            for (int panel = 0; panel < cols / 8; ++panel) {
                std::memcpy(packed + pack_offset(k / 32, cols / 8, group, panel) + 128,
                            scales + group * cols + panel * 8, 8 * sizeof(half));
            }
        }
        block_q8_0 q[k / 32], scratch[k / 32];
        q8_lut::group table[k / 32];
        floats(x, q, k);
        q8_lut::prepare(k, x, scratch, table);
        for (const auto & group : table) {
            single += group.single;
            dual += !group.single;
        }
        std::vector<float> out(cols + 32, sentinel);
        q8_lut::tile(k, cols, packed, table, out.data() + 16);
        for (int i = 0; i < 16; ++i) {
            if (out[i] != sentinel || out[16+cols+i] != sentinel) return 1;
        }
        for (int c = 0; c < cols; ++c) {
            float expected = 0;
            for (int group = 0; group < k / 32; ++group) {
                int dot = 0;
                for (int i = 0; i < 32; ++i) dot += q4[c][group * 32 + i] * q[group].qs[i];
                expected = std::fma(float(dot), ggml_fp16_to_fp32(q[group].d) * float(scales[group * cols + c]), expected);
            }
            if (out[16+c] != expected) return 2;
        }
    }
    if (!single || !dual) return 3;
    printf("128 exact dot and canary cases, single=%d dual=%d\n", single, dual);
}
