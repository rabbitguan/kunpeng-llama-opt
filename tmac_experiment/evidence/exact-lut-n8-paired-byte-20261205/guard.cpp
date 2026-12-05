#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using half = __fp16;
#include "q8-lut.h"

int main() {
    constexpr int k = 64, cols = 24;
    constexpr float sentinel = 123456.0f;
    const auto floats = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    int single = 0;
    int dual = 0;
    int sparse = 0;
    int pairable = 0;
    for (int trial = 0; trial < 128; ++trial) {
        float x[k];
        uint8_t packed[(k / 32) * (cols / 8) * 144] = {};
        half scales[cols * (k / 32)];
        int8_t q4[cols][k];
        for (int i = 0; i < k; ++i) {
            x[i] = trial % 5 == 0 ? (i % 4 < 2 ? (i % 2 == 0 ? 1.0f : -1.0f) : 0.0f) : trial % 7 == 0 ? -1.f : float((trial * 19 + i * 23) % 255 - 127);
        }
        if (trial % 8 == 1) {
            for (int i = 0; i < k; ++i) x[i] = i % 32 == 1 ? 1.0f : -0.02f;
        } else if (trial % 3 == 0) {
            for (int i = 0; i < k; ++i) x[i] = i % 32 < 3 ? -1.0f : 0.0f;
        }
        for (int c = 0; c < cols; ++c) {
            for (int group = 0; group < k / 32; ++group) {
                scales[group * cols + c] = (c + group) % 2 ? -0.03125f : 0.25f;
            }
            for (int i = 0; i < k; ++i) {
                q4[c][i] = (trial == 1 ? 0 : (i * 7 + c * 3 + trial) % 16) - 8;
                const int code = q4[c][i] + 8;
                for (int plane = 0; plane < 4; ++plane) {
                    packed[((c / 8) * (k / 32) + i / 32) * 144 + (i % 32 / 4) * 16 + (plane % 2) * 8 + c % 8] |= ((code >> plane) & 1) << (i % 4 + (plane / 2) * 4);
                }
            }
        }
        for (int group = 0; group < k / 32; ++group) {
            for (int panel = 0; panel < cols / 8; ++panel) {
                std::memcpy(packed + (panel * (k / 32) + group) * 144 + 128,
                            scales + group * cols + panel * 8, 8 * sizeof(half));
            }
        }
        block_q8_0 q[8][k / 32], scratch[k / 32];
        q8_lut::group table[8][k / 32];
        std::vector<float> out[8];
        const q8_lut::group * tables[8];
        float * outputs[8];
        for (int row = 0; row < 8; ++row) {
            float shifted[k];
            for (int i = 0; i < k; ++i) {
                shifted[i] = x[(i + row) % k] * ((row % 2) ? -0.5f : 1.0f);
            }
            floats(shifted, q[row], k);
            q8_lut::prepare(k, shifted, scratch, table[row]);
            tables[row] = table[row];
            out[row].assign(cols + 32, sentinel);
            outputs[row] = out[row].data() + 16;
            for (const auto & group : table[row]) {
                single += group.single;
                pairable += group.pairable;
                sparse += group.wide_index >= 0;
                dual += !group.single && group.wide_index < 0;
            }
        }
        for (int row = 0; row < 8; row += 2) q8_lut::tile_pair_specialized(k, cols, packed, tables+row, outputs+row);
        for (int row = 0; row < 8; ++row) {
            for (int i = 0; i < 16; ++i) {
                if (out[row][i] != sentinel || out[row][16+cols+i] != sentinel) return 1;
            }
            for (int c = 0; c < cols; ++c) {
                float expected = 0;
                for (int group = 0; group < k / 32; ++group) {
                    int dot = 0;
                    for (int i = 0; i < 32; ++i) dot += q4[c][group * 32 + i] * q[row][group].qs[i];
                    expected = std::fma(float(dot), ggml_fp16_to_fp32(q[row][group].d) * float(scales[group * cols + c]), expected);
                }
                if (out[row][16+c] != expected) return 2;
            }
        }
    }
    if (!single || !dual || !sparse || !pairable) return 3;
    printf("128 eight-row exact dot and canary cases, single=%d sparse=%d dual=%d pairable=%d\n", single, sparse, dual, pairable);
}
