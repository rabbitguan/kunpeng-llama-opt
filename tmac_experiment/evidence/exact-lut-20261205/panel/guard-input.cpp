#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <vector>

using half = __fp16;
#include "q8-lut.h"

int main() {
    constexpr int k = 32, cols = 24;
    constexpr float sentinel = 123456.0f;
    const auto floats = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    int single = 0;
    int dual = 0;
    for (int trial = 0; trial < 128; ++trial) {
        float x[k];
        uint8_t packed[k * cols / 2] = {};
        half scales[cols];
        int8_t q4[cols][k];
        for (int i = 0; i < k; ++i) {
            x[i] = trial % 5 == 0 ? (i % 4 < 2 ? (i % 2 == 0 ? 1.0f : -1.0f) : 0.0f) : trial % 7 == 0 ? -1.f : float((trial * 19 + i * 23) % 255 - 127);
        }
        for (int c = 0; c < cols; ++c) {
            scales[c] = c % 2 ? -0.03125f : 0.25f;
            for (int i = 0; i < k; ++i) {
                q4[c][i] = (trial == 1 ? 0 : (i * 7 + c * 3 + trial) % 16) - 8;
                const int code = q4[c][i] + 8;
                for (int plane = 0; plane < 4; ++plane) {
                    packed[(c / 8) * 128 + (i / 4) * 16 + (plane % 2) * 8 + c % 8] |= ((code >> plane) & 1) << (i % 4 + (plane / 2) * 4);
                }
            }
        }
        block_q8_0 q, scratch;
        q8_lut::group table;
        floats(x, &q, k);
        q8_lut::prepare(k, x, &scratch, &table);
        single += table.single;
        dual += !table.single;
        std::vector<float> out(cols + 32, sentinel);
        q8_lut::tile(k, cols, packed, scales, &table, out.data() + 16);
        for (int i = 0; i < 16; ++i) {
            if (out[i] != sentinel || out[16+cols+i] != sentinel) return 1;
        }
        for (int c = 0; c < cols; ++c) {
            int dot = 0;
            for (int i = 0; i < k; ++i) dot += q4[c][i] * q.qs[i];
            const float expected = float(dot) * (ggml_fp16_to_fp32(q.d) * float(scales[c]));
            if (out[16+c] != expected) return 2;
        }
    }
    if (!single || !dual) return 3;
    printf("128 exact dot and canary cases, single=%d dual=%d\n", single, dual);
}
