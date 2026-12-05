#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using half = __fp16;
#include "q8-lut.h"
#define q8_lut q8_ref
#include "q8-reference.h"
#undef q8_lut

int main() {
    constexpr int k = 64, cols = 24;
    constexpr float sentinel = 123456.0f;
    const auto floats = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    int single = 0;
    int dual = 0;
    for (int trial = 0; trial < 1024; ++trial) {
        float x[k];
        uint8_t packed[(k / 32) * (cols / 8) * 144] = {};
        half scales[cols * (k / 32)];
        int8_t q4[cols][k];
        for (int i = 0; i < k; ++i) {
            if (trial % 4 == 0) {
                const float v[] = {-1.f, 1.f, 0.f, 0.f};
                x[i] = v[i % 4];
            } else if (trial % 4 == 1) {
                const float v[] = {-1.f, 1.f, 1.f/127.f, 0.f};
                x[i] = v[i % 4];
            } else if (trial % 4 == 2) {
                const float v[] = {-1.f, 1.f, 2.f/127.f, 0.f};
                x[i] = v[i % 4];
            } else {
                x[i] = (trial % 7 == 0) ? 0.f : float((trial * 19 + i * 23) % 255 - 127);
            }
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
        block_q8_0 q[k / 32], scratch[k / 32];
        q8_lut::group table[k / 32];
        floats(x, q, k);
        q8_lut::prepare(k, x, scratch, table);
        q8_ref::group reference[k / 32];
        q8_ref::prepare(k, x, &scratch[0], reference);
        for (int i = 0; i < k / 32; ++i) {
            const auto & a = table[i];
            const auto & b = reference[i];
            if (a.single != b.single || a.bias != b.bias || a.scale != b.scale ||
                std::memcmp(a.lo, b.lo, sizeof(a.lo)) ||
                (!a.single && std::memcmp(a.hi, b.hi, sizeof(a.hi)))) return 4;
        }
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
    printf("1024 exact table byte, dot and canary cases, single=%d dual=%d\n", single, dual);
}
