#include "q8-gemv.h"
#ifndef TMAC_GEMV_STANDALONE
#include "ggml-cpu.h"
#include "ggml-cpu-quants.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    try {
#ifndef TMAC_GEMV_STANDALONE
        ggml_cpu_init();
#endif
        std::mt19937 random(20261129);
        int cases = 0;
        for (int k : {64, 128, 1536, 4096, 8960}) {
            for (int padding : {0, 34}) {
                for (int pattern = 0; pattern < 5; ++pattern) {
                    const size_t stride = size_t(k / 32) * sizeof(block_q8_0) + padding;
                    std::vector<uint8_t> raw(4 * stride, 0x5a);
                    std::vector<block_q8_0> y(k / 32);
                    for (int group = 0; group < k / 32; ++group) {
                        y[group].d = ggml_fp32_to_fp16(pattern == 0 ? 0 : pattern == 4 ? 65504 : (group % 2 ? -0.0625f : 0.125f));
                        for (int j = 0; j < 32; ++j) y[group].qs[j] = pattern == 3 ? -128 : int8_t(random());
                        for (int row = 0; row < 4; ++row) {
                            auto * x = reinterpret_cast<block_q8_0 *>(raw.data() + row * stride) + group;
                            x->d = ggml_fp32_to_fp16(pattern == 4 ? -65504 : ((row + group) % 2 ? -0.03125f : 0.015625f));
                            for (int j = 0; j < 32; ++j) x->qs[j] = pattern == 3 ? -128 : int8_t(random());
                        }
                    }
                    const auto before = raw;
                    const auto input_before = y;
                    float output[6] = {12345, 0, 0, 0, 0, -12345};
                    if (!ggml_q8_gemv4(k, output + 1, raw.data(), stride, y.data())) throw std::runtime_error("GEMV4 was not executed");
                    if (output[0] != 12345 || output[5] != -12345 || raw != before || memcmp(y.data(), input_before.data(), y.size() * sizeof(y[0]))) {
                        throw std::runtime_error("GEMV4 buffer guard failed");
                    }
                    for (int row = 0; row < 4; ++row) {
                        const auto * x = reinterpret_cast<const block_q8_0 *>(raw.data() + row * stride);
                        double expected = 0;
                        for (int group = 0; group < k / 32; ++group) {
                            int dot = 0;
                            for (int j = 0; j < 32; ++j) dot += int(x[group].qs[j]) * int(y[group].qs[j]);
                            expected += dot * double(ggml_fp16_to_fp32(x[group].d)) * ggml_fp16_to_fp32(y[group].d);
                        }
                        const double scale = std::max(1.0, std::abs(expected));
                        if (!std::isfinite(output[row + 1]) || std::abs(output[row + 1] - expected) > 2e-5 * scale) {
                            throw std::runtime_error("GEMV4 scalar reference mismatch");
                        }
#ifndef TMAC_GEMV_STANDALONE
                        float original;
                        ggml_vec_dot_q8_0_q8_0(k, &original, 0, x, 0, y.data(), 0, 1);
                        if (std::abs(output[row + 1] - original) > 2e-5 * scale) throw std::runtime_error("GEMV4 original kernel mismatch");
#endif
                    }
                    ++cases;
                }
            }
        }
        float output[4] = {1, 2, 3, 4};
        for (int k : {-64, 0, 32, 96}) {
            if (ggml_q8_gemv4(k, output, nullptr, 0, nullptr)) throw std::runtime_error("Unsupported K was accepted");
        }
        for (size_t stride : {size_t(0), SIZE_MAX}) {
            if (ggml_q8_gemv4(64, output, nullptr, stride, nullptr)) throw std::runtime_error("Invalid stride was accepted");
        }
        if (output[0] != 1 || output[3] != 4) throw std::runtime_error("Fallback wrote output");
        std::printf("{\"status\":\"pass\",\"cases\":%d,\"outputs\":4}\n", cases);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
