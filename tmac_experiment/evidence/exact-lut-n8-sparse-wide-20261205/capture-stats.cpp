#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

using half = __fp16;
#include "q8-lut.h"

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    constexpr int k = 14336;
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<float> x(k);
    std::vector<block_q8_0> scratch(k / 32);
    std::vector<q8_lut::group> table(k / 32);
    for (int i = 0; i < 6; ++i) {
        if (!in.read(reinterpret_cast<char *>(x.data()), k * sizeof(float))) return 2;
        q8_lut::prepare(k, x.data(), scratch.data(), table.data());
        int counts[3] = {};
        int wide_subtables = 0;
        for (int g = 0; g < k / 32; ++g) {
            const auto & group = table[g];
            ++counts[group.single ? 0 : group.wide_index >= 0 ? 1 : 2];
            for (int j = 0; j < 32; j += 4) {
                int span = 0;
                for (int l = 0; l < 4; ++l) span += std::abs(int(scratch[g].qs[j+l]));
                wide_subtables += span > 255;
            }
        }
        std::printf("{\"row\":%d,\"single\":%d,\"sparse\":%d,\"dual\":%d,\"wide_subtables\":%d}\n",
            i, counts[0], counts[1], counts[2], wide_subtables);
    }
    return in.peek() == EOF ? 0 : 3;
}
