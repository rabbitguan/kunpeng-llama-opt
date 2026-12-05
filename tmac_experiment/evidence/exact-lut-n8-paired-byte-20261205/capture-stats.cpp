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
        int pairable = 0, pairable_groups = 0;
        for (int g = 0; g < k / 32; ++g) {
            int span[8] = {};
            for (int j = 0; j < 8; ++j) {
                for (int i = 0; i < 4; ++i) span[j] += std::abs(int(scratch[g].qs[4*j+i]));
            }
            int pairs = 0;
            for (int j = 0; j < 8; j += 2) {
                pairs += (span[j]+1)/2 + (span[j+1]+1)/2 <= 127;
            }
            pairable += pairs;
            pairable_groups += pairs == 4;
        }
        std::printf("{\"row\":%d,\"pairable\":%d,\"pairable_groups\":%d}\n",i,pairable,pairable_groups);

    }
    return in.peek() == EOF ? 0 : 3;
}
