#include <chrono>
#include <cstdio>

namespace stage {
using clock = std::chrono::steady_clock;
static auto now() { return clock::now(); }
struct Record { double convert, prepare, wait, consume, output; long n; long chunks; };
struct Trace {
    Record rows[64][256] = {};
    int size[64] = {};
    ~Trace() {
        for (int t = 0; t < 64; ++t) {
            for (int i = 0; i < size[t]; ++i) {
                const auto & r = rows[t][i];
                std::fprintf(stderr, "screen_stage,%d,%d,%ld,%.3f,%.3f,%.3f,%.3f,%.3f,%ld\n",
                    t,i,r.n,r.convert,r.prepare,r.wait,r.consume,r.output,r.chunks);
            }
        }
    }
};
static Trace trace;
static double us(clock::time_point a, clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b-a).count();
}
static void save(int ith, Record r) {
    if (ith < 64 && trace.size[ith] < 256) {
        trace.rows[ith][trace.size[ith]++] = r;
    }
}
}
