// Dumps enclosures for comparison with mpmath (see tests.py).
//   test_core exp                     exp enclosures (lattice, tables, general argument)
//   test_core trace weights n W T k sigma...   interval states after every loop and outputs, generic path; and lattice states
#include <cinttypes>
#include "core.hpp"
int main(int argc, char** argv) {
    ExpEnc X; std::string m = argc > 1 ? argv[1] : "";
    if (m == "exp") {
        for (int d = 0; d <= ExpEnc::LAT + 3; d++) { u64 l, h; X.lattice(d, l, h); printf("L %d %" PRIu64 " %" PRIu64 "\n", d, l, h); }
        for (int d = 0; d <= ExpEnc::LAT; d++) printf("T %d %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "\n", d, X.lo48[d], X.hi48[d], X.lo56[d], X.hi56[d]);
        u64 s = 12345; auto out = [&](u128 a) { u64 l, h; X.general(a, l, h); printf("G %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", (u64)(a >> 64), (u64)a, l, h); };
        for (int t = 0; t < 100000; t++) { u128 a = ((u128)(splitmix(s) % 52) << 62) | (splitmix(s) >> 2); if (t % 4 == 0) a >>= splitmix(s) % 60; out(a); }
        for (u64 i = 0; i < 50; i++) for (int j = -1; j <= 1; j++) for (u64 f : {0ull, 1ull, 128ull, 255ull}) { i128 a = ((i128)i << 62) + ((i128)f << 54) + j; if (a >= 0) out((u128)a); }
        return 0;
    }
    if (m == "trace") {
        Weights W; W.load(argv[2]); int n = atoi(argv[3]), w = atoi(argv[4]), T = atoi(argv[5]); u64 k = strtoull(argv[6], 0, 10); std::vector<int> sg; for (int i = 0; i < n; i++) sg.push_back(atoi(argv[7 + i]));
        Generic G(W, X, n, w); const int M = n * w;
        for (int c = 0; c < W.c; c++) for (int i = 0; i < n; i++) for (int b = 0; b < w; b++) G.xl[c * M + i * w + b] = G.xh[c * M + i * w + b] = embed4(W, c, (i >> b) & 1 ? 1 : -1, (sg[i] >> b) & 1 ? 1 : -1) * (1ll << 38);
        for (int t = 0; t < T; t++) { G.step((k >> t) & 1); printf("X"); for (size_t z = 0; z < G.xl.size(); z++) printf(" %" PRId64 " %" PRId64, G.xl[z], G.xh[z]); printf("\n"); }
        printf("O"); for (int i = 0; i < n; i++) for (int b = 0; b < w; b++) { i64 l, h; G.output(i, b, l, h); printf(" %" PRId64 " %" PRId64, l, h); } printf("\n"); return 0;
    }
    return 2;
}
