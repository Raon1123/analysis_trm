// all10: runs the network on every permutation of n items (default n = 10, addresses 0..n-1, W = 20) with every distinct
// power k = 0..ord(sigma)-1 (T = number of binary digits of k, at least 1), plus one random 64-bit exponent with T = 64.
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <mutex>
#include <set>
#include <thread>
#include "core.hpp"

static constexpr int NMAX = 10, GMAX = 32, L = 16;       // L: padded lane count over keys
static Weights W; static ExpEnc X;
static int N = 10, WB = 20; static bool GROUP = true, RAND64 = true, POWERS = true, SELF = false; static u64 SEED = 20260101;

struct Stats {
    u64 perms = 0, runs = 0, runs64 = 0, loops = 0, tokens = 0, bits = 0, tok_wrong = 0, tok_und = 0, bit_wrong = 0, bit_und = 0, runs_bad = 0, tight = 0, fallback = 0; i64 margin = INT64_MAX;
    void add(const Stats& o) { perms += o.perms; runs += o.runs; runs64 += o.runs64; loops += o.loops; tokens += o.tokens; bits += o.bits; tok_wrong += o.tok_wrong; tok_und += o.tok_und; bit_wrong += o.bit_wrong; bit_und += o.bit_und; runs_bad += o.runs_bad; tight += o.tight; fallback += o.fallback; margin = std::min(margin, o.margin); }
    std::string str() const {
        char b[600]; snprintf(b, sizeof b, "perms %" PRIu64 " runs %" PRIu64 " runs64 %" PRIu64 " loops %" PRIu64 " tokens %" PRIu64 " bits %" PRIu64 " tok_wrong %" PRIu64 " tok_und %" PRIu64 " bit_wrong %" PRIu64 " bit_und %" PRIu64 " runs_bad %" PRIu64 " tight %" PRIu64 " fallback %" PRIu64 " margin_q42 %" PRId64,
            perms, runs, runs64, loops, tokens, bits, tok_wrong, tok_und, bit_wrong, bit_und, runs_bad, tight, fallback, margin); return b;
    }
    bool parse(const char* s) { return sscanf(s, "perms %" SCNu64 " runs %" SCNu64 " runs64 %" SCNu64 " loops %" SCNu64 " tokens %" SCNu64 " bits %" SCNu64 " tok_wrong %" SCNu64 " tok_und %" SCNu64 " bit_wrong %" SCNu64 " bit_und %" SCNu64 " runs_bad %" SCNu64 " tight %" SCNu64 " fallback %" SCNu64 " margin_q42 %" SCNd64,
            &perms, &runs, &runs64, &loops, &tokens, &bits, &tok_wrong, &tok_und, &bit_wrong, &bit_und, &runs_bad, &tight, &fallback, &margin) == 14; }
};

// One network run. Bits whose whole input column (address bit and sigma-address bit of every token) coincide receive the
// same arithmetic in every loop (the per-bit parameters are shared and the attention matrix is common), so one
// representative column per group is computed and its score contribution is multiplied by the group size.
struct Net {
    int G = 0, M = 0; int mult[GMAX], rep[GMAX]; uint32_t mask[GMAX];
    alignas(64) int32_t x0[Weights::MAXC][GMAX * NMAX], x[Weights::MAXC][GMAX * NMAX];   // [c][g*N+i], exact state * 4
    alignas(64) i64 hl[Weights::MAXC * GMAX * NMAX], xl[Weights::MAXC * GMAX * NMAX], xh[Weights::MAXC * GMAX * NMAX], al[4 * GMAX * NMAX], ah[4 * GMAX * NMAX];
    LocalUpdate lu; u64 tight = 0, fallback = 0, loops = 0;
    uint32_t addr[NMAX]; int sig[NMAX];

    void embed(const uint32_t* ad, const int* sigma) {
        for (int i = 0; i < N; i++) { addr[i] = ad[i]; sig[i] = sigma[i]; }
        std::pair<uint32_t, uint32_t> key[GMAX]; G = 0;
        for (int b = 0; b < WB; b++) {
            uint32_t ka = 0, ks = 0; for (int i = 0; i < N; i++) { ka |= ((ad[i] >> b) & 1u) << i; ks |= ((ad[sigma[i]] >> b) & 1u) << i; }
            int g = G; if (GROUP) for (g = 0; g < G; g++) if (key[g] == std::make_pair(ka, ks)) break;
            if (g == G) { key[G] = {ka, ks}; mult[G] = 0; rep[G] = b; mask[G] = 0; G++; }
            mult[g]++; mask[g] |= 1u << b;
        }
        M = G * N;
        for (int c = 0; c < W.c; c++) for (int g = 0; g < G; g++) for (int i = 0; i < N; i++)
            x0[c][g * N + i] = (int32_t)embed4(W, c, ((ad[i] >> rep[g]) & 1) ? 1 : -1, ((ad[sigma[i]] >> rep[g]) & 1) ? 1 : -1);
    }
    bool to_lattice() {                                   // accept the enclosure only if every state is a proved exact multiple of 1/4
        i64 bad = 0; const i64 lowm = (1ll << 38) - 1; const int tot = W.c * M;
        for (int m = 0; m < tot; m++) bad |= (xl[m] ^ xh[m]) | (xl[m] & lowm);
        if (bad) return false;
        for (int c = 0; c < W.c; c++) for (int m = 0; m < M; m++) x[c][m] = (int32_t)(xl[c * M + m] >> 38);
        return true;
    }
    bool step(int dig) {
        alignas(64) int32_t h[Weights::MAXC][GMAX * NMAX], q[4][NMAX][GMAX], k[4][GMAX][L], v[NMAX][4 * GMAX];
        for (int c = 0; c < W.c; c++) { const int32_t d = (int32_t)W.D[dig][c]; for (int m = 0; m < M; m++) { h[c][m] = x[c][m] + d; hl[c * M + m] = (i64)h[c][m] << 38; } }
        for (int r = 0; r < W.dk; r++) for (int g = 0; g < G; g++) {
            for (int j = 0; j < L; j++) k[r][g][j] = 0;
            for (int i = 0; i < N; i++) { int32_t a = 0, b = 0; for (auto& t : W.rQ[r]) a += (int32_t)t.w * h[t.i][g * N + i]; for (auto& t : W.rK[r]) b += (int32_t)t.w * h[t.i][g * N + i]; q[r][i][g] = a * mult[g]; k[r][g][i] = b; }
        }
        const int R = W.dv * G;
        for (int i = 0; i < N; i++) for (int e = 0; e < W.dv; e++) for (int g = 0; g < G; g++) { int32_t a = 0; for (auto& t : W.rV[e]) a += (int32_t)t.w * h[t.i][g * N + i]; v[i][e * G + g] = a; }   // * 1/16
        alignas(64) i64 Nl[NMAX][4 * GMAX], Nh[NMAX][4 * GMAX]; i64 Zl[NMAX], Zh[NMAX]; int js[NMAX];
        for (int i = 0; i < N; i++) {
            alignas(64) int32_t s[L] = {0};                                    // exact score * 256
            for (int r = 0; r < W.dk; r++) for (int g = 0; g < G; g++) { const int32_t a = q[r][i][g]; const int32_t* kk = k[r][g]; for (int j = 0; j < L; j++) s[j] += a * kk[j]; }
            int J = 0; for (int j = 1; j < N; j++) if (s[j] > s[J]) J = j;
            js[i] = J; i64 *nl = Nl[i], *nh = Nh[i]; for (int e = 0; e < R; e++) nl[e] = nh[e] = 0;
            i64 zl = 1ll << 48, zh = 1ll << 48;                                // weight of the arg max itself is exactly 1
            for (int j = 0; j < N; j++) if (j != J) {
                int d = std::min(s[J] - s[j], (int32_t)ExpEnc::LAT); const i64 wl = X.lo48[d], wh = X.hi48[d]; zl += wl; zh += wh;
                for (int e = 0; e < R; e++) { i64 dv = v[j][e] - v[J][e], a = dv * wl, b = dv * wh; nl[e] += std::min(a, b); nh[e] += std::max(a, b); }   // Q52
            }
            Zl[i] = zl; Zh[i] = zh;
        }
        // attention value = v_J + N/Z.  First try with 1/Z in [0,1] (Z >= 1), then with the exact division enclosure.
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < N; i++) for (int e = 0; e < W.dv; e++) for (int g = 0; g < G; g++) {
                i64 a = Nl[i][e * G + g], b = Nh[i][e * G + g], lo, hi, base = (i64)v[js[i]][e * G + g] << 38;
                if (pass == 0) { lo = a < 0 ? fl_shr(a, 10) : 0; hi = b > 0 ? ce_shr(b, 10) : 0; }
                else { lo = (i64)fl_div((i128)a << 38, a >= 0 ? Zh[i] : Zl[i]); hi = (i64)ce_div((i128)b << 38, b >= 0 ? Zl[i] : Zh[i]); }
                al[e * M + g * N + i] = base + lo; ah[e * M + g * N + i] = base + hi;
            }
            lu.run(W, M, M, hl, hl, al, ah, xl, xh);
            if (to_lattice()) return true;
            if (pass == 0) tight++;
        }
        return false;
    }
    // runs T loops; fills proved sign masks per token and the smallest proved |output| (Q42)
    void run(u64 kexp, int T, uint32_t* pos, uint32_t* neg, i64& margin) {
        for (int c = 0; c < W.c; c++) memcpy(x[c], x0[c], M * sizeof(int32_t));
        loops += T;
        for (int i = 0; i < N; i++) pos[i] = neg[i] = 0;
        for (int t = 0; t < T; t++) if (!step((kexp >> t) & 1)) { generic(kexp, T, pos, neg, margin); return; }
        for (int g = 0; g < G; g++) for (int i = 0; i < N; i++) {
            i64 o = W.u0 * 4; for (int c = 0; c < W.c; c++) o += W.U[c] * x[c][g * N + i];      // exact output * 16
            if (o > 0) pos[i] |= mask[g]; else if (o < 0) neg[i] |= mask[g];
            margin = std::min<i64>(margin, (i64)llabs(o) << 38);
        }
    }
    void generic(u64 kexp, int T, uint32_t* pos, uint32_t* neg, i64& margin) {                  // whole run, all WB bits, interval states
        fallback++; Generic Gn(W, X, N, WB);
        for (int c = 0; c < W.c; c++) for (int i = 0; i < N; i++) for (int b = 0; b < WB; b++)
            Gn.xl[c * N * WB + i * WB + b] = Gn.xh[c * N * WB + i * WB + b] = embed4(W, c, ((addr[i] >> b) & 1) ? 1 : -1, ((addr[sig[i]] >> b) & 1) ? 1 : -1) * (1ll << 38);
        for (int t = 0; t < T; t++) Gn.step((kexp >> t) & 1);
        for (int i = 0; i < N; i++) for (int b = 0; b < WB; b++) { i64 lo, hi; Gn.output(i, b, lo, hi); if (lo > 0) { pos[i] |= 1u << b; margin = std::min(margin, lo); } else if (hi < 0) { neg[i] |= 1u << b; margin = std::min(margin, -hi); } }
    }
};

static u64 fact(int n) { u64 f = 1; for (int i = 2; i <= n; i++) f *= i; return f; }
static void unrank(u64 r, int* p) { std::vector<int> a; for (int i = 0; i < N; i++) a.push_back(i); for (int i = 0; i < N; i++) { u64 f = fact(N - 1 - i); int q = (int)(r / f); r %= f; p[i] = a[q]; a.erase(a.begin() + q); } }
static int digits(u64 k) { int d = 1; while (k >>= 1) d++; return d; }

static Stats run_shard(Net& net, u64 lo, u64 hi) {
    Stats st; int p[NMAX]; unrank(lo, p); uint32_t ad[NMAX]; for (int i = 0; i < N; i++) ad[i] = i;
    const uint32_t full = WB == 32 ? ~0u : (1u << WB) - 1; uint32_t pos[NMAX], neg[NMAX]; net.tight = net.fallback = net.loops = 0;
    auto check = [&](u64 kexp, int T, const int* expct) {
        bool bad = false;
        if (SELF) {                                       // same run through the generic interval path; proved signs must agree
            uint32_t p2[NMAX], n2[NMAX]; i64 mg = INT64_MAX; for (int i = 0; i < N; i++) p2[i] = n2[i] = 0;
            net.generic(kexp, T, p2, n2, mg); net.fallback--;
            for (int i = 0; i < N; i++) require(p2[i] == pos[i] && n2[i] == neg[i], "self-check: fast path and generic path disagree");
        }
        for (int i = 0; i < N; i++) {
            uint32_t e = ad[expct[i]], wr = ((pos[i] & ~e) | (neg[i] & e)) & full, un = full & ~(pos[i] | neg[i]);
            st.tokens++; st.bits += WB; st.bit_wrong += __builtin_popcount(wr); st.bit_und += __builtin_popcount(un);
            if (wr) st.tok_wrong++; else if (un) st.tok_und++;
            bad |= (wr | un) != 0;
        }
        st.runs_bad += bad;
    };
    for (u64 r = lo; r < hi; r++) {
        net.embed(ad, p); st.perms++;
        // expected answers by plain composition: q = sigma^k
        if (POWERS) {
            int q[NMAX]; for (int i = 0; i < N; i++) q[i] = i;
            for (u64 k = 0;; k++) {
                net.run(k, digits(k), pos, neg, st.margin); check(k, digits(k), q); st.runs++;
                bool id = true; for (int i = 0; i < N; i++) { q[i] = p[q[i]]; id &= q[i] == i; }
                if (id) break;                                                  // sigma^(k+1) = identity: k = ord-1 was the last one
            }
        }
        if (RAND64) {
            u64 s = SEED ^ (r * 0xD1B54A32D192ED03ull); u64 k = splitmix(s); int q[NMAX], res[NMAX]; for (int i = 0; i < N; i++) { q[i] = p[i]; res[i] = i; }
            for (u64 e = k; e; e >>= 1) { int t[NMAX]; if (e & 1) { for (int i = 0; i < N; i++) t[i] = q[res[i]]; memcpy(res, t, sizeof t); } for (int i = 0; i < N; i++) t[i] = q[q[i]]; memcpy(q, t, sizeof t); }
            net.run(k, 64, pos, neg, st.margin); check(k, 64, res); st.runs64++;
        }
        bool more = std::next_permutation(p, p + N);
        if (r + 1 < hi) require(more, "permutation enumeration ended early");
        else if (more) { int z[NMAX]; unrank(hi, z); require(!memcmp(z, p, N * sizeof(int)), "shard boundary mismatch"); }
        else require(hi == fact(N), "enumeration end");
    }
    st.tight = net.tight; st.fallback = net.fallback; st.loops = net.loops; return st;
}

int main(int argc, char** argv) {
    std::string wp = "../weights/weights.json", log = "all10.log"; int threads = 2, shards = 360, from = 0, to = -1; bool quiet = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto nx = [&]() { if (++i >= argc) die("missing value for " + a); return std::string(argv[i]); };
        if (a == "--weights") wp = nx(); else if (a == "--log") log = nx(); else if (a == "--threads") threads = stoi(nx()); else if (a == "--shards") shards = stoi(nx());
        else if (a == "--from") from = stoi(nx()); else if (a == "--to") to = stoi(nx()); else if (a == "--n") N = stoi(nx()); else if (a == "--W") WB = stoi(nx());
        else if (a == "--no-group") GROUP = false; else if (a == "--no-rand64") RAND64 = false; else if (a == "--no-powers") POWERS = false; else if (a == "--seed") SEED = stoull(nx()); else if (a == "--selfcheck") SELF = true; else if (a == "--quiet") quiet = true;
        else die("unknown option " + a);
    }
    require(N >= 1 && N <= NMAX && WB >= 1 && WB <= 30 && (1 << WB) >= N, "bad n or W"); require(threads >= 1 && threads <= 2, "threads must be 1 or 2");
    W.load(wp); const u64 F = fact(N); if ((u64)shards > F) shards = (int)F; if (to < 0) to = shards - 1; require(from >= 0 && from <= to && to < shards, "bad shard range");
    char hdr[256]; snprintf(hdr, sizeof hdr, "# all10 v1 weights_fnv %016" PRIx64 " n %d W %d shards %d group %d powers %d rand64 %d seed %" PRIu64, W.hash, N, WB, shards, GROUP, POWERS, RAND64, SEED);
    std::map<int, Stats> done; double prev_secs = 0;
    { std::ifstream f(log); std::string ln; bool first = true; while (std::getline(f, ln)) { if (first) { if (ln != hdr) die("log file " + log + " belongs to different settings; use another --log"); first = false; continue; }
        int id, off = 0; double sec; Stats s; if (sscanf(ln.c_str(), "shard %d sec %lf %n", &id, &sec, &off) == 2 && ln.size() > 4 && ln.substr(ln.size() - 4) == " end" && s.parse(ln.c_str() + off)) { if (!done.count(id)) prev_secs += sec; done[id] = s; } } }
    FILE* lf = fopen(log.c_str(), "a"); if (!lf) die("cannot open log"); if (ftell(lf) == 0) { fprintf(lf, "%s\n", hdr); fflush(lf); }
    std::vector<int> todo; for (int s = from; s <= to; s++) if (!done.count(s)) todo.push_back(s);
    if (!quiet) printf("%s\nshards %d..%d, %zu already in log, %zu to do, %d threads\n", hdr, from, to, (size_t)(to - from + 1) - todo.size(), todo.size(), threads), fflush(stdout);
    std::atomic<size_t> next{0}; std::mutex mu; auto t0 = std::chrono::steady_clock::now(); double shard_secs = 0; size_t fin = 0;
    auto work = [&]() { Net* net = new (std::align_val_t(64)) Net; for (;;) { size_t q = next++; if (q >= todo.size()) break; int s = todo[q]; auto a = std::chrono::steady_clock::now();
        Stats st = run_shard(*net, F * s / shards, F * (s + 1) / shards); double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        std::lock_guard<std::mutex> g(mu); done[s] = st; shard_secs += sec; fin++; fprintf(lf, "shard %d sec %.3f %s end\n", s, sec, st.str().c_str()); fflush(lf);
        if (!quiet && (fin % 20 == 0 || fin == todo.size())) printf("%zu/%zu shards, %.0f s\n", fin, todo.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()), fflush(stdout); } };
    std::vector<std::thread> th; for (int i = 0; i < threads; i++) th.emplace_back(work); for (auto& t : th) t.join(); fclose(lf);
    Stats tot; for (int s = from; s <= to; s++) tot.add(done[s]);
    printf("TOTAL %s\n", tot.str().c_str());
    printf("smallest proved |output| = %.6f; wall %.1f s this call, %.1f thread-seconds over all shards\n", tot.margin / 4398046511104.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), prev_secs + shard_secs);
    if (from == 0 && to == shards - 1) require(tot.perms == F, "permutation count");
    bool ok = tot.bit_wrong == 0 && tot.bit_und == 0; printf("RESULT %s\n", ok ? "ALL OUTPUTS PROVED RIGHT" : "NOT ALL RIGHT"); return ok ? 0 : 1;
}
