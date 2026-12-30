// big: runs the network (T loops, default 64) on every token of a problem given in a text file; n up to 1,000,000 and beyond.
//
// Problem file (whitespace-separated text, '#' starts a comment until end of line):
//     n W
//     addresses range            |  addresses list a_0 ... a_{n-1}        (distinct, < 2^W)
//     sigma s_0 ... s_{n-1}      item indices: item i is mapped to item s_i, a permutation of 0..n-1
//     exponents m k_1 ... k_m    decimal, each < 2^64
//
// Modes: shortcut (default, O(n W) per loop), brute (full n^2 softmax for every token), both (full comparison of every state).
// --sample s: in shortcut mode, additionally evaluate s random tokens per loop by brute force over all n keys and compare.
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <functional>
#include <memory>
#include <thread>
#include "core.hpp"

static Weights W; static ExpEnc X; static int THREADS = 2; static bool MEMO = true;
typedef uint16_t Id;                                      // exact state of one (token, bit): base-9 digits x*4+4 of the channels
static constexpr int NID = 59049;                         // 9^5

static void parallel(size_t n, const std::function<void(size_t, size_t, int)>& f) {     // contiguous chunks
    if (THREADS == 1 || n < 2) { f(0, n, 0); return; }
    std::vector<std::thread> t; for (int i = 0; i < THREADS; i++) t.emplace_back([&, i] { f(n * i / THREADS, n * (i + 1) / THREADS, i); }); for (auto& x : t) x.join();
}
static Id encode(const int* x4) { int r = 0; for (int c = W.c - 1; c >= 0; c--) r = r * 9 + (x4[c] + 4); return (Id)r; }
static void decode(int id, int* x4) { for (int c = 0; c < W.c; c++) { x4[c] = id % 9 - 4; id /= 9; } }

struct Problem { int n = 0, w = 0; std::vector<u64> addr; std::vector<int> sig; std::vector<u64> ks; };
static Problem read_problem(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) die("cannot open " + path);
    std::string s; std::vector<char> buf(1 << 20); size_t g; while ((g = fread(buf.data(), 1, buf.size(), f)) > 0) s.append(buf.data(), g); fclose(f);
    size_t p = 0;
    auto tok = [&]() { for (;;) { while (p < s.size() && isspace((unsigned char)s[p])) p++; if (p < s.size() && s[p] == '#') { while (p < s.size() && s[p] != '\n') p++; continue; } break; }
        size_t q = p; while (p < s.size() && !isspace((unsigned char)s[p])) p++; if (p == q) die("problem file: unexpected end"); return s.substr(q, p - q); };
    auto num = [&]() { std::string t = tok(); if (t.size() > 20) die("problem file: bad number " + t); u128 v = 0; for (char c : t) { if (c < '0' || c > '9') die("problem file: bad number " + t); v = v * 10 + (c - '0'); } if (v >> 64) die("problem file: number does not fit in 64 bits " + t); return (u64)v; };
    auto word = [&](const char* w) { std::string t = tok(); if (t != w) die(std::string("problem file: expected '") + w + "', got '" + t + "'"); };
    Problem P; u64 n = num(), w = num(); require(n >= 1 && n <= (1u << 24), "n out of range (1..2^24)"); require(w >= 1 && w <= 40, "W out of range (1..40)"); P.n = (int)n; P.w = (int)w;
    word("addresses"); std::string m = tok(); P.addr.resize(n);
    if (m == "range") for (u64 i = 0; i < n; i++) P.addr[i] = i; else if (m == "list") for (u64 i = 0; i < n; i++) P.addr[i] = num(); else die("problem file: addresses must be 'range' or 'list'");
    { std::vector<u64> a = P.addr; std::sort(a.begin(), a.end()); for (u64 i = 1; i < n; i++) require(a[i] != a[i - 1], "addresses are not distinct"); require((a[n - 1] >> w) == 0, "address >= 2^W"); }
    word("sigma"); std::vector<char> seen(n); P.sig.resize(n); for (u64 i = 0; i < n; i++) { u64 v = num(); require(v < n && !seen[v], "sigma is not a permutation of 0..n-1"); seen[v] = 1; P.sig[i] = (int)v; }
    word("exponents"); u64 c = num(); for (u64 i = 0; i < c; i++) P.ks.push_back(num());
    { bool extra = false; while (p < s.size()) { if (s[p] == '#') { while (p < s.size() && s[p] != '\n') p++; } else { if (!isspace((unsigned char)s[p])) extra = true; p++; } } require(!extra, "problem file: trailing data"); }
    return P;
}
// expected answers by cycle decomposition (no network code involved)
static std::vector<int> power(const std::vector<int>& s, u64 k) {
    size_t n = s.size(); std::vector<int> r(n), cyc; std::vector<char> seen(n);
    for (size_t i = 0; i < n; i++) if (!seen[i]) { cyc.clear(); for (int j = (int)i; !seen[j]; j = s[j]) { seen[j] = 1; cyc.push_back(j); } u64 L = cyc.size(), o = k % L; for (u64 a = 0; a < L; a++) r[cyc[a]] = cyc[(a + o) % L]; }
    return r;
}

struct CodeMap {                                          // key code -> token
    std::vector<int32_t> tab; std::vector<u64> key; u64 mask = 0; bool direct = false;
    void init(int n, int w) { direct = w <= 24; size_t sz = 1; if (direct) sz = (size_t)1 << w; else { while (sz < 2 * (size_t)n) sz *= 2; key.resize(sz); } tab.resize(sz); mask = sz - 1; }
    static u64 mix(u64 x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ull; return x ^ (x >> 29); }
    void clear() { std::fill(tab.begin(), tab.end(), -1); }
    bool insert(u64 c, int j) { if (direct) { if (tab[c] >= 0) return false; tab[c] = j; return true; } u64 h = mix(c) & mask; while (tab[h] >= 0) { if (key[h] == c) return false; h = (h + 1) & mask; } key[h] = c; tab[h] = j; return true; }
    int find(u64 c) const { if (direct) return tab[c]; u64 h = mix(c) & mask; while (tab[h] >= 0) { if (key[h] == c) return tab[h]; h = (h + 1) & mask; } return -1; }
};

// exact linear images of one state id for a given digit
struct Lin { int h[5], q[4], k[4], v[4]; };               // h * 4, q,k,v * 16
static Lin lin(int id, int g) {
    Lin r; int x[5]; decode(id, x); for (int c = 0; c < W.c; c++) r.h[c] = x[c] + (int)W.D[g][c];
    auto ap = [&](const std::vector<Row>& R, int* o) { for (size_t i = 0; i < 4; i++) o[i] = 0; for (size_t i = 0; i < R.size(); i++) for (auto& t : R[i]) o[i] += (int)t.w * r.h[t.i]; };
    ap(W.rQ, r.q); ap(W.rK, r.k); ap(W.rV, r.v); return r;
}
// local update of one (token,bit) from exact h and an attention enclosure (Q42); -1 if the new state is not proved to be a lattice point
static int local(LocalUpdate& lu, const Lin& a, const i64* al, const i64* ah) {
    i64 hl[5], xl[5], xh[5]; for (int c = 0; c < W.c; c++) hl[c] = (i64)a.h[c] * (1ll << 38);
    lu.run(W, 1, 1, hl, hl, al, ah, xl, xh); int x[5];
    for (int c = 0; c < W.c; c++) { if (xl[c] != xh[c] || (xl[c] & ((1ll << 38) - 1))) return -1; x[c] = (int)(xl[c] >> 38); }
    return encode(x);
}

struct Engine {
    const Problem& P; const int n, w; const size_t nw;
    std::vector<Id> cur, nxt; std::vector<int32_t> js; CodeMap cm; std::string why;
    // per-loop tables over the distinct state ids present
    std::vector<int> ids; std::vector<int> idx; std::vector<Lin> L; int m = 0; std::vector<char> pres;   // pres[b*m+a]
    u64 worstR = 0;                                       // largest non-target weight bound seen, Q62
    u64 memo_entries = 0;
    Engine(const Problem& p) : P(p), n(p.n), w(p.w), nw((size_t)p.n * p.w), cur(nw), nxt(nw), js(n), idx(NID) { cm.init(n, w); }

    void embed() { parallel(n, [&](size_t a, size_t e, int) { for (size_t i = a; i < e; i++) for (int b = 0; b < w; b++) { int x[5]; for (int c = 0; c < W.c; c++) x[c] = (int)embed4(W, c, (P.addr[i] >> b) & 1 ? 1 : -1, (P.addr[P.sig[i]] >> b) & 1 ? 1 : -1); cur[i * w + b] = encode(x); } }); }

    void scan(int g) {
        std::vector<std::vector<char>> pt(THREADS, std::vector<char>((size_t)NID * w));
        parallel(n, [&](size_t a, size_t e, int t) { char* q = pt[t].data(); for (size_t i = a; i < e; i++) for (int b = 0; b < w; b++) q[(size_t)b * NID + cur[i * w + b]] = 1; });
        for (int t = 1; t < THREADS; t++) for (size_t z = 0; z < pt[0].size(); z++) pt[0][z] |= pt[t][z];
        ids.clear(); for (int id = 0; id < NID; id++) { bool any = false; for (int b = 0; b < w; b++) any |= pt[0][(size_t)b * NID + id]; if (any) { idx[id] = (int)ids.size(); ids.push_back(id); } else idx[id] = -1; }
        m = (int)ids.size(); L.clear(); for (int id : ids) L.push_back(lin(id, g));
        pres.assign((size_t)m * w, 0); for (int b = 0; b < w; b++) for (int a = 0; a < m; a++) pres[(size_t)b * m + a] = pt[0][(size_t)b * NID + ids[a]];
    }
    int dot(int a, int c) const { int s = 0; for (int r = 0; r < W.dk; r++) s += L[a].q[r] * L[c].k[r]; return s; }   // * 256

    // One loop by the product-form enclosure.  Conditions checked here on the actual exact states:
    //  (1) at every bit the key vectors of all tokens take at most two values -> every key token has a W-bit code;
    //  (2) all n codes are distinct;
    //  (3) for every token the code maximising its score (bitwise maximum) belongs to an existing token j*.
    // The score is a sum over bits of a function of (query state, key value), so relative to j* every other token's
    // weight is prod_{b in differing bits} exp(-delta_b), delta_b >= 0, and by (2) the weights of all tokens other than j*
    // sum to at most prod_b (1 + exp(-delta_b)) - 1 =: R.  delta_b is taken as the smallest gap over the query states
    // present at bit b, hence one R serves all tokens.  With Z >= 1 (relative to j*),
    //     sum_j A_ij v_j - v_{j*}  lies in  [R * min(0, min_j v_j - v_{j*}), R * max(0, max_j v_j - v_{j*})].
    bool step_shortcut(int g) {
        scan(g); if (m > 4096) { why = "too many distinct states"; return false; }
        std::vector<char> kcls((size_t)m * w, 0), best((size_t)m * w, 0); 
        u128 R = 0; const u128 one = (u128)1 << 62;
        for (int b = 0; b < w; b++) {
            int r0 = -1, r1 = -1;
            for (int a = 0; a < m; a++) if (pres[(size_t)b * m + a]) {
                auto same = [&](int c) { for (int r = 0; r < W.dk; r++) if (L[a].k[r] != L[c].k[r]) return false; return true; };
                if (r0 < 0 || same(r0)) { if (r0 < 0) r0 = a; } else if (r1 < 0 || same(r1)) { if (r1 < 0) r1 = a; kcls[(size_t)b * m + a] = 1; } else { why = "more than two key values at one bit"; return false; }
            }
            if (r1 < 0) continue;                         // constant key at this bit: contributes equally to every score
            i64 delta = INT64_MAX;
            for (int a = 0; a < m; a++) if (pres[(size_t)b * m + a]) { int s0 = dot(a, r0), s1 = dot(a, r1); best[(size_t)b * m + a] = s1 > s0; delta = std::min<i64>(delta, std::abs(s1 - s0)); }
            u64 lo, e; X.lattice(delta, lo, e);           // e >= exp(-delta/256)
            R = R + e + ((R * e + one - 1) >> 62);        // (1+R)(1+e) - 1, rounded up
            if (R > one) { why = "non-target weight bound exceeds 1"; return false; }
        }
        worstR = std::max(worstR, (u64)R);
        std::vector<u64> kc(n);
        parallel(n, [&](size_t a, size_t e, int) { for (size_t i = a; i < e; i++) { u64 k = 0, q = 0; for (int b = 0; b < w; b++) { size_t z = (size_t)b * m + idx[cur[i * w + b]]; k |= (u64)kcls[z] << b; q |= (u64)best[z] << b; } kc[i] = k; qc[i] = q; } });
        cm.clear(); for (int j = 0; j < n; j++) if (!cm.insert(kc[j], j)) { why = "two tokens have the same key code"; return false; }
        std::atomic<bool> ok{true};
        parallel(n, [&](size_t a, size_t e, int) { for (size_t i = a; i < e; i++) { js[i] = cm.find(qc[i]); if (js[i] < 0) { ok = false; break; } } });
        if (!ok) { why = "best key code of some token is not present"; return false; }
        // attention enclosure as a function of the state of j* at the bit
        int vmin[4], vmax[4]; for (int e = 0; e < W.dv; e++) { vmin[e] = INT32_MAX; vmax[e] = INT32_MIN; for (int a = 0; a < m; a++) { vmin[e] = std::min(vmin[e], L[a].v[e]); vmax[e] = std::max(vmax[e], L[a].v[e]); } }
        Al.assign((size_t)m * 4, 0); Ah.assign((size_t)m * 4, 0);
        for (int a = 0; a < m; a++) for (int e = 0; e < W.dv; e++) {   // v * 1/16 in Q42 is v << 38; R Q62 * v Q4 -> Q42: >> 24
            i64 base = (i64)L[a].v[e] * (1ll << 38);
            Al[a * 4 + e] = base - (i64)ce_shr((i128)R * (L[a].v[e] - vmin[e]), 24); Ah[a * 4 + e] = base + (i64)ce_shr((i128)R * (vmax[e] - L[a].v[e]), 24);
        }
        std::vector<LocalUpdate> lus(THREADS);
        if (MEMO) {                                       // the update depends only on (state of i at b, state of j* at b): evaluate each occurring pair once
            std::vector<std::vector<char>> need(THREADS, std::vector<char>((size_t)m * m));
            parallel(n, [&](size_t a, size_t e, int t) { char* q = need[t].data(); for (size_t i = a; i < e; i++) { const Id *xi = &cur[i * w], *xj = &cur[(size_t)js[i] * w]; for (int b = 0; b < w; b++) q[(size_t)idx[xi[b]] * m + idx[xj[b]]] = 1; } });
            std::vector<int> lut((size_t)m * m, -2); bool good = true;
            for (int a = 0; a < m; a++) for (int c = 0; c < m; c++) { bool nd = false; for (auto& q : need) nd |= q[(size_t)a * m + c]; if (nd) { memo_entries++; int r = local(lus[0], L[a], &Al[c * 4], &Ah[c * 4]); lut[(size_t)a * m + c] = r; good &= r >= 0; } }
            if (!good) { why = "a new state is not proved to be an exact lattice point"; return false; }
            parallel(n, [&](size_t a, size_t e, int) { for (size_t i = a; i < e; i++) { const Id *xi = &cur[i * w], *xj = &cur[(size_t)js[i] * w]; Id* o = &nxt[i * w]; for (int b = 0; b < w; b++) o[b] = (Id)lut[(size_t)idx[xi[b]] * m + idx[xj[b]]]; } });
        } else {
            parallel(n, [&](size_t a, size_t e, int t) { for (size_t i = a; i < e && ok; i++) for (int b = 0; b < w; b++) { int c = idx[cur[(size_t)js[i] * w + b]]; int r = local(lus[t], L[idx[cur[i * w + b]]], &Al[c * 4], &Ah[c * 4]); if (r < 0) { ok = false; break; } nxt[i * w + b] = (Id)r; } });
            if (!ok) { why = "a new state is not proved to be an exact lattice point"; return false; }
        }
        Rcur = (u64)R; return true;
    }
    std::vector<u64> qc; std::vector<i64> Al, Ah; u64 Rcur = 0;

    // ---- brute force over all keys (its own code path: explicit scores s_ij for every j) ----
    std::vector<int32_t> kmat;                            // [r][b][j] key component * 16
    void brute_prepare(int g) {
        kmat.resize((size_t)W.dk * nw); std::vector<Lin> T(NID); std::vector<char> have(NID);
        std::vector<int32_t> K((size_t)NID * W.dk);
        for (size_t z = 0; z < nw; z++) if (!have[cur[z]]) { have[cur[z]] = 1; T[cur[z]] = lin(cur[z], g); for (int r = 0; r < W.dk; r++) K[(size_t)cur[z] * W.dk + r] = T[cur[z]].k[r]; }
        parallel(w, [&](size_t a, size_t e, int) { for (int r = 0; r < W.dk; r++) for (size_t b = a; b < e; b++) { int32_t* o = &kmat[((size_t)r * w + b) * n]; for (int j = 0; j < n; j++) o[j] = K[(size_t)cur[(size_t)j * w + b] * W.dk + r]; } });
        for (int e = 0; e < W.dv; e++) { bmin[e] = INT32_MAX; bmax[e] = INT32_MIN; for (int id = 0; id < NID; id++) if (have[id]) { bmin[e] = std::min(bmin[e], T[id].v[e]); bmax[e] = std::max(bmax[e], T[id].v[e]); } }
        for (int e = 0; e < W.dv; e++) require((i64)(bmax[e] - bmin[e]) * n < (1ll << 32), "brute force: 128-bit accumulator bound");
        LT.swap(T);
    }
    int bmin[4], bmax[4]; std::vector<Lin> LT;
    struct BruteRes { int arg; i128 restlo, resthi; std::vector<i64> al, ah; std::vector<int> out; };   // rest: sum of weights of keys != arg, Q56
    void brute_token(int i, LocalUpdate& lu, std::vector<int32_t>& s, BruteRes& R) const {
        s.assign(n, 0); int32_t* sp = s.data();
        for (int r = 0; r < W.dk; r++) for (int b = 0; b < w; b++) { const int32_t q = LT[cur[(size_t)i * w + b]].q[r]; const int32_t* k = &kmat[((size_t)r * w + b) * n]; if (q) for (int j = 0; j < n; j++) sp[j] += q * k[j]; }
        int32_t mx = INT32_MIN; for (int j = 0; j < n; j++) mx = std::max(mx, sp[j]);
        int J = 0; while (sp[J] != mx) J++;
        std::vector<i128> Nl((size_t)w * 4), Nh((size_t)w * 4); i128 rl = 0, rh = 0; i64 tail = 0;
        const Id* xJ = &cur[(size_t)J * w];
        for (int j = 0; j < n; j++) if (mx - sp[j] < ExpEnc::LAT) { if (j == J) continue;
            const int d = mx - sp[j]; const i64 wl = X.lo56[d], wh = X.hi56[d]; rl += wl; rh += wh; const Id* xj = &cur[(size_t)j * w];
            for (int b = 0; b < w; b++) for (int e = 0; e < W.dv; e++) { i64 dv = LT[xj[b]].v[e] - LT[xJ[b]].v[e]; i128 a = (i128)dv * wl, c = (i128)dv * wh; Nl[b * 4 + e] += std::min(a, c); Nh[b * 4 + e] += std::max(a, c); }
        } else tail++;                                    // weight in [0, 2^-56]
        rh += tail; R.arg = J; R.restlo = rl; R.resthi = rh; R.al.assign((size_t)w * 4, 0); R.ah.assign((size_t)w * 4, 0); R.out.assign(w, -1);
        const i128 Zl = ((i128)1 << 56) + rl, Zh = ((i128)1 << 56) + rh;
        for (int b = 0; b < w; b++) {
            for (int e = 0; e < W.dv; e++) {
                const int vJ = LT[xJ[b]].v[e]; i128 a = Nl[b * 4 + e] - (i128)tail * std::max(0, vJ - bmin[e]), c = Nh[b * 4 + e] + (i128)tail * std::max(0, bmax[e] - vJ);   // Q60
                R.al[b * 4 + e] = (i64)vJ * (1ll << 38) + (i64)fl_div(a * ((i128)1 << 38), a >= 0 ? Zh : Zl); R.ah[b * 4 + e] = (i64)vJ * (1ll << 38) + (i64)ce_div(c * ((i128)1 << 38), c >= 0 ? Zl : Zh);
            }
            R.out[b] = local(lu, LT[cur[(size_t)i * w + b]], &R.al[b * 4], &R.ah[b * 4]);
        }
    }
};

int main(int argc, char** argv) {
    std::string wp = "../weights/weights.json", mode = "shortcut", file, outp; int T = 64, sample = 0; u64 seed = 1; bool inject = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto nx = [&]() { if (++i >= argc) die("missing value for " + a); return std::string(argv[i]); };
        if (a == "--weights") wp = nx(); else if (a == "--mode") mode = nx(); else if (a == "--sample") sample = stoi(nx()); else if (a == "--threads") THREADS = stoi(nx()); else if (a == "--T") T = stoi(nx());
        else if (a == "--inject-fault") inject = true; else if (a == "--no-memo") MEMO = false; else if (a == "--out") outp = nx(); else if (a == "--seed") seed = stoull(nx()); else if (a[0] != '-' && file.empty()) file = a; else die("unknown option " + a);
    }
    if (file.empty()) die("usage: big PROBLEM [--mode shortcut|brute|both] [--sample s] [--weights f] [--threads 1|2] [--T 64] [--no-memo] [--out prefix] [--seed s]");
    require(mode == "shortcut" || mode == "brute" || mode == "both", "bad --mode"); require(THREADS >= 1 && THREADS <= 2, "threads must be 1 or 2"); require(T >= 1 && T <= 64, "T must be 1..64"); require(sample >= 0, "bad --sample");
    W.load(wp); auto now = [] { return std::chrono::steady_clock::now(); }; auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    auto t0 = now(); Problem P = read_problem(file); if (sample > P.n) sample = P.n;
    printf("problem %s: n %d W %d exponents %zu; T %d mode %s sample %d memo %d weights_fnv %016" PRIx64 " (read in %.1f s)\n", file.c_str(), P.n, P.w, P.ks.size(), T, mode.c_str(), sample, MEMO, W.hash, secs(t0, now())); fflush(stdout);
    Engine E(P); E.qc.resize(P.n); Verdict tot; i64 margin = INT64_MAX; u64 rng = seed, cmp_tok = 0, cmp_bad = 0; const int n = P.n, w = P.w; bool generic_used = false;
    for (size_t q = 0; q < P.ks.size(); q++) {
        const u64 k = P.ks[q]; if (T < 64 && (k >> T)) die("exponent does not fit in T digits");
        auto t1 = now(); E.embed(); bool ok = true; std::string why; int tfail = -1; E.worstR = 0; u64 cmp0 = cmp_tok; std::unique_ptr<Generic> G; double tsh = 0, tbr = 0;
        for (int t = 0; t < T && ok; t++) {
            const int g = (k >> t) & 1; std::vector<Id> bn;
            auto a = now();
            if (mode != "brute") { ok = E.step_shortcut(g); if (!ok) { why = E.why; tfail = t; } }
            if (inject && ok && t == 5) { int x[5]; decode(E.nxt[E.nw / 2], x); x[0] = -x[0]; E.nxt[E.nw / 2] = encode(x); }   // test of the comparison itself: falsify one shortcut state
            auto b = now(); tsh += secs(a, b);
            if (ok && (mode != "shortcut" || sample)) {
                std::vector<int> toks; if (mode == "shortcut") for (int s = 0; s < sample; s++) toks.push_back((int)(splitmix(rng) % n)); else { toks.resize(n); for (int i = 0; i < n; i++) toks[i] = i; }
                E.brute_prepare(g); if (mode == "brute") bn.resize(E.nw);
                std::atomic<u64> bad{0}, unproved{0}; std::atomic<size_t> nextc{0};
                parallel(THREADS, [&](size_t, size_t, int) { LocalUpdate lu; std::vector<int32_t> s; Engine::BruteRes R;
                    for (;;) { size_t z = nextc++; if (z >= toks.size()) break; int i = toks[z]; E.brute_token(i, lu, s, R);
                        for (int bb = 0; bb < w; bb++) if (R.out[bb] < 0) { unproved++; break; }
                        if (mode == "brute") { for (int bb = 0; bb < w; bb++) bn[(size_t)i * w + bb] = (Id)std::max(0, R.out[bb]); continue; }
                        // agreement: same target key, brute weight sum below the bound, overlapping attention enclosures, same exact new state
                        bool good = R.arg == E.js[i] && R.restlo <= ce_shr((i128)E.Rcur, 6);
                        for (int bb = 0; bb < w && good; bb++) { int c = E.idx[E.cur[(size_t)E.js[i] * w + bb]]; for (int e = 0; e < W.dv; e++) good &= R.al[bb * 4 + e] <= E.Ah[c * 4 + e] && R.ah[bb * 4 + e] >= E.Al[c * 4 + e]; good &= R.out[bb] == (int)E.nxt[(size_t)i * w + bb]; }
                        if (!good) bad++;
                    } });
                if (mode == "brute") { if (unproved) { ok = false; why = "a new state is not proved to be an exact lattice point"; tfail = t; } else E.nxt.swap(bn); }
                else { cmp_tok += toks.size(); cmp_bad += bad; }
            }
            tbr += secs(b, now()); if (ok) E.cur.swap(E.nxt);
        }
        if (!ok) {                                        // the fast evaluations do not apply; small problems can still be enclosed with interval states
            printf("  k=%" PRIu64 ": loop %d: %s\n", k, tfail, why.c_str());
            if (n <= 300) { G.reset(new Generic(W, X, n, w)); generic_used = true; for (int c = 0; c < W.c; c++) for (int i = 0; i < n; i++) for (int b = 0; b < w; b++) { size_t z = (size_t)c * E.nw + (size_t)i * w + b; G->xl[z] = G->xh[z] = embed4(W, c, (P.addr[i] >> b) & 1 ? 1 : -1, (P.addr[P.sig[i]] >> b) & 1 ? 1 : -1) * (1ll << 38); } for (int t = 0; t < T; t++) G->step((k >> t) & 1); printf("  evaluated with generic interval states instead\n"); }
        }
        Verdict v; std::vector<int> ex = power(P.sig, k); std::vector<u64> ans(n); i64 mg = INT64_MAX;
        for (int i = 0; i < n; i++) {
            u64 pos = 0, neg = 0; const u64 full = (1ull << w) - 1, e = P.addr[ex[i]];
            if (ok) for (int b = 0; b < w; b++) { int x[5]; decode(E.cur[(size_t)i * w + b], x); i64 o = W.u0 * 4; for (int c = 0; c < W.c; c++) o += W.U[c] * x[c]; if (o > 0) pos |= 1ull << b; else if (o < 0) neg |= 1ull << b; mg = std::min<i64>(mg, llabs(o) << 38); }
            else if (G) for (int b = 0; b < w; b++) { i64 lo, hi; G->output(i, b, lo, hi); if (lo > 0) { pos |= 1ull << b; mg = std::min(mg, lo); } else if (hi < 0) { neg |= 1ull << b; mg = std::min(mg, -hi); } }
            const u64 wr = ((pos & ~e) | (neg & e)) & full, un = full & ~(pos | neg); ans[i] = pos;
            v.bits_wrong += __builtin_popcountll(wr); v.bits_und += __builtin_popcountll(un); if (wr) v.tok_wrong++; else if (un) v.tok_und++; else v.tok_ok++;
        }
        margin = std::min(margin, mg); tot.tok_ok += v.tok_ok; tot.tok_wrong += v.tok_wrong; tot.tok_und += v.tok_und; tot.bits_wrong += v.bits_wrong; tot.bits_und += v.bits_und;
        printf("k=%" PRIu64 ": tokens right %" PRIu64 " wrong %" PRIu64 " undecided %" PRIu64 "; bits wrong %" PRIu64 " undecided %" PRIu64 "; smallest |output| %.4f; largest non-target weight bound %.3g; brute-compared token-loops %" PRIu64 "; %.1f s (shortcut %.1f, brute %.1f)\n",
            k, v.tok_ok, v.tok_wrong, v.tok_und, v.bits_wrong, v.bits_und, mg == INT64_MAX ? 0.0 : mg / 4398046511104.0, E.worstR / 4611686018427387904.0, cmp_tok - cmp0, secs(t1, now()), tsh, tbr); fflush(stdout);
        if (!outp.empty()) { std::string fn = outp + "." + std::to_string(q) + ".txt"; FILE* f = fopen(fn.c_str(), "w"); if (!f) die("cannot write " + fn); for (int i = 0; i < n; i++) fprintf(f, "%" PRIu64 "\n", ans[i]); fclose(f); }
    }
    printf("TOTAL n %d exponents %zu tokens %" PRIu64 " right %" PRIu64 " wrong %" PRIu64 " undecided %" PRIu64 " bits_wrong %" PRIu64 " bits_undecided %" PRIu64 " smallest |output| %.4f brute-compared token-loops %" PRIu64 " disagreements %" PRIu64 " generic %d wall %.1f s\n",
        n, P.ks.size(), tot.tok_ok + tot.tok_wrong + tot.tok_und, tot.tok_ok, tot.tok_wrong, tot.tok_und, tot.bits_wrong, tot.bits_und, margin == INT64_MAX ? 0.0 : margin / 4398046511104.0, cmp_tok, cmp_bad, generic_used, secs(t0, now()));
    bool ok = !tot.tok_wrong && !tot.tok_und && !cmp_bad; printf("RESULT %s\n", ok ? "ALL OUTPUTS PROVED RIGHT" : cmp_bad ? "SHORTCUT AND BRUTE FORCE DISAGREE" : "NOT ALL RIGHT"); return ok ? 0 : 1;
}
