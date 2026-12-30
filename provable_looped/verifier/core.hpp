// Exact (enclosure-based) evaluation of the looped transformer described in ../SPEC.md.
// Written from SPEC.md and weights.json only. No floating point is used in any proved quantity.
//
// Fixed-point conventions: "Qf" means an integer m standing for the real number m / 2^f.
//   weights            integer / 4                      (Q2)
//   lattice state x4   exact state value * 4            (Q2)
//   interval state     [lo,hi] in Q40, rounded outward
//   attention output   Q42,  y: Q44,  W1 y + c1: Q46,  y + W2 relu + c2: Q48   (all exact shifts)
//   exp enclosures     Q62, computed in 128-bit integers, rounded outward
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

typedef __int128 i128;
typedef unsigned __int128 u128;
typedef int64_t i64;
typedef uint64_t u64;

[[noreturn]] inline void die(const std::string& m) { fprintf(stderr, "FATAL: %s\n", m.c_str()); exit(3); }
inline void require(bool ok, const char* m) { if (!ok) die(m); }

inline i64 fl_shr(i64 a, int s) { return a >> s; }              // floor(a / 2^s) (arithmetic shift, C++20 / gcc)
inline i64 ce_shr(i64 a, int s) { return -((-a) >> s); }        // ceil(a / 2^s)
inline i128 fl_shr(i128 a, int s) { return a >> s; }
inline i128 ce_shr(i128 a, int s) { return -((-a) >> s); }
inline i128 fl_div(i128 a, i128 b) { i128 q = a / b; return (a % b != 0 && a < 0) ? q - 1 : q; }   // b > 0
inline i128 ce_div(i128 a, i128 b) { i128 q = a / b; return (a % b != 0 && a > 0) ? q + 1 : q; }   // b > 0

// ---------------------------------------------------------------- minimal JSON (integers only)
struct JV {
    enum { INT, ARR, OBJ } t = INT;
    i64 v = 0;
    std::vector<JV> a;
    std::map<std::string, JV> o;
    const JV& operator[](const char* k) const {
        auto it = o.find(k);
        if (it == o.end()) die(std::string("weights.json: missing key ") + k);
        return it->second;
    }
};
struct JParser {
    std::string s; size_t p = 0;
    void ws() { while (p < s.size() && isspace((unsigned char)s[p])) p++; }
    char peek() { ws(); if (p >= s.size()) die("json: unexpected end"); return s[p]; }
    void eat(char c) { if (peek() != c) die(std::string("json: expected ") + c); p++; }
    std::string str() { eat('"'); std::string r; while (p < s.size() && s[p] != '"') r += s[p++]; eat('"'); return r; }
    JV val() {
        JV r; char c = peek();
        if (c == '{') {
            r.t = JV::OBJ; p++;
            if (peek() == '}') { p++; return r; }
            for (;;) { std::string k = str(); eat(':'); r.o[k] = val(); if (peek() == ',') { p++; continue; } eat('}'); break; }
        } else if (c == '[') {
            r.t = JV::ARR; p++;
            if (peek() == ']') { p++; return r; }
            for (;;) { r.a.push_back(val()); if (peek() == ',') { p++; continue; } eat(']'); break; }
        } else {
            size_t q = p; if (s[p] == '-') p++;
            size_t d = p; while (p < s.size() && isdigit((unsigned char)s[p])) p++;
            if (p == d || (p < s.size() && (s[p] == '.' || s[p] == 'e' || s[p] == 'E'))) die("json: not an integer");
            r.v = std::stoll(s.substr(q, p - q));
        }
        return r;
    }
};

inline u64 fnv1a(const std::string& s) { u64 h = 1469598103934665603ull; for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } return h; }

// ---------------------------------------------------------------- weights
struct Term { int i; i64 w; };          // one nonzero coefficient
typedef std::vector<Term> Row;
struct Weights {
    static constexpr int MAXC = 5;
    int c = 0, dk = 0, dv = 0, hid = 0;
    std::vector<std::vector<i64>> E, D, Q, K, V, O, W1, W2;
    std::vector<i64> e0, c1, c2, U; i64 u0 = 0;
    std::vector<Row> rQ, rK, rV, rO, rW1, rW2;
    u64 hash = 0;

    static std::vector<i64> vec(const JV& j) { require(j.t == JV::ARR, "json: vector expected"); std::vector<i64> r; for (auto& x : j.a) { require(x.t == JV::INT, "json: int expected"); r.push_back(x.v); } return r; }
    static std::vector<std::vector<i64>> mat(const JV& j) { require(j.t == JV::ARR, "json: matrix expected"); std::vector<std::vector<i64>> r; for (auto& x : j.a) r.push_back(vec(x)); return r; }
    static void shape(const std::vector<std::vector<i64>>& m, int r, int c, const char* name) {
        bool ok = (int)m.size() == r; for (auto& x : m) ok = ok && (int)x.size() == c;
        if (!ok) die(std::string("weights.json: bad shape of ") + name);
    }
    static std::vector<Row> sparse(const std::vector<std::vector<i64>>& m) {
        std::vector<Row> r; for (auto& x : m) { Row t; for (int i = 0; i < (int)x.size(); i++) if (x[i]) t.push_back({i, x[i]}); r.push_back(t); } return r;
    }
    void load(const std::string& path) {
        std::ifstream f(path); if (!f) die("cannot open " + path);
        std::stringstream ss; ss << f.rdbuf(); JParser jp; jp.s = ss.str(); hash = fnv1a(jp.s);
        JV j = jp.val();
        require(j["S"].v == 4, "this program assumes S = 4");
        c = (int)j["c"].v; require(c >= 1 && c <= MAXC, "c out of range");
        require(j["heads"].a.size() == 1, "one head expected");
        const JV& h = j["heads"].a[0];
        E = mat(j["E"]); D = mat(j["D"]); e0 = vec(j["e0"]); Q = mat(h["Q"]); K = mat(h["K"]); V = mat(h["V"]); O = mat(h["O"]);
        W1 = mat(j["W1"]); W2 = mat(j["W2"]); c1 = vec(j["c1"]); c2 = vec(j["c2"]); U = vec(j["U"]); u0 = j["u0"].v;
        dk = (int)Q.size(); dv = (int)V.size(); hid = (int)W1.size();
        shape(E, c, 2, "E"); shape(D, 2, c, "D"); shape(Q, dk, c, "Q"); shape(K, dk, c, "K"); shape(V, dv, c, "V"); shape(O, c, dv, "O");
        shape(W1, hid, c, "W1"); shape(W2, c, hid, "W2");
        require((int)e0.size() == c && (int)c1.size() == hid && (int)c2.size() == c && (int)U.size() == c, "weights.json: bad vector length");
        require(dk <= 4 && dv <= 4 && hid <= 64, "dk/dv/hidden too large");
        rQ = sparse(Q); rK = sparse(K); rV = sparse(V); rO = sparse(O); rW1 = sparse(W1); rW2 = sparse(W2);
        // Static magnitude bounds: with |x| <= 1 everything stays far inside 64-bit integers.
        auto l1 = [](const std::vector<i64>& r) { i64 s = 0; for (i64 x : r) { require(llabs(x) < 4096, "weight too large"); s += llabs(x); } return s; };
        i64 Dm = 0; for (auto& r : D) for (i64 x : r) Dm = std::max(Dm, (i64)llabs(x));
        double Bh = 1 + Dm / 4.0, Bv = 0, By = 0, Bz = 0, Bo = 0, Bqk = 0, a = 0, b = 0;
        for (auto& r : V) Bv = std::max(Bv, l1(r) / 4.0 * Bh);
        for (auto& r : O) By = std::max(By, Bh + l1(r) / 4.0 * (2 * Bv + 1));
        for (int i = 0; i < hid; i++) Bz = std::max(Bz, l1(W1[i]) / 4.0 * By + llabs(c1[i]) / 4.0);
        for (int i = 0; i < c; i++) Bo = std::max(Bo, By + l1(W2[i]) / 4.0 * Bz + llabs(c2[i]) / 4.0);
        for (auto& r : Q) a += l1(r) / 4.0 * Bh;
        for (auto& r : K) b += l1(r) / 4.0 * Bh;
        Bqk = a * b; l1(U);
        for (auto& r : E) l1(r);
        require(Bo < 8192 && Bz < 32768 && Bv < 64 && Bqk < 16384, "weights too large for the fixed-point formats");
    }
};

// ---------------------------------------------------------------- exp enclosure
// exp(-a) for a >= 0 in Q62.  a = i + j/256 + r with 0 <= r < 1/256.
// exp(-t), 0 <= t <= 1, by the Taylor series sum (-t)^k/k!; its terms t^k/k! are non-increasing in k, so the
// series is alternating with decreasing terms and the truncation error after an even last index N lies in
// [-t^(N+1)/(N+1)!, 0].  Every term is itself enclosed (floor / ceil at 2^-62).
struct ExpEnc {
    static constexpr int F = 62;
    static constexpr int CUT = 48;                         // for a >= CUT the enclosure is [0, 2^-62]
    static constexpr int LAT = CUT * 256;                  // lattice arguments d/256, d = 0..LAT
    static constexpr int PS = 48, PB = 56;                 // precisions of the two lattice tables
    u64 e1lo[CUT + 1], e1hi[CUT + 1], e2lo[256], e2hi[256];
    std::vector<i64> lo48, hi48, lo56, hi56;               // tables for exp(-d/256)
    static u64 mulf(u64 a, u64 b) { return (u64)(((u128)a * b) >> F); }
    static u64 mulc(u64 a, u64 b) { return (u64)(((u128)a * b + (((u128)1 << F) - 1)) >> F); }
    static void taylor(u64 t, int N, u64& lo, u64& hi) {   // t in Q62, 0 <= t <= 1, N even
        u64 tl = 1ull << F, th = 1ull << F; i128 sl = tl, sh = th;
        for (int k = 1; k <= N + 1; k++) {
            tl = mulf(tl, t) / k; th = (mulc(th, t) + k - 1) / k;
            if (k == N + 1) { sl -= th; break; }
            if (k & 1) { sl -= th; sh -= tl; } else { sl += tl; sh += th; }
        }
        if (sl < 0) sl = 0;
        if (sh > ((i128)1 << F)) sh = (i128)1 << F;        // exp(-t) <= 1
        lo = (u64)sl; hi = (u64)sh;
    }
    ExpEnc() {
        e1lo[0] = e1hi[0] = 1ull << F; taylor(1ull << F, 24, e1lo[1], e1hi[1]);
        for (int i = 2; i <= CUT; i++) { e1lo[i] = mulf(e1lo[i - 1], e1lo[1]); e1hi[i] = mulc(e1hi[i - 1], e1hi[1]); }
        require(e1hi[CUT] <= 1, "exp table: cut-off not justified");   // so exp(-a) <= 2^-62 for all a >= CUT
        for (int j = 0; j < 256; j++) taylor((u64)j << (F - 8), 24, e2lo[j], e2hi[j]);
        lo48.resize(LAT + 1); hi48.resize(LAT + 1); lo56.resize(LAT + 1); hi56.resize(LAT + 1);
        for (int d = 0; d <= LAT; d++) {
            u64 l, h; lattice(d, l, h);
            lo48[d] = (i64)(l >> (F - PS)); hi48[d] = (i64)((h + (1ull << (F - PS)) - 1) >> (F - PS));
            lo56[d] = (i64)(l >> (F - PB)); hi56[d] = (i64)((h + (1ull << (F - PB)) - 1) >> (F - PB));
        }
        lo48[LAT] = lo56[LAT] = 0;                         // last entry stands for every d >= LAT
        require(hi48[LAT] == 1 && hi56[LAT] == 1 && lo48[0] == (1ll << PS) && hi48[0] == (1ll << PS) && lo56[0] == (1ll << PB) && hi56[0] == (1ll << PB), "exp table ends");
    }
    void lattice(i64 d, u64& lo, u64& hi) const {          // exp(-d/256), d >= 0
        if (d >= LAT) { lo = 0; hi = 1; return; }
        lo = mulf(e1lo[d >> 8], e2lo[d & 255]); hi = mulc(e1hi[d >> 8], e2hi[d & 255]);
    }
    void general(u128 a, u64& lo, u64& hi) const {         // exp(-a/2^62)
        if (a >= ((u128)CUT << F)) { lo = 0; hi = 1; return; }
        int i = (int)(a >> F); u64 f = (u64)(a & (((u128)1 << F) - 1)); int j = (int)(f >> (F - 8)); u64 r = f & ((1ull << (F - 8)) - 1);
        u64 rl, rh; taylor(r, 8, rl, rh);
        lo = mulf(mulf(e1lo[i], e2lo[j]), rl); hi = mulc(mulc(e1hi[i], e2hi[j]), rh);
    }
};

// ---------------------------------------------------------------- the per-(token,bit) part of a loop
// Given h in Q40 and the attention output a in Q42 as intervals, encloses
//   y = h + O a ;  x' = clamp(y + W2 relu(W1 y + c1) + c2)      for a batch of M entries.
// Arrays are [channel * stride + entry].
struct LocalUpdate {
    std::vector<i64> yl, yh, zl, zh, ol, oh;
    static inline void axpy(i64* __restrict lo, i64* __restrict hi, const i64* __restrict sl, const i64* __restrict sh, i64 w, int M) {
        if (w > 0) for (int m = 0; m < M; m++) { lo[m] += w * sl[m]; hi[m] += w * sh[m]; }
        else       for (int m = 0; m < M; m++) { lo[m] += w * sh[m]; hi[m] += w * sl[m]; }
    }
    void run(const Weights& W, int M, int st, const i64* hl, const i64* hh, const i64* al, const i64* ah, i64* xl, i64* xh) {
        if ((int)yl.size() < W.c * M) { yl.resize(W.c * M); yh.resize(W.c * M); }
        if ((int)zl.size() < W.hid * M) { zl.resize(W.hid * M); zh.resize(W.hid * M); }
        if ((int)ol.size() < M) { ol.resize(M); oh.resize(M); }
        for (int c = 0; c < W.c; c++) {
            i64 *l = &yl[c * M], *h = &yh[c * M];
            for (int m = 0; m < M; m++) { l[m] = hl[c * st + m] * 16; h[m] = hh[c * st + m] * 16; }        // Q44
            for (auto& t : W.rO[c]) axpy(l, h, al + t.i * st, ah + t.i * st, t.w, M);                      // Q42 * Q2
        }
        for (int u = 0; u < W.hid; u++) {
            i64 *l = &zl[u * M], *h = &zh[u * M]; const i64 b = W.c1[u] * (1ll << 44);                     // Q46
            for (int m = 0; m < M; m++) l[m] = h[m] = b;
            for (auto& t : W.rW1[u]) axpy(l, h, &yl[t.i * M], &yh[t.i * M], t.w, M);
            for (int m = 0; m < M; m++) { l[m] = l[m] > 0 ? l[m] : 0; h[m] = h[m] > 0 ? h[m] : 0; }
        }
        const i64 one = 1ll << 48;
        for (int c = 0; c < W.c; c++) {
            i64 *l = ol.data(), *h = oh.data(); const i64 b = W.c2[c] * (1ll << 46);                       // Q48
            for (int m = 0; m < M; m++) { l[m] = yl[c * M + m] * 16 + b; h[m] = yh[c * M + m] * 16 + b; }
            for (auto& t : W.rW2[c]) axpy(l, h, &zl[t.i * M], &zh[t.i * M], t.w, M);
            for (int m = 0; m < M; m++) {
                i64 a = std::max(-one, std::min(one, l[m])), d = std::max(-one, std::min(one, h[m]));
                xl[c * st + m] = a >> 8; xh[c * st + m] = -((-d) >> 8);                                    // outward to Q40
            }
        }
    }
};

// ---------------------------------------------------------------- generic interval network (no assumption on states)
// Plain n^2 evaluation with interval states; used for tests, for corrupted weights and as fallback.
struct Generic {
    const Weights& W; const ExpEnc& X; int n, w;
    std::vector<i64> xl, xh;                              // [c][i*w+b] in Q40
    LocalUpdate lu;
    Generic(const Weights& W_, const ExpEnc& X_, int n_, int w_) : W(W_), X(X_), n(n_), w(w_), xl(W.c * n * w), xh(W.c * n * w) { require(n <= 5000 && w <= 64, "generic path: n too large"); }
    void step(int g) {
        const int M = n * w; std::vector<i64> hl(W.c * M), hh(W.c * M);
        for (int c = 0; c < W.c; c++) for (int m = 0; m < M; m++) { i64 d = W.D[g][c] * (1ll << 38); hl[c * M + m] = xl[c * M + m] + d; hh[c * M + m] = xh[c * M + m] + d; }
        auto lin = [&](const std::vector<Row>& R, std::vector<i64>& lo, std::vector<i64>& hi) {            // Q42
            lo.assign(R.size() * M, 0); hi.assign(R.size() * M, 0);
            for (size_t r = 0; r < R.size(); r++) for (auto& t : R[r]) LocalUpdate::axpy(&lo[r * M], &hi[r * M], &hl[t.i * M], &hh[t.i * M], t.w, M);
        };
        std::vector<i64> ql, qh, kl, kh, vl, vh; lin(W.rQ, ql, qh); lin(W.rK, kl, kh); lin(W.rV, vl, vh);
        std::vector<i64> al(W.dv * M), ah(W.dv * M); std::vector<i128> sl(n), sh(n); std::vector<i64> wl(n), wh(n);
        std::vector<i64> hullmin(W.dv * w, INT64_MAX), hullmax(W.dv * w, INT64_MIN);
        for (int e = 0; e < W.dv; e++) for (int j = 0; j < n; j++) for (int b = 0; b < w; b++) { hullmin[e * w + b] = std::min(hullmin[e * w + b], vl[e * M + j * w + b]); hullmax[e * w + b] = std::max(hullmax[e * w + b], vh[e * M + j * w + b]); }
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                i128 lo = 0, hi = 0;                                                                       // Q84
                for (int r = 0; r < W.dk; r++) for (int b = 0; b < w; b++) {
                    i128 a = ql[r * M + i * w + b], A = qh[r * M + i * w + b], k = kl[r * M + j * w + b], K = kh[r * M + j * w + b];
                    i128 p1 = a * k, p2 = a * K, p3 = A * k, p4 = A * K;
                    lo += std::min(std::min(p1, p2), std::min(p3, p4)); hi += std::max(std::max(p1, p2), std::max(p3, p4));
                }
                sl[j] = lo; sh[j] = hi;
            }
            int js = 0; for (int j = 1; j < n; j++) if (sh[j] > sh[js]) js = j;
            const i128 ref = sh[js]; i128 Zl = 0, Zh = 0;                                                  // weights relative to exp(ref), Q56
            for (int j = 0; j < n; j++) {
                u64 a, b, d; X.general((u128)ce_shr(ref - sl[j], 22), a, d); X.general((u128)fl_shr(ref - sh[j], 22), d, b);
                wl[j] = (i64)(a >> 6); wh[j] = (i64)((b + 63) >> 6); Zl += wl[j]; Zh += wh[j];
            }
            for (int e = 0; e < W.dv; e++) for (int b = 0; b < w; b++) {
                // sum_j A_j v_j = m + (sum_j w_j (v_j - m)) / Z for any constant m
                i64 mid = vl[e * M + js * w + b]; i128 Nl = 0, Nh = 0;
                for (int j = 0; j < n; j++) {
                    i64 dl = vl[e * M + j * w + b] - mid, dh = vh[e * M + j * w + b] - mid;
                    Nl += (i128)dl * (dl >= 0 ? wl[j] : wh[j]); Nh += (i128)dh * (dh >= 0 ? wh[j] : wl[j]);
                }
                // a softmax average also lies in the hull of the values; that is all we use when Z has no positive lower bound
                i64 L = hullmin[e * w + b], H = hullmax[e * w + b];
                if (Zl > 0) { L = (i64)std::max<i128>(L, mid + fl_div(Nl, Nl >= 0 ? Zh : Zl)); H = (i64)std::min<i128>(H, mid + ce_div(Nh, Nh >= 0 ? Zl : Zh)); }
                al[e * M + i * w + b] = L; ah[e * M + i * w + b] = H;
            }
        }
        lu.run(W, M, M, hl.data(), hh.data(), al.data(), ah.data(), xl.data(), xh.data());
    }
    // output enclosure in Q42
    void output(int i, int b, i64& lo, i64& hi) const {
        const int M = n * w; lo = hi = W.u0 * (1ll << 40);
        for (int c = 0; c < W.c; c++) { i64 u = W.U[c], l = xl[c * M + i * w + b], h = xh[c * M + i * w + b]; lo += u * (u > 0 ? l : h); hi += u * (u > 0 ? h : l); }
    }
};

// embedding of one (token, bit): exact state * 4
inline i64 embed4(const Weights& W, int c, int ab, int sb) { return std::max<i64>(-4, std::min<i64>(4, W.E[c][0] * ab + W.E[c][1] * sb + W.e0[c])); }

struct Verdict { u64 bits_ok = 0, bits_wrong = 0, bits_und = 0, tok_ok = 0, tok_wrong = 0, tok_und = 0; };
inline u64 splitmix(u64& s) { u64 z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
