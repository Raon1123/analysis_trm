// Strict reader of net.txt (SPEC.md) and the one-loop MLP kernel used by every mode.
#pragma once
#include "interval.hpp"
#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using std::string; using std::vector; using std::pair;
typedef pair<int, double> Term;            // (index, exact weight)
typedef vector<vector<Term>> Sparse;       // row -> terms

[[noreturn]] static void die(const string& s) { fprintf(stderr, "ERROR: %s\n", s.c_str()); exit(8); }

struct Net {
  int B, K, D, H, E, M, T; long den;
  vector<Sparse> WQ, WK, WV, WO;           // [h][e]->(c,w) ; WO [h][c]->(e,w)
  vector<Sparse> G, OV;                    // G[h][c] = {(c', sum_e WQ[e,c'] WK[e,c])};  OV[h][c] = {(c', sum_e WO[c,e] WV[e,c'])}
  Sparse Win, Wout, WU; vector<double> bin, bout;
  long entries = 0;

  void load(const string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) die("cannot open " + path);
    std::stringstream ss; ss << f.rdbuf(); string all = ss.str();
    if (all.empty() || all.back() != '\n') die("file must end with newline");
    for (char ch : all) if (!(ch == '\n' || (ch >= 32 && ch < 127))) die("non-ASCII or control byte in net file");
    vector<string> L; { std::stringstream q(all); string l; while (std::getline(q, l)) L.push_back(l); }
    const char* names[] = {"perm-power-net", "B", "K", "D", "H", "E", "M", "T", "den"}; long hv[9];
    auto split = [&](const string& l) { vector<string> r; string cur; for (char ch : l + " ") { if (ch == ' ') { if (cur.empty()) die("bad spacing: " + l); r.push_back(cur); cur.clear(); } else cur += ch; } return r; };
    auto num = [&](const string& s) { size_t p = s[0] == '-' ? 1 : 0; if (p == s.size() || s.size() > 12) die("bad integer " + s);
      for (size_t i = p; i < s.size(); i++) if (s[i] < '0' || s[i] > '9') die("bad integer " + s);
      if (s[p] == '0' && s.size() > 1) die("bad integer " + s); return atol(s.c_str()); };
    if (L.size() < 9) die("short header");
    for (int i = 0; i < 9; i++) { auto t = split(L[i]); if (t.size() != 2 || t[0] != names[i]) die("bad header line: " + L[i]); hv[i] = num(t[1]); }
    if (hv[0] != 1) die("unknown version");
    B = hv[1]; K = hv[2]; D = hv[3]; H = hv[4]; E = hv[5]; M = hv[6]; T = hv[7]; den = hv[8];
    if (B < 1 || B > 30 || K < 1 || K > 64 || H < 0 || E < 1 || M < 0 || T < 0 || D < 3 * B + K || D > 4096) die("header out of range");
    if (den < 1 || den > (1 << 20) || (den & (den - 1))) die("den must be a power of two (needed for exact arithmetic here)");
    const char* mats[] = {"WQ", "WK", "WV", "WO", "Win", "bin", "Wout", "bout", "WU"};
    vector<vector<long>> dims = {{H, E, D}, {H, E, D}, {H, E, D}, {H, D, E}, {M, D}, {M}, {D, M}, {D}, {B, D}};
    // integers, exact
    typedef std::map<vector<long>, long> IM; vector<IM> W(9);
    vector<long> prev;
    for (size_t i = 9; i < L.size(); i++) {
      auto t = split(L[i]); int m = -1; for (int j = 0; j < 9; j++) if (t[0] == mats[j]) m = j;
      if (m < 0 || t.size() != dims[m].size() + 2) die("bad line: " + L[i]);
      vector<long> key{m}, idx; for (size_t a = 0; a < dims[m].size(); a++) { long v = num(t[a + 1]); if (v < 0 || v >= dims[m][a]) die("index range: " + L[i]); key.push_back(v); idx.push_back(v); }
      long v = num(t.back()); if (v == 0 || labs(v) > (1L << 24)) die("bad value: " + L[i]);
      if (!(prev < key)) die("not sorted or duplicate: " + L[i]);
      prev = key; W[m][idx] = v; entries++;
    }
    double s = 1.0 / den;                  // exact
    auto cube = [&](const IM& m, int rows) { vector<Sparse> r(H, Sparse(rows)); for (auto& kv : m) r[kv.first[0]][kv.first[1]].push_back({(int)kv.first[2], kv.second * s}); return r; };
    WQ = cube(W[0], E); WK = cube(W[1], E); WV = cube(W[2], E); WO = cube(W[3], D);
    auto mat = [&](const IM& m, int rows) { Sparse r(rows); for (auto& kv : m) r[kv.first[0]].push_back({(int)kv.first[1], kv.second * s}); return r; };
    Win = mat(W[4], M); Wout = mat(W[6], D); WU = mat(W[8], B);
    bin.assign(M, 0); for (auto& kv : W[5]) bin[kv.first[0]] = kv.second * s;
    bout.assign(D, 0); for (auto& kv : W[7]) bout[kv.first[0]] = kv.second * s;
    // exact integer products (|v|<=2^24, E<=4096 terms: < 2^60)
    G.assign(H, Sparse(D)); OV.assign(H, Sparse(D));
    for (int h = 0; h < H; h++) {
      std::map<pair<int, int>, long> g, o;
      for (auto& q : W[0]) if (q.first[0] == h) for (auto& k : W[1]) if (k.first[0] == h && k.first[1] == q.first[1]) g[{k.first[2], q.first[2]}] += q.second * k.second;
      for (auto& w : W[3]) if (w.first[0] == h) for (auto& v : W[2]) if (v.first[0] == h && v.first[1] == w.first[2]) o[{w.first[1], v.first[2]}] += w.second * v.second;
      for (auto& kv : g) if (kv.second) { if (labs(kv.second) >> 52) die("product too large"); G[h][kv.first.first].push_back({kv.first.second, (double)kv.second * s * s}); }
      for (auto& kv : o) if (kv.second) { if (labs(kv.second) >> 52) die("product too large"); OV[h][kv.first.first].push_back({kv.first.second, (double)kv.second * s * s}); }
    }
  }
};

static thread_local m8 poison;             // lanes whose numbers left [-1e6,1e6] or became NaN: never PASS

// x'[c] = y[c] + bout[c] + sum_m Wout[c,m] clamp(bin[m] + Win[m].y)   for c in outs, on a box y.
//
// Residual updates cancel (y - clamp(y)), so naive interval evaluation would blow up.  We use the
// piecewise-linear mean value form.  Let mid be a point of the box and dy = y - mid.  For each unit m,
// clamp(p(y)) - clamp(p(mid)) = s_m (p(y) - p(mid)) for some real s_m in [0,1] (clamp is monotone and
// 1-Lipschitz); s_m = 0 if p is saturated on one side over the whole box, s_m = 1 if p stays in [-1,1].  Hence
//   x'(y)[c] = x'(mid)[c] + sum_{c'} J[c,c'] dy[c'],   J[c,c'] = [c=c'] + sum_m Wout[c,m] s_m Win[m,c'].
struct Kernel {
  struct JT { int out; double delta; int a, b; };
  vector<int> outs, reads, units; vector<double> bin, bout; Sparse win, wout;       // wout by local unit index
  vector<vector<JT>> J; vector<Term> jt;      // J[local read index]
  // Speed only: units whose s_m has always been the same number so far (ref 0 or 1) are folded into constant (exact) Jacobian entries;
  // ref 2 = keep separate.  Every call checks that all lanes agree with ref, otherwise the full list J is used for that call and ref is relaxed.
  vector<char> ref; vector<vector<JT>> Jv; vector<vector<Term>> Jc; vector<Term> jv; long calls = 0, rebuilt = 0; bool folded = false;
  void fold() { Jv.assign(J.size(), {}); Jc.assign(J.size(), {}); jv.clear(); folded = true; rebuilt = calls;
    for (size_t r = 0; r < J.size(); r++) for (auto& e : J[r]) { double k = e.delta; JT f{e.out, 0, (int)jv.size(), 0}; for (int q = e.a; q < e.b; q++) { int u = ref[jt[q].first]; if (u == 1) k += jt[q].second; else if (u == 2) jv.push_back(jt[q]); }   // k exact: multiples of 2^-40, below 2^13
        f.b = jv.size(); f.delta = k; if (!(std::fabs(k) < 8192)) { folded = false; return; } if (f.b > f.a) Jv[r].push_back(f); else if (k != 0) Jc[r].push_back({e.out, k}); } }
  void build(const Net& N, const vector<int>& o) {
    outs = o; vector<int> um(N.M, -1); vector<char> rd(N.D, 0);
    for (int c : outs) { rd[c] = 1; bout.push_back(N.bout[c]); wout.push_back({});
      for (auto& t : N.Wout[c]) { if (um[t.first] < 0) { um[t.first] = units.size(); units.push_back(t.first); win.push_back(N.Win[t.first]); bin.push_back(N.bin[t.first]); }
        wout.back().push_back({um[t.first], t.second}); } }
    for (auto& w : win) for (auto& t : w) rd[t.first] = 1;
    for (int c = 0; c < N.D; c++) if (rd[c]) reads.push_back(c);
    for (int c : reads) { J.push_back({});
      for (size_t oi = 0; oi < outs.size(); oi++) { JT e{(int)oi, outs[oi] == c ? 1.0 : 0.0, (int)jt.size(), 0};
        for (auto& t : wout[oi]) for (auto& w : win[t.first]) if (w.first == c) jt.push_back({t.first, t.second * w.second});   // exact: < 2^49
        e.b = jt.size(); if (e.delta != 0 || e.b > e.a) J.back().push_back(e); } }
  }
  void run(const B8* y, B8* xn) {
    size_t nr = reads.size(), nu = units.size(), no = outs.size();
    static thread_local vector<v8> mid, slo, shi; static thread_local vector<B8> dy, u, p; static thread_local vector<v8> midc;
    if (mid.size() < nr) { mid.resize(nr); dy.resize(nr); }
    if (u.size() < nu) { u.resize(nu); p.resize(nu); slo.resize(nu); shi.resize(nu); }
    static thread_local vector<B8> Y; if (Y.size() < 4097) Y.resize(4097);     // point coordinates, by c
    static thread_local vector<B8> DY; if (DY.size() < 4097) DY.resize(4097);
    static thread_local vector<char> nz; if (nz.size() < 4097) nz.resize(4097);
    bool wide = false; const v8 zero = bc(0.0), one = bc(1.0);
    for (size_t r = 0; r < nr; r++) { int c = reads[r]; v8 lo = -y[c].n;
      poison |= ~((y[c].n < bc(1e6)) & (y[c].h < bc(1e6)));                     // NaN/huge input: lane is poisoned here, once
      v8 m = bc(0.5) * (y[c].h + lo); m = vmax(vmin(m, y[c].h), lo);            // any point of the box
      Y[c] = pt(m); DY[c] = {m + y[c].n, y[c].h - m};                           // dy in [-(mid-lo), hi-mid], both >= 0
      nz[c] = any((DY[c].n != zero) | (DY[c].h != zero)); wide |= nz[c]; }
    for (size_t m = 0; m < nu; m++) { B8 a = pt(bin[m]); for (auto& t : win[m]) axpy(a, t.second, Y[t.first]);
      u[m] = {vmin(vmax(a.n, bc(-1.0)), one), vmin(vmax(a.h, bc(-1.0)), one)};
      if (wide) { bool w = false; for (auto& t : win[m]) if (nz[t.first]) { axpy(a, t.second, DY[t.first]); w = true; } (void)w;
        // a now encloses p over the whole box (and at mid, since dy contains 0)
        m8 sat = (a.n <= bc(-1.0)) | (a.h <= bc(-1.0)); m8 lin = (a.n <= one) & (a.h <= one);
        slo[m] = (lin & ~sat) ? one : zero; shi[m] = sat ? zero : one; } }
    bool use = false; if (wide) { calls++; if (ref.empty()) ref.assign(nu, 3); bool same = true;
      for (size_t m = 0; m < nu; m++) if (ref[m] != 2) { v8 t = bc((double)ref[m]); if (any((slo[m] != t) | (shi[m] != t))) { same = false; bool u1 = !any(slo[m] != one), u0 = !any(shi[m] != zero); ref[m] = ref[m] == 3 && (u0 || u1) ? (u1 ? 1 : 0) : 2; } }
      if (!same) folded = false; use = folded; if (!folded && calls >= 64 && calls - rebuilt >= 64) fold(); }
    for (size_t o = 0; o < no; o++) { B8 a = Y[outs[o]]; a.n = a.n - bc(bout[o]); a.h = a.h + bc(bout[o]);
      for (auto& t : wout[o]) axpy(a, t.second, u[t.first]); xn[o] = a; }
    if (wide) for (size_t r = 0; r < nr; r++) { int c = reads[r]; if (!nz[c]) continue; v8 a = DY[c].n, b = DY[c].h;
      if (use) for (auto& t : Jc[r]) { B8& o = xn[t.first]; if (t.second >= 0) { v8 w = bc(t.second); o.h = o.h + w * b; o.n = o.n + w * a; } else { v8 w = bc(-t.second); o.h = o.h + w * a; o.n = o.n + w * b; } }
      const vector<Term>& jt = use ? jv : this->jt;
      for (auto& e : use ? Jv[r] : J[r]) { v8 jh = bc(e.delta), jn = bc(-e.delta);
        for (int q = e.a; q < e.b; q++) { double w = jt[q].second; int m = jt[q].first;
          if (w >= 0) { jh = jh + bc(w) * shi[m]; jn = jn - bc(w) * slo[m]; } else { jh = jh - bc(-w) * slo[m]; jn = jn + bc(-w) * shi[m]; } }
        v8 P = vmax(jh, zero), Q = vmax(jn, zero);           // J in [-Q,P] as far as sign matters; d in [-a,b]
        xn[e.out].h = xn[e.out].h + vmax(P * b, Q * a); xn[e.out].n = xn[e.out].n + vmax(P * a, Q * b); } }
    for (size_t o = 0; o < no; o++) { m8 ok = (xn[o].n < bc(1e6)) & (xn[o].h < bc(1e6)); poison |= ~ok; }
  }
};
