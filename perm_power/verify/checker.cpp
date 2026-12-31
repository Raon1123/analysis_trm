// Independent rigorous checker for the looping permutation-power transformer.  Semantics: ../SPEC.md only.
// See interval.hpp for the arithmetic, net.hpp for the MLP step.  Four evaluators:
//   Plain : no shortcuts (full softmax over all j, raw WQ/WK/WV/WO, every coordinate, every item).
//   Absorb: small n, one absorbing box per discrete label, proved invariant once; every run is then a table lookup (absorb.hpp).
//   Memo  : small n, tables of rigorously computed one-loop transitions between interval boxes.
//   Big   : large n, softmax tail bounded by a product over code bits.
// Usage (build with ./build.sh OUT):
//   OUT check10 NET --threads 4 [--shard s --shards S] [--large m] [--n 10] [--engine absorb|memo|plain] [--grid 40]
//   OUT checkfile NET --file CASES --threads 4 [--engine auto|plain|big] [--dump F]       (CASES from gencases.py)
//   OUT crosscheck NET --samples 200                                                    (all evaluators against each other)
// Exit status 0 = everything PASS, 1 = something proved WRONG, 2 = something UNDECIDED (or nothing tested), 8/9 = error.
// check10 coverage: small_pairs must total 39020911 over all shards for n=10 (sum of the orders of all permutations);
// rank_hash summed mod 2^64 over the shards must be 11b188df3eaf0a18.
// Verdict codes: 0 PASS (proved), 1 WRONG (proved), 2 UNDECIDED.
#include "net.hpp"
#include <atomic>
#include <chrono>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
typedef uint64_t u64; typedef uint32_t u32; typedef unsigned __int128 u128;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static u64 smix(u64& s) { u64 z = (s += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
static int bitlen(u64 x) { int r = 0; while (x) { r++; x >>= 1; } return r; }
static double codev(u64 j, int b) { return (j >> b) & 1 ? 1.0 : -1.0; }
// exact initial value of coordinate c of item i
static double init_coord(const Net& N, int c, u64 i, u64 si, u64 k) {
  if (c < N.B) return codev(i, c); if (c < 2 * N.B) return codev(si, c - N.B); if (c < 3 * N.B) return codev(i, c - 2 * N.B);
  if (c < 3 * N.B + N.K) return codev(k, c - 3 * N.B); return 0; }
struct Iv { double n, h; };      // [-n,h]

// expected answers sigma^k by cycle decomposition on integers
static vector<u32> power(const vector<u32>& s, u64 k) {
  size_t n = s.size(); vector<u32> r(n); vector<char> seen(n, 0); vector<u32> cyc;
  for (size_t a = 0; a < n; a++) if (!seen[a]) { cyc.clear(); u32 x = a; while (!seen[x]) { seen[x] = 1; cyc.push_back(x); x = s[x]; }
    size_t L = cyc.size(), sh = k % L; for (size_t q = 0; q < L; q++) r[cyc[q]] = cyc[(q + sh) % L]; }
  return r; }
static bool is_perm(const vector<u32>& s) { vector<char> z(s.size(), 0); for (u32 x : s) { if (x >= s.size() || z[x]) return false; z[x] = 1; } return true; }

// o[b] encloses sum_c WU[b,c] x[c].  logit(j)-logit(t) = -2 sum_{b: bits differ} code(t)_b o_b.
// PASS iff for all j != t, j<n: sum over differing bits of code(t)_b o_b is provably > 0.
static int verdict(const vector<Iv>& o, u64 n, u64 t) {
  if (t >= n) return 2; int nb = n > 1 ? bitlen(n - 1) : 0; double lo_n[32], hi[32]; bool all = true;
  for (int b = 0; b < nb; b++) { if ((t >> b) & 1) { lo_n[b] = o[b].n; hi[b] = o[b].h; } else { lo_n[b] = o[b].h; hi[b] = o[b].n; }
    if (!(lo_n[b] < 1e300 && hi[b] < 1e300)) return 2; if (!(lo_n[b] < 0)) all = false; }
  if (all) return 0;                                   // every differing bit contributes > 0
  for (int b = 0; b < nb; b++) { u64 j = t ^ (1ULL << b); if (j < n && hi[b] <= 0) return 1; }
  if (n > (1u << 14)) return 2;                        // (all-bits test failed and no single flip refutes)
  bool und = false;
  for (u64 j = 0; j < n; j++) if (j != t) { double sn = 0, sh = 0; u64 d = j ^ t; for (int b = 0; b < nb; b++) if ((d >> b) & 1) { sn += lo_n[b]; sh += hi[b]; }
    if (sh <= 0) return 1; if (!(sn < 0)) und = true; }
  return und ? 2 : 0; }

// ------------------------------------------------------------------ Plain
struct Plain {
  const Net& N; Kernel ker; vector<Iv> X; int n = 0;      // X[i*D+c]
  explicit Plain(const Net& N) : N(N) { vector<int> all; for (int c = 0; c < N.D; c++) all.push_back(c); ker.build(N, all); }
  bool bad = false;
  void run(const vector<u32>& s, u64 k, int T) {
    n = s.size(); int D = N.D, E = N.E; X.resize((size_t)n * D); vector<Iv> XN(X.size()); bad = false; poison = m8{};
    for (int i = 0; i < n; i++) for (int c = 0; c < D; c++) { double v = init_coord(N, c, i, s[i], k); X[i * D + c] = {-v, v}; }
    vector<Iv> kk((size_t)N.H * n * E), vv(kk.size());
    vector<B8> x(D), y(D), xn(D), q(E), z(E); vector<v8> sn(n), sh(n), an(n), ah(n);
    for (int t = 0; t < T; t++) {
      for (int h = 0; h < N.H; h++) for (int j = 0; j < n; j++) for (int e = 0; e < E; e++) for (int w = 0; w < 2; w++) {
        double a = 0, b = 0; for (auto& tm : (w ? N.WV : N.WK)[h][e]) { Iv& xx = X[j * D + tm.first]; double W = tm.second;
          if (W >= 0) { a += W * xx.n; b += W * xx.h; } else { a += -W * xx.h; b += -W * xx.n; } }
        (w ? vv : kk)[((size_t)h * n + j) * E + e] = {a, b}; }
      for (int i0 = 0; i0 < n; i0 += 8) {
        for (int c = 0; c < D; c++) for (int l = 0; l < 8; l++) { Iv& a = X[std::min(i0 + l, n - 1) * D + c]; x[c].n[l] = a.n; x[c].h[l] = a.h; }
        y = x;
        for (int h = 0; h < N.H; h++) { const Iv* kh = &kk[(size_t)h * n * E]; const Iv* vh = &vv[(size_t)h * n * E];
          for (int e = 0; e < E; e++) { q[e] = pt(0.0); for (auto& tm : N.WQ[h][e]) axpy(q[e], tm.second, x[tm.first]); }
          // lane-wise reference item: the best-looking score (any choice is sound)
          v8 best = bc(-HUGE_VAL); m8 ref{};
          for (int j = 0; j < n; j++) { v8 m = bc(0.0); for (int e = 0; e < E; e++) { const Iv& a = kh[j * E + e]; m = m + (q[e].h - q[e].n) * bc(a.h - a.n); }
            m8 g = m > best; best = g ? m : best; ref = g ? (m8{} + (int64_t)j) : ref; }
          // d_j = s_j - s_ref = sum_e q_e (k_je - k_ref,e);  w_j = e^{d_j};  a_j = w_j / (1 + sum_{l != ref} w_l)
          v8 Sh = bc(1.0), Sn = bc(-1.0);
          for (int j = 0; j < n; j++) { B8 d = pt(0.0);
            for (int e = 0; e < E; e++) { B8 kr; for (int l = 0; l < 8; l++) { const Iv& a = kh[ref[l] * E + e]; kr.n[l] = a.n; kr.h[l] = a.h; }
              const Iv& a = kh[j * E + e]; d = add(d, mul(q[e], sub(bx(a.n, a.h), kr))); }
            m8 isr = ref == (m8{} + (int64_t)j); v8 zero = bc(0.0);
            sh[j] = isr ? zero : exp_up(d.h); sn[j] = isr ? zero : exp_nlo(d.n); Sh = Sh + sh[j]; Sn = Sn + sn[j]; }
          for (int j = 0; j < n; j++) { ah[j] = vmin(sh[j] / (-Sn), bc(1.0)); an[j] = vmin(sn[j] / Sh, bc(0.0)); }
          // sum_j a_j v_j = v_ref + sum_{j != ref} a_j (v_j - v_ref), a_j in [-an,ah], an <= 0 <= ah
          for (int e = 0; e < E; e++) { B8 r; for (int l = 0; l < 8; l++) { const Iv& a = vh[ref[l] * E + e]; r.n[l] = a.n; r.h[l] = a.h; }
            B8 acc = r; v8 zero = bc(0.0);
            for (int j = 0; j < n; j++) { const Iv& a = vh[j * E + e]; B8 d = sub(bx(a.n, a.h), r); v8 al = -an[j]; m8 isr = ref == (m8{} + (int64_t)j);
              v8 ph = d.h >= zero ? ah[j] * d.h : al * d.h, pn = d.n >= zero ? ah[j] * d.n : al * d.n;
              acc.h = acc.h + (isr ? zero : ph); acc.n = acc.n + (isr ? zero : pn); }
            z[e] = acc; }
          for (int c = 0; c < D; c++) for (auto& tm : N.WO[h][c]) axpy(y[c], tm.second, z[tm.first]); }
        ker.run(y.data(), xn.data());
        for (int l = 0; l < 8 && i0 + l < n; l++) for (int c = 0; c < D; c++) XN[(i0 + l) * D + c] = {xn[c].n[l], xn[c].h[l]};
        if (any(poison)) { bad = true; return; } }
      X.swap(XN); } }
  vector<Iv> out(int i) const { vector<Iv> o(N.B); for (int b = 0; b < N.B; b++) { double a = 0, c = 0;
      for (auto& tm : N.WU[b]) { const Iv& xx = X[i * N.D + tm.first]; double W = tm.second; if (W >= 0) { a += W * xx.n; c += W * xx.h; } else { a += -W * xx.h; c += -W * xx.n; } } o[b] = {a, c}; } return o; }
  int judge(int i, u64 t) const { return bad ? 2 : verdict(out(i), n, t); }
};

// ------------------------------------------------------------------ static structure
struct Structure {
  // R ("register"): coordinates that are the same real number for all items at every loop.  Greatest set such that
  // the initial value does not depend on the item (c >= 3B), no head writes to them, and their hidden units read only R.
  // N: the rest.  kdep: coordinates that can syntactically depend on k (closure through units, queries, keys, values).
  vector<char> R, kdep; vector<int> Rl, Nl;
  Structure(const Net& N) {
    int D = N.D; R.assign(D, 0); for (int c = 3 * N.B; c < D; c++) { bool w = false; for (int h = 0; h < N.H; h++) w |= !N.OV[h][c].empty(); R[c] = !w; }
    for (bool ch = true; ch;) { ch = false; for (int c = 0; c < D; c++) if (R[c]) for (auto& t : N.Wout[c]) for (auto& w : N.Win[t.first]) if (!R[w.first]) { if (R[c]) ch = true; R[c] = 0; } }
    for (int c = 0; c < D; c++) (R[c] ? Rl : Nl).push_back(c);
    kdep.assign(D, 0); for (int c = 3 * N.B; c < 3 * N.B + N.K; c++) kdep[c] = 1;
    vector<char> hd(N.H, 0);
    for (bool ch = true; ch;) { ch = false;
      for (int h = 0; h < N.H; h++) if (!hd[h]) { bool d = false; for (int c = 0; c < D; c++) { for (auto& t : N.G[h][c]) d |= kdep[c] | kdep[t.first]; for (auto& t : N.OV[h][c]) d |= kdep[t.first]; } if (d) { hd[h] = 1; ch = true; } }
      auto ydep = [&](int c) { if (kdep[c]) return true; for (int h = 0; h < N.H; h++) if (hd[h] && !N.OV[h][c].empty()) return true; return false; };
      for (int c = 0; c < D; c++) if (!kdep[c]) { bool d = ydep(c); for (auto& t : N.Wout[c]) for (auto& w : N.Win[t.first]) d |= ydep(w.first); if (d) { kdep[c] = 1; ch = true; } } }
  }
};
static B8 dotB(const vector<Term>& r, const B8* x) { B8 a = pt(0.0); for (auto& t : r) axpy(a, t.second, x[t.first]); return a; }

// ------------------------------------------------------------------ Memo
// Fixed-size-key open-addressing table with exact key comparison.
template <int W> struct Table {
  struct Ent { u64 k[W]; u64 v; }; vector<Ent> t; size_t mask = 0, cnt = 0;
  Table() { t.assign(1 << 12, Ent{}); mask = t.size() - 1; for (auto& e : t) e.v = ~0ULL; }
  static size_t hs(const u64* k) { u64 h = 0x9e3779b97f4a7c15ULL; for (int i = 0; i < W; i++) { u128 p = (u128)(h ^ k[i]) * 0xd6e8feb86659fd93ULL; h = (u64)p ^ (u64)(p >> 64); } return h; }
  u64* find(const u64* k) { size_t i = hs(k) & mask; while (t[i].v != ~0ULL) { bool eq = true; for (int a = 0; a < W; a++) eq &= t[i].k[a] == k[a]; if (eq) return &t[i].v; i = (i + 1) & mask; } return nullptr; }
  void put(const u64* k, u64 v) { if (2 * (cnt + 1) > t.size()) { vector<Ent> o; o.swap(t); t.assign(o.size() * 2, Ent{}); for (auto& e : t) e.v = ~0ULL; mask = t.size() - 1; for (auto& e : o) if (e.v != ~0ULL) raw(e.k, e.v); }
    raw(k, v); cnt++; }
  void raw(const u64* k, u64 v) { size_t i = hs(k) & mask; while (t[i].v != ~0ULL) i = (i + 1) & mask; memcpy(t[i].k, k, 8 * W); t[i].v = v; }
};
// Interned boxes: id -> box over a coordinate list.  Id 0 is BAD (poisoned or outside the a-priori hull).
struct Store { vector<int> co; vector<double> d; std::unordered_map<string, u32> ix; vector<char> inhull; vector<double>* Hb = nullptr; vector<double> viol; double grid = 0x1p40;
  u32 intern(const vector<Iv>& b) { bool bad = false; vector<Iv> r(b.size());
    // widen outward to a dyadic grid (default 2^-40, option --grid; division by a power of two is exact): always sound, keeps the number of distinct boxes finite and small
    for (size_t a = 0; a < b.size(); a++) { if (!(b[a].n < 1e6 && b[a].h < 1e6)) { bad = true; break; } r[a] = {std::ceil(b[a].n * grid) / grid + 0.0, std::ceil(b[a].h * grid) / grid + 0.0};
      if (inhull.size() && inhull[a]) { double m = std::max(r[a].n, r[a].h); if (!(m <= (*Hb)[co[a]])) { bad = true; if (viol.empty()) viol.assign(co.size(), 0.0); viol[a] = std::max(viol[a], m); } } }
    if (d.empty() && ix.empty()) { d.assign(2 * co.size(), 0.0); ix[string("bad")] = 0; }
    if (bad) return 0; string key((char*)r.data(), r.size() * sizeof(Iv)); key += "!"; auto it = ix.find(key); if (it != ix.end()) return it->second;
    u32 id = ix.size(); if (id >= (1u << 28)) die("memo: too many distinct states"); ix[key] = id; for (auto& a : r) { d.push_back(a.n); d.push_back(a.h); } return id; }
  void load(u32 id, B8* x) const { for (size_t a = 0; a < co.size(); a++) x[co[a]] = bx(d[2 * (id * co.size() + a)], d[2 * (id * co.size() + a) + 1]); }
};
/* Soundness of Memo (nothing about the net being right is assumed):
   Invariant: at each loop, item i's real state lies in the product of box(id0[i]) (coordinates that cannot depend on k),
   box(id1[i]) (the other item-dependent coordinates) and the register box of the current loop.
   A transition value is computed once by the interval code from *exactly* the boxes named in its key:
     J-key  (head, own boxes read by the query, register view, tuple of all items' key-projection boxes) -> reference item j*, e
            with sum_{j != j*} a_j <= tail(e) = 2^(-e/4), from upper bounds of s_j - s_{j*} for all j<n;
     T-key  (block, own boxes, register view, boxes of x_{j*} read by the values, e) -> enclosing box of the block after the loop,
            using sum_j a_j x_j in x_{j*} + [0,tail(e)]*(Hull - x_{j*}), Hull = [-Hb[c],Hb[c]]; Hb is guessed by a pilot, and every interned state is
            checked to lie in Hull (else id 0 = BAD, which makes the whole run UNDECIDED).
   A function evaluated on equal arguments gives equal results, so looking it up instead of recomputing is sound.  Keys are compared
   exactly (no hashing risk).  Undecided runs are redone with Plain. */
struct Memo {
  const Net& N; const Structure& S; int n, T; Kernel kb[2], kr; Store st[2], view[2], kp; bool has[2];
  vector<int> hb[2]; vector<int> qm, km, vm; int ownm[2]; bool wur[2]; bool ctxper; Table<4> J, Tr; Table<8> ctx; Table<2> Vt, Kp; vector<char> verd; vector<vector<u32>> ctxv; vector<double> Hb;
  vector<u32> init0; bool kinN = false; vector<B8> x, y, xn;
  static double tail(int e) { static const double q[4] = {1.0, 0.8408965, 0.7071068, 0.5946036}; return std::ldexp(q[e & 3], -(e >> 2)); }   // >= 2^(-e/4)
  // pilot: enlarge the a-priori hull until random instances no longer leave it (only affects how often we are UNDECIDED)
  static vector<double> pilot(const Net& N, const Structure& S, int n, int T, double grid) { vector<double> H(N.D, 1.0); u64 sd = 99;
    for (int round = 0; round < 12; round++) { Memo M(N, S, n, T, H, grid); u64 ks[8]; for (int l = 0; l < 8; l++) ks[l] = l < 4 ? l * 7 : smix(sd) & (N.K < 64 ? (1ULL << N.K) - 1 : ~0ULL); vector<u32> o[8][2]; M.registers(ks, o);
      for (int a = 0; a < 40; a++) { vector<u32> s(n); for (int i = 0; i < n; i++) s[i] = i; for (int i = n - 1; i > 0; i--) std::swap(s[i], s[smix(sd) % (i + 1)]); M.perm(s.data(), o[0][0]); u32 f[16]; for (int l = 0; l < 8; l++) M.run(s.data(), ks[l], o[l][1], f); }
      bool ch = false; for (int b = 0; b < 2; b++) for (size_t a = 0; a < M.st[b].viol.size(); a++) if (M.st[b].viol[a] > 0) { double v = M.st[b].viol[a]; if (v > 1e3) return H; H[M.st[b].co[a]] = v + (v - 1.0) * 0.25 + 0x1p-20; ch = true; }
      if (!ch) break; } return H; }
  Memo(const Net& N, const Structure& S, int n, int T, const vector<double>& Hull, double grid) : N(N), S(S), n(n), T(T), Hb(Hull) {
    if (n > 16) die("memo: n <= 16"); if (N.H > 8) die("memo: too many heads");
    int D = N.D; vector<int> bl[2]; auto blk = [&](int c) { return S.kdep[c] ? 1 : 0; };
    for (int c : S.Nl) { bl[blk(c)].push_back(c); if (c >= 3 * N.B && c < 3 * N.B + N.K) kinN = true; }
    kr.build(N, S.Rl); x.resize(D); y.resize(D); xn.resize(D); qm.assign(N.H, 0); km = vm = qm;
    vector<char> isv(D, 0), rv[2] = {vector<char>(D, 0), vector<char>(D, 0)};
    for (int h = 0; h < N.H; h++) for (int c = 0; c < D; c++) { for (auto& t : N.G[h][c]) { if (!S.R[c]) { km[h] |= 1 << blk(c); if (!S.R[t.first]) qm[h] |= 1 << blk(t.first); } }
        for (auto& t : N.OV[h][c]) if (!S.R[t.first]) { vm[h] |= 1 << blk(t.first); isv[t.first] = 1; } }
    for (int b = 0; b < 2; b++) { has[b] = !bl[b].empty(); kb[b].build(N, bl[b]); st[b].co = bl[b]; st[b].Hb = &Hb; st[b].grid = grid; for (int c : bl[b]) st[b].inhull.push_back(isv[c]);
      ownm[b] = 0; vector<char> uses(N.H, 0);
      for (int c : kb[b].reads) { if (S.R[c]) rv[b][c] = 1; else ownm[b] |= 1 << blk(c); for (int h = 0; h < N.H; h++) if (!N.OV[h][c].empty()) uses[h] = 1; }
      for (int h = 0; h < N.H; h++) if (uses[h]) { hb[b].push_back(h); for (int c = 0; c < D; c++) { for (auto& t : N.G[h][c]) if (!S.R[c] && S.R[t.first]) rv[b][t.first] = 1; for (auto& t : N.OV[h][c]) if (S.R[t.first]) rv[b][t.first] = 1; } }
      if (hb[b].size() > 2) die("memo: more than 2 heads feed one block; use plain mode"); }
    for (int b = 0; b < N.B; b++) for (auto& t : N.WU[b]) if (S.R[t.first]) rv[1][t.first] = 1;
    for (int b = 0; b < 2; b++) for (int c = 0; c < D; c++) if (rv[b][c]) { view[b].co.push_back(c); if (b == 0 && S.kdep[c]) die("internal: closure"); }
    for (int h : hb[0]) if ((qm[h] | km[h] | vm[h]) & 2) die("internal: closure");
    if (ownm[0] & 2) die("internal: closure");
    init0.assign(2 * 256, ~0u); for (int c = 0; c < D; c++) kp.co.push_back(c);
    kp.grid = view[0].grid = view[1].grid = grid;
    for (Store* q : {&st[0], &st[1], &view[0], &view[1], &kp}) q->intern(vector<Iv>(q->co.size(), Iv{0, 0}));   // creates the BAD id 0
  }
  vector<Iv> grab(const vector<int>& co, const B8* v, int lane) { vector<Iv> r; for (int c : co) r.push_back({v[c].n[lane], v[c].h[lane]}); return r; }
  // register trajectories for 8 powers at once -> view ids per loop (index T = final)
  void registers(const u64* ks, vector<u32> (*out)[2]) {
    poison = m8{}; vector<B8> r(N.D), rn(N.D); for (int c : S.Rl) for (int l = 0; l < 8; l++) { double v = init_coord(N, c, 0, 0, ks[l]); r[c].n[l] = -v; r[c].h[l] = v; }
    for (int l = 0; l < 8; l++) for (int b = 0; b < 2; b++) out[l][b].assign(T + 1, 0);
    for (int t = 0; t <= T; t++) { for (int l = 0; l < 8; l++) for (int b = 0; b < 2; b++) out[l][b][t] = poison[l] ? 0 : view[b].intern(grab(view[b].co, r.data(), l));
      if (t == T) break; kr.run(r.data(), rn.data()); for (size_t a = 0; a < S.Rl.size(); a++) r[S.Rl[a]] = rn[a]; } }
  u32 init_id(int b, u32 i, u32 si, u64 k) { u32& c = init0[b * 256 + i * 16 + si]; if (c != ~0u && !(b == 1 && kinN)) return c;
    vector<Iv> r; for (int q : st[b].co) { double v = init_coord(N, q, i, si, k); r.push_back({-v, v}); } return c = st[b].intern(r); }
  u32 kproj(int h, u32 a, u32 b) { // box of x_j on the item-dependent coordinates read by the keys of head h
    u64 key[2] = {((u64)(h + 1) << 32) | ((km[h] & 1) ? a : 0), (km[h] & 2) ? b : 0};
    if (auto* p = Kp.find(key)) return *p; load(a, b); vector<Iv> r((size_t)N.D, Iv{0, 0}); for (int c = 0; c < N.D; c++) if (!N.G[h][c].empty() && !S.R[c]) r[c] = {x[c].n[0], x[c].h[0]};
    u32 id = kp.intern(r); Kp.put(key, id); return id; }
  void load(u32 a, u32 b) { if (has[0]) st[0].load(a, x.data()); if (has[1]) st[1].load(b, x.data()); }
  u32 context(int h, const u32* a, const u32* b) { u64 key[8] = {0}; for (int j = 0; j < n; j++) key[j / 2] |= (u64)kproj(h, a[j], b[j]) << (32 * (j & 1));
    if (auto* p = ctx.find(key)) return *p; vector<u32> v; for (int j = 0; j < n; j++) v.push_back((u32)(key[j / 2] >> (32 * (j & 1)))); u32 id = ctxv.size(); ctxv.push_back(v); ctx.put(key, id); return id; }
  // returns j* | e<<8
  u32 attend(int b, int h, u32 a, u32 c, u32 vw, u32 cx) {
    u64 key[4] = {(u64)h | (u64)b << 8 | (u64)vw << 16, cx, (qm[h] & 1) ? a : 0, (qm[h] & 2) ? c : 0}; if (auto* p = J.find(key)) return *p;
    load(a, c); view[b].load(vw, x.data()); vector<B8> g(N.D); vector<int> ks; for (int q = 0; q < N.D; q++) if (!N.G[h][q].empty() && !S.R[q]) { ks.push_back(q); g[q] = dotB(N.G[h][q], x.data()); }
    // register coordinates in the key are equal for all j and cancel in s_j - s_{j*}
    auto& v = ctxv[cx]; vector<vector<B8>> xj(n, vector<B8>(N.D)); int best = 0; double bm = -HUGE_VAL; bool bad = false;
    for (int j = 0; j < n; j++) { if (v[j] == 0) bad = true; kp.load(v[j], xj[j].data()); double m = 0; for (int q : ks) m += (g[q].h[0] - g[q].n[0]) * (xj[j][q].h[0] - xj[j][q].n[0]); if (m > bm) { bm = m; best = j; } }
    double eps = 0; for (int j = 0; j < n; j++) if (j != best) { B8 d = pt(0.0); for (int q : ks) d = add(d, mul(g[q], sub(xj[j][q], xj[best][q]))); eps += exp_up(d.h)[0]; }
    int e = 0; if (!bad && eps < 1) while (e < 240 && eps <= tail(e + 1)) e++;           // sum_{j != j*} a_j <= min(1, eps) <= tail(e)
    u32 r = best | e << 8; J.put(key, r); return r; }
  u32 step(int b, u32 a, u32 c, u32 vw, const u32* at, const u32* ja, const u32* jc) {
    u64 key[4] = {(u64)b | (u64)vw << 1, (u64)((ownm[b] & 1) ? a : 0) | (u64)((ownm[b] & 2) ? c : 0) << 32, 0, 0};
    for (size_t q = 0; q < hb[b].size(); q++) { int h = hb[b][q]; key[0] |= (u64)(at[q] >> 8) << (48 + 8 * q); key[2 + q] = (u64)((vm[h] & 1) ? ja[q] : 0) | (u64)((vm[h] & 2) ? jc[q] : 0) << 32; }
    if (vw >= (1ULL << 32)) die("view id"); if (auto* p = Tr.find(key)) return *p;
    static thread_local vector<B8> z; z.resize(N.D); poison = m8{};
    vector<B8> own(N.D); load(a, c); view[b].load(vw, x.data()); own = x; for (int q : kb[b].reads) y[q] = own[q];
    for (size_t q = 0; q < hb[b].size(); q++) { int h = hb[b][q]; x = own; load(ja[q], jc[q]); double eps = tail(at[q] >> 8);
      for (int r = 0; r < N.D; r++) { z[r] = x[r]; if (!S.R[r]) { z[r].h = x[r].h + bc(eps) * (bc(Hb[r]) + x[r].n); z[r].n = x[r].n + bc(eps) * (bc(Hb[r]) + x[r].h); } }   // register part: identical for all j
      for (int r : kb[b].reads) for (auto& t : N.OV[h][r]) axpy(y[r], t.second, z[t.first]); }
    kb[b].run(y.data(), xn.data()); vector<Iv> r; for (size_t q = 0; q < st[b].co.size(); q++) r.push_back({xn[q].n[0], xn[q].h[0]});
    u32 id = any(poison) ? st[b].intern(vector<Iv>(r.size(), Iv{HUGE_VAL, HUGE_VAL})) : st[b].intern(r); Tr.put(key, id); return id; }
  // one block for one loop; false if some state is BAD
  bool loop(int b, const u32* a, const u32* c, u32 vw, const u32* cx, u32* out) { bool ok = true;
    for (int i = 0; i < n; i++) { u32 at[2], ja[2], jc[2]; for (size_t q = 0; q < hb[b].size(); q++) { at[q] = attend(b, hb[b][q], a[i], c[i], vw, cx[hb[b][q]]); int j = at[q] & 255; ja[q] = a[j]; jc[q] = c[j]; }
      out[i] = step(b, a[i], c[i], vw, at, ja, jc); ok &= out[i] != 0; } return ok; }
  // k-independent phase
  vector<u32> A, cx; bool ok0; vector<u32> zeroes;
  void perm(const u32* s, const vector<u32>& vw0) { A.assign((T + 1) * 16, 0); cx.assign((T + 1) * 8, 0); zeroes.assign(16, 0); ok0 = true;
    if (has[0]) for (int i = 0; i < n; i++) ok0 &= (A[i] = init_id(0, i, s[i], 0)) != 0;
    for (int t = 0; t < T && ok0; t++) { for (int h = 0; h < N.H; h++) if (!(km[h] & 2)) cx[t * 8 + h] = context(h, &A[t * 16], zeroes.data());
      ok0 &= vw0[t] != 0; if (has[0]) ok0 &= loop(0, &A[t * 16], zeroes.data(), vw0[t], &cx[t * 8], &A[(t + 1) * 16]); } }
  // verdict per item for one power; fin (optional) receives final ids of block 1
  bool run(const u32* s, u64 k, const vector<u32>& vw1, u32* fin) { if (!ok0) return false; u32 c[2][16] = {{0}}; int f = 0; bool ok = true;
    if (has[1]) for (int i = 0; i < n; i++) ok &= (c[0][i] = init_id(1, i, s[i], k)) != 0;
    for (int t = 0; t < T && ok; t++) { u32 cc[8]; for (int h = 0; h < N.H; h++) cc[h] = (km[h] & 2) ? context(h, &A[t * 16], c[f]) : cx[t * 8 + h];
      ok &= vw1[t] != 0; if (has[1] && ok) { ok &= loop(1, &A[t * 16], c[f], vw1[t], cc, c[f ^ 1]); f ^= 1; } }
    memcpy(fin, c[f], sizeof(u32) * 16); return ok && vw1[T] != 0; }
  const char* verdicts(u32 a, u32 c, u32 vw) { u64 key[2] = {(u64)a << 32 | c, vw}; if (auto* p = Vt.find(key)) return &verd[*p];
    load(a, c); view[1].load(vw, x.data()); vector<Iv> o(N.B); for (int b = 0; b < N.B; b++) { B8 r = dotB(N.WU[b], x.data()); o[b] = {r.n[0], r.h[0]}; }
    size_t p = verd.size(); for (int t = 0; t < n; t++) verd.push_back(verdict(o, n, t)); Vt.put(key, p); return &verd[p]; }
};

#include "absorb.hpp"

// ------------------------------------------------------------------ Big
/* Softmax tail for large n without assuming the net is right.
   Score identity (exact integers): s_ij = sum_c g_c x_j[c], g_c = sum_c' G[c][c'] x_i[c'].  Register coordinates are equal for all j and
   drop out of s_j - s_{j*}.  Every other key coordinate c is assigned a code bit b(c) (by sampling: a guess, soundness does not depend on it)
   and hulls L_c(0), L_c(1) of x_j[c] over *all* j with that bit 0 / 1 are computed by a full pass.  So for all j, x_j[c] in L_c(bit_b(c)(j)).
   Item i picks beta_b = sign of the score change of bit b; j* = the index with these bits (if >= n: the best index < n).  With
     U_b = upper bound of sum_{c: b(c)=b} g_c (L_c(1-beta_b) - L_c(beta_b)),  W = sum_c |g_c| max width L_c,
   s_j - s_{j*} <= W + sum_{b: j,j* differ} U_b, hence
     sum_{j != j*} a_j <= sum_{j != j*} e^{s_j - s_{j*}} <= e^W ( prod_{b < bitlen(n-1)} (1 + e^{U_b}) - 1 ) =: eps  (sum over a superset of 0..n-1).
   Then sum_j a_j x_j in x_{j*} + [0,min(1,eps)] (Hull - x_{j*}), Hull = coordinate-wise hull over all j, also from a full pass. */
struct Big {
  const Net& N; const Structure& S; int th; Kernel kn, kr; vector<Kernel> kt; vector<vector<int>> kc; vector<int> vc, vpos; vector<char> isR;
  vector<B8> X; vector<B8> xr; size_t n = 0, nn = 0; bool bad = false; double worst = 0; long ge_n = 0;
  Big(const Net& N, const Structure& S, int th) : N(N), S(S), th(th) { kn.build(N, S.Nl); kr.build(N, S.Rl); kt.assign(th, kn); nn = S.Nl.size(); vpos.assign(N.D, -1);
    for (int h = 0; h < N.H; h++) { kc.push_back({}); for (int c = 0; c < N.D; c++) if (!N.G[h][c].empty() && !S.R[c]) kc[h].push_back(c); }
    for (int h = 0; h < N.H; h++) for (int c = 0; c < N.D; c++) for (auto& t : N.OV[h][c]) if (!S.R[t.first] && vpos[t.first] < 0) { vpos[t.first] = vc.size(); vc.push_back(t.first); } }
  template <class F> void par(size_t cnt, F f) { std::atomic<size_t> nx{0}; const size_t ch = 1024; vector<std::thread> w; std::mutex mu;
    for (int a = 0; a < th; a++) w.emplace_back([&, a] { require_upward(); poison = m8{}; for (;;) { size_t s = nx.fetch_add(ch); if (s >= cnt) break; f(a, s, std::min(cnt, s + ch)); } if (any(poison)) { std::lock_guard<std::mutex> g(mu); bad = true; } });
    for (auto& t : w) t.join(); }
  void run(const vector<u32>& s, u64 k, int T) { n = s.size(); size_t nb = (n + 7) / 8; X.assign(nb * nn, B8{}); xr.assign(N.D, pt(0.0)); bad = false; worst = 0; ge_n = 0;
    vector<int> loc(N.D, -1); for (size_t a = 0; a < nn; a++) loc[S.Nl[a]] = a;
    for (int c : S.Rl) xr[c] = pt(init_coord(N, c, 0, 0, k));
    par(nb, [&](int, size_t a, size_t e) { for (; a < e; a++) for (size_t q = 0; q < nn; q++) { v8 v; for (int l = 0; l < 8; l++) { size_t i = std::min(a * 8 + l, n - 1); v[l] = init_coord(N, S.Nl[q], i, s[i], k); } X[a * nn + q] = pt(v); } });
    // padding lanes of the last batch replicate item n-1
    int bits = n > 1 ? bitlen(n - 1) : 0; size_t nv = vc.size(); vector<Iv> V(n * std::max<size_t>(nv, 1)); vector<int> allk; for (auto& q : kc) for (int c : q) allk.push_back(c); std::sort(allk.begin(), allk.end()); allk.erase(std::unique(allk.begin(), allk.end()), allk.end());
    const double INF = HUGE_VAL; struct Hl { double n[2], h[2]; };
    for (int t = 0; t < T; t++) {
      // guess bit of each key coordinate from a sample
      vector<int> bitof(N.D, 0); { u64 sd = 12345 + t; vector<size_t> sm; if (n <= 512) for (size_t i = 0; i < n; i++) sm.push_back(i); else { for (int b = 0; b < bits; b++) { sm.push_back(1ULL << b); sm.push_back((n - 1) & ~(1ULL << b)); } sm.push_back(0); sm.push_back(n - 1); for (int a = 0; a < 448; a++) sm.push_back(smix(sd) % n); }
        for (int c : allk) { double bw = INF; for (int b = 0; b < std::max(bits, 1); b++) { Hl g{{-INF, -INF}, {-INF, -INF}}; for (size_t i : sm) { const B8& v = X[i / 8 * nn + loc[c]]; int z = (i >> b) & 1; g.n[z] = std::max(g.n[z], v.n[i % 8]); g.h[z] = std::max(g.h[z], v.h[i % 8]); }
            double w = std::max(g.n[0] + g.h[0], g.n[1] + g.h[1]); if (w < bw) { bw = w; bitof[c] = b; } } } }
      // full pass: hulls and a compact copy of the value coordinates
      vector<vector<Hl>> Lt(th, vector<Hl>(N.D, Hl{{-INF, -INF}, {-INF, -INF}})); vector<vector<Iv>> Ht(th, vector<Iv>(nv, Iv{-INF, -INF}));
      par(nb, [&](int w, size_t a, size_t e) { for (; a < e; a++) { int m = std::min<size_t>(8, n - a * 8);
          for (int c : allk) { const B8& v = X[a * nn + loc[c]]; Hl& g = Lt[w][c]; for (int l = 0; l < m; l++) { int z = ((a * 8 + l) >> bitof[c]) & 1; if (v.n[l] > g.n[z]) g.n[z] = v.n[l]; if (v.h[l] > g.h[z]) g.h[z] = v.h[l]; } }
          for (size_t q = 0; q < nv; q++) { const B8& v = X[a * nn + loc[vc[q]]]; Iv& g = Ht[w][q]; for (int l = 0; l < m; l++) { V[(a * 8 + l) * nv + q] = {v.n[l], v.h[l]}; if (v.n[l] > g.n) g.n = v.n[l]; if (v.h[l] > g.h) g.h = v.h[l]; } } } });
      vector<Iv> Hu(nv, Iv{-INF, -INF}); for (auto& w : Ht) for (size_t q = 0; q < nv; q++) { Hu[q].n = std::max(Hu[q].n, w[q].n); Hu[q].h = std::max(Hu[q].h, w[q].h); }
      vector<B8> dL(N.D); vector<double> wid(N.D, 0);
      for (int c : allk) { Hl g{{-INF, -INF}, {-INF, -INF}}; for (auto& w : Lt) for (int z = 0; z < 2; z++) { g.n[z] = std::max(g.n[z], w[c].n[z]); g.h[z] = std::max(g.h[z], w[c].h[z]); }
        for (int z = 0; z < 2; z++) if (g.h[z] == -INF) g.n[z] = g.n[1 - z], g.h[z] = g.h[1 - z];      // no j has this bit value: hull irrelevant
        dL[c] = sub(bx(g.n[1], g.h[1]), bx(g.n[0], g.h[0])); wid[c] = std::max(g.n[0] + g.h[0], g.n[1] + g.h[1]); }
      vector<double> wo(th, 0); vector<long> gn(th, 0);
      par(nb, [&](int w, size_t a, size_t e) { static thread_local vector<B8> x, y, xn; Kernel& kn = kt[w]; x = xr; y = xr; xn.resize(N.D); B8 U0[32];
        for (; a < e; a++) { B8* xb = &X[a * nn]; for (size_t q = 0; q < nn; q++) x[S.Nl[q]] = y[S.Nl[q]] = xb[q];
          for (int h = 0; h < N.H; h++) { v8 W = bc(0.0); for (int b = 0; b < bits; b++) U0[b] = pt(0.0);
            v8 zero = bc(0.0), one = bc(1.0);
            for (int c : kc[h]) { B8 gc = dotB(N.G[h][c], x.data()); if (wid[c] > 0) W = W + vmax(vmax(gc.h, gc.n), zero) * bc(wid[c]); if (bits) { B8 p = mul(gc, dL[c]); int b = bitof[c]; U0[b] = add(U0[b], p); } }
            // U0[b] encloses the score change when bit b goes 0 -> 1 (hull form); choose beta by its midpoint
            m8 js{}; v8 Uf[32]; for (int b = 0; b < bits; b++) { m8 up = U0[b].h > U0[b].n; js |= up & (m8{} + (1LL << b)); Uf[b] = up ? U0[b].n : U0[b].h; }
            m8 big = js >= (m8{} + (int64_t)n);
            if (any(big)) for (int l = 0; l < 8; l++) if (big[l]) { gn[w]++; u64 bst = n - 1; double bs = -INF; u64 want = js[l];          // best index < n for these bit preferences
                auto cost = [&](u64 j) { double r = 0; for (int b = 0; b < bits; b++) if (((j ^ want) >> b) & 1) r -= std::fabs(U0[b].h[l] - U0[b].n[l]); return r; };
                bs = cost(n - 1); for (int d = 0; d < bits; d++) if (((n - 1) >> d) & 1) { u64 j = ((((n - 1) >> (d + 1)) << 1) << d) | (want & ((1ULL << d) - 1)); double q = cost(j); if (q > bs) { bs = q; bst = j; } }
                js[l] = bst; for (int b = 0; b < bits; b++) Uf[b][l] = (bst >> b) & 1 ? U0[b].n[l] : U0[b].h[l]; }
            v8 E = zero; for (int b = 0; b < bits; b++) { v8 r = exp_up(Uf[b]); E = E + r + E * r; }
            m8 anyW = W > zero; if (any(anyW)) E = E * exp_up(W);
            E = (E < one) ? E : one;                          // NaN or >= 1 -> 1
            for (int l = 0; l < 8; l++) if (E[l] > wo[w]) wo[w] = E[l];
            for (int c : kn.reads) for (auto& tm : N.OV[h][c]) { int vp = vpos[tm.first]; if (vp < 0) { axpy(y[c], tm.second, xr[tm.first]); continue; }   // sum_j a_j = 1
              B8 z; for (int l = 0; l < 8; l++) { const Iv& q = V[(size_t)js[l] * nv + vp]; z.n[l] = q.n; z.h[l] = q.h; }
              B8 o; o.h = z.h + E * (bc(Hu[vp].h) + z.n); o.n = z.n + E * (bc(Hu[vp].n) + z.h); axpy(y[c], tm.second, o); } }
          kn.run(y.data(), xn.data()); for (size_t q = 0; q < nn; q++) xb[q] = xn[q]; } });
      for (double q : wo) worst = std::max(worst, q); for (long q : gn) ge_n += q;
      poison = m8{}; vector<B8> rn(N.D); kr.run(xr.data(), rn.data()); for (size_t q = 0; q < S.Rl.size(); q++) xr[S.Rl[q]] = rn[q]; if (any(poison)) bad = true;
      if (bad) return; } }
  void judge(const vector<u32>& tgt, long* cnt, vector<pair<size_t, int>>& ex) { std::mutex mu; cnt[0] = cnt[1] = cnt[2] = 0; if (bad) { cnt[2] = n; return; }
    vector<int> loc(N.D, -1); for (size_t a = 0; a < nn; a++) loc[S.Nl[a]] = a; auto Xc = xr;
    par((n + 7) / 8, [&](int, size_t a, size_t e) { long c3[3] = {0}; vector<B8> x = xr; vector<Iv> o(N.B); vector<pair<size_t, int>> el;
      for (; a < e; a++) { for (size_t q = 0; q < nn; q++) x[S.Nl[q]] = X[a * nn + q]; vector<B8> r(N.B); for (int b = 0; b < N.B; b++) r[b] = dotB(N.WU[b], x.data());
        for (int l = 0; l < 8 && a * 8 + l < n; l++) { for (int b = 0; b < N.B; b++) o[b] = {r[b].n[l], r[b].h[l]}; int v = verdict(o, n, tgt[a * 8 + l]); c3[v]++; if (v && el.size() < 4) el.push_back({a * 8 + l, v}); } }
      std::lock_guard<std::mutex> g(mu); for (int q = 0; q < 3; q++) cnt[q] += c3[q]; for (auto& q : el) if (ex.size() < 8) ex.push_back(q); }); }
  Iv state(size_t i, int c) const { for (size_t a = 0; a < nn; a++) if (S.Nl[a] == c) { const B8& v = X[i / 8 * nn + a]; return {v.n[i % 8], v.h[i % 8]}; } return {xr[c].n[0], xr[c].h[0]}; }
};

// ------------------------------------------------------------------ modes
struct Args { std::map<string, string> a; string get(const string& k, const string& d) { auto it = a.find(k); return it == a.end() ? d : it->second; } u64 num(const string& k, u64 d) { auto it = a.find(k); return it == a.end() ? d : strtoull(it->second.c_str(), 0, 10); } };
static vector<u32> unrank(int n, u64 r) { vector<u64> f(n + 1, 1); for (int i = 1; i <= n; i++) f[i] = f[i - 1] * i; vector<u32> p, l; for (int i = 0; i < n; i++) l.push_back(i); for (int i = n; i > 0; i--) { u64 q = r / f[i - 1]; r %= f[i - 1]; p.push_back(l[q]); l.erase(l.begin() + q); } return p; }
static u64 order_of(const vector<u32>& s) { u64 L = 1; vector<char> z(s.size(), 0); for (size_t a = 0; a < s.size(); a++) if (!z[a]) { u64 c = 0; u32 x = a; while (!z[x]) { z[x] = 1; x = s[x]; c++; } u64 g = std::__gcd(L, c); L = L / g * c; } return L; }

static int mode_check10(const Net& N, const Structure& S, Args& A) {
  int n = A.num("--n", 10), th = A.num("--threads", 2), T = N.T, large = A.num("--large", 1); string eng = A.get("--engine", "absorb"); bool plain = eng == "plain"; if (!plain && eng != "memo" && eng != "absorb") die("engine"); u64 seed = A.num("--seed", 1);
  u64 sh = A.num("--shard", 0), shs = A.num("--shards", 1), nf = 1; long maxesc = A.num("--max-escalate", 20000);
  if (n < 1 || n > 12 || n > (1L << std::min(N.B, 30)) || sh >= shs) die("check10 arguments"); for (int i = 2; i <= n; i++) nf *= i;
  u64 lo = (u64)((u128)nf * sh / shs), hi = (u64)((u128)nf * (sh + 1) / shs); if (A.a.count("--limit")) hi = std::min(hi, lo + A.num("--limit", 0));
  std::atomic<u64> nx{lo}; std::mutex mu; u64 tot[10] = {0}; u64 oh = 0; std::atomic<long> esc{0}; const int KS = 64; if (N.K < 6) die("check10 needs K >= 6"); const u64 top = 1ULL << (N.K - 1), kmask = top | (top - 1);
  Absorb* AB = eng == "absorb" ? Absorb::make(N, S, n, T, true, A.num("--absorb-modes", 4)) : nullptr; if (AB) { u64 sd = 4242; int cov = 0; const int Q = 400; vector<uint8_t> pt(T + 1); for (int a = 0; a < Q; a++) { vector<u32> p = unrank(n, smix(sd) % nf); u64 k = smix(sd) & kmask; if (a & 1) k %= order_of(p); auto tg = power(p, k); cov += AB->kpath(k, pt.data()) && AB->run(p.data(), pt.data(), tg.data()) < 2; }
    printf("absorb covers %d of %d random runs\n", cov, Q); if (cov < Q * 95 / 100 && !A.a.count("--force-absorb")) { delete AB; AB = nullptr; } }                // only a choice of speed: uncovered runs go to Plain anyway
  if (eng == "absorb" && !AB) { printf("absorb not applicable, using memo\n"); eng = "memo"; }
  vector<vector<uint8_t>> spat(KS, vector<uint8_t>(T + 1)); vector<char> sok(KS, 0); if (AB) for (int k = 0; k < KS; k++) sok[k] = AB->kpath(k, spat[k].data()); size_t cap = A.num("--memo-cap", 300000);
  double grid = std::ldexp(1.0, A.num("--grid", 40)); vector<double> hull = plain || AB ? vector<double>() : Memo::pilot(N, S, n, T, grid); double t0 = now(); std::atomic<int> shown{0}; double lastp = t0;
  auto work = [&] { require_upward(); Memo* M = nullptr; Plain P(N); u64 c[10] = {0}, h = 0; const u64 CH = 256;
    vector<vector<u32>> small(KS); vector<u32> vw0; vector<uint8_t> lpat(T + 1);
    auto fresh = [&] { delete M; M = new Memo(N, S, n, T, hull, grid); for (int a = 0; a < KS; a += 8) { u64 ks[8]; for (int l = 0; l < 8; l++) ks[l] = a + l; vector<u32> o[8][2]; M->registers(ks, o); for (int l = 0; l < 8; l++) small[a + l] = o[l][1]; if (!a) vw0 = o[0][0]; } }; if (!plain && !AB) fresh();
    for (;;) { u64 a = nx.fetch_add(CH); if (a >= hi) break; u64 e = std::min(hi, a + CH); if (M && M->st[0].ix.size() + M->st[1].ix.size() + M->Tr.cnt / 4 > cap) fresh();   // bounded memory: start again with empty tables
      vector<u32> s0 = unrank(n, a);
      for (; a < e; a += 8) { int g = std::min<u64>(8, e - a); vector<u32> ps[8]; u64 L[8]; for (int q = 0; q < g; q++) { ps[q] = s0; L[q] = order_of(s0); std::next_permutation(s0.begin(), s0.end()); }
        vector<vector<u32>> lv(8 * large); vector<u64> lk(8 * large, top);
        for (int m = 0; m < large; m++) { u64* ks = &lk[8 * m]; for (int q = 0; q < g; q++) { u64 sd = seed * 0x100000001b3ULL ^ (a + q) * 0x9e3779b97f4a7c15ULL ^ (u64)m << 56; u64 r = smix(sd) % L[q], b;
              do { b = (smix(sd) & kmask) | top; b = b - b % L[q] + r; } while (b < top || b > kmask); ks[q] = b; }                 // uniform residue, k in [2^(K-1),2^K)
          if (M) { vector<u32> o[8][2]; M->registers(ks, o); for (int l = 0; l < 8; l++) lv[8 * m + l].swap(o[l][1]); } }
        for (int q = 0; q < g; q++) { auto& s = ps[q]; c[0]++; { u64 z = a + q + 1; h += smix(z); }
          if (M) M->perm(s.data(), vw0);
          vector<vector<u32>> pw(L[q], vector<u32>(n)); for (int i = 0; i < n; i++) { u32 x = i; for (u64 r = 0; r < L[q]; r++) { pw[r][i] = x; x = s[x]; } if (x != (u32)i) die("order"); }
          for (u64 r = 0; r < L[q] + large; r++) { bool big = r >= L[q]; u64 k = big ? lk[8 * (r - L[q]) + q] : r; const u32* tg = pw[k % L[q]].data(); int v = 0;
            if (!plain && L[q] > KS) die("order too large for the small-k table");
            if (AB) { bool g; const uint8_t* pt; if (big) { g = AB->kpath(k, lpat.data()); pt = lpat.data(); } else { g = sok[k]; pt = spat[k].data(); } v = g ? AB->run(s.data(), pt, tg) : 2; }
            if (M) { u32 fin[16]; const auto& vw = big ? lv[8 * (r - L[q]) + q] : small[k]; if (!M->run(s.data(), k, vw, fin)) v = 2; else for (int i = 0; i < n; i++) { int w = M->verdicts(M->A[T * 16 + i], fin[i], vw[T])[tg[i]]; v = v == 1 || w == 1 ? 1 : std::max(v, w); } }
            if (plain || v == 2) { if (plain || esc.fetch_add(1) < maxesc) { if (!plain) c[5]++; P.run(s, k, T); v = 0; for (int i = 0; i < n; i++) { int w = P.judge(i, tg[i]); v = v == 1 || w == 1 ? 1 : std::max(v, w); } } }
            c[big ? 2 : 1]++; if (v == 1) c[3]++; if (v == 2) c[4]++;
            if (v && shown.fetch_add(1) < 5) { std::lock_guard<std::mutex> gg(mu); printf("%s: rank %llu k %llu sigma", v == 1 ? "WRONG" : "UNDECIDED", (unsigned long long)(a + q), (unsigned long long)k); for (u32 x : s) printf(" %u", x); printf("\n"); } } } }
      { std::lock_guard<std::mutex> gg(mu); if (now() - lastp > 60) { lastp = now(); fprintf(stderr, "progress %.2f%% %.0fs\n", 100.0 * (std::min(a, hi) - lo) / (hi - lo), now() - t0); } } }
    std::lock_guard<std::mutex> gg(mu); for (int q = 0; q < 6; q++) tot[q] += c[q]; oh += h; if (M) { tot[6] = std::max<u64>(tot[6], M->st[0].ix.size()); tot[7] = std::max<u64>(tot[7], M->st[1].ix.size()); tot[8] = std::max<u64>(tot[8], M->Tr.cnt); } delete M; };
  vector<std::thread> w; for (int i = 0; i < th; i++) w.emplace_back(work); for (auto& t : w) t.join();
  if (tot[0] != hi - lo) die("coverage");
  printf("check10 engine=%s n=%d T=%d ranks=[%llu,%llu) permutations=%llu small_pairs=%llu large_k_pairs=%llu(k>=2^%d) wrong=%llu undecided=%llu escalated_to_plain=%llu escalation_cap=%ld\n", AB ? "absorb" : eng.c_str(), n, T, (unsigned long long)lo, (unsigned long long)hi, (unsigned long long)tot[0], (unsigned long long)tot[1], (unsigned long long)tot[2], N.K - 1, (unsigned long long)tot[3], (unsigned long long)tot[4], (unsigned long long)tot[5], maxesc);
  printf("rank_hash=%016llx boxes=%llu/%llu transitions=%llu seconds=%.1f threads=%d\n", (unsigned long long)oh, (unsigned long long)tot[6], (unsigned long long)tot[7], (unsigned long long)tot[8], now() - t0, th);
  bool ok = !tot[3] && !tot[4] && tot[0]; printf("RESULT %s\n", ok ? "PASS" : tot[3] ? "FAIL" : "UNDECIDED"); return ok ? 0 : tot[3] ? 1 : 2; }

static int mode_file(const Net& N, const Structure& S, Args& A) {
  FILE* f = fopen(A.get("--file", "").c_str(), "rb"); if (!f) die("cannot open --file"); int th = A.num("--threads", 2); string eng = A.get("--engine", "auto"); bool quiet = A.a.count("--quiet"); u64 pl = A.num("--plain-max", 24), em = A.num("--escalate-max", 1000);
  Big G(N, S, th); Plain P(N); long rec = 0, items = 0, W = 0, U = 0, rw = 0, ru = 0; double t0 = now();
  FILE* dump = A.a.count("--dump") ? fopen(A.get("--dump", "").c_str(), "w") : nullptr;
  for (;;) { u32 n; u64 k; size_t r = fread(&n, 1, 4, f); if (r == 0 && feof(f)) break; if (r != 4 || fread(&k, 1, 8, f) != 8) die("truncated record"); if (n < 1 || (u64)n > (1ULL << N.B)) die("n out of range");
    if (N.K < 64 && (k >> N.K)) die("k out of range");
    vector<u32> s(n); if (fread(s.data(), 4, n, f) != n) die("truncated record"); if (!is_perm(s)) die("record is not a permutation");
    auto tg = power(s, k); long c[3] = {0}; vector<pair<size_t, int>> ex; double t1 = now(); string used; double worst = -1;
    auto doplain = [&] { P.run(s, k, N.T); c[0] = c[1] = c[2] = 0; ex.clear(); for (u32 i = 0; i < n; i++) { int v = P.judge(i, tg[i]); c[v]++; if (v && ex.size() < 8) ex.push_back({i, v}); } used += "plain"; };
    if (eng == "plain" || (eng == "auto" && n <= pl)) doplain();
    else { G.run(s, k, N.T); G.judge(tg, c, ex); used = "big"; worst = G.worst; if (c[2] && eng == "auto" && n <= em) { used += "->"; doplain(); } }
    if (dump) { fprintf(dump, "%u %llu\n", n, (unsigned long long)k); for (u32 i = 0; i < n; i++) { for (int b = 0; b < N.B; b++) { Iv o; if (used == "big" ? G.bad : P.bad) o = {HUGE_VAL, HUGE_VAL}; else if (used == "big") { double x = 0, y = 0; for (auto& tm : N.WU[b]) { Iv q = G.state(i, tm.first); double w = tm.second; if (w >= 0) { x += w * q.n; y += w * q.h; } else { x += -w * q.h; y += -w * q.n; } } o = {x, y}; } else o = P.out(i)[b]; fprintf(dump, "%a %a ", -o.n, o.h); } fprintf(dump, "\n"); } }
    rec++; items += n; W += c[1]; U += c[2]; rw += c[1] > 0; ru += c[1] == 0 && c[2] > 0;
    if (!quiet || c[1] || c[2]) { if (rec <= 2000) { printf("record %ld n=%u k=%llu engine=%s pass=%ld wrong=%ld undecided=%ld max_tail=%.3g sec=%.1f\n", rec - 1, n, (unsigned long long)k, used.c_str(), c[0], c[1], c[2], worst, now() - t1); for (auto& e : ex) printf("   item %zu %s\n", e.first, e.second == 1 ? "WRONG" : "UNDECIDED"); fflush(stdout); } } }
  if (dump) fclose(dump);
  printf("checkfile records=%ld items=%ld wrong_items=%ld undecided_items=%ld records_wrong=%ld records_undecided=%ld seconds=%.1f\n", rec, items, W, U, rw, ru, now() - t0);
  bool ok = rec && !W && !U; printf("RESULT %s\n", ok ? "PASS" : W ? "FAIL" : "UNDECIDED"); return ok ? 0 : W ? 1 : 2; }

// random small instances through all three evaluators; enclosures of the same real numbers must intersect at every tested depth
static bool M_reset(std::map<int, Memo*>& Ms) { size_t c = 0; for (auto& q : Ms) c += q.second->Tr.cnt; if (c < 2000000) return false; for (auto& q : Ms) delete q.second; Ms.clear(); return true; }
static int mode_cross(const Net& N, const Structure& S, Args& A) {
  int n = A.num("--n", 10), cnt = A.num("--samples", 200); u64 sd = A.num("--seed", 7); long dis = 0, cmp = 0, vd = 0; double maxw[3] = {0}; Plain P(N); Big G(N, S, 1); long v3[4][3] = {{0}}; long cov = 0; double wa = 0;
  double grid = std::ldexp(1.0, A.num("--grid", 40)); vector<double> hull = Memo::pilot(N, S, n, N.T, grid);
  for (int a = 0; a < cnt; a++) { int T = (a % 2) ? N.T : 1 + smix(sd) % std::max(1, N.T); vector<u32> s(n); for (int i = 0; i < n; i++) s[i] = i; for (int i = n - 1; i > 0; i--) std::swap(s[i], s[smix(sd) % (i + 1)]);
    static std::map<int, Absorb*> As; if (!As.count(T)) { Absorb* z = As.empty() ? Absorb::make(N, S, n, T, true) : As.begin()->second ? new Absorb(*As.begin()->second) : nullptr; if (z) z->T = T; As[T] = z; }
    static std::map<int, Memo*> Ms; if (M_reset(Ms)) {} if (!Ms[T]) Ms[T] = new Memo(N, S, n, T, hull, grid); Memo& M = *Ms[T]; u64 k = smix(sd); if (a % 3) k %= 40; if (N.K < 64) k &= (1ULL << N.K) - 1;
    u64 ks[8]; for (auto& q : ks) q = k; vector<u32> o[8][2]; M.registers(ks, o); M.perm(s.data(), o[0][0]); u32 fin[16]; bool ok = M.run(s.data(), k, o[0][1], fin); P.run(s, k, T); G.run(s, k, T); auto tg = power(s, k);
    // absorb: the label boxes must meet the plain enclosures (both contain the real state)
    if (Absorb* z = As[T]) { vector<uint8_t> pat(T + 1); u64 fk = 0; int lb[16]; int v = z->kpath(k, pat.data(), &fk) ? z->run(s.data(), pat.data(), tg.data(), lb) : 2; int vp = 0; for (int i = 0; i < n; i++) { int w = P.judge(i, tg[i]); vp = vp == 1 || w == 1 ? 1 : std::max(vp, w); } v3[3][v]++; if (v < 2 && vp < 2 && v != vp) vd++;
      bool full = z->kpath(k, pat.data(), &fk) && (v < 2 || z->run(s.data(), pat.data(), tg.data(), nullptr) < 2); if (full && !P.bad) { cov++; for (int i = 0; i < n; i++) for (int c = 0; c < N.D; c++) { Iv b = z->cls[c] == 2 ? z->B[lb[i] * z->ns + z->xpos[c]] : z->cls[c] == 1 ? z->ckbox(c, (fk >> (c - 3 * N.B)) & 1) : z->cst(c, i), p = P.X[i * N.D + c]; cmp++; wa = std::max(wa, b.n + b.h); if (b.h < -p.n || p.h < -b.n) dis++; } } }
    for (int i = 0; i < n; i++) { if (ok) { M.load(M.A[T * 16 + i], fin[i]); } int vp = P.judge(i, tg[i]), vm = ok ? M.verdicts(M.A[T * 16 + i], fin[i], o[0][1][T])[tg[i]] : 2; if ((vp ^ vm) == 1 && vp < 2 && vm < 2) vd++;
      if (ok) M.load(M.A[T * 16 + i], fin[i]);
      vector<Iv> ob(N.B); for (int b = 0; b < N.B; b++) { double x = 0, y = 0; for (auto& tm : N.WU[b]) { Iv q = G.state(i, tm.first); double w = tm.second; if (w >= 0) { x += w * q.n; y += w * q.h; } else { x += -w * q.h; y += -w * q.n; } } ob[b] = {x, y}; } int vb = G.bad ? 2 : verdict(ob, n, tg[i]); if (vb < 2 && vp < 2 && vb != vp) vd++;
      v3[0][vp]++; v3[1][vm]++; v3[2][vb]++;
      if (!P.bad) for (int c = 0; c < N.D; c++) { Iv p = P.X[i * N.D + c]; maxw[0] = std::max(maxw[0], p.n + p.h); if (!G.bad) { Iv g = G.state(i, c); cmp++; if (g.h < -p.n || p.h < -g.n) dis++; maxw[2] = std::max(maxw[2], g.n + g.h); }
        if (ok && !S.R[c]) { cmp++; double mn = M.x[c].n[0], mh = M.x[c].h[0]; maxw[1] = std::max(maxw[1], mn + mh); if (mh < -p.n || p.h < -mn) dis++; } } } }
  printf("crosscheck n=%d samples=%d interval_pairs=%ld disjoint=%ld contradictory_verdicts=%ld\n", n, cnt, cmp, dis, vd); const char* nm[] = {"plain", "memo", "big"};
  for (int q = 0; q < 3; q++) printf("  %-5s pass=%ld wrong=%ld undecided=%ld max_width=%.3g\n", nm[q], v3[q][0], v3[q][1], v3[q][2], maxw[q]);
  printf("  absorb (whole instances) pass=%ld wrong=%ld undecided=%ld boxes_compared_on=%ld max_width=%.3g\n", v3[3][0], v3[3][1], v3[3][2], cov, wa);
  bool ok = !dis && !vd; printf("RESULT %s\n", ok ? "CONSISTENT" : "INCONSISTENT"); return ok ? 0 : 1; }

int main(int c, char** v) {
  if (c < 3) { fprintf(stderr, "usage: checker check10|checkfile|crosscheck|info NET [--n N --threads P --shard s --shards S --large m --limit L --engine memo|plain|big|auto --file F --dump F --quiet --seed X]\n"); return 64; }
  require_upward(); string m = v[1]; Args A; for (int i = 3; i < c; i++) { string s = v[i]; if (s.substr(0, 2) != "--") die("bad argument " + s); string val = "1"; size_t e = s.find('='); if (e != string::npos) { val = s.substr(e + 1); s = s.substr(0, e); } else if (i + 1 < c && strncmp(v[i + 1], "--", 2)) val = v[++i]; A.a[s] = val; }
  { const char* known[] = {"--n", "--threads", "--shard", "--shards", "--large", "--limit", "--engine", "--file", "--dump", "--quiet", "--seed", "--samples", "--grid", "--max-escalate", "--memo-cap", "--absorb-modes", "--force-absorb", "--plain-max", "--escalate-max"}; for (auto& q : A.a) { bool k = false; for (auto w : known) k |= q.first == w; if (!k) die("unknown option " + q.first); } }
  if (m == "exptest") { u64 s = 5; for (int i = 0; i < 20000; i++) { double r = (double)(smix(s) >> 11) * 0x1p-53; double x = i % 4 == 0 ? r * 1400 - 700 : i % 4 == 1 ? -r * 40 : i % 4 == 2 ? (r - .5) * 1e-6 : std::floor(r * 200 - 100) * 0.6931471805599453; printf("%a %a %a\n", x, -exp_nlo(bc(-x))[3], exp_up(bc(x))[3]); } return 0; }
  Net N; N.load(v[2]); Structure S(N); int nk = 0; for (int q : S.Nl) nk += !S.kdep[q];
  printf("net %s: B=%d K=%d D=%d H=%d E=%d M=%d T=%d den=%ld nonzeros=%ld | register coords %zu, item coords %zu (%d independent of k)\n", v[2], N.B, N.K, N.D, N.H, N.E, N.M, N.T, N.den, N.entries, S.Rl.size(), S.Nl.size(), nk); fflush(stdout);
  if (m == "info") return 0; if (m == "check10") return mode_check10(N, S, A); if (m == "checkfile") return mode_file(N, S, A); if (m == "crosscheck") return mode_cross(N, S, A); die("unknown mode"); }
