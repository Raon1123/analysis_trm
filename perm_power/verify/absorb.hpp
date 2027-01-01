// Absorbing enclosures for small n: one box per discrete label, proved to be mapped into each other by every loop.
#pragma once
/* Coordinates are split into
     const : never written (no Wout row, bout 0, no head writes them): exactly their initial value for ever;
     K part: the coordinates 3B..3B+K-1.  Coordinate c has two boxes CK[c][s], s = 0/1 (the label is a sign);
     X part: all others.  Box B[L] (intervals for the coordinates and for the linear forms tau, see Comp) for a label L = (i?, p, a, e): p, a < n are *names* read off the signs of the P and S
             coordinates, e is an optional piece of history (see mode), i is used only if some const item code is read by the item itself.
   How the boxes are found (grow) is irrelevant for soundness: it is a guess.  verify() is the proof.  It recomputes every table entry with
   the frozen boxes and stores a new label only if the interval image is contained in the box of that label:
     (0) the exact initial state of (i, sigma(i)=p, a=i) lies in B[start label]; +-1 lies in CK[c][sign].
     (1) K part: for all signs of the K coordinates read (or their union box if there are too many), with X inputs anywhere in GX (the hull of all
         B), item codes anywhere in [-1,1] and head outputs anywhere in the hull of all values, the image of coordinate c is in CK[c][s'].
     (2) X part: for each own label L, each sign pattern w of the K coordinates read, the reference items j*_h and tails eps_h are
         computed from B[L] for all j<n (key coordinates of item j in KB[j]); then for every pair (p_{j*_0}, p_{j*_1}) of pointer names of the reference
         items, whose values lie in VB[j][p] = hull of the B[L'] with name p, the image is in B[L'].
     (3) verdict tables from B[L] and the signs of the K coordinates read by WU.
   Entries that fail are marked and never used: a run that meets one is redone by Plain.  Hence, by induction on the loops, in a run without
   marked entries item i's real state after t loops is in B[L_i(t)] x CK[signs(t)], for the label sequence obtained by table lookup. */

/* One loop as a composed map.  For linear functionals F_o of the new state,
     out_o = sum_c F_o[c] x'[c],   x'[c] = y[c] + bout[c] + sum_m Wout[c,m] clamp(p_m),   p_m = bin[m] + sum_c Win[m,c] y[c],
     y[c] = x[c] + sum_h sum_r OV_h[c,r] v_h[r]          (v_h = sum_j a_hj x_j, restricted to the coordinates r read by the values).
   Everything is expressed in the inputs in = (x[c]; v_0[r]; v_1[r]) with composed coefficients, so that no box around the intermediate y is
   ever formed (scratch coordinates mix many bits; a box around them would lose that).  Also a state enclosure may carry, besides
   coordinate intervals, an interval tau_m for the X-part of unit m's input, sum_{c in X} Win[m,c] x[c]; p_m is enclosed both ways, intersected.
   Mean value form: with mid a point and d = in - mid, out(in) - out(mid) = sum_in (C[o,in] + sum_m Cu[o,m] s_m A[m,in]) d_in, s_m in [0,1];
   s_m = 1 if p_m in [-1,1] both at mid and at in, s_m = 0 if both are on the same saturated side.  Matrices of J for a pattern of s are cached. */
struct Comp {
  int no = 0, nb = 0, ni = 0, D = 0; vector<int> units, inK, inC, inOf; vector<double> cst, bin; Sparse A, Ax;   // A[u] = (input, w); Ax[u]: inputs that are X coordinates of the own state
  vector<vector<v8>> C, Cp, Cn; vector<vector<pair<int, double>>> Ain; 
  struct JM { vector<v8> P, Q; }; std::unordered_map<string, JM> cache; vector<char> isX;
  static double chk(double v) { if (!(std::fabs(v) < 0x1p20)) die("composed coefficient too large"); return v; }
  void build(const Net& N, const vector<vector<Term>>& F, const vector<char>& cls) { D = N.D; isX.assign(D, 0); for (int c = 0; c < D; c++) isX[c] = cls[c] == 2; no = F.size(); nb = (no + 7) / 8; vector<int> um(N.M, -1); cst.assign(8 * nb, 0.0);
    for (auto& f : F) for (auto& t : f) for (auto& w : N.Wout[t.first]) if (um[w.first] < 0) { um[w.first] = units.size(); units.push_back(w.first); }
    std::map<pair<int, int>, int> id; auto in = [&](int k, int c) { auto it = id.find({k, c}); if (it != id.end()) return it->second; int q = ni++; id[{k, c}] = q; inK.push_back(k); inC.push_back(c); return q; };
    // exact: every coefficient is an integer multiple of den^-3 >= 2^-30 and every partial sum is checked to be below 2^20 (50 bits), so doubles hold them exactly
    if (N.den > 1024) die("absorb: den <= 1024 needed"); 
    auto yrow = [&](const vector<Term>& f, std::map<int, double>& out) { for (auto& t : f) { { double& e = out[in(0, t.first)]; e = chk(e + t.second); } for (int h = 0; h < N.H; h++) for (auto& o : N.OV[h][t.first]) { double& e = out[in(1 + h, o.first)]; e = chk(e + chk(t.second * o.second)); } } };
    vector<std::map<int, double>> rowsA, rowsC; for (int m : units) { rowsA.emplace_back(); yrow(N.Win[m], rowsA.back()); bin.push_back(N.bin[m]); } for (auto& f : F) { rowsC.emplace_back(); yrow(f, rowsC.back()); }
    C.assign(ni, vector<v8>(nb, bc(0.0))); Cp.assign(units.size(), vector<v8>(nb, bc(0.0))); Cn = Cp; Ain.resize(ni);
    for (int o = 0; o < no; o++) { for (auto& t : rowsC[o]) C[t.first][o / 8][o % 8] = t.second; double c0 = 0; for (auto& t : F[o]) { c0 = chk(c0 + chk(t.second * N.bout[t.first])); for (auto& w : N.Wout[t.first]) { int u = um[w.first]; double z = Cp[u][o / 8][o % 8] - Cn[u][o / 8][o % 8] + chk(t.second * w.second); chk(z); Cp[u][o / 8][o % 8] = z > 0 ? z : 0; Cn[u][o / 8][o % 8] = z < 0 ? -z : 0; } } cst[o] = c0; }
    for (size_t u = 0; u < units.size(); u++) { A.push_back({}); Ax.push_back({}); for (auto& t : rowsA[u]) if (t.second != 0) { A[u].push_back(t); Ain[t.first].push_back({(int)u, t.second}); if (inK[t.first] == 0 && cls[inC[t.first]] == 2) Ax[u].push_back(t); } } }
  static void ax(Iv& a, double w, Iv x) { if (w >= 0) { a.n += w * x.n; a.h += w * x.h; } else { a.n += -w * x.h; a.h += -w * x.n; } }
  // in[q]: input boxes; tau[u]: enclosure of sum over Ax[u] (or +inf bounds if unknown).  false = numbers out of range
  bool eval(const vector<Iv>& in, const vector<Iv>& tau, vector<v8>& rn, vector<v8>& rh) {
    size_t nu = units.size(); static thread_local vector<double> mid, a, b; mid.resize(ni); a.resize(ni); b.resize(ni); static thread_local vector<Iv> u; u.resize(nu); string pat(nu, 0);
    for (int q = 0; q < ni; q++) { double lo = -in[q].n, hi = in[q].h; if (!(in[q].n < 1e6 && hi < 1e6 && lo <= hi)) return false; double m = std::max(lo, std::min(hi, 0.5 * (lo + hi))); mid[q] = m; a[q] = m + in[q].n; b[q] = hi - m; }
    for (size_t m = 0; m < nu; m++) { Iv p{-bin[m], bin[m]}; for (auto& t : A[m]) ax(p, t.second, {-mid[t.first], mid[t.first]});
      Iv f = p; for (auto& t : A[m]) ax(f, t.second, {a[t.first], b[t.first]});                     // whole box
      Iv g{-bin[m], bin[m]}; if (tau[m].n < 1e6 && tau[m].h < 1e6) { g.n += tau[m].n; g.h += tau[m].h; for (auto& t : A[m]) if (!(inK[t.first] == 0 && isX[inC[t.first]])) ax(g, t.second, in[t.first]); f.n = std::min(f.n, g.n); f.h = std::min(f.h, g.h); }
      f.n = std::max(f.n, p.n); f.h = std::max(f.h, p.h);                                            // must also contain p(mid)
      u[m] = {std::min(std::max(p.n, -1.0), 1.0), std::min(std::max(p.h, -1.0), 1.0)}; pat[m] = (f.n <= -1 || f.h <= -1) ? 0 : (f.n <= 1 && f.h <= 1) ? 1 : 2; }
    auto it = cache.find(pat); if (it == cache.end()) { if (cache.size() * (size_t)ni * nb * 128 > 1000000000ULL) cache.clear();
      JM J; J.P.assign((size_t)ni * nb, bc(0.0)); J.Q = J.P; for (int q = 0; q < ni; q++) { v8 *P = &J.P[(size_t)q * nb], *Q = &J.Q[(size_t)q * nb]; for (int o = 0; o < nb; o++) { P[o] = C[q][o]; Q[o] = -C[q][o]; }
        for (auto& t : Ain[q]) { int s = pat[t.first]; if (!s) continue; v8 w = bc(std::fabs(t.second)); auto &cp = t.second >= 0 ? Cp[t.first] : Cn[t.first], &cn = t.second >= 0 ? Cn[t.first] : Cp[t.first];     // Cu*A = w*(cp-cn)
          if (s == 1) for (int o = 0; o < nb; o++) { P[o] = P[o] + (w * cp[o] + (-w) * cn[o]); Q[o] = Q[o] + (w * cn[o] + (-w) * cp[o]); } else for (int o = 0; o < nb; o++) { P[o] = P[o] + w * cp[o]; Q[o] = Q[o] + w * cn[o]; } }
        for (int o = 0; o < nb; o++) { P[o] = vmax(P[o], bc(0.0)); Q[o] = vmax(Q[o], bc(0.0)); } } it = cache.emplace(pat, std::move(J)).first; }
    const JM& J = it->second; rn.assign(nb, bc(0.0)); rh = rn; for (int o = 0; o < nb; o++) for (int l = 0; l < 8; l++) { rn[o][l] = -cst[8 * o + l]; rh[o][l] = cst[8 * o + l]; }
    for (int q = 0; q < ni; q++) { if (mid[q] != 0) { v8 m = bc(mid[q]), k = bc(-mid[q]); for (int o = 0; o < nb; o++) { rh[o] = rh[o] + C[q][o] * m; rn[o] = rn[o] + C[q][o] * k; } }
      if (a[q] != 0 || b[q] != 0) { v8 va = bc(a[q]), vb = bc(b[q]); const v8 *P = &J.P[(size_t)q * nb], *Q = &J.Q[(size_t)q * nb]; for (int o = 0; o < nb; o++) { rh[o] = rh[o] + vmax(P[o] * vb, Q[o] * va); rn[o] = rn[o] + vmax(P[o] * va, Q[o] * vb); } } }
    for (size_t m = 0; m < nu; m++) { v8 un = bc(u[m].n), uh = bc(u[m].h); for (int o = 0; o < nb; o++) { rh[o] = rh[o] + Cp[m][o] * uh + Cn[m][o] * un; rn[o] = rn[o] + Cp[m][o] * un + Cn[m][o] * uh; } }
    for (int o = 0; o < nb; o++) if (any(~((rn[o] < bc(1e6)) & (rh[o] < bc(1e6))))) return false; return true; }
};
struct Absorb {
  const Net& N; const Structure& S; int n, T, mode, ni, ne, nL; bool ok = false; string why;
  vector<char> cls;                         // 0 const, 1 K part, 2 X part
  vector<int> X, xpos, kreads, kx, kxrest, kw, kwrest; Comp cx; Sparse tmpl; vector<int> tu, tw; size_t ns = 0; vector<Iv> B, VB, KB; vector<Iv> GX; vector<Iv> CK; vector<int> heads, vX;
  struct KC { Comp k; int c; vector<int> kr, rest; vector<uint8_t> tab; }; vector<KC> kc;   // tab: 0/1 new sign, 2 fail
  vector<uint8_t> att, vtab; vector<double> eps; vector<int> tab; bool shift = false; long fails = 0, entries = 0, cfails = 0; int sweeps = 0; double width = 0;
  static Iv hull(Iv a, Iv b) { return {std::max(a.n, b.n), std::max(a.h, b.h)}; }
  static Iv none() { return {-HUGE_VAL, -HUGE_VAL}; }
  int lab(int i, int p, int a, int e) const { return ((e * n + a) * n + p) * ni + (ni > 1 ? i : 0); }
  int pn(int L) const { return L / ni % n; }
  int start(int i, int p) const { return lab(i, p, i, mode == 0 ? 0 : mode == 3 ? i * n + i : i); }
  Iv cst(int c, int i) const { if (c < N.B) { if (i < 0) return {1, 1}; double v = codev(i, c); return {-v, v}; } return {0, 0}; }

  // modes: e = nothing | name fetched by head 0 | by head 1 | by both
  Absorb(const Net& N, const Structure& S, int n, int T, int mode) : N(N), S(S), n(n), T(T), mode(mode) {
    int D = N.D, B0 = N.B; cls.assign(D, 2); xpos.assign(D, -1); if (n > (1 << std::min(B0, 8)) || n > 12) { why = "n"; return; }
    for (int c = 0; c < D; c++) { bool w = !N.Wout[c].empty() || N.bout[c] != 0; for (int h = 0; h < N.H; h++) w |= !N.OV[h][c].empty(); if (!w) cls[c] = 0; if (c >= 3 * B0 && c < 3 * B0 + N.K) cls[c] = 1; }
    for (int c = B0; c < 3 * B0; c++) if (cls[c] == 0) cls[c] = 2;                     // P and S always carry labels
    for (int c = 0; c < D; c++) if (cls[c] == 2) { xpos[c] = X.size(); X.push_back(c); }
    // linear forms carried with the state: X-parts of hidden-unit inputs and of WU rows with at least two terms
    tu.assign(N.M, -1); tw.assign(B0, -1); auto form = [&](const vector<Term>& row) { vector<Term> f; for (auto& t : row) if (cls[t.first] == 2) f.push_back(t); if (f.size() < 2) return -1; tmpl.push_back(f); return (int)(X.size() + tmpl.size() - 1); };
    { vector<char> un(N.M, 0); for (int c : X) for (auto& w : N.Wout[c]) un[w.first] = 1; for (int m = 0; m < N.M; m++) if (un[m]) tu[m] = form(N.Win[m]); for (int b = 0; b < B0; b++) tw[b] = form(N.WU[b]); }
    ns = X.size() + tmpl.size(); Sparse F; for (int c : X) F.push_back({{c, 1.0}}); for (auto& f : tmpl) F.push_back(f); cx.build(N, F, cls);
    vector<char> rd(D, 0), used(N.H, 0); vector<double> infl(D, 0), winf(D, 0); auto touch = [&](int c, double w) { rd[c] = 1; infl[c] += std::fabs(w); };
    for (int q = 0; q < cx.ni; q++) { double w = 0; for (auto& t : cx.Ain[q]) w += std::fabs(t.second); if (cx.inK[q]) { used[cx.inK[q] - 1] = 1; if (cls[cx.inC[q]] == 1) touch(cx.inC[q], w); } else touch(cx.inC[q], w); }
    for (int h = 0; h < N.H; h++) if (used[h]) { heads.push_back(h); for (int c = 0; c < D; c++) if (!S.R[c]) for (auto& t : N.G[h][c]) touch(t.first, t.second); }
    ni = 1; for (int c = 0; c < B0; c++) if (cls[c] == 2) ni = n; else if (rd[c]) ni = n;
    for (int b = 0; b < B0; b++) for (auto& t : N.WU[b]) { winf[t.first] += std::fabs(t.second); if (t.first < B0) ni = n; }
    if (heads.size() > 2 || N.H > 2) { why = "more than two heads"; return; }
    auto split = [&](const vector<double>& f, size_t cap, vector<int>& a, vector<int>& r) { vector<pair<double, int>> v; for (int c = 0; c < D; c++) if (cls[c] == 1 && f[c] > 0) v.push_back({-f[c], c}); std::sort(v.begin(), v.end()); for (auto& q : v) (a.size() < cap ? a : r).push_back(q.second); };
    split(infl, ni > 1 ? 2 : 3, kx, kxrest); split(winf, 5, kw, kwrest);
    for (int c = 3 * B0; c < 3 * B0 + N.K; c++) { kc.emplace_back(); KC& q = kc.back(); q.c = c; q.k.build(N, {{{c, 1.0}}}, cls); vector<double> f(D, 0); f[c] = 1e3; for (int a = 0; a < q.k.ni; a++) for (auto& t : q.k.Ain[a]) f[q.k.inC[a]] += std::fabs(t.second); split(f, 6, q.kr, q.rest); q.tab.assign(1u << q.kr.size(), 2); }
    ne = mode == 0 ? 1 : mode == 3 ? n * n : n; nL = ni * n * n * ne; if ((size_t)nL * (1u << kx.size()) * n * n > (mode ? 3000000 : 60000000)) { why = "too many labels"; return; }
    B.assign((size_t)nL * ns, none()); CK.assign(2 * N.K, none());
    for (int k = 0; k < N.K; k++) { CK[2 * k] = {1, -1}; CK[2 * k + 1] = {-1, 1}; }
    for (int i = 0; i < n; i++) for (int p = 0; p < n; p++) { int L = start(i, p); auto z = initial(i, p); for (size_t q = 0; q < ns; q++) B[L * ns + q] = hull(B[L * ns + q], z[q]); }
    double prev = HUGE_VAL; for (sweeps = 1; sweeps <= 60; sweeps++) { double g = sweep(true); if (g == 0) break; if (sweeps > 40 && g >= prev) break; prev = g; }
    fails = cfails = entries = 0; sweep(false); verdicts();
    // (0) initial containment
    ok = true; for (int i = 0; i < n; i++) for (int p = 0; p < n; p++) { int L = start(i, p); auto z = initial(i, p); for (size_t q = 0; q < ns; q++) if (!in(z[q], B[L * ns + q])) ok = false; }
    for (int k = 0; k < N.K; k++) if (!in({1, -1}, CK[2 * k]) || !in({-1, 1}, CK[2 * k + 1])) ok = false;
    if (!ok) why = "initial state not covered";
    shift = true; for (int k = 0; k < N.K; k++) { auto& q = kc[k]; int c = 3 * N.B + k; int at = -1; for (size_t b = 0; b < q.kr.size(); b++) if (q.kr[b] == c + 1) at = b; for (size_t w = 0; w < q.tab.size(); w++) shift &= q.tab[w] == (k + 1 < N.K ? (at < 0 ? 9 : (int)((w >> at) & 1)) : 0); }
    for (int L = 0; L < nL; L++) for (size_t q = 0; q < X.size(); q++) { Iv b = B[L * ns + q]; if (b.n > -HUGE_VAL) width = std::max(width, b.n + b.h); } }
  vector<Iv> initial(int i, int p) const { vector<Iv> r; for (int c : X) { double v = init_coord(N, c, i, p, 0); r.push_back({-v, v}); } for (auto& f : tmpl) { Iv a{0, 0}; for (auto& t : f) Comp::ax(a, t.second, r[xpos[t.first]]); r.push_back(a); } return r; }
  static bool in(Iv a, Iv b) { return a.n <= b.n && a.h <= b.h; }                 // false for NaN
  Iv ckbox(int c, int s) const { const Iv* q = &CK[2 * (c - 3 * N.B)]; return s < 0 ? hull(q[0], q[1]) : q[s]; }
  // enlarge a box to contain an image; returns the size of the violation
  static double grow(Iv& b, Iv im) { double v = 0; if (b.n == -HUGE_VAL) { b = im; return 1e-3; }
    if (im.n > b.n) { v = std::max(v, im.n - b.n); b.n = im.n + 0.25 * (im.n - b.n) + 0x1p-14; } if (im.h > b.h) { v = std::max(v, im.h - b.h); b.h = im.h + 0.25 * (im.h - b.h) + 0x1p-14; } return v; }

  // one pass over all table entries.  gr: enlarge the guess.  !gr: fill the tables with the boxes frozen (this is the proof).
  double sweep(bool gr) { size_t nx = X.size(); int D = N.D; double change = 0;
    // derived hulls: VB[j][p] over labels with name p (and i=j if tracked), KB[j], GX.  Labels never reached have empty boxes and stay out.
    VB.assign((size_t)n * n * nx, none()); KB.assign((size_t)n * nx, none()); GX.assign(ns, none());
    for (int L = 0; L < nL; L++) { for (int j = 0; j < n; j++) if (ni == 1 || L % ni == j) for (size_t q = 0; q < nx; q++) { Iv b = B[L * ns + q]; Iv& v = VB[((size_t)j * n + pn(L)) * nx + q]; v = hull(v, b); KB[j * nx + q] = hull(KB[j * nx + q], b); } for (size_t q = 0; q < ns; q++) GX[q] = hull(GX[q], B[L * ns + q]); }
    vector<Iv> CKn = CK, Bn = gr ? B : vector<Iv>(); auto B8of = [](Iv a) { return bx(a.n, a.h); }; const Iv inf{HUGE_VAL, HUGE_VAL}; vector<v8> rn, rh;
    auto taus = [&](const Comp& k, const Iv* st) { vector<Iv> t; for (int m : k.units) t.push_back(tu[m] < 0 ? inf : st[tu[m]]); return t; };
    // (1) K part
    for (auto& q : kc) { auto tau = taus(q.k, GX.data()); for (size_t w = 0; w < q.tab.size(); w++) { vector<Iv> v(D); for (int c = 0; c < D; c++) v[c] = cls[c] == 2 ? GX[xpos[c]] : cls[c] == 0 ? cst(c, -1) : ckbox(c, -1); for (size_t b = 0; b < q.kr.size(); b++) v[q.kr[b]] = ckbox(q.kr[b], (w >> b) & 1);
        vector<Iv> inp; for (int a = 0; a < q.k.ni; a++) inp.push_back(v[q.k.inC[a]]);                  // head outputs are convex combinations of item values, all inside v
        int k = q.c - 3 * N.B, s = 2; Iv r{0, 0}; if (q.k.eval(inp, tau, rn, rh)) { r = {rn[0][0], rh[0][0]}; s = r.n < 0 ? 1 : r.h < 0 ? 0 : 2; }
        if (gr) { if (s < 2) change = std::max(change, grow(CKn[2 * k + s], r)); } else { if (s < 2 && !in(r, CK[2 * k + s])) s = 2; q.tab[w] = s; if (s == 2) fails++; } } }
    // (2) X part
    int nw = 1 << kx.size(); if (!gr) { att.assign((size_t)nL * nw * 2, 0); tab.assign((size_t)nL * nw * n * n, -1); }
    vector<vector<int>> kcs(N.H); for (int h : heads) for (int c = 0; c < D; c++) if (!N.G[h][c].empty() && !S.R[c]) kcs[h].push_back(c);   // register coordinates are equal for all items and cancel
    vector<B8> x(D), g(D); vector<Iv> inp(cx.ni), im(ns); vector<vector<Iv>> con(2, vector<Iv>((size_t)n * cx.ni));
    for (int L = 0; L < nL; L++) { if (B[L * ns].n == -HUGE_VAL) continue;                 // empty label: entries stay marked
      int own_i = ni > 1 ? L % ni : -1; auto tau = taus(cx, &B[L * ns]); for (int w = 0; w < nw; w++) {
        for (int c = 0; c < D; c++) x[c] = B8of(cls[c] == 2 ? B[L * ns + xpos[c]] : cls[c] == 0 ? cst(c, own_i) : ckbox(c, -1)); for (size_t b = 0; b < kx.size(); b++) x[kx[b]] = B8of(ckbox(kx[b], (w >> b) & 1));
        for (int q = 0; q < cx.ni; q++) if (!cx.inK[q]) inp[q] = {x[cx.inC[q]].n[0], x[cx.inC[q]].h[0]};
        int js[2] = {0, 0}; for (size_t hi = 0; hi < heads.size(); hi++) { int h = heads[hi]; for (int c : kcs[h]) g[c] = dotB(N.G[h][c], x.data());
          auto kb = [&](int c, int j) { return cls[c] == 2 ? KB[j * nx + xpos[c]] : cls[c] == 0 ? cst(c, j) : Iv{x[c].n[0], x[c].h[0]}; };
          double bm = -HUGE_VAL; for (int j = 0; j < n; j++) { double m = 0; for (int c : kcs[h]) { Iv k = kb(c, j); m += (g[c].h[0] - g[c].n[0]) * (k.h - k.n); } if (m > bm) { bm = m; js[hi] = j; } }
          double e = 0; for (int j0 = 0; j0 < n; j0 += 8) { B8 d = pt(0.0); for (int c : kcs[h]) { B8 k; Iv r = kb(c, js[hi]); for (int l = 0; l < 8; l++) { Iv a = kb(c, std::min(j0 + l, n - 1)); k.n[l] = a.n; k.h[l] = a.h; } d = add(d, mul(g[c], sub(k, B8of(r)))); }
            v8 u = exp_up(d.h); for (int l = 0; l < 8 && j0 + l < n; l++) if (j0 + l != js[hi]) e += u[l]; }
          if (!(e < 1)) e = 1;                                                        // sum of the other attention weights
          // value vector fetched by head h when the reference item has pointer name p
          for (int p = 0; p < n; p++) for (int q = 0; q < cx.ni; q++) if (cx.inK[q] == h + 1) { int r = cx.inC[q]; Iv z; if (cls[r] == 1) z = {x[r].n[0], x[r].h[0]};    // all items: same sign box, convex
                else { Iv v = cls[r] == 2 ? VB[((size_t)js[hi] * n + p) * nx + xpos[r]] : cst(r, js[hi]), H = cls[r] == 2 ? GX[xpos[r]] : cst(r, -1); if (v.n == -HUGE_VAL) v = H; z.h = v.h + e * (H.h + v.n); z.n = v.n + e * (H.n + v.h); }
                con[hi][(size_t)p * cx.ni + q] = z; } }
        size_t row = (size_t)L * nw + w; if (!gr) { att[2 * row] = js[0]; att[2 * row + 1] = js[1]; }
        bool two = heads.size() == 2; for (int q = 0; q < n * n; q++) { int p0 = q / n, p1 = q % n; bool cons = !two || (js[0] == js[1]) == (p0 == p1);   // two items cannot share a pointer unless equal
            if (!cons && (gr || !A_all)) continue;                                    // such entries never occur for a permutation-valued pointer; they stay marked
            for (size_t hi = 0; hi < heads.size(); hi++) { const Iv* c = &con[hi][(size_t)(hi ? p1 : p0) * cx.ni]; for (int a = 0; a < cx.ni; a++) if (cx.inK[a] == heads[hi] + 1) inp[a] = c[a]; }
            entries++; int L2 = -1; bool good = cx.eval(inp, tau, rn, rh); if (good) { for (size_t c = 0; c < ns; c++) im[c] = {rn[c / 8][c % 8], rh[c / 8][c % 8]}; int p = 0, a = 0; for (int b = 0; b < N.B; b++) { Iv u = im[xpos[N.B + b]], v = im[xpos[2 * N.B + b]]; if (u.h > u.n) p |= 1 << b; if (v.h > v.n) a |= 1 << b; }
              if (p < n && a < n) L2 = lab(own_i, p, a, mode == 0 ? 0 : mode == 1 ? p0 : mode == 2 ? p1 : p0 * n + p1); }
            if (L2 >= 0) { if (gr) { bool sane = true; for (size_t c = 0; c < nx; c++) if (!(im[c].n + im[c].h < 0.75)) sane = false; if (sane) for (size_t c = 0; c < ns; c++) change = std::max(change, grow(Bn[L2 * ns + c], im[c])); }
              else for (size_t c = 0; c < ns; c++) if (!in(im[c], B[L2 * ns + c])) { L2 = -1; break; } }
            if (!gr) { tab[row * n * n + q] = L2; if (L2 < 0) { fails++; if (cons) cfails++; } } } } }
    if (gr) { B.swap(Bn); CK.swap(CKn); } return change; }
  bool A_all = false;
  // (3)
  void verdicts() { int nw = 1 << kw.size(); vtab.assign((size_t)nL * nw * n, 2); vector<B8> x(N.D);
    for (int L = 0; L < nL; L++) if (B[L * ns].n > -HUGE_VAL) for (int w = 0; w < nw; w++) { for (int c = 0; c < N.D; c++) { Iv v = cls[c] == 2 ? B[L * ns + xpos[c]] : cls[c] == 0 ? cst(c, ni > 1 ? L % ni : -1) : ckbox(c, -1); x[c] = bx(v.n, v.h); } for (size_t b = 0; b < kw.size(); b++) { Iv v = ckbox(kw[b], (w >> b) & 1); x[kw[b]] = bx(v.n, v.h); }
        vector<Iv> o(N.B); for (int b = 0; b < N.B; b++) { B8 r = dotB(N.WU[b], x.data()); o[b] = {r.n[0], r.h[0]}; if (tw[b] >= 0) { Iv f = B[L * ns + tw[b]]; for (auto& t : N.WU[b]) if (cls[t.first] != 2) Comp::ax(f, t.second, {x[t.first].n[0], x[t.first].h[0]}); o[b] = {std::min(o[b].n, f.n), std::min(o[b].h, f.h)}; } } for (int t = 0; t < n; t++) vtab[((size_t)L * nw + w) * n + t] = verdict(o, n, t); } }
  // sign patterns along the run of one power: pat[t] for the X tables, pat[T] for the verdict table; false if a K entry is marked
  bool kpath(u64 k, uint8_t* pat, u64* fin = nullptr) const { u64 m = k; auto pick = [&](const vector<int>& v) { int w = 0; for (size_t b = 0; b < v.size(); b++) w |= (int)((m >> (v[b] - 3 * N.B)) & 1) << b; return w; };
    for (int t = 0; t < T; t++) { pat[t] = pick(kx); if (shift) m >>= 1; else { u64 r = 0; for (int q = 0; q < N.K; q++) { int s = kc[q].tab[pick(kc[q].kr)]; if (s == 2) return false; r |= (u64)s << q; } m = r; } } pat[T] = pick(kw); if (fin) *fin = m; return true; }
  // label run; returns 0/1/2 for the instance, 2 also when a marked entry is met
  int run(const u32* s, const uint8_t* pat, const u32* tgt, int* out = nullptr) const { int A[2][16], P[2][16], f = 0; int bk = kx.size(), nn = n * n; for (int i = 0; i < n; i++) { A[0][i] = start(i, s[i]); P[0][i] = s[i]; }
    for (int t = 0; t < T; t++) { int bad = 0; const int *a = A[f], *p = P[f]; int *a2 = A[f ^ 1], *p2 = P[f ^ 1]; for (int i = 0; i < n; i++) { size_t row = ((size_t)a[i] << bk) + pat[t]; int L = tab[row * nn + p[att[2 * row]] * n + p[att[2 * row + 1]]]; bad |= L; a2[i] = L; p2[i] = L < 0 ? 0 : pnt[L]; } if (bad < 0) return 2; f ^= 1; }
    int v = 0; for (int i = 0; i < n; i++) { int w = vtab[(((size_t)A[f][i] << kw.size()) + pat[T]) * n + tgt[i]]; v = v == 1 || w == 1 ? 1 : std::max(v, w); if (out) out[i] = A[f][i]; } return v; }
  vector<uint8_t> pnt; void finish() { pnt.resize(nL); for (int L = 0; L < nL; L++) pnt[L] = pn(L); }
  static Absorb* make(const Net& N, const Structure& S, int n, int T, bool talk, int modes = 4) { Absorb* best = nullptr;
    for (int m = 0; m < modes; m++) { if (m == 3 && N.B > 30) break; double t0 = now(); Absorb* a = new Absorb(N, S, n, T, m); a->finish();
      if (talk) { printf("absorb mode=%d labels=%d entries=%ld marked=%ld marked_consistent=%ld sweeps=%d widest_box=%.3g k_shift=%d own_code_read=%d ok=%d %s sec=%.1f\n", m, a->nL, a->entries, a->fails, a->cfails, a->sweeps, a->width, a->shift, a->ni > 1, a->ok, a->why.c_str(), now() - t0); fflush(stdout); }
      if (!a->ok) { delete a; continue; } if (!best || a->cfails * best->entries < best->cfails * a->entries) { delete best; best = a; } else delete a; if (best->cfails == 0) break; }
    return best; }
};
