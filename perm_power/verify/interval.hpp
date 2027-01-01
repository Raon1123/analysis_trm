// Outward-rounded interval arithmetic on 8 lanes of double.
//
// Soundness convention.  The whole program runs with the FPU (MXCSR) in
// round-toward-+infinity.  An interval [lo,hi] is stored as the pair (n,h) with n = -lo, h = hi.
// Every computed n and h is a sum/product/quotient evaluated with one upward rounding per operation
// on upper bounds, hence n >= -lo_true and h >= hi_true.  A floating negation is exact, but we never
// negate a *rounded upper bound* and then use it as an upper bound of the negative (this is why -lo is stored).
// Compile with: -frounding-math -ffp-contract=off   (no -ffast-math).  build.sh does.
#pragma once
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef double v8 __attribute__((vector_size(64)));
typedef int64_t m8 __attribute__((vector_size(64)));
static inline v8 bc(double a) { return v8{a, a, a, a, a, a, a, a}; }
static inline v8 vmax(v8 a, v8 b) { return a > b ? a : b; }
static inline v8 vmin(v8 a, v8 b) { return a < b ? a : b; }
static inline bool any(m8 m) { for (int i = 0; i < 8; i++) if (m[i]) return true; return false; }

struct B8 { v8 n, h; };                 // the interval [-n, h], lane-wise
static inline B8 pt(v8 x) { return {-x, x}; }
static inline B8 pt(double x) { return pt(bc(x)); }
static inline B8 bx(double n, double h) { return {bc(n), bc(h)}; }
static inline B8 add(B8 a, B8 b) { return {a.n + b.n, a.h + b.h}; }
static inline B8 sub(B8 a, B8 b) { return {a.n + b.h, a.h + b.n}; }
// a + w*x for an exact constant w
static inline void axpy(B8& a, double w, const B8& x) {
  if (w >= 0) { v8 W = bc(w); a.n = a.n + W * x.n; a.h = a.h + W * x.h; }
  else { v8 W = bc(-w); a.n = a.n + W * x.h; a.h = a.h + W * x.n; }
}
// general product: each candidate is a single upward-rounded product of exact (possibly negated) endpoints
static inline B8 mul(B8 a, B8 b) {
  v8 al = -a.n, bl = -b.n;
  return {vmax(vmax(a.n * b.h, a.h * b.n), vmax(al * b.n, (-a.h) * b.h)),
          vmax(vmax(a.h * b.h, a.n * b.n), vmax(al * b.h, a.h * bl))};
}

static inline void require_upward() {
  std::fesetround(FE_UPWARD);
  volatile double one = 1.0, tiny = 0x1p-80;
  volatile double s = one + tiny, d = -one - tiny;
  volatile double t = one / 3.0;
  if (!(s > 1.0) || !(d == -1.0) || fegetround() != FE_UPWARD) { fprintf(stderr, "rounding mode not active\n"); exit(9); }
  (void)t;
}

// ---- exp ----
// exp_up(u) >= e^u for every real argument <= u.  Derivation (all operations rounded upward):
//  * u' = max(u,-700) >= u, so e^{u'} >= e^u.  u > 700 returns +inf.
//  * k integer (any value works; chosen so that 0 <= r <= 0.7).  r_true = u' - k ln2.
//    fma-free: (-k)*L + u' with L >= ln2 when -k >= 0 and L <= ln2 when -k < 0, so computed r >= r_true;
//    then r = max(r,0) >= r_true.  We check r <= 0.7 and return +inf otherwise.
//  * For 0 <= r <= 0.7 Taylor with Lagrange remainder: e^r <= sum_{i<16} r^i/i! + e^{0.7} r^16/16!, e^0.7 < 2.02.
//    All terms are non-negative, coefficients are upper bounds, so upward Horner gives an upper bound.
//  * Multiplication by 2^k (k >= -1011) is exact as the result stays in the normal range.
struct ExpTab {
  double c[17], inv;
  ExpTab() {
    int old = fegetround(); fesetround(FE_UPWARD);
    volatile double f = 1.0; c[0] = 1.0;
    for (int i = 1; i <= 16; i++) { volatile double d = i; f = f / d; c[i] = f; }   // each >= 1/i!
    volatile double x = c[16], y = 2.02; x = x * y; c[16] = x;
    inv = 1.4426950408889634;
    fesetround(old);
  }
};
static const ExpTab ET;
static const double LN2_LO = 0x1.62e42fefa39efp-1;   // <= ln 2 = 0x1.62e42fefa39ef35793c7673...p-1
static const double LN2_UP = 0x1.62e42fefa39f0p-1;   // >= ln 2
static inline v8 exp_up(v8 u0) {
  v8 u = vmax(u0, bc(-700.0));
  u = vmin(u, bc(701.0));
  // k: nearest-below integer; exactness is irrelevant, see the check on r
  const double big = 0x1.8p52;
  v8 kd = (u * bc(ET.inv) - bc(0.5) + bc(big)) - bc(big);   // rounds up (x-0.5): in [x-0.5, x+0.5]
  m8 over = kd > u * bc(ET.inv);
  kd = over ? kd - bc(1.0) : kd;
  v8 mk = -kd;
  v8 L = mk >= bc(0.0) ? bc(LN2_UP) : bc(LN2_LO);
  v8 r = mk * L + u;
  r = vmax(r, bc(0.0));
  m8 bad = !(r <= bc(0.7));
  v8 p = bc(ET.c[16]);
  for (int i = 15; i >= 0; i--) p = p * r + bc(ET.c[i]);
  m8 ki = __builtin_convertvector(kd, m8);
  m8 bits = (ki + 1023) << 52;
  v8 sc; memcpy(&sc, &bits, 64);
  v8 res = p * sc;
  v8 inf = bc(HUGE_VAL);
  res = bad ? inf : res;
  res = (u0 <= bc(700.0)) ? res : inf;                       // also catches NaN
  return res;
}
// -(lower bound of e^x) for all x >= -n:  e^x >= 1/e^n >= 1/exp_up(n);  (-1)/E rounded up is >= -(1/E).
static inline v8 exp_nlo(v8 n) { return bc(-1.0) / exp_up(n); }
