"""Exact operating characteristics of pre-specified pass/fail rules on success counts.

Setting. Each run of an arm either succeeds or not. An arm has the same number of runs in
each of a few strata, and success rates may differ between strata. A decision rule maps the
two arm totals (x1, x2) to one token. Everything here is a property of the design: the
module holds rules and sample sizes and contains no results.

Conventions
  x1, x2   totals of the first (reference) and second (comparison) arm
  delta    mean rate of arm 1 minus mean rate of arm 2
  region   boolean array of shape (N1 + 1, N2 + 1): region[x1, x2] is True if a token fires
  icc      correlation between two runs of one arm that share a seed number (across strata)

Only numpy is required. Probabilities are exact up to floating point unless a function name
starts with `simulate_`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------------------
# Count distributions
# --------------------------------------------------------------------------------------


def binom_pmf(n: int, p: float) -> np.ndarray:
    """P(X = 0..n) for X ~ Bin(n, p)."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"rate outside [0, 1]: {p}")
    if p in (0.0, 1.0):
        out = np.zeros(n + 1)
        out[0 if p == 0.0 else n] = 1.0
        return out
    x = np.arange(n + 1)
    log_fact = np.array([math.lgamma(i + 1) for i in range(n + 1)])
    return np.exp(log_fact[n] - log_fact - log_fact[::-1] + x * math.log(p) + (n - x) * math.log1p(-p))


def convolve_all(pmfs: Sequence[np.ndarray]) -> np.ndarray:
    out = np.ones(1)
    for pmf in pmfs:
        out = np.convolve(out, pmf)
    return out


def strata_pmf(n_per_stratum: int, rates: Sequence[float]) -> np.ndarray:
    """Law of the arm total: sum over strata of Bin(n_per_stratum, rate)."""
    return convolve_all([binom_pmf(n_per_stratum, p) for p in rates])


def self_convolve(pmf: np.ndarray, times: int) -> np.ndarray:
    return convolve_all([pmf] * times)


def region_prob(region: np.ndarray, pmf1: np.ndarray, pmf2: np.ndarray) -> float:
    """P((X1, X2) in region) for independent arms."""
    if region.shape != (len(pmf1), len(pmf2)):
        raise ValueError(f"shape mismatch: {region.shape} vs {(len(pmf1), len(pmf2))}")
    return float(pmf1 @ region @ pmf2)


# --------------------------------------------------------------------------------------
# Decision rules
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CountRule:
    """First-match decision table on two arm totals.

    `branches` lists (token, condition) in evaluation order; a condition takes two integer
    arrays (x1, x2) and returns a boolean array. The last condition must catch the rest.
    `directional` maps the tokens that make a claim to the null they must control:
    "ni" (true delta >= margin), "sup" (true delta <= margin), "less" (arm 2 is not lower),
    "greater" (arm 2 is not higher).
    """

    name: str
    n_strata: int
    n1_per_stratum: int
    n2_per_stratum: int
    branches: tuple[tuple[str, Callable], ...]
    directional: tuple[tuple[str, str], ...]
    margin: float

    @property
    def n1(self) -> int:
        return self.n_strata * self.n1_per_stratum

    @property
    def n2(self) -> int:
        return self.n_strata * self.n2_per_stratum

    def token(self, x1: int, x2: int) -> str:
        if not (0 <= x1 <= self.n1 and 0 <= x2 <= self.n2):
            raise ValueError(f"{self.name}: counts out of range: {x1}, {x2}")
        a, b = np.array(x1), np.array(x2)
        for token, condition in self.branches:
            if bool(condition(a, b)):
                return token
        raise AssertionError(f"{self.name}: no branch matches ({x1}, {x2})")

    def regions(self) -> dict[str, np.ndarray]:
        x1, x2 = np.meshgrid(np.arange(self.n1 + 1), np.arange(self.n2 + 1), indexing="ij")
        free = np.ones(x1.shape, dtype=bool)
        out = {}
        for token, condition in self.branches:
            hit = free & condition(x1, x2)
            out[token] = hit
            free &= ~hit
        if free.any():
            raise AssertionError(f"{self.name}: some counts match no branch")
        return out

    def outcome_probs(self, rates1: Sequence[float], rates2: Sequence[float]) -> dict[str, float]:
        """Exact token probabilities, independent runs, training gate assumed to pass."""
        if len(rates1) != self.n_strata or len(rates2) != self.n_strata:
            raise ValueError(f"{self.name}: need {self.n_strata} rates per arm")
        f1 = strata_pmf(self.n1_per_stratum, rates1)
        f2 = strata_pmf(self.n2_per_stratum, rates2)
        return {token: region_prob(r, f1, f2) for token, r in self.regions().items()}


def ni_cuts(n_per_arm: int, margin: float, alpha: float) -> tuple[int, int]:
    """Largest lower cut and smallest upper cut on D = x1 - x2 with binomial size <= alpha.

    At delta = margin, D + N is a sum of 2N Bernoulli variables with mean rate (1+margin)/2.
    """
    cdf = np.cumsum(binom_pmf(2 * n_per_arm, (1 + margin) / 2))
    lower = int(np.searchsorted(cdf, alpha, side="right")) - 1  # P(S <= lower) <= alpha
    upper_tail = 1.0 - np.concatenate(([0.0], cdf[:-1]))  # P(S >= s)
    upper = int(np.argmax(upper_tail <= alpha))
    return lower - n_per_arm, upper - n_per_arm


def ni_rule(name: str, n_strata: int, seeds: int, margin: float, alpha: float) -> CountRule:
    lo, hi = ni_cuts(n_strata * seeds, margin, alpha)
    return CountRule(
        name, n_strata, seeds, seeds,
        (
            ("PASS", lambda a, b: a - b <= lo),
            ("SUP", lambda a, b: a - b >= hi),
            ("INC", lambda a, b: np.ones(np.shape(a), dtype=bool)),
        ),
        (("PASS", "ni"), ("SUP", "sup")),
        margin,
    )


def drop_rule(name: str, n_strata: int, seeds1: int, seeds2: int, floor: int, cut: int, hold: int) -> CountRule:
    """D = x1 - w*x2 with w = seeds1/seeds2; DROP if D >= cut, HOLD if D <= hold, FLOOR if x1 < floor."""
    if seeds1 % seeds2:
        raise ValueError("arm sizes must have an integer ratio")
    w = seeds1 // seeds2
    return CountRule(
        name, n_strata, seeds1, seeds2,
        (
            ("FLOOR", lambda a, b: a < floor),
            ("DROP", lambda a, b: a - w * b >= cut),
            ("HOLD", lambda a, b: a - w * b <= hold),
            ("INC", lambda a, b: np.ones(np.shape(a), dtype=bool)),
        ),
        (("DROP", "less"),),
        0.0,
    )


def two_sided_rule(name: str, n_strata: int, seeds: int, low: int, high: int, cut: int, same: int) -> CountRule:
    """Equal arms; no reading if x1 + x2 <= low or >= high; directional if |x1 - x2| >= cut."""
    return CountRule(
        name, n_strata, seeds, seeds,
        (
            ("BOUND", lambda a, b: (a + b <= low) | (a + b >= high)),
            ("HIGHER1", lambda a, b: a - b >= cut),
            ("HIGHER2", lambda a, b: b - a >= cut),
            ("NODIFF", lambda a, b: np.abs(a - b) <= same),
            ("INC", lambda a, b: np.ones(np.shape(a), dtype=bool)),
        ),
        (("HIGHER1", "less"), ("HIGHER2", "greater")),
        0.0,
    )


def rescue_rule(name: str, n_strata: int, seeds: int, ceiling: int, cut: int) -> CountRule:
    """Arm 1 = default recipe, arm 2 = changed recipe; RESCUE if x2 - x1 >= cut."""
    return CountRule(
        name, n_strata, seeds, seeds,
        (
            ("CEIL", lambda a, b: a >= ceiling),
            ("RESCUE", lambda a, b: b - a >= cut),
            ("NORESCUE", lambda a, b: np.ones(np.shape(a), dtype=bool)),
        ),
        (("RESCUE", "greater"),),
        0.0,
    )


def separation_rule(name: str, n_strata: int, seeds1: int, seeds2: int, cut: int) -> CountRule:
    """Two-sided separation class: the smaller arm is scaled up to the size of the larger one."""
    big = max(seeds1, seeds2)
    if big % seeds1 or big % seeds2:
        raise ValueError("arm sizes must have an integer ratio")
    w1, w2 = big // seeds1, big // seeds2
    return CountRule(
        name, n_strata, seeds1, seeds2,
        (
            ("SEP+", lambda a, b: w1 * a - w2 * b >= cut),
            ("SEP-", lambda a, b: w1 * a - w2 * b <= -cut),
            ("NS", lambda a, b: np.ones(np.shape(a), dtype=bool)),
        ),
        (("SEP+", "less"), ("SEP-", "greater")),
        0.0,
    )


MARGIN, ALPHA, STRATA = 0.25, 0.05, 3


def planned_rules() -> dict[str, CountRule]:
    """The planned count rules (design constants only)."""
    rules = [
        ni_rule("NI16", STRATA, 15, MARGIN, ALPHA),
        ni_rule("NI16-K56", 2, 15, MARGIN, ALPHA),
        ni_rule("NI16-RET", STRATA, 15, MARGIN, ALPHA),
        ni_rule("NI1", STRATA, 6, MARGIN, ALPHA),
        ni_rule("NI1-K56", 2, 6, MARGIN, ALPHA),
        ni_rule("NI1-RET", STRATA, 6, MARGIN, ALPHA),
        drop_rule("ZLEG16", STRATA, 15, 3, floor=15, cut=15, hold=0),
        drop_rule("ORD16", STRATA, 15, 3, floor=15, cut=15, hold=0),
        drop_rule("C16", STRATA, 15, 3, floor=15, cut=15, hold=2),
        two_sided_rule("ACTV", STRATA, 3, low=4, high=14, cut=5, same=1),
        drop_rule("ZLEG", STRATA, 6, 3, floor=7, cut=7, hold=0),
        drop_rule("ORD1", STRATA, 6, 3, floor=7, cut=7, hold=0),
        drop_rule("SCHED", STRATA, 6, 3, floor=7, cut=7, hold=1),
        drop_rule("C1", STRATA, 6, 3, floor=8, cut=8, hold=0),
        rescue_rule("LR", STRATA, 3, ceiling=5, cut=5),
        separation_rule("CL-9v9", STRATA, 3, 3, cut=5),
        separation_rule("CL-18v9", STRATA, 6, 3, cut=8),
        separation_rule("CL-18v18", STRATA, 6, 6, cut=7),
    ]
    return {r.name: r for r in rules}


# --------------------------------------------------------------------------------------
# Worst-case size, independent runs
# --------------------------------------------------------------------------------------


def _extreme_pmfs(n: int, mean_rate: float) -> np.ndarray:
    """Laws of a sum of n independent Bernoullis at the extreme points for a given mean.

    Hoeffding (1956): over all rate vectors with a fixed mean, max and min of E g(X) are
    attained where every rate is 0, 1 or one common value a. Row (r, m): r rates equal 1,
    m rates equal a, the rest 0.
    """
    total = n * mean_rate
    rows = []
    for r in range(n + 1):
        rest = total - r
        if rest < -1e-12:
            break
        if rest <= 1e-12:
            row = np.zeros(n + 1)
            row[r] = 1.0
            rows.append(row)
            break
        for m in range(max(1, math.ceil(rest - 1e-12)), n - r + 1):
            row = np.zeros(n + 1)
            row[r : r + m + 1] = binom_pmf(m, min(1.0, rest / m))
            rows.append(row)
    return np.array(rows)


def _null_means(delta: float, points: int) -> np.ndarray:
    """Mean rates of arm 1 such that arm 2 has mean rate p1 - delta inside [0, 1]."""
    return np.linspace(max(0.0, delta), min(1.0, 1.0 + delta), points)


def sup_any_mix(region: np.ndarray, delta: float, points: int) -> tuple[float, float]:
    """Supremum of P(region) over ALL run-level rate vectors with mean difference delta.

    Exact in the rate vectors (Hoeffding's extreme points); the mean of arm 1 runs over a grid
    of `points` values. Returns (supremum, mean rate of arm 1 there).
    """
    n1, n2 = region.shape[0] - 1, region.shape[1] - 1
    best = (-1.0, float("nan"))
    for p1 in _null_means(delta, points):
        value = (_extreme_pmfs(n1, p1) @ region @ _extreme_pmfs(n2, max(0.0, p1 - delta)).T).max()
        if value > best[0]:
            best = (float(value), float(p1))
    return best


def sup_common_rate(region: np.ndarray, delta: float, points: int) -> tuple[float, float]:
    """Supremum of P(region) when each arm has one rate in all strata, difference delta."""
    n1, n2 = region.shape[0] - 1, region.shape[1] - 1
    vals = [
        (region_prob(region, binom_pmf(n1, p), binom_pmf(n2, max(0.0, p - delta))), float(p))
        for p in _null_means(delta, points)
    ]
    return max(vals)


def permutation_sup(region: np.ndarray, n_strata: int) -> tuple[float, tuple[int, ...]]:
    """Largest P(region) when arm labels are permuted within strata, over all stratum margins."""
    n1, n2 = (region.shape[0] - 1) // n_strata, (region.shape[1] - 1) // n_strata
    hyper = []
    for m in range(n1 + n2 + 1):
        row = np.array([math.comb(n1, a) * math.comb(n2, m - a) if 0 <= m - a <= n2 else 0 for a in range(n1 + 1)], float)
        hyper.append(row / math.comb(n1 + n2, m))
    size1, size2 = region.shape
    best = (-1.0, ())
    for margins in itertools.combinations_with_replacement(range(n1 + n2 + 1), n_strata):
        pmf = convolve_all([hyper[m] for m in margins])
        x1 = np.arange(size1)
        x2 = sum(margins) - x1
        ok = (x2 >= 0) & (x2 < size2)
        value = float(pmf[ok] @ region[x1[ok], x2[ok]])
        if value > best[0] + 1e-15:
            best = (value, margins)
    return best


def moves_with_rates(region: np.ndarray, sign1: int, sign2: int) -> bool:
    """True if the region is closed under x1 += sign1 and under x2 += sign2.

    Then P(region) is monotone in every rate, so the worst case of the one-sided null is on
    its boundary.
    """
    step1 = region[:-1] <= region[1:] if sign1 > 0 else region[1:] <= region[:-1]
    step2 = region[:, :-1] <= region[:, 1:] if sign2 > 0 else region[:, 1:] <= region[:, :-1]
    return bool(step1.all() and step2.all())


# --------------------------------------------------------------------------------------
# Runs that share a seed number across strata (and across arms)
# --------------------------------------------------------------------------------------


def beta_binomial_pmf(n: int, p: float, icc: float) -> np.ndarray:
    """n runs of one seed: a seed-level rate from Beta(mean p, correlation icc)."""
    if icc == 0.0 or p in (0.0, 1.0):
        return binom_pmf(n, p)
    if icc == 1.0:
        out = np.zeros(n + 1)
        out[0], out[n] = 1 - p, p
        return out
    scale = (1 - icc) / icc
    a, b = p * scale, (1 - p) * scale

    def log_beta(u: float, v: float) -> float:
        return math.lgamma(u) + math.lgamma(v) - math.lgamma(u + v)

    return np.array([math.comb(n, x) * math.exp(log_beta(a + x, b + n - x) - log_beta(a, b)) for x in range(n + 1)])


def _copy_given_u(rates: Sequence[float], icc: float, u: float) -> np.ndarray:
    """Law of one seed's count given the seed's uniform draw u.

    Each run copies the seed draw with probability sqrt(icc) and otherwise has its own draw;
    a run succeeds if its draw is below its stratum's rate. Equal rates give correlation icc.
    """
    q = math.sqrt(icc)
    return convolve_all([binom_pmf(1, min(1.0, q * (u < p) + (1 - q) * p)) for p in rates])


def copy_pair_pmf(rates1: Sequence[float], rates2: Sequence[float], icc: float, coupling: str) -> np.ndarray:
    """Joint law of one seed's counts in two arms, shape (strata + 1, strata + 1).

    coupling: "none" (separate seed draws), "same" (both arms use the same draw: a seed that is
    good for one arm is good for the other), "opposite" (draw u in arm 1, 1 - u in arm 2).
    """
    if coupling not in ("none", "same", "opposite"):
        raise ValueError(coupling)

    def average(rates: Sequence[float]) -> np.ndarray:
        cuts = sorted({0.0, 1.0, *rates})
        return sum((hi - lo) * _copy_given_u(rates, icc, (lo + hi) / 2) for lo, hi in itertools.pairwise(cuts))

    if coupling == "none":
        return np.outer(average(rates1), average(rates2))
    second = list(rates2) if coupling == "same" else [1 - p for p in rates2]
    cuts = sorted({0.0, 1.0, *rates1, *second})
    joint = np.zeros((len(rates1) + 1, len(rates2) + 1))
    for lo, hi in itertools.pairwise(cuts):
        u = (lo + hi) / 2
        u2 = u if coupling == "same" else 1 - u
        joint += (hi - lo) * np.outer(_copy_given_u(rates1, icc, u), _copy_given_u(rates2, icc, u2))
    return joint


def _convolve2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1))
    for i, j in zip(*np.nonzero(b)):
        out[i : i + a.shape[0], j : j + a.shape[1]] += a * b[i, j]
    return out


def region_prob_paired(region: np.ndarray, seed_joint: np.ndarray, seeds: int) -> float:
    """P(region) when both arms use the same `seeds` seed numbers with per-seed law seed_joint."""
    law = np.ones((1, 1))
    for _ in range(seeds):
        law = _convolve2d(law, seed_joint)
    return float((law * region).sum())


def region_prob_clustered(region: np.ndarray, n_strata: int, p1: float, p2: float, icc: float) -> float:
    """P(region) for independent arms whose runs are beta-binomial within seed."""
    s1, s2 = (region.shape[0] - 1) // n_strata, (region.shape[1] - 1) // n_strata
    f1 = self_convolve(beta_binomial_pmf(n_strata, p1, icc), s1)
    f2 = self_convolve(beta_binomial_pmf(n_strata, p2, icc), s2)
    return region_prob(region, f1, f2)


def _two_point_laws(n_strata: int, total: float) -> list[np.ndarray]:
    """Extreme points of the laws on {0..n_strata} with mean `total`."""
    laws = []
    nearest = round(total)
    if abs(total - nearest) < 1e-12:
        row = np.zeros(n_strata + 1)
        row[nearest] = 1.0
        laws.append(row)
    for lo in range(n_strata + 1):
        for hi in range(lo + 1, n_strata + 1):
            if lo < total - 1e-12 and total + 1e-12 < hi:
                row = np.zeros(n_strata + 1)
                row[hi] = (total - lo) / (hi - lo)
                row[lo] = 1 - row[hi]
                laws.append(row)
    return laws


def _cluster_extremes(n_strata: int, seeds: int, mean_rate: float) -> np.ndarray:
    laws = _two_point_laws(n_strata, n_strata * mean_rate)
    powers = [[np.ones(1)] for _ in laws]
    for law, chain in zip(laws, powers):
        for _ in range(seeds):
            chain.append(np.convolve(chain[-1], law))
    rows = []
    for combo in itertools.combinations_with_replacement(range(len(laws)), seeds):
        rows.append(convolve_all([powers[i][combo.count(i)] for i in range(len(laws))]))
    return np.array(rows)


def sup_any_dependence(region: np.ndarray, n_strata: int, delta: float, points: int) -> tuple[float, float]:
    """Supremum of P(region) over ANY dependence between the runs of one seed number.

    Seed numbers and arms are independent; every seed of an arm has the arm's mean. The
    probability is linear in each seed's law, so extremes are products of two-point laws.
    """
    s1, s2 = (region.shape[0] - 1) // n_strata, (region.shape[1] - 1) // n_strata
    best = (-1.0, float("nan"))
    for p1 in _null_means(delta, points):
        value = (_cluster_extremes(n_strata, s1, p1) @ region @ _cluster_extremes(n_strata, s2, max(0.0, p1 - delta)).T).max()
        if value > best[0]:
            best = (float(value), float(p1))
    return best


# --------------------------------------------------------------------------------------
# Post hoc alternatives for the non-inferiority question (arm 1 minus arm 2 >= margin?)
# --------------------------------------------------------------------------------------


def score_statistic(n1: int, n2: int, margin: float) -> np.ndarray:
    """Farrington-Manning score z for every (x1, x2); small values speak for delta < margin."""
    p1 = np.arange(n1 + 1)[:, None] / n1
    p2 = np.arange(n2 + 1)[None, :] / n2
    r = n2 / n1
    a = 1 + r
    b = -(1 + r + p1 + r * p2 + margin * (r + 2))
    c = margin**2 + margin * (2 * p1 + r + 1) + p1 + r * p2
    d = -p1 * margin * (1 + margin)
    v = b**3 / (3 * a) ** 3 - b * c / (6 * a**2) + d / (2 * a)
    u = np.where(v >= 0, 1.0, -1.0) * np.sqrt(np.maximum(b**2 / (3 * a) ** 2 - c / (3 * a), 0.0))
    ratio = np.divide(v, u**3, out=np.zeros_like(v), where=u != 0)
    w = (math.pi + np.arccos(np.clip(ratio, -1, 1))) / 3
    q1 = np.clip(2 * u * np.cos(w) - b / (3 * a), margin, 1.0)
    q2 = q1 - margin
    return (p1 - p2 - margin) / np.sqrt(q1 * (1 - q1) / n1 + q2 * (1 - q2) / n2)


def newcombe_upper(n1: int, n2: int, z: float) -> np.ndarray:
    """Newcombe hybrid-score upper limit of delta for every (x1, x2)."""

    def wilson(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.arange(n + 1) / n
        mid = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return p, mid - half, mid + half

    p1, _, hi1 = wilson(n1)
    p2, lo2, _ = wilson(n2)
    return (p1[:, None] - p2[None, :]) + np.sqrt((hi1 - p1)[:, None] ** 2 + (p2 - lo2)[None, :] ** 2)


def max_p_region(statistic: np.ndarray, delta: float, alpha: float, points: int) -> tuple[np.ndarray, np.ndarray]:
    """Barnard-type exact unconditional test: p-value = largest null chance of a statistic as small.

    Returns (region with p <= alpha, p-value array). The null is delta fixed, one rate per arm,
    maximised over a grid of `points` rates. Ties share a p-value.
    """
    n1, n2 = statistic.shape[0] - 1, statistic.shape[1] - 1
    flat = np.round(statistic.ravel(), 10)
    order = np.argsort(flat, kind="stable")
    ranked = flat[order]
    last = np.searchsorted(ranked, ranked, side="right") - 1  # end of each tie group
    p_sorted = np.zeros(len(flat))
    for p1 in _null_means(delta, points):
        joint = np.outer(binom_pmf(n1, p1), binom_pmf(n2, max(0.0, p1 - delta))).ravel()[order]
        p_sorted = np.maximum(p_sorted, np.cumsum(joint)[last])
    pvalue = np.empty(len(flat))
    pvalue[order] = np.minimum(p_sorted, 1.0)
    pvalue = pvalue.reshape(statistic.shape)
    return pvalue <= alpha, pvalue


def max_p_region_any_mix(statistic: np.ndarray, delta: float, alpha: float, points: int) -> np.ndarray:
    """Like `max_p_region`, then tightened until the size is <= alpha for unequal run rates too.

    Outcomes keep the order of the max-p values; the largest level whose region has
    `sup_any_mix` <= alpha is used.
    """
    region, pvalue = max_p_region(statistic, delta, alpha, points)
    for level in sorted(np.unique(pvalue[region]), reverse=True):
        region = pvalue <= level
        if sup_any_mix(region, delta, points)[0] <= alpha:
            return region
    return np.zeros_like(region)


Z_ALPHA = 1.6448536269514722  # one-sided 5% point of the standard normal


def ni_alternatives(n_per_arm: int, margin: float, alpha: float, points: int) -> dict[str, np.ndarray]:
    """Rejection regions of the planned cut and of post hoc tests of the same null."""
    n = n_per_arm
    lo, _ = ni_cuts(n, margin, alpha)
    d = np.arange(n + 1)[:, None] - np.arange(n + 1)[None, :]
    score = score_statistic(n, n, margin)
    upper = newcombe_upper(n, n, Z_ALPHA)
    return {
        "planned": d <= lo,
        "score_asymptotic": score <= -Z_ALPHA,
        "score_exact": max_p_region_any_mix(score, margin, alpha, points),
        "newcombe_asymptotic": upper < margin,
        "newcombe_exact": max_p_region_any_mix(upper, margin, alpha, points),
    }


def smallest_n(power_at: Callable[[int], float], target: float, step: int, n_max: int) -> tuple[int | None, int | None]:
    """(first N reaching the target, first N from which every larger N up to n_max reaches it)."""
    grid = list(range(step, n_max + 1, step))
    ok = [power_at(n) >= target for n in grid]
    first = next((n for n, good in zip(grid, ok) if good), None)
    stable = None
    for n, good in zip(reversed(grid), reversed(ok)):
        if not good:
            break
        stable = n
    return first, stable


# --------------------------------------------------------------------------------------
# Tipping points, gates
# --------------------------------------------------------------------------------------


def tipping_point(rule: CountRule, x1: int, x2: int) -> dict:
    """Fewest single-run changes that alter the token, over all pairs of counts."""
    base = rule.token(x1, x2)
    region = rule.regions()[base]
    a, b = np.nonzero(~region)
    if len(a) == 0:
        return {"token": base, "flips": None}
    cost = np.abs(a - x1) + np.abs(b - x2)
    k = int(np.argmin(cost))

    def along(values: np.ndarray, start: int) -> int | None:
        idx = np.nonzero(~values)[0]
        return int(np.abs(idx - start).min()) if len(idx) else None

    return {
        "token": base,
        "flips": int(cost[k]),
        "to_counts": [int(a[k]), int(b[k])],
        "to_token": rule.token(int(a[k]), int(b[k])),
        "flips_arm1_only": along(region[:, x2], x1),
        "flips_arm2_only": along(region[x1, :], x2),
    }


def gate_pass_prob(n_runs: int, needed: int, rate: float) -> float:
    return float(binom_pmf(n_runs, rate)[needed:].sum())


# --------------------------------------------------------------------------------------
# Rank-sum tests with Holm correction
# --------------------------------------------------------------------------------------


def rank_sum_null(n: int, m: int) -> np.ndarray:
    """Exact null law of the Mann-Whitney U = #{(i, j): x_i > y_j}, no ties."""
    # ways[k][u]: number of k-subsets of the ranks seen so far with U = u
    size = n * m + 1
    ways = np.zeros((n + 1, n * (n + m) + 1))
    ways[0, 0] = 1
    for rank in range(1, n + m + 1):
        for k in range(min(n, rank), 0, -1):
            ways[k, rank:] += ways[k - 1, :-rank]
    offset = n * (n + 1) // 2
    counts = ways[n, offset : offset + size]
    return counts / counts.sum()


def rank_sum_pvalues(n: int, m: int) -> np.ndarray:
    """Two-sided exact p-value for every value of U."""
    pmf = rank_sum_null(n, m)
    distance = np.abs(2 * np.arange(n * m + 1) - n * m)
    tail = np.bincount(distance, weights=pmf)
    return np.minimum(1.0, tail[::-1].cumsum()[::-1][distance])


def simulate_holm_rank_sum(
    rng: np.random.Generator, n_sim: int, n_per_arm: int, shifts: Sequence[float], sds: Sequence[float], alpha: float
) -> dict[str, float]:
    """Three normal arms, all pairs tested by rank-sum, Holm-corrected.

    Returns the rejection rate of each pair ("0-1", "0-2", "1-2") and of at least one pair.
    """
    if len(shifts) != 3 or len(sds) != 3:
        raise ValueError("exactly three arms")
    arms = [rng.normal(mu, sd, size=(n_sim, n_per_arm)) for mu, sd in zip(shifts, sds)]
    table = rank_sum_pvalues(n_per_arm, n_per_arm)
    pairs = [(0, 1), (0, 2), (1, 2)]
    p = np.stack([table[(arms[i][:, :, None] > arms[j][:, None, :]).sum(axis=(1, 2))] for i, j in pairs], axis=1)
    order = np.argsort(p, axis=1)
    adjusted = np.maximum.accumulate(np.take_along_axis(p, order, 1) * np.array([3, 2, 1]), axis=1)
    reject = np.zeros_like(p, dtype=bool)
    np.put_along_axis(reject, order, adjusted <= alpha, axis=1)
    out = {f"{i}-{j}": float(reject[:, c].mean()) for c, (i, j) in enumerate(pairs)}
    out["any"] = float(reject.any(axis=1).mean())
    return out


# --------------------------------------------------------------------------------------
# Family-wise error over keys that share runs
# --------------------------------------------------------------------------------------

# arm -> seeds per stratum. Suffix 16 / 1 = long / short setting. "two" = two-state model,
# "loop" = looped single-state model, "abl" = ablated model, "skip" = loop with skipped input,
# "cell*" = altered loops, "lo"/"hi" = lower / higher learning rate.
ARMS: dict[str, int] = {
    "two16": 15, "loop16": 15, "abl16": 3, **{f"cell16_{i}": 3 for i in range(7)},
    "two1": 6, "loop1": 6, "skip1": 3, "abl1": 3, "abl1_lo": 3, **{f"cell1_{i}": 3 for i in range(6)},
    "two1_lo": 3, "two1_hi": 3, "loop1_lo": 3, "loop1_hi": 3, "abl1_hi": 3,
}  # fmt: skip

# key -> (rule, arm 1, arm 2, family). Cell 0 of the long setting is the full cell.
KEYS: dict[str, tuple[str, str, str, str]] = {
    "NI16": ("NI16", "two16", "loop16", "long"),
    "NI16-K56": ("NI16-K56", "two16", "loop16", "long"),
    "NI16-RET": ("NI16-RET", "two16", "loop16", "long"),
    "ZLEG16": ("ZLEG16", "two16", "abl16", "long"),
    "ORD16": ("ORD16", "loop16", "abl16", "long"),
    **{f"C16_{i}": ("C16", "loop16", f"cell16_{i}", "long") for i in range(7)},
    "ACTV": ("ACTV", "cell16_0", "abl16", "long"),
    "NI1": ("NI1", "two1", "loop1", "short"),
    "NI1-K56": ("NI1-K56", "two1", "loop1", "short"),
    "NI1-RET": ("NI1-RET", "two1", "loop1", "short"),
    "ZLEG": ("ZLEG", "two1", "abl1", "short"),
    "ORD1": ("ORD1", "loop1", "abl1", "short"),
    "SCHED": ("SCHED", "loop1", "skip1", "short"),
    "LR": ("LR", "abl1", "abl1_lo", "short"),
    **{f"C1_{i}": ("C1", "loop1", f"cell1_{i}", "short") for i in range(6)},
}

RATE_PAIRS: dict[str, list[tuple[str, str, str]]] = {  # learning-rate study: low, default, high
    "two-loop": [("CL-9v9", "two1_lo", "loop1_lo"), ("CL-18v18", "two1", "loop1"), ("CL-9v9", "two1_hi", "loop1_hi")],
    "two-abl": [("CL-9v9", "two1_lo", "abl1_lo"), ("CL-18v9", "two1", "abl1"), ("CL-9v9", "two1_hi", "abl1_hi")],
    "loop-abl": [("CL-9v9", "loop1_lo", "abl1_lo"), ("CL-18v9", "loop1", "abl1"), ("CL-9v9", "loop1_hi", "abl1_hi")],
}


def simulate_familywise(
    rng: np.random.Generator, n_sim: int, base_rate: float, two_state_gain: float, retention: float, icc: float
) -> dict[str, float]:
    """Chance that at least one directional token fires although its claim is false.

    World: every arm has success rate `base_rate` in every stratum, except the two-state arms,
    which have base_rate + two_state_gain. Strata are k = 5, 6, 7 in that order. A success is
    retained with probability `retention`. Runs of one seed number within an arm are correlated
    with `icc` (copy model); arms are independent of each other, gates are assumed to pass.
    Comparisons that involve a two-state arm are counted as errors only if their claim is false:
    a gain >= margin makes PASS false, a gain <= margin makes SUP false, and "arm 2 is lower" is
    false only if the true rate of arm 2 is not lower.
    """
    rules = planned_rules()
    rate = {arm: base_rate + (two_state_gain if arm.startswith("two") else 0.0) for arm in ARMS}
    counts, kept = {}, {}
    q = math.sqrt(icc)
    for arm, seeds in ARMS.items():
        shape = (n_sim, seeds, STRATA)
        own = rng.random(shape) < rate[arm]
        if icc > 0:
            shared = np.broadcast_to(rng.random((n_sim, seeds, 1)) < rate[arm], shape)
            own = np.where(rng.random(shape) < q, shared, own)
        counts[arm] = own.sum(axis=1)
        kept[arm] = rng.binomial(counts[arm], retention)

    def false_tokens(rule: CountRule, r1: float, r2: float) -> list[str]:
        delta = r1 - r2
        is_false = {
            "ni": delta >= rule.margin - 1e-12, "sup": delta <= rule.margin + 1e-12,
            "less": delta <= 1e-12, "greater": delta >= -1e-12,
        }  # fmt: skip
        return [token for token, null in rule.directional if is_false[null]]

    hits: dict[str, np.ndarray] = {}
    family_of: dict[str, str] = {}
    n_false_claims = 0
    for key, (rule_name, a1, a2, family) in KEYS.items():
        rule = rules[rule_name]
        source, scale = (kept, retention) if key.endswith("RET") else (counts, 1.0)
        x1 = source[a1][:, : rule.n_strata].sum(axis=1)
        x2 = source[a2][:, : rule.n_strata].sum(axis=1)
        tokens = false_tokens(rule, scale * rate[a1], scale * rate[a2])
        n_false_claims += len(tokens)
        regions = rule.regions()
        hit = np.zeros(n_sim, dtype=bool)
        for token in tokens:
            hit |= regions[token][x1, x2]
        hits[key], family_of[key] = hit, family
    for pair, legs in RATE_PAIRS.items():
        plus, minus = [], []
        for rule_name, a1, a2 in legs:
            regions = rules[rule_name].regions()
            x1, x2 = counts[a1].sum(axis=1), counts[a2].sum(axis=1)
            plus.append(regions["SEP+"][x1, x2])
            minus.append(regions["SEP-"][x1, x2])
        delta = rate[legs[0][1]] - rate[legs[0][2]]
        robust_plus, robust_minus = np.all(plus, axis=0), np.all(minus, axis=0)
        error = np.any(plus, axis=0) & np.any(minus, axis=0)  # reversal is false: same sign at all rates
        if delta <= 1e-12:
            error = error | robust_plus
        if delta >= -1e-12:
            error = error | robust_minus
        hits[f"CL_{pair}"], family_of[f"CL_{pair}"] = error, "rates"
    out = {key: float(h.mean()) for key, h in hits.items()}
    for family in ("long", "short", "rates"):
        out[f"any_{family}"] = float(np.any([h for k, h in hits.items() if family_of[k] == family], axis=0).mean())
    judged = np.any([h for k, h in hits.items() if family_of[k] != "rates"], axis=0)
    out["any_long_or_short"] = float(judged.mean())
    out["any_all_counts"] = float(np.any(list(hits.values()), axis=0).mean())
    out["n_false_claims"] = n_false_claims
    return out


def union_of_drops(rule: CountRule, rate: float, n_cells: int) -> float:
    """Exact P(at least one of n_cells drops) when all cells share the reference arm and its rate."""
    region = rule.regions()["DROP"]
    per_reference = region @ binom_pmf(rule.n2, rate)
    return float(binom_pmf(rule.n1, rate) @ (1 - (1 - per_reference) ** n_cells))


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def summary(rates: Sequence[float], points: int) -> dict:
    """Worst-case size and equal-arm behaviour of every planned count rule."""
    out = {}
    for name, rule in planned_rules().items():
        regions = rule.regions()
        size = {}
        for token, null in rule.directional:
            region = regions[token] if null != "greater" else regions[token].T
            size[token] = {
                "any_mix": sup_any_mix(region, rule.margin, points)[0],
                "common_rate": sup_common_rate(region, rule.margin, points)[0],
            }
        out[name] = {
            "runs": [rule.n1, rule.n2],
            "size": size,
            "equal_arms": {str(p): rule.outcome_probs([p] * rule.n_strata, [p] * rule.n_strata) for p in rates},
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="icml_audit power", description=__doc__.splitlines()[0])
    parser.add_argument("--rates", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0])
    parser.add_argument("--points", type=int, default=51, help="grid size for the nuisance rate")
    args = parser.parse_args(argv)
    print(json.dumps(summary(args.rates, args.points), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
