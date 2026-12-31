"""Tests for tools/icml_audit/power.py: closed forms, brute force and limiting cases."""

import itertools
import math

import numpy as np
import pytest

from tools.icml_audit import power as pw


def brute_force_total(rates):
    out = np.zeros(len(rates) + 1)
    for bits in itertools.product((0, 1), repeat=len(rates)):
        out[sum(bits)] += math.prod(p if b else 1 - p for b, p in zip(bits, rates))
    return out


def test_strata_pmf_matches_enumeration():
    rates = (0.2, 0.55, 1.0)
    runs = [p for p in rates for _ in range(3)]
    np.testing.assert_allclose(pw.strata_pmf(3, rates), brute_force_total(runs), atol=1e-14)


def test_binom_pmf_large_n_and_bad_rate():
    pmf = pw.binom_pmf(300, 0.37)
    assert pmf.sum() == pytest.approx(1, abs=1e-12)
    assert pmf @ np.arange(301) == pytest.approx(111, abs=1e-9)
    with pytest.raises(ValueError):
        pw.binom_pmf(3, 1.2)


@pytest.mark.parametrize("n, cuts", [(45, (3, 20)), (18, (-1, 10)), (30, (0, 15)), (12, (-2, 8))])
def test_cuts_are_the_tightest_with_size_alpha(n, cuts):
    assert pw.ni_cuts(n, 0.25, 0.05) == cuts
    pmf = pw.binom_pmf(2 * n, 0.625)
    lo, hi = cuts[0] + n, cuts[1] + n
    assert pmf[: lo + 1].sum() <= 0.05 < pmf[: lo + 2].sum()
    assert pmf[hi:].sum() <= 0.05 < pmf[hi - 1 :].sum()


@pytest.mark.parametrize("rule", pw.planned_rules().values(), ids=lambda r: r.name)
def test_every_count_pair_has_exactly_one_token(rule):
    regions = rule.regions()
    assert (sum(r.astype(int) for r in regions.values()) == 1).all()
    for x1, x2 in [(0, 0), (rule.n1, rule.n2), (rule.n1, 0), (rule.n1 // 2, rule.n2 // 2)]:
        assert regions[rule.token(x1, x2)][x1, x2]
    probs = rule.outcome_probs([0.4] * rule.n_strata, [0.6] * rule.n_strata)
    assert sum(probs.values()) == pytest.approx(1, abs=1e-12)


def test_ni_pass_at_equal_arms_is_closed_form():
    rule = pw.planned_rules()["NI1"]
    for p in (0.3, 0.5, 0.9):
        tie = float((pw.binom_pmf(18, p) ** 2).sum())
        assert rule.outcome_probs([p] * 3, [p] * 3)["PASS"] == pytest.approx((1 - tie) / 2, abs=1e-12)
    assert rule.outcome_probs([1.0] * 3, [1.0] * 3)["PASS"] == 0


def test_supremum_over_mixes_bounds_random_mixes_and_is_attained():
    region = pw.planned_rules()["NI1"].regions()["PASS"]
    sup, _ = pw.sup_any_mix(region, 0.25, 61)
    exact = float(pw.binom_pmf(36, 0.625)[:18].sum())
    assert sup == pytest.approx(exact, abs=1e-10)
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.random(3) ** rng.choice([0.2, 1, 5])
        b = rng.random(3)
        b *= (a.mean() - 0.25) / b.mean()
        if a.mean() < 0.25 or b.max() > 1:
            continue
        assert pw.region_prob(region, pw.strata_pmf(6, a), pw.strata_pmf(6, b)) <= sup + 1e-12


def test_extreme_mixes_beat_random_run_level_mixes_for_weighted_rule():
    region = pw.planned_rules()["ZLEG"].regions()["DROP"]
    sup, _ = pw.sup_any_mix(region, 0.0, 101)
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = rng.random(18), rng.random(9)
        target = min(a.mean(), b.mean())
        a, b = a * target / a.mean(), b * target / b.mean()
        f1 = pw.convolve_all([pw.binom_pmf(1, p) for p in a])
        f2 = pw.convolve_all([pw.binom_pmf(1, p) for p in b])
        assert pw.region_prob(region, f1, f2) <= sup + 1e-3  # 1e-3: grid over the mean


def test_permutation_sup_small_case_by_enumeration():
    region = pw.drop_rule("tiny", 2, 2, 1, floor=1, cut=2, hold=0).regions()["DROP"]
    value, _ = pw.permutation_sup(region, 2)
    best = 0.0
    for data in itertools.product((0, 1), repeat=6):
        strata = [data[:3], data[3:]]
        hits = [
            region[sum(s) - s[i] + sum(t) - t[j], s[i] + t[j]]
            for s, t in [strata]
            for i in range(3)
            for j in range(3)
        ]
        best = max(best, float(np.mean(hits)))
    assert value == pytest.approx(best, abs=1e-12)


@pytest.mark.parametrize("icc", [0.0, 0.1, 0.5, 1.0])
def test_seed_models_have_the_stated_mean_and_correlation(icc):
    p, x = 0.7, np.arange(4)
    for law in (pw.beta_binomial_pmf(3, p, icc), pw.copy_pair_pmf([p] * 3, [0.2] * 3, icc, "same").sum(axis=1)):
        assert law.sum() == pytest.approx(1, abs=1e-12)
        mean = law @ x
        variance = law @ x**2 - mean**2
        assert mean == pytest.approx(3 * p, abs=1e-12)
        assert variance == pytest.approx(3 * p * (1 - p) * (1 + 2 * icc), abs=1e-12)


def test_coupling_signs_and_zero_icc():
    x = np.arange(4)
    for coupling, sign in (("none", 0), ("same", 1), ("opposite", -1)):
        joint = pw.copy_pair_pmf([0.6] * 3, [0.4] * 3, 0.5, coupling)
        cov = x @ joint @ x - (joint.sum(1) @ x) * (joint.sum(0) @ x)
        assert np.sign(round(cov, 12)) == sign
        np.testing.assert_allclose(
            pw.copy_pair_pmf([0.6] * 3, [0.4] * 3, 0.0, coupling),
            np.outer(pw.binom_pmf(3, 0.6), pw.binom_pmf(3, 0.4)),
            atol=1e-14,
        )


def test_paired_law_with_no_coupling_equals_independent_arms():
    rule = pw.planned_rules()["NI1"]
    region = rule.regions()["PASS"]
    paired = pw.region_prob_paired(region, pw.copy_pair_pmf([0.6] * 3, [0.4] * 3, 0.0, "none"), 6)
    assert paired == pytest.approx(rule.outcome_probs([0.6] * 3, [0.4] * 3)["PASS"], abs=1e-12)


def test_worst_dependence_dominates_the_seed_models():
    region = pw.planned_rules()["ZLEG"].regions()["DROP"]
    sup, _ = pw.sup_any_dependence(region, 3, 0.0, 41)
    for icc in (0.0, 0.25, 1.0):
        for p in (0.25, 0.5, 0.75):
            assert pw.region_prob_clustered(region, 3, p, p, icc) <= sup + 1e-12


def test_score_statistic_against_brute_force_restricted_mle():
    n, margin = 12, 0.25
    z = pw.score_statistic(n, n, margin)
    grid = np.linspace(margin, 1, 75001)
    for x1, x2 in [(0, 0), (12, 12), (12, 0), (7, 9), (3, 1), (11, 12), (0, 12)]:
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = [
                (x1, np.log(grid)),
                (n - x1, np.log(1 - grid)),
                (x2, np.log(grid - margin)),
                (n - x2, np.log(1 - grid + margin)),
            ]
            loglik = sum(c * t for c, t in terms if c)
        q = grid[np.nanargmax(loglik)]
        se = math.sqrt((q * (1 - q) + (q - margin) * (1 - q + margin)) / n)
        assert z[x1, x2] == pytest.approx(((x1 - x2) / n - margin) / se, abs=1e-3)


def test_exact_alternatives_control_size_and_pass_at_the_ceiling():
    regions = pw.ni_alternatives(18, 0.25, 0.05, 151)
    for name in ("planned", "score_exact", "newcombe_exact"):
        assert pw.moves_with_rates(regions[name], -1, +1), name
        assert pw.sup_any_mix(regions[name], 0.25, 151)[0] <= 0.05 + 1e-9, name
    assert not regions["planned"][18, 18]
    assert regions["score_exact"][18, 18]


def test_any_mix_calibration_only_removes_outcomes():
    score = pw.score_statistic(45, 45, 0.25)
    common, _ = pw.max_p_region(score, 0.25, 0.05, 61)
    robust = pw.max_p_region_any_mix(score, 0.25, 0.05, 61)
    assert not (robust & ~common).any()
    assert robust[45, 45]


def test_newcombe_published_example():
    # Newcombe (1998), 56/70 against 48/80: 95% interval 0.0524 to 0.3339
    assert pw.newcombe_upper(70, 80, 1.959964)[56, 48] == pytest.approx(0.3339, abs=5e-5)


def test_smallest_n_reports_first_and_stable():
    assert pw.smallest_n(lambda n: {1: 0.9, 2: 0.7, 3: 0.8, 4: 0.9}[n], 0.8, 1, 4) == (1, 3)
    assert pw.smallest_n(lambda n: 0.0, 0.8, 1, 4) == (None, None)


def test_tipping_point_by_hand():
    rule = pw.planned_rules()["C16"]
    assert rule.token(45, 9) == "HOLD"
    tip = pw.tipping_point(rule, 45, 9)
    assert (tip["flips"], tip["to_token"], tip["flips_arm2_only"]) == (1, "INC", 1)
    assert pw.tipping_point(pw.planned_rules()["NI1"], 9, 9)["to_token"] == "PASS"


def test_rank_sum_null_small_case_and_level():
    np.testing.assert_allclose(pw.rank_sum_null(2, 2), np.array([1, 1, 2, 1, 1]) / 6)
    p = pw.rank_sum_pvalues(15, 15)
    pmf = pw.rank_sum_null(15, 15)
    assert pmf.sum() == pytest.approx(1)
    assert pmf[p <= 0.05].sum() <= 0.05
    assert p[0] == pytest.approx(2 / math.comb(30, 15))


def test_holm_simulation_level_and_power():
    rng = np.random.default_rng(3)
    null = pw.simulate_holm_rank_sum(rng, 4000, 15, (0, 0, 0), (1, 1, 1), 0.05)
    assert null["any"] < 0.06
    strong = pw.simulate_holm_rank_sum(rng, 1000, 15, (0, 0, 5), (1, 1, 1), 0.05)
    assert strong["0-2"] == strong["1-2"] == 1.0


def test_familywise_simulation_agrees_with_exact_single_keys():
    rng = np.random.default_rng(4)
    res = pw.simulate_familywise(rng, 40000, 0.5, 0.0, 1.0, 0.0)
    rules = pw.planned_rules()
    for key in ("ZLEG", "ORD16", "LR"):
        rule = rules[key]
        token = rule.directional[0][0]
        exact = rule.outcome_probs([0.5] * 3, [0.5] * 3)[token]
        assert res[key] == pytest.approx(exact, abs=5 * math.sqrt(exact / 40000))
    exact_union = pw.union_of_drops(rules["C16"], 0.5, 7)
    assert res["any_long"] > exact_union - 0.01
    assert res["any_all_counts"] >= max(res["any_long"], res["any_short"], res["any_rates"])


def test_command_line(capsys):
    assert pw.main(["--rates", "0.5", "--points", "5"]) == 0
    assert '"NI16"' in capsys.readouterr().out
