"""Tests for the bundle checker: rules by hand, clean bundles stay clean, planted faults are found."""

import itertools
import json
import math
import random

import numpy as np
import pytest

from tools.icml_audit import bundle_claims as bc
from tools.icml_audit import bundle_data as bdata
from tools.icml_audit import bundle_design as bd
from tools.icml_audit import bundle_groups as bg
from tools.icml_audit import bundle_shared as bsh
from tools.icml_audit import bundle_sim as bs
from tools.icml_audit import check_bundle as cb


def normal_p(problems):
    """Fast stand-in for the 200000-shuffle test (same rank sums, normal approximation)."""
    out = []
    for ranks, n1 in problems:
        n, mu = len(ranks), n1 * (len(ranks) + 1) / 2
        sd = math.sqrt(sum((x - (n + 1) / 2) ** 2 for x in ranks) / (n - 1) * n1 * (n - n1) / n)
        out.append((int(math.erfc(abs(sum(ranks[:n1]) - mu) / sd / math.sqrt(2)) * 200000) + 1) / 200001)
    return tuple(out)


@pytest.fixture(autouse=True)
def fast_p(monkeypatch):
    monkeypatch.setattr(bc, "shuffle_p", normal_p)


@pytest.fixture(scope="module")
def clean():
    mp = pytest.MonkeyPatch()
    mp.setattr(bc, "shuffle_p", normal_p)
    try:
        return bs.simulate(100)
    finally:
        mp.undo()


def errors(bundle, path):
    return [f for f in cb.check_bundle(bundle.write(path)) if f["severity"] == "error"]


# ------------------------------------------------------------------ rules
def test_design_counts():
    by = {c: sum(n.startswith(c) for n in bd.ALL_RUNS) for c in ("cc27", "cx27", "cu27", "sd27")}
    assert by == {"cc27": 147, "cx27": 81, "cu27": 54, "sd27": 45}
    assert sorted(bd.launch_order()) == sorted(bd.ALL_RUNS)


def test_ni_and_drop_tokens_at_the_cuts():
    assert bc.ni_token(3, 3, 20, True, True) == "NI-PASS"
    assert bc.ni_token(3, 3, 20, False, True) == "NI-PASS-TRAINFAIL"
    assert bc.ni_token(4, 3, 20, True, True) == "NI-INC"
    assert bc.ni_token(20, 3, 20, False, True) == "TRM-SUP"
    assert bc.ni_token(20, 3, 20, True, False) == "TRM-SUP-TRAINFAIL"
    c16 = lambda ref, d, ok=True: bc.drop_token("C16", ref, d, 15, 15, 2, "HOLD", ok)  # noqa: E731
    assert [c16(14, 14), c16(15, 15), c16(40, 14), c16(40, 2), c16(40, 3), c16(40, 15, False)] == [
        "C16-FLOOR", "C16-DROP", "C16-INC", "C16-HOLD", "C16-INC", "C16-DROP-TRAINFAIL"]


def test_sched_actv_lr_tokens():
    assert bc.sched_token(6, 6, 0, False) == "S-FLOOR"
    assert bc.sched_token(18, 7, 2, True) == "S-DROP"
    assert bc.sched_token(18, 7, 3, False) == "S-DROP-TRAINFAIL"
    assert bc.sched_token(18, 1, 3, False) == "S-HOLD"
    assert bc.sched_token(18, 2, 1, True) == "S-INC-TRAINFAIL"
    assert bc.actv_token(2, 2, True, True) == bc.actv_token(9, 5, True, True) == "ACTV-BOUND"
    assert bc.actv_token(9, 4, True, False) == "ACTV-LOOPED-HIGHER-TRAINFAIL"
    assert bc.actv_token(0, 5, True, False) == "ACTV-SINGLEZ-HIGHER"
    assert bc.actv_token(4, 3, True, True) == "ACTV-NODIFF"
    assert [bc.lr_token(5, 4), bc.lr_token(4, 5), bc.lr_token(4, 4)] == ["L-CEIL", "L-RESCUE", "L-NORESCUE-CENSORED"]


def cells(drop=(), **other):
    return {c: "C1-DROP" if c in drop else other.get(c, "C1-HOLD") for c in bd.CELLS}


def test_reading_first_match():
    f = lambda *sets: frozenset(map(frozenset, sets))  # noqa: E731
    everything = ("H", "HS", "HP", "HPS")
    assert bc.reading(cells(everything, S="C1-FLOOR"))[0] == "FLOOR"
    assert bc.reading(cells(everything, S="C1-DROP-TRAINFAIL"))[0] == "VOID"
    assert bc.reading(cells(everything, S="C1-INC"))[0] == "NOID-INC"
    assert bc.reading(cells())[0] == "NODROP"
    assert bc.reading(cells(("H",)))[0] == "NONMONO"
    assert bc.reading(cells(everything)) == ("MAIN", f("H"))
    assert bc.reading(cells(("HS", "HPS"))) == ("INT", f("HS"))
    assert bc.reading(cells(("HP", "HS", "PS", "HPS"))) == ("INT-ANY2", f("HP", "HS", "PS"))
    assert bc.reading(cells((*everything, "PS"))) == ("MIX", f("H", "PS"))
    assert bc.reading_matches("RD1-MIX:PS|H", "RD1", "MIX", f("H", "PS"))
    assert not bc.reading_matches("RD1-MAIN:H", "RD1", "MIX", f("H", "PS"))


def test_median_with_censoring():
    assert bc.median_step([10, 20, None]) == 20
    assert bc.median_step([10, 20, None, None]) == "> 122050"
    assert bc.median_step([10, 20, 31, None]) == 25.5


def test_holm_and_midranks():
    p = bc.holm({"a": 0.04, "b": 0.01, "c": 0.03})
    assert p == pytest.approx({"b": 0.03, "c": 0.06, "a": 0.06})
    assert bc.midranks([3, 1, 3, 2]) == (3.5, 1, 3.5, 2)


def test_shuffle_p_is_close_to_enumeration(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(bc, "SHUFFLES", 20000)
    ranks = (1.0, 2.0, 4.0, 3.0, 5.0, 6.0, 7.0)
    dev = [abs(sum(c) - 12) for c in itertools.combinations(ranks, 3)]
    exact = np.mean([d >= abs(sum(ranks[:3]) - 12) for d in dev])
    assert bc.shuffle_p.__wrapped__(((ranks, 3),))[0] == pytest.approx(exact, abs=0.01)


def test_orders_and_powers_against_brute_force():
    perms = np.array(list(itertools.permutations(range(6))))
    got = bdata.orders(perms)
    for p, o in list(zip(perms.tolist(), got))[::37]:
        x, t = p, 1
        while x != list(range(6)):
            x, t = [p[i] for i in x], t + 1
        assert t == o
    assert dict(zip(*np.unique(got, return_counts=True))) == {
        o: c for o, c in sorted(bdata.order_counts(6).items())}
    p = random.Random(1).sample(range(6), 6)
    twice = [p[p[i]] for i in range(6)]
    assert bdata.compose_power(np.array([p]), 2)[0].tolist() == twice


def test_group_probabilities_against_enumeration():
    exact = sum(math.comb(9, k) * 0.2 ** k * 0.8 ** (9 - k) for k in range(8, 10))
    assert bg.binom_upper(8, 9, 0.2) >= math.log10(exact)  # a bound, never below the true value
    assert bg.binom_upper(9, 9, 0.2) == pytest.approx(9 * math.log10(0.2))
    draws = list(itertools.combinations(range(8), 3))
    exact = np.mean([sum(i < 4 for i in d) >= 2 for d in draws])
    assert 10 ** bg.runs_upper(2, 3, 4, 8) == pytest.approx(exact)


def test_true_averages_are_never_excluded():
    rng = np.random.default_rng(3)
    x = np.where(rng.random((200, 25)) < 0.5, 512, rng.integers(0, 513, (200, 25))).astype(float)
    assert bg._could_be_average(x, 512)["mean of the last 3 evaluations"].mean() < 0.05
    for w in (2, 3, 4, 5):
        pad = np.concatenate([np.repeat(x[:, :1], w - 1, axis=1), x], axis=1)
        y = np.round(np.lib.stride_tricks.sliding_window_view(pad, w, axis=1).mean(2))
        assert bg._could_be_average(y, 512)[f"mean of the last {w} evaluations"].all()
    y = np.round(np.cumsum(x, axis=1) / np.arange(1, 26))
    assert bg._could_be_average(y, 512)["mean of all evaluations so far"].all()


def test_cycle_types_cover_the_group():
    table = bdata.type_table(7)
    assert sum(size for size, *_ in table.values()) == math.factorial(7)
    perms = np.array([random.Random(i).sample(range(7), 7) for i in range(300)])
    codes, _ = bdata.cycle_types(perms)
    assert [table[c][1] for c in codes.tolist()] == bdata.orders(perms).tolist()


def test_isolated_pair_needs_a_gap():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(10, 500, (60, 12)), axis=1).round()
    find = lambda: bsh.find_shared(x, (6, 12), 3, 505, 20, 0.5)  # noqa: E731
    assert not [e for e in find().values() if e["verdict"] == "error"]
    x[7, 3:] = x[41, 3:]
    assert [p for p, e in find().items() if e["verdict"] == "error"] == [(7, 41)]


def test_job_with_broken_continuation_is_two_commands():
    text = bd.job_text(bd.ARMS["R1:TRM"], 5, 21)
    assert len(bd.split_commands(text)) == 1
    assert len(bd.split_commands(text.replace("\\\n    seed", "\n    seed"))) == 2


# ------------------------------------------------------------------ whole bundles
@pytest.mark.parametrize("seed", [100, 3, 202])
def test_clean_bundles_have_no_errors(seed, tmp_path):
    assert errors(bs.simulate(seed), tmp_path) == []


@pytest.mark.parametrize("name, check", [
    ("claim_mean_digit", "claims"), ("claim_run_left_out", "claims"), ("claim_p_uncorrected", "claims"),
    ("claim_definition_one_sided", "claims"), ("log_copied_run", "copied_curve"),
    ("log_copied_with_more_noise", "copied_curve"), ("log_resumed_from_other_run", "copied_curve"),
    ("log_copied_across_cohorts_with_noise", "copied_curve"), ("sd_resumed_from_other_run", "copied_curve"),
    ("group_stale_every_third", "group_transform"), ("group_coarser", "group_transform"),
    ("sd_group_running_maximum", "group_transform"),
    ("derived_mean_of_two", "derived_curve"), ("sd_derived_mean_of_two", "derived_curve"),
    ("group_even_from_neighbours", "group_transform"), ("data_even_only", "data_parity"),
    ("data_test_translated_from_train", "data_translated_split"), ("data_rows_by_order", "data_row_order"),
    ("data_neighbour_constraint", "data_pair_distribution"), ("data_extra_file", "data_file"),
    ("log_reversed", "curve_shape"),
    ("log_arms_relabelled_with_names", "identity"), ("log_run_missing", "registered_once"),
    ("log_one_value_edited", "curve_values"), ("log_curve_edited_columns_not", "derived_columns"),
    ("log_test_train_swapped", "curve_shape"), ("sd_y_not_last", "cross_file"), ("sd_steps_out_of_order", "eval_grid"),
    ("data_label_wrong_power", "data_labels"), ("data_split_overlap", "data_overlap"),
    ("data_low_order", "data_order_filter"), ("data_filter_of_other_k", "data_order_distribution"),
    ("job_skip_period", "job_field"), ("job_space_after_backslash", "job_field"), ("meta_seed_range", "meta"),
])
def test_planted_fault_is_reported(name, check, clean, tmp_path):
    b = clean.copy()
    # a fault may not apply to the run it draws (None): draw again
    assert any(bs.FAULTS[name](b, np.random.default_rng(s)) is not None for s in range(5, 25))
    assert check in {f["check"] for f in errors(b, tmp_path)}


def test_command_line(clean, tmp_path, capsys):
    root = clean.write(tmp_path / "b")
    assert cb.main([str(root), "--json"]) == 0
    json.loads(capsys.readouterr().out)
    (root / "claims.json").write_text("{")
    assert cb.main([str(root), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)[0]["check"] == "checker_failure"
    assert cb.main([str(tmp_path / "absent")]) == 2


def test_empty_folder_is_reported_not_raised(tmp_path):
    assert any(f["check"] == "log_file" for f in cb.check_bundle(tmp_path))
