"""Unit, CLI, and smoke tests for tools/icml_figs (ICML 2027 unified figure package)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from tools.icml_figs.cli import main as cli_main
from tools.icml_figs.qa import audit_figure
from tools.icml_figs.registry import REGISTRY, filter_registry
from tools.icml_figs.style import (
    ARM_COLORS,
    COL_W,
    FS_MIN,
    TEXT_W,
    apply_icml_style,
    exact_margin_inversion,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_style_rcparams_and_okabe_ito():
    apply_icml_style()
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42
    assert plt.rcParams["axes.spines.top"] is False
    assert plt.rcParams["axes.spines.right"] is False
    assert ARM_COLORS["TRM"] == "#0072B2"
    assert ARM_COLORS["LT-g7"] == "#D55E00"
    assert ARM_COLORS["TRM-1z"] == "#009E73"


def test_registry_completeness_and_filtering():
    assert len(REGISTRY) == 12
    buildable = filter_registry(buildable_only=True)
    assert {s.fig_id for s in buildable} == {
        "fig1_track0_paired_estimands",
        "fig1_trackA_scars_and_phases",
        "fig1_trackB_trainable_recursion",
        "fig_three_inheritances",
        "fig_obs1_identity",
        "fig_eps_inversion",
        "fig_sudoku_decomp",
        "fig_zrank_refutation",
        "fig_cg_skeleton",
    }
    track_b = filter_registry(track="B", buildable_only=True)
    assert "fig_cg_skeleton" in {s.fig_id for s in track_b}
    with pytest.raises(KeyError):
        filter_registry(ids=["nonexistent_fig"])


def test_qa_catches_font_floor_width_and_banned_words():
    apply_icml_style()
    fig, ax = plt.subplots(figsize=(4.5, 2.0))
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 0.5, "equal-compute matched model", fontsize=6.0)
    rep = audit_figure(fig, "bad_fig", fs_min=FS_MIN)
    plt.close(fig)

    assert not rep.passed
    joined = "\n".join(rep.violations)
    assert "width 4.500 in" in joined
    assert "font 6.00pt < 7.0pt" in joined
    assert "banned term 'matched'" in joined
    assert "banned term 'equal-compute'" in joined


def test_qa_catches_canvas_overflow():
    apply_icml_style()
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.plot([0, 1], [0, 1])
    fig.text(0.98, 0.5, "Text way past right edge of figure canvas", fontsize=8.0, ha="left")
    rep = audit_figure(fig, "overflow_fig", fs_min=FS_MIN)
    plt.close(fig)

    assert not rep.passed
    assert any("overflow" in v for v in rep.violations)


@pytest.mark.parametrize(
    "n,d,expected_sup,expected_ni",
    [
        # h=16 (N=45) exact entries from C_prereg_disclosures.tex tab:app-eps
        (45, -10, -0.3948, -0.0384),
        (45, -5, -0.2897, 0.0731),
        (45, 0, -0.1825, 0.1825),
        (45, 3, -0.1171, 0.2471),
        (45, 4, -0.0951, 0.2684),
        (45, 10, 0.0384, 0.3948),
        (45, 19, 0.2449, 0.5781),
        (45, 20, 0.2683, 0.5979),
        # h=1 (N=18) exact entries from C_prereg_disclosures.tex tab:app-eps
        (18, -6, -0.5902, -0.0332),
        (18, -3, -0.4456, 0.1338),
        (18, -1, -0.3449, 0.2410),
        (18, 0, -0.2934, 0.2934),
        (18, 3, -0.1338, 0.4456),
        (18, 6, 0.0332, 0.5902),
        (18, 9, 0.2086, 0.7258),
        (18, 10, 0.2693, 0.7687),
    ],
)
def test_exact_margin_inversion_matches_paper_table(n, d, expected_sup, expected_ni):
    eps_sup, eps_ni = exact_margin_inversion(d, n, alpha_one_sided=0.05)
    assert round(eps_sup, 4) == expected_sup
    assert round(eps_ni, 4) == expected_ni


def test_cli_list_and_build_all_to_tmp(tmp_path: Path, capsys):
    rc_list = cli_main(["list"])
    assert rc_list == 0
    out_text = capsys.readouterr().out
    assert "fig_three_inheritances" in out_text
    assert "fig_sudoku_decomp" in out_text
    assert "fig_cg_skeleton" in out_text

    rc_build = cli_main(["build", "--all", "--out-dir", str(tmp_path), "--no-png"])
    assert rc_build == 0
    for spec in filter_registry(buildable_only=True):
        pdf = tmp_path / f"{spec.fig_id}.pdf"
        receipt = tmp_path / f"{spec.fig_id}.qa.json"
        assert pdf.exists() and pdf.stat().st_size > 0
        assert receipt.exists()
    assert (tmp_path / "qa_manifest.json").exists()

    showcase_pdf = tmp_path / "showcase.pdf"
    rc_show = cli_main(["showcase", "--out-pdf", str(showcase_pdf)])
    assert rc_show == 0
    assert showcase_pdf.exists() and showcase_pdf.stat().st_size > 0


@pytest.mark.parametrize(
    "rel_script,expected_h",
    [
        (
            "lab/23_reports/11_lab-reports/2026-11-19_icml27-paper/"
            "tex_rewriteA_inherited-scars-20261206/figs/fig_sudoku_decomp.py",
            2.18,
        ),
        (
            "lab/23_reports/11_lab-reports/2026-11-19_icml27-paper/"
            "tex_rewriteB_trainable-recursion-20261206/make_fig_cg.py",
            2.48,
        ),
    ],
)
def test_track_thin_wrappers_delegate_and_pass_qa(tmp_path: Path, rel_script: str, expected_h: float):
    script = REPO_ROOT / rel_script
    if not script.exists():
        pytest.skip(f"{script} not present")
    spec = importlib.util.spec_from_file_location("wrapper_test", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_pdf = tmp_path / "wrapped.pdf"
    rep = mod.render(out_pdf, preview_png=False, write_receipt=False)
    assert rep.passed, rep.violations
    assert rep.width_in == pytest.approx(TEXT_W, abs=0.01)
    assert rep.height_in == pytest.approx(expected_h, abs=0.01)
    assert rep.min_font_pt is not None and rep.min_font_pt >= FS_MIN
