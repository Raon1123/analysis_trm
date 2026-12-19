"""Declarative registry of all ICML 2027 paper figures across Tracks 0, A, and B."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .figures import (
    c1_three_inheritances,
    c2_obs1_identity,
    c4_eps_inversion,
    c5_sudoku_decomp,
    c6_zrank_refutation,
    c7_cg_skeleton,
    fig1_track0_paired_estimands,
    fig1_trackA_scars_and_phases,
    fig1_trackB_trainable_recursion,
)
from .qa import QAReport

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "reports/figures/2026-12-14_icml27-claim-figures"
PAPER_ROOT = REPO_ROOT / "lab/23_reports/11_lab-reports/2026-11-19_icml27-paper"

TRACK_DIRS: dict[str, Path] = {
    "0": PAPER_ROOT / "tex_D29cand_supp-cohorts-exploratory-20261213/figs",
    "A": PAPER_ROOT / "tex_rewriteA_inherited-scars-20261206/figs",
    "B": PAPER_ROOT / "tex_rewriteB_trainable-recursion-20261206/figs",
}


@dataclass(frozen=True)
class FigureSpec:
    fig_id: str
    claim_id: str
    title: str
    tracks: tuple[str, ...]
    status: str  # "ready" | "withheld" | "external"
    size_in: tuple[float, float]
    data_source: str
    renderer: Callable[..., QAReport] | None = None
    external_pdf: Path | None = None
    selftest_script: Path | None = None
    track_sync_targets: tuple[str, ...] = ()  # track keys ("0", "A", "B") that include this PDF


REGISTRY: dict[str, FigureSpec] = {
    "fig1_track0_paired_estimands": FigureSpec(
        fig_id="fig1_track0_paired_estimands",
        claim_id="FIG1-0",
        title="[Track 0 Hero] Paired estimands, 2-task design & live Sudoku proof",
        tracks=("0",),
        status="ready",
        size_in=(12.5, 5.8),
        data_source="Track 0 design + EXP-028 per_run.csv/eval_long.csv (cc27 WITHHELD)",
        renderer=fig1_track0_paired_estimands.render,
    ),
    "fig1_trackA_scars_and_phases": FigureSpec(
        fig_id="fig1_trackA_scars_and_phases",
        claim_id="FIG1-A",
        title="[Track A Hero] Three inheritances, scar S & Phase-IV collapse",
        tracks=("A",),
        status="ready",
        size_in=(12.5, 5.8),
        data_source="Obs. 1 wiring + EXP-028 eval_long.csv (45 runs, judged)",
        renderer=fig1_trackA_scars_and_phases.render,
    ),
    "fig1_trackB_trainable_recursion": FigureSpec(
        fig_id="fig1_trackB_trainable_recursion",
        claim_id="FIG1-B",
        title="[Track B Hero] Three axes unlocking recursion & 4-phase barrier",
        tracks=("B",),
        status="ready",
        size_in=(12.5, 5.8),
        data_source="Exploratory h=1 sigma^k ladder + 4-phase / E7 roadmap",
        renderer=fig1_trackB_trainable_recursion.render,
    ),
    "fig_three_inheritances": FigureSpec(
        fig_id="fig_three_inheritances",
        claim_id="C1",
        title="Three inheritances, cancellation identity & prior-work estimands",
        tracks=("A", "0", "B"),
        status="ready",
        size_in=(6.75, 2.45),
        data_source="Track A 01_intro.tex (tab:prior, Eq. 1-2)",
        renderer=c1_three_inheritances.render,
    ),
    "fig_obs1_identity": FigureSpec(
        fig_id="fig_obs1_identity",
        claim_id="C2",
        title="Observation 1 bitwise identity, (H,P,S) loss shifts & 21-call strip",
        tracks=("A", "0", "B"),
        status="ready",
        size_in=(6.75, 2.55),
        data_source="Track A A_wiring_identity.tex (tab:wiring, §A.2)",
        renderer=c2_obs1_identity.render,
    ),
    "fig_main": FigureSpec(
        fig_id="fig_main",
        claim_id="C3",
        title="Confirmatory sigma^k hard-band reach counts & decision axis D",
        tracks=("0", "A"),
        status="withheld",
        size_in=(6.75, 2.30),
        data_source="cc27 confirmatory cohort (WITHHELD pre-unblinding)",
        external_pdf=TRACK_DIRS["0"] / "fig_main.pdf",
        selftest_script=TRACK_DIRS["0"] / "fig_main.py",
    ),
    "fig_cube": FigureSpec(
        fig_id="fig_cube",
        claim_id="C3",
        title="2x2x2 (H,P,S) factorial localization cube",
        tracks=("0", "A"),
        status="withheld",
        size_in=(3.25, 2.40),
        data_source="cx27/cu27 factorial cohorts (WITHHELD pre-unblinding)",
        external_pdf=TRACK_DIRS["0"] / "fig_cube.pdf",
        selftest_script=TRACK_DIRS["0"] / "fig_cube.py",
    ),
    "fig_eps_inversion": FigureSpec(
        fig_id="fig_eps_inversion",
        claim_id="C4",
        title="E2-CPU exact finite-sample margin inversion eps*_NI(D) & eps*_SUP(D)",
        tracks=("0", "A", "B"),
        status="ready",
        size_in=(6.75, 2.62),
        data_source="Exact Bin(2N, (1+eps)/2) Clopper-Pearson inversion (tab:app-eps)",
        renderer=c4_eps_inversion.render,
    ),
    "fig_sudoku_decomp": FigureSpec(
        fig_id="fig_sudoku_decomp",
        claim_id="C5",
        title="Sudoku-Extreme (EXP-028) trajectories, Phase-IV retention & segments",
        tracks=("A", "0", "B"),
        status="ready",
        size_in=(6.75, 2.18),
        data_source="reports/figures/2026-12-01_exp028-sudoku/{eval_long,per_run}.csv",
        renderer=c5_sudoku_decomp.render,
        track_sync_targets=("A",),
    ),
    "fig_phases": FigureSpec(
        fig_id="fig_phases",
        claim_id="C6",
        title="Exploratory h=1 sigma^k 4-phase trajectories",
        tracks=("A", "B", "0"),
        status="external",
        size_in=(6.75, 3.65),
        data_source="tex_D29cand.../figs/data/fig_phases*.json (exploratory EXP-015/016)",
        external_pdf=TRACK_DIRS["0"] / "fig_phases.pdf",
    ),
    "fig_zrank_refutation": FigureSpec(
        fig_id="fig_zrank_refutation",
        claim_id="C6",
        title="Carried-state effective rank across regimes (compression refutation)",
        tracks=("A", "B", "0"),
        status="ready",
        size_in=(6.75, 2.52),
        data_source="Track A B_phases_rank.tex (tab:zrank, 512 probe ex., EMA)",
        renderer=c6_zrank_refutation.render,
    ),
    "fig_cg_skeleton": FigureSpec(
        fig_id="fig_cg_skeleton",
        claim_id="C7",
        title="Exploratory (C, G) design plane & injection/block/budget contrasts",
        tracks=("B",),
        status="ready",
        size_in=(6.75, 2.48),
        data_source="2026-12-01_ablation-skeleton-summary.md & SYNTHESIS.md",
        renderer=c7_cg_skeleton.render,
        track_sync_targets=("B",),
    ),
}


def filter_registry(*, ids: list[str] | None = None, track: str | None = None, buildable_only: bool = False) -> list[FigureSpec]:
    specs = list(REGISTRY.values())
    if ids:
        unknown = [i for i in ids if i not in REGISTRY]
        if unknown:
            raise KeyError(f"Unknown figure ID(s): {unknown}. Available: {list(REGISTRY)}")
        specs = [REGISTRY[i] for i in ids]
    if track:
        t = track.upper()
        specs = [s for s in specs if t in s.tracks]
    if buildable_only:
        specs = [s for s in specs if s.renderer is not None]
    return specs
