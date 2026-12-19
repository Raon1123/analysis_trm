"""Claim C5: Sudoku-Extreme (EXP-028, h=16, 15 seeds/arm) Phase-IV retention decomposition.

Canonical unified implementation replacing duplicated rcParams/QA logic in Track A's
`tex_rewriteA.../figs/fig_sudoku_decomp.py`. Preserves exact print size 6.75 x 2.18 in
so Track A's verified 8.0p body layout stays untouched.

Data source: `reports/figures/2026-12-01_exp028-sudoku/{eval_long.csv, per_run.csv}`.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from ..qa import QAReport
from ..style import (
    ARM_COLORS,
    ARM_MARKERS,
    FS_MIN,
    GRID_LIGHT,
    INK,
    TEXT_W,
    apply_icml_style,
    finalize_figure,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = REPO_ROOT / "reports/figures/2026-12-01_exp028-sudoku"

FIG_H: float = 2.18
ARM_MAP = {"trm": "TRM", "g7": "LT-g7", "noz": "TRM-1z"}
ARM_ORDER_SUDOKU = ["LT-g7", "TRM", "TRM-1z"]


def _load_sudoku_data(data_root: Path):
    by_run: dict[str, list[tuple[int, float]]] = defaultdict(list)
    run_arm: dict[str, str] = {}
    with open(data_root / "eval_long.csv", newline="") as f:
        for row in csv.DictReader(f):
            r = row["run"].strip()
            a = ARM_MAP[row["arm"].strip()]
            by_run[r].append((int(row["step"]), float(row["test_exact"])))
            run_arm[r] = a

    for r in by_run:
        by_run[r].sort(key=lambda x: x[0])

    per_run: dict[str, dict] = {}
    with open(data_root / "per_run.csv", newline="") as f:
        for row in csv.DictReader(f):
            r = row["run"].strip()
            a = ARM_MAP[row["arm"].strip()]
            peak_val = max(v for _, v in by_run[r])
            final_val = float(row["final_test_exact"])
            per_run[r] = {
                "arm": a,
                "seed": int(row["seed"]),
                "peak": peak_val,
                "final": final_val,
                "drop": peak_val - final_val,
                "steps": float(row["mean_train_steps"]),
            }
    return by_run, run_arm, per_run


def render(
    out_pdf: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    preview_png: bool = True,
    write_receipt: bool = True,
) -> QAReport:
    apply_icml_style()
    by_run, run_arm, per_run = _load_sudoku_data(data_root)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(TEXT_W, FIG_H),
        gridspec_kw={"width_ratios": [1.28, 1.02, 1.05], "wspace": 0.34},
    )
    fig.subplots_adjust(left=0.068, right=0.992, bottom=0.205, top=0.865)

    # Panel (a): 10-eval trajectories
    ax = axes[0]
    steps_k = sorted({s / 1000.0 for pts in by_run.values() for s, _ in pts})
    for a in ["TRM", "LT-g7", "TRM-1z"]:
        col = ARM_COLORS[a]
        arm_runs = [r for r, arm in run_arm.items() if arm == a]
        for r in arm_runs:
            xs = [s / 1000.0 for s, _ in by_run[r]]
            ys = [v for _, v in by_run[r]]
            ax.plot(xs, ys, color=col, alpha=0.24, lw=0.6, zorder=2)
        med_y = [
            statistics.median(v for r in arm_runs for s, v in by_run[r] if abs(s / 1000.0 - sk) < 1e-6)
            for sk in steps_k
        ]
        ax.plot(steps_k, med_y, color=col, lw=1.7, marker=ARM_MARKERS[a], ms=2.6, label=a, zorder=4)
    ax.set_title("(a) Held-out accuracy over training", pad=5)
    ax.set_xlabel("Training step (thousands)")
    ax.set_ylabel("Held-out puzzle exactness")
    ax.set_xlim(4.0, 67.5)
    ax.set_ylim(0.0, 0.88)
    ax.set_xticks([13.0, 26.0, 39.1, 52.1, 65.1])
    ax.set_xticklabels(["13", "26", "39", "52", "65.1"])
    ax.grid(axis="y", color=GRID_LIGHT, lw=0.4, zorder=0)
    ax.legend(loc="lower right", fontsize=FS_MIN, handlelength=1.4, labelspacing=0.25)

    # Panel (b): Peak -> Final paired retention slopegraph per arm
    ax = axes[1]
    base_x = {"LT-g7": 0.0, "TRM": 1.15, "TRM-1z": 2.30}
    dx = 0.36
    xtick_pos, xtick_lbl = [], []
    for a in ARM_ORDER_SUDOKU:
        col = ARM_COLORS[a]
        bx = base_x[a]
        runs_a = sorted((d for d in per_run.values() if d["arm"] == a), key=lambda d: d["seed"])
        for d in runs_a:
            ax.plot([bx, bx + dx], [d["peak"], d["final"]], color=col, alpha=0.35, lw=0.7, zorder=2)
            ax.scatter([bx], [d["peak"]], color=col, s=8, alpha=0.55, edgecolors="none", zorder=3)
            ax.scatter([bx + dx], [d["final"]], color=col, s=9, alpha=0.75, edgecolors="none", zorder=3)
        mp = statistics.median(d["peak"] for d in runs_a)
        mf = statistics.median(d["final"] for d in runs_a)
        ax.plot([bx - 0.08, bx + 0.08], [mp, mp], color=INK, lw=1.6, zorder=5)
        ax.plot([bx + dx - 0.08, bx + dx + 0.08], [mf, mf], color=INK, lw=1.6, zorder=5)
        xtick_pos.append(bx + dx / 2.0)
        xtick_lbl.append(a)
    ax.set_title("(b) Peak to final retention", pad=5)
    ax.set_ylabel("Peak (left) vs. final Y (right)")
    ax.set_xlim(-0.25, 2.95)
    ax.set_ylim(0.08, 0.88)
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_lbl)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.grid(axis="y", color=GRID_LIGHT, lw=0.4, zorder=0)
    ax.text(
        2.30 + dx / 2.0, 0.105, "15/15 drop >0.10",
        ha="center", va="bottom", fontsize=FS_MIN, color=ARM_COLORS["TRM-1z"],
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=6,
    )

    # Panel (c): Final Y vs mean training supervision segments
    ax = axes[2]
    for a in ARM_ORDER_SUDOKU:
        col = ARM_COLORS[a]
        mk = ARM_MARKERS[a]
        runs_a = [d for d in per_run.values() if d["arm"] == a]
        xs = [d["steps"] for d in runs_a]
        ys = [d["final"] for d in runs_a]
        ax.scatter(xs, ys, color=col, marker=mk, s=18, alpha=0.72,
                   edgecolors="white", linewidths=0.3, label=a, zorder=3)
        ax.scatter([statistics.median(xs)], [statistics.median(ys)],
                   color=col, marker=mk, s=44, edgecolors=INK, linewidths=0.8, zorder=5)
    ax.set_title("(c) Final Y vs. training segments", pad=5)
    ax.set_xlabel("Mean training segments (h <= 16)")
    ax.set_ylabel("Registered final Y")
    ax.set_xlim(4.3, 11.5)
    ax.set_ylim(0.15, 0.88)
    ax.set_xticks([5, 7, 9, 11])
    ax.grid(axis="both", color=GRID_LIGHT, lw=0.4, zorder=0)

    return finalize_figure(fig, out_pdf, preview_png=preview_png, write_receipt=write_receipt, strict=True)
