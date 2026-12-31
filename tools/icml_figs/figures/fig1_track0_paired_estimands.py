"""Track 0 (D23cand) Figure 1: Paired Estimands, Two-Task Pre-Specified Design, & Live Sudoku Proof.

Spacious standalone PDF edition (12.5 x 5.8 in, 8.5–13.5 pt typography, LaTeX math symbols).
Visual thesis for *In-Architecture Ablation Credit vs. Advantage over a Separately Designed
Single-State Model*:
  - Panel (a): Why one reference is not enough — Gamma_in (credit) vs Gamma_x (advantage),
    exact TRM cancellation, and the h=1 bitwise (H, P, S) factorization.
  - Panel (b): Visual two-task pre-specified confirmatory matrix with proportional run-count
    bars, RQ1–RQ4 mapping, and explicit WITHHELD vs JUDGED governance badges.
  - Panel (c): Live confirmatory evidence on Task 2 (EXP-028, 15 seeds/arm) showing all 45
    individual seeds, registered final medians, descriptive peak medians (incl. 0/15 drops in TRM),
    and directional brackets for Gamma_x, Gamma_in, and Gamma_in - Gamma_x.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..qa import QAReport
from ..style import (
    ARM_COLORS,
    ARM_MARKERS,
    GRID_LIGHT,
    INK,
    INK_MUTED,
    apply_spacious_style,
    finalize_figure,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = REPO_ROOT / "reports/figures/2026-12-01_exp028-sudoku"
ARM_MAP = {"trm": "TRM", "g7": "LT-g7", "noz": "TRM-1z"}

FIG_SIZE = (12.5, 5.8)


def _load_sudoku_summary(data_root: Path):
    by_run: dict[str, list[float]] = defaultdict(list)
    with open(data_root / "eval_long.csv", newline="") as f:
        for row in csv.DictReader(f):
            by_run[row["run"].strip()].append(float(row["test_exact"]))

    finals: dict[str, list[float]] = {"LT-g7": [], "TRM": [], "TRM-1z": []}
    peaks: dict[str, list[float]] = {"LT-g7": [], "TRM": [], "TRM-1z": []}
    with open(data_root / "per_run.csv", newline="") as f:
        for row in csv.DictReader(f):
            r = row["run"].strip()
            arm = ARM_MAP[row["arm"].strip()]
            finals[arm].append(float(row["final_test_exact"]))
            peaks[arm].append(max(by_run[r]))
    return finals, peaks


def build_figure(*, data_root: Path = DEFAULT_DATA_ROOT) -> Figure:
    apply_spacious_style()
    finals, peaks = _load_sudoku_summary(data_root)

    fig = plt.figure(figsize=FIG_SIZE)
    fig.suptitle(
        "Track 0 (D23cand): In-Architecture Ablation Credit vs. Standalone Single-State Advantage",
        x=0.02, y=0.965, ha="left", fontsize=13.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.02, 0.915,
        "Takeaway: An in-architecture ablation drop does not equal an advantage over a separately designed single-state model — TRM cancels from their difference.",
        ha="left", fontsize=10.2, color=INK_MUTED,
    )

    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.08, 1.08, 1.24],
        left=0.015, right=0.985, bottom=0.125, top=0.83, wspace=0.25,
    )

    # ------------------------------------------------------------------
    # Panel (a): Paired Estimands & TRM Cancellation Identity
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10)
    ax_a.axis("off")
    ax_a.set_title("(a) Paired estimands & TRM cancellation", loc="left", pad=8, fontsize=11.8)

    ax_a.add_patch(mpatches.FancyBboxPatch(
        (0.15, 8.68), 9.7, 1.12, boxstyle="round,pad=0.14",
        facecolor="#f4f4f2", edgecolor="#cccccc", lw=0.9, zorder=1,
    ))
    ax_a.text(
        5.0, 9.24,
        r"Shared: $C = 42$ layers, $G = 14$ grad, 1 recipe",
        ha="center", va="center", fontsize=9.1, color=INK, fontweight="bold",
    )

    # Narrower bottom boxes (w=4.05) give clean visible shaft for horizontal <-> arrow
    nodes = [
        (5.0, 7.15, 7.2, 1.22, ARM_COLORS["TRM"], r"TRM (two latent states: $z_H, z_L$)", "#eef6fc"),
        (2.18, 3.25, 4.05, 1.48, ARM_COLORS["TRM-1z"], "TRM-1z\n(retrained ablation)", "#edf8f3"),
        (7.82, 3.25, 4.05, 1.48, ARM_COLORS["LT-g7"], "LT-g7\n(separate 1-state)", "#fef3ea"),
    ]
    for cx, cy, w, h, col, lbl, fc in nodes:
        ax_a.add_patch(mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.12",
            facecolor=fc, edgecolor=col, lw=1.6, zorder=3,
        ))
        ax_a.text(cx, cy, lbl, ha="center", va="center", fontsize=9.1,
                  fontweight="bold", color=col, linespacing=1.18, zorder=4)

    ax_a.annotate("", xy=(2.55, 4.12), xytext=(4.25, 6.40),
                  arrowprops=dict(arrowstyle="<->", lw=1.6, color=ARM_COLORS["TRM-1z"]))
    ax_a.text(1.55, 5.55, "In-arch credit\n" + r"$\Gamma_{\mathrm{in}} = R_{\mathrm{TRM}} - R_{\mathrm{1z}}$",
              ha="center", va="center", fontsize=9.1, fontweight="bold", color=ARM_COLORS["TRM-1z"], linespacing=1.18)

    ax_a.annotate("", xy=(7.45, 4.12), xytext=(5.75, 6.40),
                  arrowprops=dict(arrowstyle="<->", lw=1.6, color=ARM_COLORS["LT-g7"]))
    ax_a.text(8.45, 5.55, "Standalone adv.\n" + r"$\Gamma_{\times} = R_{\mathrm{TRM}} - R_{\mathrm{g7}}$",
              ha="center", va="center", fontsize=9.1, fontweight="bold", color=ARM_COLORS["LT-g7"], linespacing=1.18)

    # Clean horizontal shaft between TRM-1z (right edge ~4.32) and LT-g7 (left edge ~5.68)
    ax_a.annotate("", xy=(5.62, 3.25), xytext=(4.38, 3.25),
                  arrowprops=dict(arrowstyle="<->", lw=1.45, color=INK, mutation_scale=11))

    ax_a.add_patch(mpatches.FancyBboxPatch(
        (0.15, 0.20), 9.7, 2.02, boxstyle="round,pad=0.14",
        facecolor="#fffdf7", edgecolor=INK, lw=1.1, zorder=2,
    ))
    ax_a.text(5.0, 1.65, r"$\Gamma_{\mathrm{in}} - \Gamma_{\times} = R_{\mathrm{LT\text{-}g7}} - R_{\mathrm{TRM\text{-}1z}}$",
              ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK)
    ax_a.text(
        5.0, 0.76,
        r"At $h=1$, CPU eager bitwise equal up to $(H, P, S)$;" + "\n"
        + r"only $S$ (skipped $x$) comes from the excised $z_H$ update.",
        ha="center", va="center", fontsize=8.8, color=INK_MUTED, linespacing=1.22,
    )

    # ------------------------------------------------------------------
    # Panel (b): Visual Two-Task Pre-Specified Experimental Matrix
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 10)
    ax_b.axis("off")
    ax_b.set_title("(b) Pre-specified two-task experimental matrix", loc="left", pad=8, fontsize=11.8)

    # Task 1 container (WITHHELD)
    ax_b.add_patch(mpatches.FancyBboxPatch(
        (0.12, 4.15), 9.76, 5.65, boxstyle="round,pad=0.14",
        facecolor="#f8f8f6", edgecolor="#888888", lw=1.1, ls="--", zorder=1,
    ))
    ax_b.text(0.42, 9.32, r"Task 1: Permutation powers $\sigma^k$ ($K_F=\{5,6,7\}$)",
              ha="left", va="center", fontsize=9.1, fontweight="bold", color=INK)
    ax_b.text(9.58, 8.64, "PRE-SPECIFIED · WITHHELD", ha="right", va="center", fontsize=8.0,
              fontweight="bold", color="#555555",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="#e4e4e0", edgecolor="#999999", lw=0.6))

    # Proportional run-count rows inside Task 1 (max bar = 129 runs -> width 3.35)
    t1_rows = [
        (7.42, "RQ1 Advantage", r"NI16, NI1 (Hoeffding, $\epsilon^*$)", 126, "126 runs", "#888888"),
        (6.02, "RQ2 Credit", "ZLEG / ZLEG16 + ORD*", 18, "18* runs", "#9a9a9a"),
        (4.62, "RQ3 Localize", r"$2{\times}2{\times}2$ $(H,P,S)$ U1, XF, R3", 129, "129 runs", "#777777"),
    ]
    max_runs = 130.0
    for y0, rq, detail, n_runs, n_lbl, bar_col in t1_rows:
        ax_b.text(0.42, y0 + 0.34, rq, ha="left", va="center", fontsize=8.6, fontweight="bold", color=INK)
        ax_b.text(0.42, y0 - 0.16, detail, ha="left", va="center", fontsize=8.1, color=INK_MUTED)
        bw = max(0.32, 2.75 * (n_runs / max_runs))
        ax_b.add_patch(mpatches.Rectangle(
            (5.48, y0 - 0.12), bw, 0.44, facecolor=bar_col, alpha=0.55, edgecolor="#555555", lw=0.7, zorder=3,
        ))
        ax_b.text(5.48 + bw + 0.16, y0 + 0.10, n_lbl, ha="left", va="center", fontsize=8.2, fontweight="bold", color="#444444")

    # Task 2 container (JUDGED)
    ax_b.add_patch(mpatches.FancyBboxPatch(
        (0.12, 1.45), 9.76, 2.30, boxstyle="round,pad=0.14",
        facecolor="#eef6fc", edgecolor=ARM_COLORS["TRM"], lw=1.25, zorder=1,
    ))
    ax_b.text(0.42, 3.32, r"Task 2: Sudoku-Extreme (EXP-028, $h=16$)",
              ha="left", va="center", fontsize=9.1, fontweight="bold", color=ARM_COLORS["TRM"])
    ax_b.text(9.58, 3.32, "JUDGED", ha="right", va="center", fontsize=8.1,
              fontweight="bold", color="white",
              bbox=dict(boxstyle="round,pad=0.15", facecolor=ARM_COLORS["TRM"], edgecolor="none"))

    # RQ4 proportional bar row
    y4 = 2.15
    ax_b.text(0.42, y4 + 0.28, "RQ4 Cross-task", ha="left", va="center", fontsize=8.6, fontweight="bold", color=INK)
    ax_b.text(0.42, y4 - 0.22, "2-sided rank-sum (Holm)", ha="left", va="center", fontsize=8.1, color=INK_MUTED)
    bw4 = 2.75 * (45.0 / max_runs)
    ax_b.add_patch(mpatches.Rectangle(
        (5.48, y4 - 0.08), bw4, 0.44, facecolor=ARM_COLORS["TRM"], alpha=0.85, edgecolor=INK, lw=0.7, zorder=3,
    ))
    ax_b.text(5.48 + bw4 + 0.16, y4 + 0.14, "45 runs (15/arm)", ha="left", va="center",
              fontsize=8.2, fontweight="bold", color=ARM_COLORS["TRM"])

    # Governance footer (wrapped cleanly inside box)
    ax_b.add_patch(mpatches.FancyBboxPatch(
        (0.12, 0.08), 9.76, 1.04, boxstyle="round,pad=0.12",
        facecolor="#fafafa", edgecolor="#cccccc", lw=0.8, zorder=2,
    ))
    ax_b.text(
        5.0, 0.60,
        "*ORD reuses R1/R2; 7 internally frozen rule docs;\nall pre-judgement reads explicitly disclosed",
        ha="center", va="center", fontsize=8.1, color=INK_MUTED, fontweight="bold", linespacing=1.18,
    )

    # ------------------------------------------------------------------
    # Panel (c): Live Confirmatory Proof on Task 2 (EXP-028 Sudoku)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[2])
    arms_y = [("LT-g7", 2.0), ("TRM", 1.0), ("TRM-1z", 0.0)]
    rng = np.random.default_rng(42)

    meds: dict[str, float] = {}
    for arm, y in arms_y:
        vals = finals[arm]
        med = statistics.median(vals)
        pmed = statistics.median(peaks[arm])
        meds[arm] = med
        col = ARM_COLORS[arm]
        mk = ARM_MARKERS[arm]

        ax_c.plot([pmed, med], [y, y], color=col, lw=1.4, ls=":", alpha=0.75, zorder=2)
        ax_c.scatter([pmed], [y], facecolor="white", edgecolor=col, marker="D", s=46, lw=1.4, zorder=4)

        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_c.scatter(vals, y + jitter, color=col, marker=mk, s=34, alpha=0.72,
                     edgecolors="white", lw=0.45, zorder=3)
        ax_c.plot([med, med], [y - 0.26, y + 0.26], color=INK, lw=2.4, zorder=5)
        ax_c.text(med, y + 0.30, f"final {med:.3f}", ha="center", va="bottom",
                  fontsize=9.2, fontweight="bold", color=INK)
        if arm == "LT-g7":
            ax_c.text(pmed - 0.02, y - 0.30, f"peak {pmed:.3f}", ha="right", va="top",
                      fontsize=8.4, color=col, fontweight="bold")
        elif arm == "TRM":
            ax_c.text(med + 0.06, y - 0.30, "peak = final (0/15 drops)", ha="right", va="top",
                      fontsize=8.2, color=col, fontweight="bold")
        else:
            ax_c.text(pmed, y - 0.30, f"peak {pmed:.3f}", ha="center", va="top",
                      fontsize=8.4, color=col, fontweight="bold")

    # Directional right-side brackets
    x_br = 0.875
    ax_c.plot([x_br - 0.02, x_br, x_br, x_br - 0.02], [2.0, 2.0, 1.04, 1.04],
              color=ARM_COLORS["LT-g7"], lw=1.5, zorder=4)
    ax_c.text(
        x_br + 0.02, 1.52,
        r"$\Gamma_{\times}$ (TRM − g7)" + "\n" + r"$-0.047$ · INC" + "\n" + r"($p_{\mathrm{Holm}}=0.098$)",
        ha="left", va="center", fontsize=8.5, color=ARM_COLORS["LT-g7"], fontweight="bold", linespacing=1.15,
    )

    ax_c.plot([x_br - 0.02, x_br, x_br, x_br - 0.02], [0.96, 0.96, 0.0, 0.0],
              color=ARM_COLORS["TRM-1z"], lw=1.5, zorder=4)
    ax_c.text(
        x_br + 0.02, 0.48,
        r"$\Gamma_{\mathrm{in}}$ (TRM − 1z)" + "\n" + r"$+0.338$ · trm>noz" + "\n" + r"($p_{\mathrm{Holm}}=3.9{\times}10^{-8}$)",
        ha="left", va="center", fontsize=8.5, color=ARM_COLORS["TRM-1z"], fontweight="bold", linespacing=1.15,
    )

    # Bottom cancellation gap arrow
    ax_c.annotate(
        "", xy=(meds["LT-g7"], -0.58), xytext=(meds["TRM-1z"], -0.58),
        arrowprops=dict(arrowstyle="<->", lw=1.6, color=INK),
    )
    ax_c.text(
        0.58, -0.68,
        r"$\Gamma_{\mathrm{in}} - \Gamma_{\times} = +0.385$ (g7 > noz, $p_{\mathrm{Holm}} = 3.9\times 10^{-8}$)",
        ha="center", va="top", fontsize=8.7, fontweight="bold", color=INK,
    )

    ax_c.set_yticks([2.0, 1.0, 0.0])
    ax_c.set_yticklabels(["LT-g7", "TRM", "TRM-1z"], fontsize=10.2, fontweight="bold")
    ax_c.set_xlim(0.0, 1.30)
    ax_c.set_ylim(-1.05, 2.70)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_xlabel(r"Final puzzle exactness $Y$ (15/arm; INC = inconclusive)")
    ax_c.set_title("(c) Live confirmatory proof on Task 2 (EXP-028)", loc="left", pad=8, fontsize=11.8)
    ax_c.grid(True, axis="x", color=GRID_LIGHT, lw=0.6, ls=":", zorder=0)

    leg_handles = [
        Line2D([], [], color=INK, lw=2.2, label="Final median (registered)"),
        Line2D([], [], color=INK_MUTED, marker="D", mfc="white", ms=6, ls="none", label="Per-run peak median (descr.)"),
    ]
    ax_c.legend(handles=leg_handles, loc="upper left", fontsize=8.3, handlelength=1.4)

    return fig


def render(
    out_pdf: Path,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    preview_png: bool = True,
    write_receipt: bool = True,
) -> QAReport:
    fig = build_figure(data_root=data_root)
    return finalize_figure(
        fig, out_pdf,
        preview_png=preview_png,
        write_receipt=write_receipt,
        strict=True,
        allowed_widths=None,
    )
