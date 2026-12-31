"""Claim C6: Carried-state effective rank refutation (tab:zrank in B_phases_rank.tex).

Visualizes exact verified medians and min-max ranges of participation-ratio effective rank
across saved exploratory checkpoints (EMA weights on 512 probe examples).
Print size: 6.75 x 2.52 in (ICML double-column).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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

# Exact verified data from B_phases_rank.tex tab:zrank (lines 64-70)
ZRANK_ROWS = [
    ("TRM", "early", 2, 30, 27, 32, 29, 24, 34),
    ("TRM", "memorizing, late", 6, 18, 6, 25, 7, 4, 26),
    ("TRM", "generalizing", 10, 7, 3, 15, 7, 3, 16),
    ("LT-g7", "early", 9, 33, 20, 60, 53, 47, 61),
    ("LT-g7", "generalizing", 13, 5, 2, 13, 5, 2, 12),
    ("TRM-1z", "early", 8, 35, 20, 44, 14, 9, 19),
    ("TRM-1z", "memorizing, late", 9, 13, 7, 20, 15, 12, 20),
]

REGIME_Y = {
    ("TRM", "early"): 6.4,
    ("TRM", "memorizing, late"): 5.55,
    ("TRM", "generalizing"): 4.7,
    ("LT-g7", "early"): 3.45,
    ("LT-g7", "generalizing"): 2.6,
    ("TRM-1z", "early"): 1.35,
    ("TRM-1z", "memorizing, late"): 0.5,
}


def render(out_pdf: Path, *, preview_png: bool = True, write_receipt: bool = True) -> QAReport:
    apply_icml_style()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(TEXT_W, 2.52), sharey=True,
        gridspec_kw={"wspace": 0.14},
    )
    fig.subplots_adjust(left=0.225, right=0.985, bottom=0.295, top=0.875)

    for ax in (ax_a, ax_b):
        ax.axhspan(0.12, 1.75, color="#eef8f4", alpha=0.8, zorder=0)
        for y_sep in (4.07, 1.98):
            ax.axhline(y_sep, color="#cccccc", lw=0.6, ls="--", zorder=1)
        ax.grid(True, axis="x", color=GRID_LIGHT, lw=0.45, ls=":", zorder=0)

    for model, regime, _n, tr_m, tr_lo, tr_hi, te_m, te_lo, te_hi in ZRANK_ROWS:
        y = REGIME_Y[(model, regime)]
        col = ARM_COLORS[model]
        mk = ARM_MARKERS[model]
        fc = col if regime == "generalizing" else "white"

        ax_a.plot([tr_lo, tr_hi], [y, y], color=col, lw=1.8, alpha=0.75, solid_capstyle="round", zorder=3)
        ax_a.scatter([tr_m], [y], color=fc, edgecolor=col, marker=mk, s=44, lw=1.2, zorder=4)
        ax_a.text(tr_hi + 1.5, y, f"{tr_m}", va="center", ha="left", fontsize=FS_MIN, color=INK)

        ax_b.plot([te_lo, te_hi], [y, y], color=col, lw=1.8, alpha=0.75, solid_capstyle="round", zorder=3)
        ax_b.scatter([te_m], [y], color=fc, edgecolor=col, marker=mk, s=44, lw=1.2, zorder=4)
        ax_b.text(te_hi + 1.5, y, f"{te_m}", va="center", ha="left", fontsize=FS_MIN, color=INK)

    ax_a.annotate(
        "Compresses 35 -> 13\nwithout generalizing",
        xy=(26.5, 0.50), xytext=(36.0, 0.50),
        fontsize=FS_MIN, fontweight="bold", color=ARM_COLORS["TRM-1z"], va="center",
        arrowprops=dict(arrowstyle="->", lw=0.9, color=ARM_COLORS["TRM-1z"]),
    )
    ax_b.annotate(
        "Held-out exact <= 0.0234\n(rank stays ~14-15)",
        xy=(26.5, 0.50), xytext=(31.5, 0.90),
        fontsize=FS_MIN, color=ARM_COLORS["TRM-1z"], va="center",
        arrowprops=dict(arrowstyle="->", lw=0.8, color=ARM_COLORS["TRM-1z"]),
    )
    ax_b.annotate(
        "Late mem. TRM\nmatches gen. rank (7)",
        xy=(30.5, 5.55), xytext=(35.0, 5.55),
        fontsize=FS_MIN, color=ARM_COLORS["TRM"], va="center",
        arrowprops=dict(arrowstyle="->", lw=0.8, color=ARM_COLORS["TRM"]),
    )

    ax_a.set_yticks([REGIME_Y[(m, r)] for m, r, *_ in ZRANK_ROWS])
    ax_a.set_yticklabels([f"{m}: {r} (n={n})" for m, r, n, *_ in ZRANK_ROWS], fontsize=FS_MIN)

    for ax, title in (
        (ax_a, "(a) Training probe (512 ex., EMA)"),
        (ax_b, "(b) Held-out probe (512 ex., EMA)"),
    ):
        ax.set_xlim(0, 68)
        ax.set_ylim(-0.1, 7.1)
        ax.set_xticks([0, 15, 30, 45, 60])
        ax.set_xlabel("Carried-state effective rank (median & min-max)")
        ax.set_title(title, loc="left", pad=5)

    handles = [
        Line2D([], [], color=ARM_COLORS["TRM"], marker=ARM_MARKERS["TRM"], ls="none", ms=5.2, label="TRM"),
        Line2D([], [], color=ARM_COLORS["LT-g7"], marker=ARM_MARKERS["LT-g7"], ls="none", ms=5.2, label="LT-g7"),
        Line2D([], [], color=ARM_COLORS["TRM-1z"], marker=ARM_MARKERS["TRM-1z"], ls="none", ms=5.2, label="TRM-1z"),
        Line2D([], [], color=INK, marker="o", mfc=INK, ls="none", ms=4.8, label="Filled: generalizing"),
        Line2D([], [], color=INK, marker="o", mfc="white", ls="none", ms=4.8, label="Open: early / memorizing"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.56, 0.005),
        ncol=5, fontsize=FS_MIN, handletextpad=0.35, columnspacing=0.95,
    )

    return finalize_figure(fig, out_pdf, preview_png=preview_png, write_receipt=write_receipt, strict=True)
