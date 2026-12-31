"""Claim C7: Exploratory (C, G) plane and single-factor injection/block/budget contrasts.

Canonical unified implementation replacing Track B's standalone `make_fig_cg.py`.
Preserves exact print size 6.75 x 2.48 in so Track B's verified 8.0p layout stays untouched.

Sources: `2026-12-01_ablation-skeleton-summary.md`, `2026-11-27_gradient-depth-conjecture/SYNTHESIS.md`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..qa import QAReport
from ..style import (
    ARM_COLORS,
    FS_MIN,
    GRID_LIGHT,
    INK,
    INK_MUTED,
    TEXT_W,
    apply_icml_style,
    finalize_figure,
)

FIG_H: float = 2.48


def render(out_pdf: Path, *, preview_png: bool = True, write_receipt: bool = True) -> QAReport:
    apply_icml_style()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(TEXT_W, FIG_H),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.56},
    )
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.175, top=0.875)

    # Panel (a): Exploratory (C, G) plane at h=1
    c_grid = np.linspace(10, 92, 200)
    ax_a.fill_between(c_grid, 3.5, c_grid, color="#edf5fb", alpha=0.70, zorder=0)
    ax_a.plot([10, 48], [10, 48], linestyle="--", linewidth=0.85, color=INK_MUTED, zorder=1)
    ax_a.text(33.5, 36.8, r"$G = C$", rotation=38, fontsize=FS_MIN, color=INK_MUTED, ha="center", va="bottom")
    ax_a.text(64.5, 5.2, r"Unrolled warmup ($C_{\mathrm{nograd}} = C - G > 0$)",
              fontsize=FS_MIN, color=ARM_COLORS["TRM"], ha="center", va="bottom")

    col_trm = ARM_COLORS["TRM"]
    col_sz = ARM_COLORS["TRM-1z"]
    col_lt = ARM_COLORS["LT-g7"]
    col_unt = ARM_COLORS["Untied"]
    col_q = ARM_COLORS["Queued"]

    ax_a.scatter([13.2], [15.0], marker="D", s=34, facecolor="white", edgecolor=col_unt, lw=1.2, zorder=4)
    ax_a.annotate("Untied 14L: 0/9", (13.2, 15.0), xytext=(10.8, 38.5),
                  fontsize=FS_MIN, color=col_unt, arrowprops=dict(arrowstyle="-", lw=0.55, color=col_unt))

    ax_a.scatter([14.8], [13.2], marker="o", s=36, facecolor="white", edgecolor=col_trm, lw=1.2, zorder=4)
    ax_a.annotate("TRM H1: 0/3", (14.8, 13.2), xytext=(10.8, 5.2),
                  fontsize=FS_MIN, color=col_trm, arrowprops=dict(arrowstyle="-", lw=0.55, color=col_trm))

    ax_a.scatter([16.0], [16.0], marker="^", s=38, facecolor="none", edgecolor=col_q, lw=1.1, linestyle=":", zorder=4)
    ax_a.annotate("LT (14,14) [q]", (16.0, 16.0), xytext=(17.5, 24.5),
                  fontsize=FS_MIN, color=col_q, arrowprops=dict(arrowstyle="-", lw=0.55, ls=":", color=col_q))

    ax_a.scatter([24.0], [8.0], marker="o", s=36, facecolor="white", edgecolor=col_trm, lw=1.2, zorder=4)
    ax_a.text(26.2, 8.0, "L3: 0/3", fontsize=FS_MIN, color=col_trm, ha="left", va="center")

    ax_a.scatter([28.0], [14.0], marker="^", s=38, facecolor="none", edgecolor=col_q, lw=1.1, zorder=4)
    ax_a.text(28.0, 16.8, "(28,14) [q]", fontsize=FS_MIN, color=col_q, ha="center", va="bottom")

    ax_a.scatter([42.0], [42.0], marker="s", s=42, facecolor="#f7c8a4", edgecolor=col_lt, lw=1.2, zorder=4)
    ax_a.text(42.0, 44.5, "LT-full (42,42): 3/18", fontsize=FS_MIN, color=col_lt, va="bottom", ha="center")

    # (42, 14) cluster
    ax_a.scatter([40.6], [12.7], marker="^", s=38, facecolor="white", edgecolor=col_sz, lw=1.2, zorder=5)
    ax_a.scatter([41.6], [14.8], marker="o", s=40, facecolor="#6baed6", edgecolor=col_trm, lw=1.1, zorder=5)
    ax_a.scatter([43.2], [14.8], marker="s", s=42, facecolor=col_lt, edgecolor="#873600", lw=1.0, zorder=5)
    ax_a.scatter([43.2], [12.7], marker="s", s=38, facecolor="#f19c5d", edgecolor="#873600", lw=1.0, zorder=5)

    ax_a.add_patch(mpatches.FancyBboxPatch(
        (39.3, 11.1), 5.3, 5.2, boxstyle="round,pad=0.3",
        facecolor="none", edgecolor=INK, linestyle="-", linewidth=0.7, zorder=3,
    ))
    ax_a.annotate(
        "(42,14) cluster:\ng7 12h/8h: 18/18, 9/9\nTRM: 9/12 | 1z: 0/9",
        xy=(44.6, 15.2), xytext=(45.5, 22.8), fontsize=FS_MIN,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffdf9", edgecolor="#999999", lw=0.6),
        arrowprops=dict(arrowstyle="->", lw=0.65, color=INK), zorder=6,
    )

    ax_a.scatter([78.0], [26.0], marker="o", s=40, facecolor=col_trm, edgecolor="#08306b", lw=1.0, zorder=4)
    ax_a.text(78.0, 21.8, "L12: 3/3", fontsize=FS_MIN, color=col_trm, ha="center", va="top")

    ax_a.scatter([84.0], [14.0], marker="o", s=40, facecolor=col_trm, edgecolor="#08306b", lw=1.0, zorder=4)
    ax_a.text(85.0, 10.6, "H6: 3/3", fontsize=FS_MIN, color=col_trm, ha="right", va="top")

    ax_a.scatter([84.0], [42.0], marker="*", s=72, facecolor="none", edgecolor=col_q, lw=1.2, zorder=5)
    ax_a.text(85.5, 39.2, "E7 (84,42) [q]\nbreaks G vs C-G",
              fontsize=FS_MIN, color=col_q, ha="right", va="top", fontweight="bold")

    ax_a.set_xlim(10, 90)
    ax_a.set_ylim(3.5, 49.5)
    ax_a.set_xlabel(r"Forward layer calls $C$ per step")
    ax_a.set_ylabel(r"Gradient depth $G$")
    ax_a.set_title(r"(a) Exploratory $(C, G)$ plane ($h=1$)", loc="left", pad=5)
    ax_a.set_xticks([14, 28, 42, 56, 70, 84])
    ax_a.set_yticks([8, 14, 26, 42])
    ax_a.grid(True, linestyle=":", linewidth=0.45, color=GRID_LIGHT, zorder=0)

    # Panel (b): Single-Factor Contrasts & Budget Censoring
    rows = [
        ("LT-g7 (21/21 x, G=14)", 18 / 18, "18/18", col_lt, ""),
        ("LT-full (21/21 x, G=42)", 3 / 18, "3/18", ARM_COLORS["LT-full"], ""),
        ("LT-noinj (1/21 x, G=42)", 0 / 18, "0/18", ARM_COLORS["LT-noinj"], "///"),
        ("TRM TF (42,14)", 9 / 12, "9/12", col_trm, ""),
        ("TRM MLP (42,14)", 0 / 3, "0/3", "#9ecae1", "///"),
        ("TRM-1z h=1 (122k)", 0 / 9, "0/9", col_sz, "///"),
        ("TRM-1z h=1 (185.5k)", 1 / 9, "1/9", "#66c2a4", ""),
        ("TRM-1z h=16 (122k)", 0 / 9, "0/9", col_sz, "///"),
        ("TRM-1z h=16 (185.5k)", 2 / 9, "2/9", "#66c2a4", ""),
    ]
    y_pos = np.array([8.6, 7.7, 6.8, 5.5, 4.6, 3.3, 2.4, 1.3, 0.4])

    for y, (_label, frac, count_str, color, hatch) in zip(y_pos, rows):
        bar_w = max(frac, 0.015)
        ax_b.barh(y, bar_w, height=0.62, color=color, alpha=0.92 if frac > 0 else 0.35,
                  edgecolor=INK, linewidth=0.5, hatch=hatch, zorder=3)
        ax_b.text(min(frac + 0.035, 1.03), y, count_str, va="center", ha="left", fontsize=FS_MIN, color=INK)

    for y_sep in (6.15, 3.95):
        ax_b.axhline(y_sep, color="#bbbbbb", linestyle="--", linewidth=0.55, zorder=1)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([r[0] for r in rows], fontsize=FS_MIN)
    ax_b.set_xlim(0, 1.26)
    ax_b.set_ylim(-0.3, 9.3)
    ax_b.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"])
    ax_b.set_xlabel(r"Exploratory hard-band reach ($K_F$)")
    ax_b.set_title("(b) Injection, block & budget", loc="left", pad=5)
    ax_b.grid(True, axis="x", linestyle=":", linewidth=0.45, color=GRID_LIGHT, zorder=0)

    return finalize_figure(fig, out_pdf, preview_png=preview_png, write_receipt=write_receipt, strict=True)
