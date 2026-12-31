"""Claim C1: Three Inheritances, cancellation identity, and prior-work estimand matrix.

Source: Track A `01_intro.tex` (`tab:prior`, Eq. 1–2).
Print size: 6.75 x 2.45 in (ICML double-column).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from ..qa import QAReport
from ..style import (
    ARM_COLORS,
    FS,
    FS_LABEL,
    FS_MIN,
    FS_TITLE,
    GRID_LIGHT,
    INK,
    INK_MUTED,
    TEXT_W,
    apply_icml_style,
    finalize_figure,
)

# Verified from 01_intro.tex tab:prior
PRIOR_STUDIES: tuple[tuple[str, bool, bool, str], ...] = (
    ("Jolicoeur et al. (2025)", True, False, "none stated"),
    ("Shen et al. (2026)", True, False, "1-step grad."),
    ("Huang et al. (2026a)", True, False, "per-arm LR"),
    ("Movahedi et al. (2026)", False, True, "infer. compute"),
    ("Huang et al. (2026b)", False, True, "scale, depth"),
    ("Rodrigues et al. (2026)", False, True, "none stated"),
    ("This work (paired)", True, True, "C=42, G=14, rec."),
)


def render(out_pdf: Path, *, preview_png: bool = True, write_receipt: bool = True) -> QAReport:
    apply_icml_style()

    fig = plt.figure(figsize=(TEXT_W, 2.45))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.12, 1.0],
        left=0.015, right=0.985, bottom=0.07, top=0.88, wspace=0.14,
    )

    # Panel (a): Three Inheritances + Bookkeeping Cancellation Triangle
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.set_title("(a) Three inheritances & cancellation identity", loc="left", pad=4, fontsize=FS_TITLE)

    stages = [
        (0.10, "1. Weights", "removed by\nretraining", "#f2f2f0", "#777777"),
        (3.55, "2. Recipes", "shared LR,\nwd, batch", "#fef3e7", ARM_COLORS["LT-g7"]),
        (7.00, "3. Scars (H,P,S)", "kept wiring\nfrom excised z", "#e8f4f8", ARM_COLORS["TRM"]),
    ]
    for x0, title, desc, fc, ec in stages:
        box = mpatches.FancyBboxPatch(
            (x0, 3.75), 2.82, 1.38, boxstyle="round,pad=0.10",
            facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x0 + 1.41, 4.78, title, ha="center", va="center", fontsize=FS, fontweight="bold", color=INK)
        ax.text(x0 + 1.41, 4.15, desc, ha="center", va="center", fontsize=FS_MIN, color=INK_MUTED, linespacing=1.1)

    for x_arr in (3.04, 6.49):
        ax.annotate(
            "", xy=(x_arr + 0.40, 4.44), xytext=(x_arr, 4.44),
            arrowprops=dict(arrowstyle="->", lw=0.95, color=INK_MUTED),
        )

    nodes = {
        "TRM": (5.0, 2.88, ARM_COLORS["TRM"], "TRM (2 states)"),
        "TRM-1z": (1.85, 0.96, ARM_COLORS["TRM-1z"], "TRM-1z (ablation)"),
        "LT-g7": (8.15, 0.96, ARM_COLORS["LT-g7"], "LT-g7 (separate 1z)"),
    }
    for key, (nx, ny, col, lbl) in nodes.items():
        w_box = 3.15 if key != "TRM" else 2.8
        pill = mpatches.FancyBboxPatch(
            (nx - w_box / 2, ny - 0.34), w_box, 0.68, boxstyle="round,pad=0.08",
            facecolor="white", edgecolor=col, linewidth=1.35, zorder=4,
        )
        ax.add_patch(pill)
        ax.text(nx, ny, lbl, ha="center", va="center", fontsize=FS, fontweight="bold", color=col, zorder=5)

    ax.annotate(
        "", xy=(2.45, 1.36), xytext=(4.35, 2.50),
        arrowprops=dict(arrowstyle="<->", lw=1.0, color=ARM_COLORS["TRM-1z"]),
    )
    ax.text(2.35, 2.15, r"$\Gamma_{\mathrm{in}} = R_{\mathrm{TRM}} - R_{\mathrm{1z}}$",
            ha="center", va="center", fontsize=FS_MIN, color=ARM_COLORS["TRM-1z"], fontweight="bold")

    ax.annotate(
        "", xy=(7.55, 1.36), xytext=(5.65, 2.50),
        arrowprops=dict(arrowstyle="<->", lw=1.0, color=ARM_COLORS["LT-g7"]),
    )
    ax.text(7.70, 2.15, r"$\Gamma_{\times} = R_{\mathrm{TRM}} - R_{\mathrm{g7}}$",
            ha="center", va="center", fontsize=FS_MIN, color=ARM_COLORS["LT-g7"], fontweight="bold")

    ax.annotate(
        "", xy=(6.50, 0.96), xytext=(3.50, 0.96),
        arrowprops=dict(arrowstyle="<->", lw=1.2, color=INK),
    )
    ax.text(5.0, 1.48, r"$\Gamma_{\mathrm{in}} - \Gamma_{\times} = R_{\mathrm{g7}} - R_{\mathrm{1z}}$",
            ha="center", va="center", fontsize=FS_MIN, color=INK, fontweight="bold")
    ax.text(5.0, 0.16, "TRM cancels; pure single-state gap (H, P, S)",
            ha="center", va="center", fontsize=FS_MIN, color=INK_MUTED)

    # Panel (b): Prior-work estimand matrix (tab:prior)
    ax2 = fig.add_subplot(gs[1])
    n_rows = len(PRIOR_STUDIES)
    ys = list(range(n_rows - 1, -1, -1))

    ax2.axhspan(-0.45, 0.45, color="#e8f4f8", zorder=0)
    ax2.axhline(0.5, color=INK, linewidth=0.7, linestyle="-", zorder=1)
    ax2.axhline(3.5, color=GRID_LIGHT, linewidth=0.7, linestyle="--", zorder=1)

    for y, (study, has_in, has_x, shared) in zip(ys, PRIOR_STUDIES):
        is_ours = "This work" in study
        weight = "bold" if is_ours else "normal"
        col_txt = INK if is_ours else "#333333"
        ax2.text(-0.05, y, study, ha="right", va="center", fontsize=FS_MIN, fontweight=weight, color=col_txt)

        if has_in:
            ax2.scatter([0.45], [y], s=48, marker="o", color=ARM_COLORS["TRM-1z"], edgecolor=INK, lw=0.6, zorder=4)
        else:
            ax2.scatter([0.45], [y], s=32, marker="o", facecolor="white", edgecolor="#bbbbbb", lw=0.7, zorder=3)

        if has_x:
            ax2.scatter([1.15], [y], s=48, marker="s", color=ARM_COLORS["LT-g7"], edgecolor=INK, lw=0.6, zorder=4)
        else:
            ax2.scatter([1.15], [y], s=32, marker="s", facecolor="white", edgecolor="#bbbbbb", lw=0.7, zorder=3)

        ax2.text(1.55, y, shared, ha="left", va="center", fontsize=FS_MIN, fontweight=weight, color=col_txt)

    ax2.text(0.45, n_rows - 0.15, r"$\Gamma_{\mathrm{in}}$", ha="center", va="bottom",
             fontsize=FS_LABEL, fontweight="bold", color=ARM_COLORS["TRM-1z"])
    ax2.text(1.15, n_rows - 0.15, r"$\Gamma_{\times}$", ha="center", va="bottom",
             fontsize=FS_LABEL, fontweight="bold", color=ARM_COLORS["LT-g7"])
    ax2.text(1.55, n_rows - 0.15, "Shared scope", ha="left", va="bottom",
             fontsize=FS, fontweight="bold", color=INK)

    ax2.set_xlim(-2.65, 3.25)
    ax2.set_ylim(-0.6, n_rows + 0.45)
    ax2.axis("off")
    ax2.set_title("(b) Estimands measured in prior literature", loc="left", pad=4, fontsize=FS_TITLE)

    return finalize_figure(fig, out_pdf, preview_png=preview_png, write_receipt=write_receipt, strict=True)
