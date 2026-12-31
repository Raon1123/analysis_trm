"""Claim C2: Observation 1 (Halt-1 bitwise identity, (H,P,S) necessity controls & 21-call strip).

Source: Track A `A_wiring_identity.tex` (`tab:wiring`, §A.2 lines 76–82).
Print size: 6.75 x 2.55 in (ICML double-column).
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

# Verified CPU eager float32 loss shifts from A_wiring_identity.tex L77-82
OBS1_CONTROLS = [
    ("Equal pair\n(LT-g7 + H,P,S)", 0.00, 0.00, ARM_COLORS["TRM"], "o", "0.0 (bitwise)"),
    ("Revert H (8 -> 4)\n[default]", 0.44, 0.55, "#5D6D7E", "D", "0.44-0.55"),
    ("Revert S (skip 7 -> 0)\n[inherited scar]", 0.46, 0.61, ARM_COLORS["LT-g7"], "s", "0.46-0.61"),
    ("Revert P (pref 16 -> 1)\n[default]", 0.55, 0.69, "#5D6D7E", "^", "0.55-0.69"),
    ("Revert H (8 -> 16)\n[default]", 1.14, 1.17, "#5D6D7E", "D", "1.14-1.17"),
]


def render(out_pdf: Path, *, preview_png: bool = True, write_receipt: bool = True) -> QAReport:
    apply_icml_style()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(TEXT_W, 2.55),
        gridspec_kw={"width_ratios": [1.05, 1.12], "wspace": 0.46},
    )
    fig.subplots_adjust(left=0.225, right=0.985, bottom=0.275, top=0.865)

    # Panel (a): Observation 1 necessity controls
    ys = np.arange(len(OBS1_CONTROLS) - 1, -1, -1, dtype=float)
    ax_a.axhspan(1.55, 2.45, color="#fef3e7", alpha=0.85, zorder=0)
    ax_a.axvline(0.0, color=INK, lw=0.7, ls="--", zorder=1)

    for y, (_lbl, lo, hi, col, mk, tag) in zip(ys, OBS1_CONTROLS):
        if hi == 0.0:
            ax_a.scatter([0.0], [y], color=col, marker=mk, s=46, edgecolor=INK, lw=0.7, zorder=4)
            ax_a.text(0.07, y, tag, va="center", ha="left", fontsize=FS_MIN, fontweight="bold", color=col)
        else:
            ax_a.plot([lo, hi], [y, y], color=col, lw=3.2, solid_capstyle="round", zorder=3)
            ax_a.scatter([lo, hi], [y, y], color=col, marker=mk, s=26, edgecolor=INK, lw=0.5, zorder=4)
            ax_a.text(hi + 0.05, y, tag, va="center", ha="left", fontsize=FS_MIN, color=INK)

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([r[0] for r in OBS1_CONTROLS], fontsize=FS_MIN)
    ax_a.set_xlim(-0.08, 1.56)
    ax_a.set_ylim(-0.55, 4.55)
    ax_a.set_xticks([0.0, 0.4, 0.8, 1.2])
    ax_a.set_xlabel(r"CPU eager fp32 $|\Delta\mathrm{loss}|$ vs. TRM-1z")
    ax_a.set_title("(a) Obs. 1 bitwise identity & (H,P,S) shifts", loc="left", pad=5)
    ax_a.grid(True, axis="x", color=GRID_LIGHT, lw=0.45, ls=":", zorder=0)

    ax_a.text(
        1.52, 4.35, "Compiled CPU grad\nrel. diff ~1e-7\n(h=1 scope only)",
        ha="right", va="top", fontsize=FS_MIN, color=INK_MUTED,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fafafa", edgecolor="#cccccc", lw=0.5),
    )

    # Panel (b): 21-call execution strip (C=42 layers, G=14 grad layers)
    models = [
        ("TRM\n(2 states)", ARM_COLORS["TRM"], "trm"),
        ("TRM-1z\n(ablation)", ARM_COLORS["TRM-1z"], "skip"),
        ("LT-g7s\n(skip ctrl)", ARM_COLORS["LT-g7s"], "skip"),
        ("LT-g7\n(separate)", ARM_COLORS["LT-g7"], "fullx"),
    ]
    y_rows = [3.0, 2.0, 1.0, 0.0]

    ax_b.axvspan(0.5, 14.5, color="#f4f4f2", zorder=0)
    ax_b.axvspan(14.5, 21.5, color="#eaf3fa", zorder=0)
    ax_b.axvline(14.5, color=INK, lw=0.8, ls="--", zorder=2)

    for y, (_name, col, mode) in zip(y_rows, models):
        for call in range(1, 22):
            is_skip = call in (7, 14, 21)
            if mode == "fullx":
                fc, ec, hatch = col, INK, ""
            elif mode == "skip":
                fc = "white" if is_skip else col
                ec = col if is_skip else INK
                hatch = "///" if is_skip else ""
            else:
                fc = "#9ecae1" if is_skip else col
                ec = INK
                hatch = ""
            ax_b.add_patch(mpatches.Rectangle(
                (call - 0.38, y - 0.28), 0.76, 0.56,
                facecolor=fc, edgecolor=ec, linewidth=0.6, hatch=hatch, zorder=3,
            ))

    ax_b.text(7.4, 3.60, "No-grad (calls 1-14; 28L)", ha="center", va="bottom",
              fontsize=FS_MIN, color=INK_MUTED)
    ax_b.text(18.2, 3.60, "Grad (15-21)", ha="center", va="bottom",
              fontsize=FS_MIN, color=ARM_COLORS["TRM"], fontweight="bold")

    ax_b.set_yticks(y_rows)
    ax_b.set_yticklabels([m[0] for m in models], fontsize=FS_MIN)
    ax_b.set_xlim(0.3, 21.8)
    ax_b.set_ylim(-0.55, 4.15)
    ax_b.set_xticks([1, 7, 14, 21])
    ax_b.set_xticklabels(["1", "7*", "14*", "21*"])
    ax_b.set_xlabel("Block call (* = x omitted in TRM-1z/g7s)")
    ax_b.set_title("(b) Shared C=42, G=14 wiring & scar S", loc="left", pad=5)

    handles = [
        mpatches.Patch(facecolor="#666666", edgecolor=INK, lw=0.6, label="z + x"),
        mpatches.Patch(facecolor="#9ecae1", edgecolor=INK, lw=0.6, label="zH + zL (no x)"),
        mpatches.Patch(facecolor="white", edgecolor=INK, lw=0.6, hatch="///", label="z only (scar S)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.76, 0.01),
        ncol=3, fontsize=FS_MIN, handlelength=1.1, columnspacing=0.9, handletextpad=0.35,
    )

    return finalize_figure(fig, out_pdf, preview_png=preview_png, write_receipt=write_receipt, strict=True)
