"""Track B (rewriteB) Figure 1: Three Axes That Unlock Trainable Weight-Tied Recursion.

Spacious standalone PDF edition (12.5 x 5.8 in, 8.2–13.5 pt typography, LaTeX math symbols).
Refined visual & scientific precision:
  - Panel (a): Constructive exploratory reach ladder on sigma^k hard band (h=1, K_F={5,6,7})
    with anchored right-side bracket for Axis 3 (LT-full 3/18 -> LT-g7 18/18, C_nograd=28),
    explicit colored Axis 1 & Axis 2 badges, and proper LaTeX math symbols.
  - Panel (b): Top sub-panel explicitly labeled as a 4-phase schematic with the operational
    Reach = 0.90 threshold line and clean non-overlapping Axis 2 leader arrow; bottom sub-panel
    with 3 balanced full-width evidence & E7 collinearity-breaking tiers.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..qa import QAReport
from ..style import (
    ARM_COLORS,
    GRID_LIGHT,
    INK,
    INK_MUTED,
    apply_spacious_style,
    finalize_figure,
)

FIG_SIZE = (12.5, 5.8)


def build_figure() -> Figure:
    apply_spacious_style()

    fig = plt.figure(figsize=FIG_SIZE)
    fig.suptitle(
        "Track B (rewriteB): What Makes Weight-Tied Recursive Transformers Trainable?",
        x=0.02, y=0.965, ha="left", fontsize=13.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.02, 0.915,
        "Takeaway: Untied 14-layer stacks get 0/9; 6.8M recursive models succeed via three separable axes — clean wiring, input re-injection, and unrolled warmup.",
        ha="left", fontsize=10.2, color=INK_MUTED,
    )

    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.16, 1.04],
        left=0.225, right=0.985, bottom=0.125, top=0.83, wspace=0.16,
    )

    # ------------------------------------------------------------------
    # Panel (a): Constructive Trainability Ladder (Exploratory h=1 sigma^k)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    entries = [
        (r"Untied 14-Layer ($C=14, G=14$)", 0 / 9, "0/9 — untied baseline fails", ARM_COLORS["Untied"], "///"),
        (r"LT-noinj ($C=42, G=42$; $x$ call 1)", 0 / 18, "0/18 — fails train fit (no Axis 2)", ARM_COLORS["LT-noinj"], "///"),
        (r"LT-full ($C=42, G=42$; $21/21\,x$)", 3 / 18, "3/18 — +Axis 2 (re-injection)", ARM_COLORS["LT-full"], ""),
        (r"TRM-1z ($C=42, G=14$; scar $S$)", 0 / 9, "0/9* — Axis 1 scar (*1/9 @185.5k)", ARM_COLORS["TRM-1z"], "///"),
        (r"TRM ($C=42, G=14$; two states)", 9 / 12, "9/12 — two-state parent", ARM_COLORS["TRM"], ""),
        (r"LT-g7 ($C=42, G=14$; clean 1-state)", 18 / 18, "18/18 — +Axes 1 & 3 (100%)", ARM_COLORS["LT-g7"], ""),
    ]
    ys = np.arange(len(entries), dtype=float)

    for y, (_lbl, frac, tag, col, hatch) in zip(ys, entries):
        if frac > 0:
            ax_a.barh(
                y, frac, height=0.58, color=col,
                alpha=0.92, edgecolor=INK, lw=0.85, hatch=hatch, zorder=3,
            )
            ax_a.text(
                frac + 0.03, y, tag, va="center", ha="left",
                fontsize=8.9, fontweight="bold" if frac >= 0.75 else "normal", color=INK,
            )
        else:
            # Strict proportional ink (Wilke R6): true zero bar + crisp open marker on x=0
            ax_a.scatter([0.0], [y], s=54, marker="o", facecolor="white",
                         edgecolor=col, lw=1.8, zorder=5, clip_on=False)
            ax_a.text(
                0.045, y, tag, va="center", ha="left",
                fontsize=8.9, color=INK,
            )

    # Neutral dark-ink brackets so Axis boxes never collide with model arm colors
    AXIS_INK = "#2f3e4e"
    x_brk = 1.43
    ax_a.plot([1.22, x_brk, x_brk], [2.0, 2.0, 4.74], color=AXIS_INK, lw=1.5, ls="--", zorder=4)
    ax_a.annotate(
        "", xy=(1.02, 4.74), xytext=(x_brk, 4.74),
        arrowprops=dict(arrowstyle="->", lw=1.5, color=AXIS_INK, ls="--"),
        zorder=4,
    )
    ax_a.text(
        1.77, 3.38,
        "Axis 3: Warmup\n"
        "same 12×42 / pref-1\n"
        + r"$G = 42 \to 14$ ($C_{\mathrm{nograd}}{=}28$)" + "\n"
        + "3/18 → 18/18",
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=AXIS_INK,
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f7f9fb", edgecolor=AXIS_INK, lw=0.95),
        zorder=5,
    )

    # Symmetric bracket & pill for Axis 2 (LT-noinj y=1 -> LT-full y=2)
    ax_a.plot([1.36, x_brk, x_brk, 1.36], [1.0, 1.0, 1.88, 1.88], color=AXIS_INK, lw=1.25, zorder=4)
    ax_a.text(
        1.77, 1.44,
        "Axis 2: +x\n0/18 → 3/18",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=AXIS_INK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7f9fb", edgecolor=AXIS_INK, lw=0.85),
        zorder=5,
    )

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([e[0] for e in entries], fontsize=9.2)
    ax_a.set_xlim(0.0, 2.15)
    ax_a.set_ylim(-0.62, 5.65)
    ax_a.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"])
    ax_a.set_xlabel(r"Exploratory hard-band reach fraction on $\sigma^k$ ($h = 1, K_F = \{5,6,7\}$)")
    ax_a.set_title("(a) Constructive design ladder: 0/9 → 18/18", loc="left", pad=8, fontsize=11.8)
    ax_a.grid(True, axis="x", color=GRID_LIGHT, lw=0.6, ls=":", zorder=0)

    # ------------------------------------------------------------------
    # Panel (b): 4-Phase Schematic (top) + Verification Roadmap (bottom)
    # ------------------------------------------------------------------
    sub = gs[1].subgridspec(2, 1, height_ratios=[1.24, 1.16], hspace=0.26)

    ax_top = fig.add_subplot(sub[0])
    t = np.linspace(0, 10, 300)
    y_train = 1.0 / (1.0 + np.exp(-6.0 * (t - 0.55)))
    y_good = 0.96 / (1.0 + np.exp(-3.8 * (t - 5.6)))
    y_collapse = 0.78 / (1.0 + np.exp(-3.2 * (t - 5.2))) * (1.0 - 0.52 / (1.0 + np.exp(-3.5 * (t - 7.8))))

    ax_top.axvspan(0, 1.4, color="#ffffff", zorder=0)
    ax_top.axvspan(1.4, 4.8, color="#ededeb", zorder=0)
    ax_top.axvspan(4.8, 6.4, color="#d6d6d2", zorder=0)
    ax_top.axvspan(6.4, 10.0, color="#f5f5f2", zorder=0)

    # Operational Reach = 0.90 threshold line
    ax_top.axhline(0.90, color="#555555", lw=0.85, ls=":", zorder=2)
    ax_top.text(9.85, 0.85, "Reach ≥ 0.90", ha="right", va="top", fontsize=8.0, color="#555555")

    ax_top.plot(t, y_train, color="#666666", lw=1.4, ls="--", label="Train fit", zorder=3)
    ax_top.plot(t, y_good, color=ARM_COLORS["LT-g7"], lw=2.4, label="LT-g7 (clean)", zorder=4)
    ax_top.plot(t, y_collapse, color=ARM_COLORS["TRM-1z"], lw=2.0, ls="-.", label="TRM-1z (scar)", zorder=4)

    for px, pname in [(0.7, "I: Fit"), (3.1, "II: Memorization"), (5.6, "III: Jump"), (8.2, "IV: Retention")]:
        ax_top.text(px, 1.15, pname, ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)

    # Non-overlapping Axis 2 pin with clean leader arrow to Phase-I rise
    ax_top.annotate(
        "Axis 2\n(gates fit)",
        xy=(0.58, 0.55), xytext=(2.45, 0.25),
        ha="center", va="center", fontsize=8.4, color="#2471a3", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=ARM_COLORS["LT-noinj"], lw=0.7),
        arrowprops=dict(arrowstyle="->", lw=1.0, color="#2471a3"),
        zorder=5,
    )
    ax_top.text(
        3.25, 0.68, "Axes 1 & 3\n(escape Phase II)", ha="center", va="center", fontsize=8.8,
        color=ARM_COLORS["TRM"], fontweight="bold",
    )
    ax_top.text(
        8.3, 0.20, "Axis 1\n(Sudoku Phase IV)", ha="center", va="center", fontsize=8.6,
        color=ARM_COLORS["TRM-1z"], fontweight="bold",
    )

    ax_top.set_xlim(0, 10)
    ax_top.set_ylim(-0.06, 1.28)
    ax_top.set_xticks([])
    ax_top.set_yticks([0.0, 0.9, 1.0])
    ax_top.set_yticklabels(["0", "0.9", "1"])
    ax_top.set_ylabel("Exactness")
    ax_top.set_title("(b) Four-phase barrier (schematic) & axis gates", loc="left", pad=8, fontsize=11.6)
    ax_top.legend(loc="lower center", bbox_to_anchor=(0.5, -0.23), ncol=3, fontsize=8.6, handlelength=1.6, columnspacing=1.2)

    # Bottom sub-panel: 3 clean full-width evidence & separation tiers with balanced padding
    ax_bot = fig.add_subplot(sub[1])
    ax_bot.set_xlim(0, 10)
    ax_bot.set_ylim(0, 4.4)
    ax_bot.axis("off")

    rows_ev = [
        (3.05, r"Exploratory ($h = 1$)", r"27/27 core runs fit $\leq 9{,}764$ steps; reach spans $0/9 \to 18/18$", "#fef3ea", ARM_COLORS["LT-g7"]),
        (1.60, "Sudoku-Extreme (EXP-028)", r"JUDGED (45 runs, $h=16$): TRM & LT-g7 $>$ TRM-1z; 15/15 Phase-IV drop", "#eef6fc", ARM_COLORS["TRM"]),
        (0.15, "Confirmatory + E7", r"cc27 WITHHELD; off-diagonal E7 $(84, 42)$ queued to separate $G$ vs $C-G$", "#f4eef8", ARM_COLORS["Queued"]),
    ]
    for y0, badge, desc, fc, ec in rows_ev:
        ax_bot.add_patch(mpatches.FancyBboxPatch(
            (0.05, y0), 9.90, 1.18, boxstyle="round,pad=0.10",
            facecolor=fc, edgecolor=ec, lw=1.05, zorder=2,
        ))
        ax_bot.text(0.28, y0 + 0.84, badge, ha="left", va="center",
                    fontsize=9.0, fontweight="bold", color=ec)
        ax_bot.text(0.28, y0 + 0.32, desc, ha="left", va="center",
                    fontsize=8.4, color=INK)

    return fig


def render(out_pdf: Path, *, preview_png: bool = True, write_receipt: bool = True) -> QAReport:
    fig = build_figure()
    return finalize_figure(
        fig, out_pdf,
        preview_png=preview_png,
        write_receipt=write_receipt,
        strict=True,
        allowed_widths=None,
    )
