"""Track A (rewriteA) Figure 1: What Component Ablations Inherit — Scars & Phase Separation.

Spacious standalone PDF edition (12.5 x 5.8 in, 8.2–13.5 pt typography, LaTeX math symbols).
Refined visual & numerical precision:
  - Panel (a): Three Inheritances (Weights removed vs Recipes & Scars kept) + 1-cycle (7-call)
    anatomical zoom with proper math notation ($z_H$, $z_L{+}x$, $z{+}x$, Scar $S$).
  - Panel (b): Real judged Sudoku-Extreme trajectories (EXP-028, 15 seeds/arm) distinguishing
    TRM-1z's per-run peak median (0.668 at median peak step 39.1k, marked with an exact open
    diamond at (39.06k, 0.668)) from the step-39.1k cross-sectional curve median (0.642),
    plus a subtle final-checkpoint vertical accent (65.1k) and seed/median legend.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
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


def _load_eval_curves(data_root: Path):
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
    return by_run, run_arm


def build_figure(*, data_root: Path = DEFAULT_DATA_ROOT) -> Figure:
    apply_spacious_style()
    by_run, run_arm = _load_eval_curves(data_root)

    fig = plt.figure(figsize=FIG_SIZE)
    fig.suptitle(
        "Track A (rewriteA): What Component Ablations Inherit — Architectural Scars & Phase Separation",
        x=0.02, y=0.965, ha="left", fontsize=13.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.02, 0.915,
        "Takeaway: Retraining from scratch removes weights but keeps architectural scars — and final accuracy alone hides 15/15 acquisition followed by Phase-IV collapse.",
        ha="left", fontsize=10.2, color=INK_MUTED,
    )

    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.02, 1.38],
        left=0.02, right=0.985, bottom=0.13, top=0.83, wspace=0.18,
    )

    # ------------------------------------------------------------------
    # Panel (a): Three Inheritances Filter + 7-Call Cycle Anatomy
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(-0.15, 10)
    ax_a.axis("off")
    ax_a.set_title("(a) What scratch retraining leaves behind", loc="left", pad=8, fontsize=11.8)

    # Dedicated non-arm crimson for Architectural Scar S & collapse accents
    # (keeps #D55E00 orange 100% exclusive to the LT-g7 model!)
    SCAR_CRIMSON = "#a83232"
    RECIPE_SLATE = "#6e6556"

    layers = [
        (8.62, "1. Inherited Weights", "Removed by retraining from scratch", "#f2f2f0", "#888888", "REMOVED"),
        (7.12, "2. Inherited Recipes", r"Reused lr $10^{-4}$, weight decay $1.0$, batch $2048$", "#f7f5f0", RECIPE_SLATE, "INHERITED"),
        (5.62, "3. Architectural Scars", r"Wiring built around excised $z_H$: $(H, P, S)$", "#fdf2f2", SCAR_CRIMSON, "INHERITED"),
    ]
    for y0, title, desc, fc, ec, badge in layers:
        ax_a.add_patch(mpatches.FancyBboxPatch(
            (0.10, y0), 9.8, 1.18, boxstyle="round,pad=0.12",
            facecolor=fc, edgecolor=ec, lw=1.2, zorder=2,
        ))
        ax_a.text(0.38, y0 + 0.78, title, ha="left", va="center", fontsize=9.8, fontweight="bold", color=INK)
        ax_a.text(0.38, y0 + 0.30, desc, ha="left", va="center", fontsize=8.8, color=INK_MUTED)
        b_fc = "#dddddd" if badge == "REMOVED" else ec
        b_tc = "#555555" if badge == "REMOVED" else "white"
        ax_a.text(9.65, y0 + 0.59, badge, ha="right", va="center", fontsize=8.6, fontweight="bold",
                  color=b_tc, bbox=dict(boxstyle="round,pad=0.18", facecolor=b_fc, edgecolor="none"))

    # Zoomed 1-cycle (7-call) anatomical comparison with crisp breathing room above call boxes
    ax_a.text(
        0.10, 5.15,
        r"Anatomical zoom: 1 of 3 cycles (calls 1–7; $C = 42, G = 14$)",
        ha="left", va="center", fontsize=9.2, fontweight="bold", color=INK,
    )

    strip_rows = [
        (3.65, "TRM\n(2 states)", ARM_COLORS["TRM"], "trm"),
        (2.30, "TRM-1z\n(ablation)", ARM_COLORS["TRM-1z"], "scar"),
        (0.95, "LT-g7\n(separate)", ARM_COLORS["LT-g7"], "clean"),
    ]
    for c in range(1, 8):
        x_box = 1.90 + (c - 1) * 0.88
        ax_a.text(x_box + 0.37, 4.68, f"call {c}", ha="center", va="center",
                  fontsize=8.2, color=SCAR_CRIMSON if c == 7 else INK_MUTED,
                  fontweight="bold" if c == 7 else "normal")

    for y_row, name, col, mode in strip_rows:
        ax_a.text(0.10, y_row + 0.37, name, ha="left", va="center", fontsize=9.1,
                  fontweight="bold", color=col, linespacing=1.08)
        for c in range(1, 8):
            x_box = 1.90 + (c - 1) * 0.88
            is_7 = c == 7
            if mode == "clean":
                fc, ec, hatch, txt = col, INK, "", r"$z{+}x$"
            elif mode == "trm":
                fc = "#9ecae1" if is_7 else col
                ec, hatch = INK, ""
                txt = r"$z_H$" if is_7 else r"$z_L{+}x$"
            else:
                fc = "#fdf2f2" if is_7 else col
                ec = SCAR_CRIMSON if is_7 else INK
                hatch = "///" if is_7 else ""
                txt = r"no $x$" if is_7 else r"$z{+}x$"
            ax_a.add_patch(mpatches.Rectangle(
                (x_box, y_row), 0.74, 0.74,
                facecolor=fc, edgecolor=ec, lw=1.6 if (mode == "scar" and is_7) else 0.85,
                hatch=hatch, zorder=3,
            ))
            tc = SCAR_CRIMSON if (is_7 and mode == "scar") else (INK if (is_7 and mode == "trm") else "white")
            bbox_kw = dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92) if (is_7 and mode == "scar") else None
            ax_a.text(x_box + 0.37, y_row + 0.37, txt, ha="center", va="center",
                      fontsize=8.2, fontweight="bold" if is_7 else "normal", color=tc,
                      bbox=bbox_kw, zorder=4)

    x7_right = 1.90 + 6 * 0.88 + 0.76
    ax_a.annotate(
        "Architectural\n" + r"Scar $S$" + "\n" + r"(omits $x$ at" + "\ncalls 7,14,21)",
        xy=(x7_right, 2.67), xytext=(9.90, 2.67),
        ha="right", va="center", fontsize=8.5, fontweight="bold", color=SCAR_CRIMSON,
        linespacing=1.12,
        arrowprops=dict(arrowstyle="->", lw=1.35, color=SCAR_CRIMSON),
    )

    ax_a.add_patch(mpatches.FancyBboxPatch(
        (0.10, -0.10), 9.8, 0.84, boxstyle="round,pad=0.10",
        facecolor="#fafafa", edgecolor="#cccccc", lw=0.8, zorder=2,
    ))
    ax_a.text(
        5.0, 0.32,
        r"Observation 1 ($h = 1$, CPU eager): TRM-1z = LT-g7 + $(H, P, S)$ bitwise;" + "\n"
        r"reverting any single bundle shifts float32 loss by $0.44$–$1.17$.",
        ha="center", va="center", fontsize=8.4, color=INK_MUTED, fontweight="bold", linespacing=1.18,
    )

    # ------------------------------------------------------------------
    # Panel (b): Real Judged Sudoku-Extreme Trajectories (EXP-028)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    steps_k = sorted({s / 1000.0 for pts in by_run.values() for s, _ in pts})

    ax_b.axvspan(4.0, 39.1, color="#f6f9fc", zorder=0)
    ax_b.axvspan(39.1, 65.1, color="#fdf3ef", alpha=0.85, zorder=0)
    ax_b.axvline(39.1, color=INK_MUTED, lw=1.15, ls="--", zorder=2)
    ax_b.axvline(65.1, color="#444444", lw=1.05, ls=":", zorder=2)

    ax_b.text(21.5, 0.89, "Acquisition (0 – 39.1k)", ha="center", va="top",
              fontsize=9.5, fontweight="bold", color=INK_MUTED)
    ax_b.text(50.5, 0.89, "Phase-IV Retention (>39.1k)", ha="center", va="top",
              fontsize=9.5, fontweight="bold", color=SCAR_CRIMSON)
    ax_b.text(65.1, 0.89, "Final\nread", ha="center", va="top",
              fontsize=8.1, fontweight="bold", color="#444444",
              bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#bbbbbb", lw=0.5))

    med_by_arm: dict[str, list[float]] = {}
    peak_meds: dict[str, float] = {}
    peak_step_meds: dict[str, float] = {}
    for arm in ("LT-g7", "TRM", "TRM-1z"):
        col = ARM_COLORS[arm]
        mk = ARM_MARKERS[arm]
        arm_runs = [r for r, a in run_arm.items() if a == arm]
        for r in arm_runs:
            xs = [s / 1000.0 for s, _ in by_run[r]]
            ys = [v for _, v in by_run[r]]
            ax_b.plot(xs, ys, color=col, alpha=0.20, lw=0.85, zorder=2)
        meds = [
            statistics.median(v for r in arm_runs for s, v in by_run[r] if abs(s / 1000.0 - sk) < 1e-6)
            for sk in steps_k
        ]
        med_by_arm[arm] = meds
        peak_meds[arm] = statistics.median(max(v for _, v in by_run[r]) for r in arm_runs)
        peak_step_meds[arm] = statistics.median(max(by_run[r], key=lambda p: p[1])[0] / 1000.0 for r in arm_runs)
        ax_b.plot(steps_k, meds, color=col, lw=2.5, marker=mk, ms=5.2, zorder=4)

    # Exact per-run peak diamond for TRM-1z at (median peak step = 39.06k, per-run peak median = 0.6678)
    noz_pstep = peak_step_meds["TRM-1z"]
    noz_pmed = peak_meds["TRM-1z"]
    ax_b.scatter([noz_pstep], [noz_pmed], s=105, marker="D", facecolor="white",
                 edgecolor=ARM_COLORS["TRM-1z"], lw=2.0, zorder=6)

    # Direct right-edge end labels
    ax_b.text(66.5, med_by_arm["LT-g7"][-1] + 0.025,
              f"LT-g7\nfinal {med_by_arm['LT-g7'][-1]:.3f} (peak {peak_meds['LT-g7']:.3f})",
              ha="left", va="center", fontsize=9.1, fontweight="bold", color=ARM_COLORS["LT-g7"], linespacing=1.12)
    ax_b.text(66.5, med_by_arm["TRM"][-1] - 0.028,
              f"TRM\nfinal {med_by_arm['TRM'][-1]:.3f} (peak {peak_meds['TRM']:.3f})",
              ha="left", va="center", fontsize=9.1, fontweight="bold", color=ARM_COLORS["TRM"], linespacing=1.12)
    ax_b.text(66.5, med_by_arm["TRM-1z"][-1],
              f"TRM-1z\nfinal {med_by_arm['TRM-1z'][-1]:.3f} (peak {peak_meds['TRM-1z']:.3f})",
              ha="left", va="center", fontsize=9.1, fontweight="bold", color=ARM_COLORS["TRM-1z"], linespacing=1.12)

    # Numerically exact callouts pointing to exact diamond (0.668) & collapse curve
    ax_b.annotate(
        "TRM-1z acquires the task!\n"
        "15/15 seeds peak in 0.631–0.725\n"
        "(per-run peak med. 0.668; med. step 39.1k)",
        xy=(noz_pstep, noz_pmed), xytext=(7.2, 0.145),
        ha="left", va="center", fontsize=8.8, fontweight="bold", color=ARM_COLORS["TRM-1z"],
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=ARM_COLORS["TRM-1z"], lw=1.0),
        arrowprops=dict(arrowstyle="->", lw=1.4, color=ARM_COLORS["TRM-1z"], connectionstyle="arc3,rad=-0.16"),
        zorder=6,
    )

    ax_b.annotate(
        "Phase-IV retention collapse\n"
        "15/15 seeds drop > 0.10\n"
        "(median drop −0.289; 0/15 ≥ 0.60)",
        xy=(52.1, med_by_arm["TRM-1z"][7]), xytext=(52.8, 0.145),
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=SCAR_CRIMSON,
        linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fdf5f5", edgecolor=SCAR_CRIMSON, lw=1.0),
        arrowprops=dict(arrowstyle="->", lw=1.4, color=SCAR_CRIMSON),
        zorder=6,
    )

    # Compact upper-left encoding legend (explicitly clarifies all 3 right-hand peaks are per-run medians)
    leg_handles = [
        Line2D([], [], color=INK_MUTED, lw=0.9, alpha=0.45, label="Thin: 15 seeds"),
        Line2D([], [], color=INK, lw=2.3, label="Thick: step median"),
        Line2D([], [], color=ARM_COLORS["TRM-1z"], marker="D", mfc="white", ms=6.2, ls="none", label="Per-run peak median (all arms)"),
    ]
    ax_b.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.005, 0.94), fontsize=8.2, handlelength=1.4, labelspacing=0.25)

    ax_b.set_xlim(4.0, 84.5)
    ax_b.set_ylim(0.0, 0.92)
    ax_b.set_xticks([13.0, 26.0, 39.1, 52.1, 65.1])
    ax_b.set_xticklabels(["13k", "26k", "39.1k", "52.1k", "65.1k"])
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_xlabel(r"Sudoku-Extreme training step (EXP-028, $h = 16$, 15 seeds/arm, judged)")
    ax_b.set_ylabel("Held-out puzzle exactness")
    ax_b.set_title("(b) What final accuracy hides: acquisition vs. Phase-IV collapse", loc="left", pad=8, fontsize=11.8)
    ax_b.grid(True, axis="y", color=GRID_LIGHT, lw=0.6, ls=":", zorder=0)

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
