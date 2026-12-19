"""Claim C4: E2-CPU exact finite-sample margin inversion eps*_NI(D) and eps*_SUP(D).

Computes exact 90% pooled Clopper-Pearson inversion 2 * CP(D + N, 2N; 0.05) - 1
for h=16 (N=45) and h=1 (N=18), matching C_prereg_disclosures.tex tab:app-eps to 4 decimals.
Print size: 6.75 x 2.62 in (ICML double-column).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..qa import QAReport
from ..style import (
    ARM_COLORS,
    FS,
    FS_MIN,
    GRID_LIGHT,
    INK,
    INK_MUTED,
    TEXT_W,
    apply_icml_style,
    exact_margin_inversion,
    finalize_figure,
)


def _draw_panel(
    ax, *, n: int, d_ni: int, d_sup: int, title: str,
    d_min: int, d_max: int, xticks: list[int], show_ylabel: bool,
) -> None:
    ds = np.arange(d_min, d_max + 1)
    pairs = [exact_margin_inversion(int(d), n, alpha_one_sided=0.05) for d in ds]
    eps_sup = np.array([p[0] for p in pairs])
    eps_ni = np.array([p[1] for p in pairs])
    gamma_hat = ds / float(n)

    ax.axvspan(d_min, d_ni + 0.5, color="#e8f5ef", alpha=0.85, zorder=0)
    ax.axvspan(d_sup - 0.5, d_max, color="#e8f1fa", alpha=0.85, zorder=0)

    ax.axhline(0.25, color=INK, lw=0.85, ls="--", zorder=2)
    ax.axhline(0.15, color=INK_MUTED, lw=0.6, ls=":", zorder=2)
    ax.axhline(0.0, color="#aaaaaa", lw=0.5, ls="-", zorder=1)
    ax.axvline(0.0, color="#aaaaaa", lw=0.5, ls="-", zorder=1)

    ax.fill_between(ds, eps_sup, eps_ni, color="#d9d9d9", alpha=0.45, zorder=1)
    ax.plot(ds, eps_ni, color=ARM_COLORS["LT-g7"], lw=1.6, label=r"$\epsilon^*_{\mathrm{NI}}(D)$ (upper 90%)", zorder=4)
    ax.plot(ds, gamma_hat, color=INK_MUTED, lw=0.9, ls="--", label=r"$\hat{\Gamma}_{\times} = D/N$", zorder=3)
    ax.plot(ds, eps_sup, color=ARM_COLORS["TRM"], lw=1.6, ls="-.", label=r"$\epsilon^*_{\mathrm{SUP}}(D)$ (lower 90%)", zorder=4)

    _, ni_at_dni = exact_margin_inversion(d_ni, n)
    sup_at_dsup, _ = exact_margin_inversion(d_sup, n)
    ax.scatter([d_ni], [ni_at_dni], color=ARM_COLORS["LT-g7"], marker="s", s=34, edgecolor=INK, lw=0.6, zorder=5)
    ax.scatter([d_sup], [sup_at_dsup], color=ARM_COLORS["TRM"], marker="o", s=34, edgecolor=INK, lw=0.6, zorder=5)

    ax.annotate(
        f"D={d_ni} ({ni_at_dni:.3f})",
        xy=(d_ni, ni_at_dni),
        xytext=(d_min + 0.04 * (d_max - d_min), 0.44),
        ha="left", va="center",
        fontsize=FS_MIN, color=ARM_COLORS["LT-g7"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.65, color=ARM_COLORS["LT-g7"]),
    )
    ax.annotate(
        f"D={d_sup}\n({sup_at_dsup:.3f})",
        xy=(d_sup, sup_at_dsup),
        xytext=(d_sup - 0.10 * (d_max - d_min), -0.16),
        ha="center", va="center",
        fontsize=FS_MIN, color=ARM_COLORS["TRM"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.65, color=ARM_COLORS["TRM"]),
    )

    ax.text(
        (d_min + d_ni) / 2.0, 0.85, f"NI-PASS (D <= {d_ni})",
        ha="center", va="top", fontsize=FS_MIN, color=ARM_COLORS["TRM-1z"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82),
    )
    ax.text(
        d_max - 0.02 * (d_max - d_min), 0.85, f"TRM-SUP (D >= {d_sup})",
        ha="right", va="top", fontsize=FS_MIN, color=ARM_COLORS["TRM"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
    )

    ax.text(d_max - 0.02 * (d_max - d_min), 0.275, r"$\epsilon = 0.25$", ha="right", va="bottom",
            fontsize=FS_MIN, color=INK)
    ax.text(d_min + 0.02 * (d_max - d_min), 0.165, r"$\epsilon = 0.15$", ha="left", va="bottom",
            fontsize=FS_MIN, color=INK_MUTED)

    ax.set_xlim(d_min, d_max)
    ax.set_ylim(-0.45, 0.92)
    ax.set_xticks(xticks)
    ax.set_yticks([-0.4, -0.2, 0.0, 0.25, 0.5, 0.75])
    ax.set_yticklabels(["-0.4", "-0.2", "0.0", "0.25", "0.5", "0.75"])
    ax.set_xlabel(r"Net reach diff. $D = \sum_k (x_{\mathrm{TRM},k} - x_{\mathrm{g7},k})$")
    if show_ylabel:
        ax.set_ylabel(r"Exact tipping margin $\epsilon^*(D)$")
    ax.set_title(title, loc="left", pad=5)
    ax.grid(True, axis="y", color=GRID_LIGHT, lw=0.4, ls=":", zorder=0)


def render(out_pdf: Path, *, preview_png: bool = True, write_receipt: bool = True) -> QAReport:
    apply_icml_style()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(TEXT_W, 2.62), sharey=True,
        gridspec_kw={"wspace": 0.14},
    )
    fig.subplots_adjust(left=0.088, right=0.985, bottom=0.315, top=0.875)

    _draw_panel(
        ax_a, n=45, d_ni=3, d_sup=20,
        title=r"(a) $h = 16$ ($N = 45$ runs/arm; exact size $\leq 0.0471$)",
        d_min=-12, d_max=28, xticks=[-10, 0, 10, 20, 28], show_ylabel=True,
    )
    _draw_panel(
        ax_b, n=18, d_ni=-1, d_sup=10,
        title=r"(b) $h = 1$ ($N = 18$ runs/arm; exact size $\leq 0.0444$)",
        d_min=-8, d_max=14, xticks=[-8, -4, 0, 5, 10, 14], show_ylabel=False,
    )

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", bbox_to_anchor=(0.535, 0.005),
        ncol=3, fontsize=FS, handlelength=1.8, columnspacing=1.4,
    )

    return finalize_figure(fig, out_pdf, preview_png=preview_png, write_receipt=write_receipt, strict=True)
