"""Unified ICML 2027 Matplotlib visual language, helpers, and exact statistical functions.

Design choices grounded in:
- Rougier et al. (PLOS Comput. Biol.), "Ten Simple Rules for Better Figures"
- Claus Wilke, "Fundamentals of Data Visualization"
- Franconeri et al. (PSPI 2021), "The Science of Visual Data Communication"
- ICML Author Guidelines (3.25 in single-col / 6.75 in double-col, Type-42 vector PDF)
- TRM project conventions (Okabe-Ito arm palette, FS_MIN=7.0 pt, WITHHELD guard)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .qa import (  # noqa: E402
    ALLOWED_WIDTHS_IN,
    QAReport,
    audit_figure,
    audit_pdf_fonts,
    render_pdf_preview_png,
)

# --- ICML 2-column physical print dimensions (inches) ---
COL_W: float = 3.25
TEXT_W: float = 6.75

# --- Typography scale (all >= FS_MIN = 7.0 pt at print size) ---
FS_MIN: float = 7.0
FS: float = 7.5
FS_LABEL: float = 8.0
FS_TITLE: float = 8.2

# --- Colorblind-safe Okabe-Ito categorical palette (fixed globally across all tracks) ---
ARM_COLORS: dict[str, str] = {
    "TRM": "#0072B2",      # Blue (two-state parent)
    "LT-g7": "#D55E00",    # Vermilion (separately designed single-state)
    "TRM-1z": "#009E73",   # Bluish green (in-architecture single-state ablation)
    "LT-g7s": "#CC79A7",   # Reddish purple (skip-schedule control)
    "LT-full": "#E69F00",  # Orange (full-gradient baseline)
    "LT-noinj": "#56B4E9", # Sky blue (no re-injection baseline)
    "Untied": "#5D6D7E",   # Neutral slate (untied depth baseline)
    "Queued": "#7D3C98",   # Muted violet (queued separation cell)
}
ARM_ORDER: list[str] = ["TRM", "LT-g7", "TRM-1z"]

# Redundant dual-encoding channels (for grayscale print & CVD safety)
ARM_MARKERS: dict[str, str] = {
    "TRM": "o",
    "LT-g7": "s",
    "TRM-1z": "^",
    "LT-g7s": "D",
    "LT-full": "v",
    "LT-noinj": "P",
    "Untied": "X",
    "Queued": "*",
}
ARM_LINESTYLES: dict[str, str] = {
    "TRM": "-",
    "LT-g7": "--",
    "TRM-1z": "-.",
    "LT-g7s": ":",
}

# Hard-band depth k in {5, 6, 7} colors (Okabe-Ito / Tol safe)
K_COLORS: dict[int, str] = {5: "#CC79A7", 6: "#E69F00", 7: "#332288"}

# Operational 4-phase shading (neutral grayscale so arm hues pop)
PHASE_BANDS: dict[str, str] = {
    "I": "#ffffff",
    "II": "#e8e8e6",
    "III": "#c6c6c2",
    "IV": "#f5f5f3",
}

# Ink & chrome tokens (text/axes/gridlines never wear data hues)
INK: str = "#1a1a1a"
INK_MUTED: str = "#595959"
GRID: str = "#888888"
GRID_LIGHT: str = "#dddddd"
WM_COLOR: str = "#9a9a9a"

WM_MAIN: str = "WITHHELD: runs in progress"
WM_SUB: str = "frame and decision thresholds are pre-registered"

# Diverging & sequential palettes (aligned with analysis/viz_style.py)
DIVERGING_RED: str = "#a83232"
DIVERGING_MID: str = "#f0efec"
DIVERGING_BLUE: str = "#184f95"
SEQUENTIAL_BLUE_STEPS: list[str] = [
    "#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281"
]


def diverging_cmap() -> mcolors.LinearSegmentedColormap:
    return mcolors.LinearSegmentedColormap.from_list(
        "icml_diverging", [DIVERGING_RED, DIVERGING_MID, DIVERGING_BLUE], N=256
    )


def sequential_cmap() -> mcolors.LinearSegmentedColormap:
    return mcolors.LinearSegmentedColormap.from_list(
        "icml_sequential", SEQUENTIAL_BLUE_STEPS, N=256
    )


def apply_icml_style() -> None:
    """Apply canonical ICML 2027 Matplotlib rcParams (sans-serif, Type-42 vector PDF)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial", "Helvetica"],
        "font.size": FS,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "bold",
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "lines.linewidth": 1.1,
        "legend.fontsize": FS,
        "legend.frameon": False,
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "figure.dpi": 200,
    })


def watermark(ax, x: float = 0.5, y: float = 0.5, transform=None, wrap: bool = False, size: float = 8.5):
    """Render standard two-line WITHHELD note for pre-registered unblinded frames."""
    tr = transform if transform is not None else ax.transAxes
    sub = WM_SUB.replace("thresholds are", "thresholds\nare") if wrap else WM_SUB
    nsub = sub.count("\n") + 1
    ax.text(
        x, y, WM_MAIN + "\n" * (nsub + 1),
        transform=tr, ha="center", va="center",
        fontsize=size, color=WM_COLOR, zorder=6, linespacing=1.15,
    )
    ax.text(
        x, y, "\n" + sub if nsub == 1 else "\n" + sub + "\n",
        transform=tr, ha="center", va="center",
        fontsize=FS_MIN, color=WM_COLOR, zorder=6, linespacing=1.15,
    )


def apply_spacious_style() -> None:
    """Apply spacious standalone-PDF rcParams (unconstrained size, 10–13 pt typography, Type-42 PDF)."""
    apply_icml_style()
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.labelsize": 11.0,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "lines.linewidth": 1.6,
        "legend.fontsize": 9.8,
    })


def finalize_figure(
    fig: Figure,
    out_pdf: Path,
    *,
    preview_png: bool = True,
    write_receipt: bool = True,
    strict: bool = True,
    allowed_widths: Sequence[float] | None = ALLOWED_WIDTHS_IN,
    check_overflow: bool = True,
    dpi: int = 200,
) -> QAReport:
    """Run all pre-flight QA checks, save vector PDF, verify PDF fonts, and export PNG/JSON."""
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    report = audit_figure(
        fig,
        figure_name=out_pdf.stem,
        fs_min=FS_MIN,
        allowed_widths=allowed_widths,
        check_overflow=check_overflow,
    )

    if strict and not report.passed:
        plt.close(fig)
        raise AssertionError(
            f"QA failed for {out_pdf.name}:\n  - " + "\n  - ".join(report.violations)
        )

    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)

    pdf_errs, fonts = audit_pdf_fonts(out_pdf)
    report.pdf_fonts = fonts
    report.pdf_path = str(out_pdf)
    if pdf_errs:
        report.violations.extend(pdf_errs)
        report.passed = False
        if strict:
            raise AssertionError(
                f"PDF font QA failed for {out_pdf.name}:\n  - " + "\n  - ".join(pdf_errs)
            )

    if preview_png:
        png = render_pdf_preview_png(out_pdf, dpi=dpi)
        if png is not None:
            report.png_preview_path = str(png)

    if write_receipt:
        report.write_json(out_pdf.with_suffix(".qa.json"))

    return report


# --- Exact finite-sample Clopper-Pearson & E2-CPU margin inversion (dependency-free) ---

def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) <= k) using log-space accumulation for numerical stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(0, k + 1):
        lp = lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(lp)
    return min(1.0, max(0.0, total))


def _binom_sf(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n = math.lgamma(n + 1)
    total = 0.0
    for i in range(k, n + 1):
        lp = lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(lp)
    return min(1.0, max(0.0, total))


def clopper_pearson_interval(k: int, n: int, alpha_one_sided: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - 2*alpha_one_sided) Clopper-Pearson interval [lo, hi] for Bin(n, p).

    Matches scipy.stats.beta.ppf(alpha, k, n-k+1) and beta.ppf(1-alpha, k+1, n-k) to ~1e-12.
    """
    if not (0 <= k <= n and n > 0):
        raise ValueError(f"invalid k={k}, n={n}")

    # Lower bound lo solves P(Bin(n, lo) >= k) = alpha_one_sided
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if _binom_sf(k, n, m) < alpha_one_sided:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)

    # Upper bound hi solves P(Bin(n, hi) <= k) = alpha_one_sided
    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if _binom_cdf(k, n, m) > alpha_one_sided:
                a = m
            else:
                b = m
        hi = 0.5 * (a + b)

    return lo, hi


def exact_margin_inversion(d: int, n: int, alpha_one_sided: float = 0.05) -> tuple[float, float]:
    """Return (eps_SUP(D), eps_NI(D)) = 2 * CP(D + N, 2N; alpha) - 1 (E2-CPU)."""
    lo, hi = clopper_pearson_interval(d + n, 2 * n, alpha_one_sided=alpha_one_sided)
    return 2.0 * lo - 1.0, 2.0 * hi - 1.0
