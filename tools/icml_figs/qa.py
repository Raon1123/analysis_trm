"""Automated pre-flight and post-save QA checks for ICML 2027 Matplotlib figures.

Enforces web-grounded academic figure rules (Rougier, Wilke, Franconeri, ICML Author Guide)
and TRM project guardrails:
  1. Print-size ICML dimensions (3.25 in single-col or 6.75 in double-col).
  2. Minimum readable font size floor (FS_MIN = 7.0 pt at print size).
  3. Zero banned epistemic phrases (e.g., "matched", "equal-compute", "held constant").
  4. Zero text overflow / clipping outside the figure canvas.
  5. Zero Type-3 bitmap fonts in saved PDF (verified via `pdffonts`).
  6. Optional 200 dpi PNG preview export via `pdftoppm` for visual inspection.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from matplotlib.figure import Figure
from matplotlib.text import Text

# Project-wide banned terms / claims (case-insensitive regexes)
BANNED_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    ("matched", r"\bmatched\b"),
    ("equal-compute", r"\bequal[\s\-]+compute\b"),
    ("held constant", r"\bheld\s+constant\b"),
    ("equal capacity", r"\bequal\s+capacity\b"),
    ("compute-clean", r"\bcompute[\s\-]+clean\b"),
    ("ACT cannot rescue", r"\bact\s+cannot\s+rescue\b"),
    ("Omega(log k)", r"(?:\\Omega|Ω)\s*\(\s*log\s*k\s*\)"),
)

ALLOWED_WIDTHS_IN: tuple[float, ...] = (3.25, 6.75)
MAX_HEIGHT_IN: float = 8.5


@dataclass
class QAReport:
    figure_name: str
    width_in: float
    height_in: float
    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    min_font_pt: float | None = None
    text_count: int = 0
    pdf_fonts: list[dict[str, str]] = field(default_factory=list)
    pdf_path: str | None = None
    png_preview_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def write_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n")
        return path


def _iter_visible_texts(fig: Figure) -> Iterable[Text]:
    # Collect hidden tick labels on axes where axis("off") or the axis itself is hidden
    hidden_ticks: set[int] = set()
    for ax in fig.axes:
        if not ax.axison or not ax.xaxis.get_visible():
            for tick in ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks():
                hidden_ticks.add(id(tick.label1))
                hidden_ticks.add(id(tick.label2))
            hidden_ticks.add(id(ax.xaxis.label))
            hidden_ticks.add(id(ax.xaxis.offsetText))
        if not ax.axison or not ax.yaxis.get_visible():
            for tick in ax.yaxis.get_major_ticks() + ax.yaxis.get_minor_ticks():
                hidden_ticks.add(id(tick.label1))
                hidden_ticks.add(id(tick.label2))
            hidden_ticks.add(id(ax.yaxis.label))
            hidden_ticks.add(id(ax.yaxis.offsetText))

    for t in fig.findobj(Text):
        if id(t) in hidden_ticks:
            continue
        if not t.get_visible():
            continue
        txt = t.get_text()
        if not txt or not txt.strip():
            continue
        if t.get_alpha() == 0:
            continue
        yield t


def check_dimensions(
    fig: Figure,
    *,
    allowed_widths: Sequence[float] | None = ALLOWED_WIDTHS_IN,
    width_tol: float = 0.05,
    max_height: float = MAX_HEIGHT_IN,
) -> tuple[list[str], float, float]:
    w, h = float(fig.get_figwidth()), float(fig.get_figheight())
    errs: list[str] = []
    if allowed_widths is not None and len(allowed_widths) > 0:
        if not any(abs(w - aw) <= width_tol for aw in allowed_widths):
            errs.append(
                f"width {w:.3f} in does not match allowed ICML widths {list(allowed_widths)} (±{width_tol} in)"
            )
    if h <= 0 or h > max_height:
        errs.append(f"height {h:.3f} in outside (0, {max_height}] in")
    return errs, w, h


def check_font_floor(fig: Figure, *, fs_min: float = 7.0) -> tuple[list[str], float | None, int]:
    errs: list[str] = []
    min_fs: float | None = None
    count = 0
    for t in _iter_visible_texts(fig):
        fs = float(t.get_fontsize())
        count += 1
        if min_fs is None or fs < min_fs:
            min_fs = fs
        if fs < fs_min - 1e-6:
            snippet = t.get_text().replace("\n", " ")[:48]
            errs.append(f"font {fs:.2f}pt < {fs_min:.1f}pt on {snippet!r}")
    return errs, min_fs, count


def check_banned_words(
    fig: Figure,
    *,
    banned: Sequence[tuple[str, str]] = BANNED_SUBSTRINGS,
) -> list[str]:
    errs: list[str] = []
    for t in _iter_visible_texts(fig):
        txt = t.get_text()
        for label, pattern in banned:
            if re.search(pattern, txt, flags=re.IGNORECASE):
                snippet = txt.replace("\n", " ")[:60]
                errs.append(f"banned term {label!r} found in text {snippet!r}")
    return errs


def check_canvas_overflow(fig: Figure, *, margin_px: float = 2.0) -> list[str]:
    """Draw on Agg canvas and verify no visible text bounding box escapes the figure frame."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    errs: list[str] = []
    for t in _iter_visible_texts(fig):
        # Ignore texts clipped intentionally inside an Axes clip box
        if t.get_clip_on() and t.axes is not None:
            continue
        try:
            tb = t.get_window_extent(renderer=renderer)
        except Exception:
            continue
        if tb.width == 0 and tb.height == 0:
            continue
        if (
            tb.x0 < fig_bbox.x0 - margin_px
            or tb.y0 < fig_bbox.y0 - margin_px
            or tb.x1 > fig_bbox.x1 + margin_px
            or tb.y1 > fig_bbox.y1 + margin_px
        ):
            snippet = t.get_text().replace("\n", " ")[:48]
            errs.append(
                f"text overflow outside canvas: {snippet!r} "
                f"(bbox=[{tb.x0:.1f},{tb.y0:.1f},{tb.x1:.1f},{tb.y1:.1f}] vs "
                f"canvas=[{fig_bbox.x0:.1f},{fig_bbox.y0:.1f},{fig_bbox.x1:.1f},{fig_bbox.y1:.1f}])"
            )
    return errs


def audit_pdf_fonts(pdf_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Inspect embedded PDF fonts via `pdffonts` and fail if any Type 3 font appears."""
    pdffonts = shutil.which("pdffonts")
    if pdffonts is None:
        return [], []
    proc = subprocess.run(
        [pdffonts, str(pdf_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = proc.stdout.strip().splitlines()
    fonts: list[dict[str, str]] = []
    errs: list[str] = []
    for line in lines[2:]:
        parts = line.split()
        if len(parts) < 5:
            continue
        name = parts[0]
        # Font type can be two tokens, e.g. "Type 1", "Type 3", "CID TrueType", "TrueType"
        if parts[1] in ("Type", "CID"):
            ftype = f"{parts[1]} {parts[2]}"
            enc = parts[3]
            emb = parts[4]
        else:
            ftype = parts[1]
            enc = parts[2]
            emb = parts[3]
        fonts.append({"name": name, "type": ftype, "encoding": enc, "emb": emb})
        if "type 3" in ftype.lower():
            errs.append(f"forbidden Type 3 font in {pdf_path.name}: {name}")
        if emb.lower() != "yes":
            errs.append(f"non-embedded font in {pdf_path.name}: {name} ({ftype})")
    return errs, fonts


def render_pdf_preview_png(pdf_path: Path, out_png: Path | None = None, *, dpi: int = 200) -> Path | None:
    """Render first page of a vector PDF to PNG using `pdftoppm` for visual QA inspection."""
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm is None:
        return None
    if out_png is None:
        out_png = pdf_path.with_suffix(".png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    prefix = out_png.with_suffix("")
    subprocess.run(
        [pdftoppm, "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(prefix)],
        check=True,
        capture_output=True,
        text=True,
    )
    return out_png


def audit_figure(
    fig: Figure,
    figure_name: str,
    *,
    fs_min: float = 7.0,
    allowed_widths: Sequence[float] | None = ALLOWED_WIDTHS_IN,
    check_overflow: bool = True,
) -> QAReport:
    violations: list[str] = []
    dim_errs, w, h = check_dimensions(fig, allowed_widths=allowed_widths)
    violations.extend(dim_errs)

    font_errs, min_fs, text_count = check_font_floor(fig, fs_min=fs_min)
    violations.extend(font_errs)

    violations.extend(check_banned_words(fig))

    if check_overflow:
        violations.extend(check_canvas_overflow(fig))

    return QAReport(
        figure_name=figure_name,
        width_in=round(w, 4),
        height_in=round(h, 4),
        passed=len(violations) == 0,
        violations=violations,
        min_font_pt=round(min_fs, 2) if min_fs is not None else None,
        text_count=text_count,
    )
