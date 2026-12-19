"""Unified CLI for listing, building, auditing, and syncing ICML 2027 figures.

Usage:
    CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs list
    CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs build --all
    CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs build fig_obs1_identity fig_eps_inversion
    CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs build --track A
    CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs audit
    CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs sync --track B --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from .figures import (
    fig1_track0_paired_estimands,
    fig1_trackA_scars_and_phases,
    fig1_trackB_trainable_recursion,
)
from .qa import audit_figure, audit_pdf_fonts, render_pdf_preview_png
from .registry import DEFAULT_OUT_DIR, REGISTRY, TRACK_DIRS, FigureSpec, filter_registry


def _run_selftest_preview(spec: FigureSpec, out_dir: Path) -> dict:
    assert spec.selftest_script is not None
    proc = subprocess.run(
        [sys.executable, str(spec.selftest_script), "--selftest", "--keep"],
        check=True,
        capture_output=True,
        text=True,
    )
    kept_pdf: Path | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("kept: "):
            kept_pdf = Path(line.split("kept: ", 1)[1].strip())
    assert kept_pdf and kept_pdf.exists(), f"selftest did not output kept pdf: {proc.stdout}"
    dst_pdf = out_dir / f"{spec.fig_id}_selftest.pdf"
    shutil.copy2(kept_pdf, dst_pdf)
    shutil.rmtree(kept_pdf.parent)
    errs, fonts = audit_pdf_fonts(dst_pdf)
    png = render_pdf_preview_png(dst_pdf, dpi=200)
    return {
        "figure_name": f"{spec.fig_id}_selftest",
        "source_script": str(spec.selftest_script),
        "pdf_path": str(dst_pdf),
        "png_preview_path": str(png) if png else None,
        "pdf_font_errors": errs,
        "pdf_font_count": len(fonts),
        "passed": len(errs) == 0,
    }


def _audit_external_pdf(src_pdf: Path, dst_stem: str, out_dir: Path) -> dict:
    dst_pdf = out_dir / f"{dst_stem}.pdf"
    shutil.copy2(src_pdf, dst_pdf)
    errs, fonts = audit_pdf_fonts(dst_pdf)
    png = render_pdf_preview_png(dst_pdf, dpi=200)
    return {
        "figure_name": dst_stem,
        "source_pdf": str(src_pdf),
        "pdf_path": str(dst_pdf),
        "png_preview_path": str(png) if png else None,
        "pdf_font_errors": errs,
        "pdf_font_count": len(fonts),
        "passed": len(errs) == 0,
    }


def cmd_list(args: argparse.Namespace) -> int:
    specs = filter_registry(track=args.track)
    header = f"{'ID':24s} {'Claim':5s} {'Status':9s} {'Tracks':7s} {'Size (in)':11s} Title"
    print(header)
    print("-" * len(header))
    for s in specs:
        tracks = ",".join(s.tracks)
        size = f"{s.size_in[0]:.2f}x{s.size_in[1]:.2f}"
        print(f"{s.fig_id:24s} {s.claim_id:5s} {s.status:9s} {tracks:7s} {size:11s} {s.title}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = None if args.all else (args.fig_ids or None)
    specs = filter_registry(ids=ids, track=args.track, buildable_only=True)
    if not specs:
        print("No buildable figures matched selection.", file=sys.stderr)
        return 1

    manifest: dict[str, dict] = {}
    for spec in specs:
        assert spec.renderer is not None
        out_pdf = out_dir / f"{spec.fig_id}.pdf"
        rep = spec.renderer(out_pdf, preview_png=not args.no_png, write_receipt=not args.no_receipt)
        manifest[spec.fig_id] = rep.to_dict()
        print(
            f"[BUILD] {spec.fig_id:24s} claim={spec.claim_id} passed={rep.passed} "
            f"size={rep.width_in:.2f}x{rep.height_in:.2f}in min_font={rep.min_font_pt}pt"
        )

    if args.include_audit:
        manifest.update(_run_audit_suite(out_dir))

    manifest_path = out_dir / "qa_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    all_ok = all(item["passed"] for item in manifest.values())
    print(f"\nQA PASSED: {all_ok} ({len(manifest)} items) -> {manifest_path}")
    return 0 if all_ok else 1


def _run_audit_suite(out_dir: Path) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for spec in REGISTRY.values():
        if spec.external_pdf is not None and spec.external_pdf.exists():
            stem = f"{spec.fig_id}_withheld_empty" if spec.status == "withheld" else f"{spec.fig_id}_audit"
            res = _audit_external_pdf(spec.external_pdf, stem, out_dir)
            results[stem] = res
            print(f"[AUDIT] {stem:28s} passed={res['passed']} fonts={res['pdf_font_count']}")
        if spec.selftest_script is not None and spec.selftest_script.exists():
            res = _run_selftest_preview(spec, out_dir)
            results[f"{spec.fig_id}_selftest"] = res
            print(f"[SELFTEST] {spec.fig_id:25s} passed={res['passed']} fonts={res['pdf_font_count']}")
    return results


def cmd_audit(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = _run_audit_suite(out_dir)
    manifest_path = out_dir / "audit_manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    all_ok = all(item["passed"] for item in results.values())
    print(f"\nAUDIT PASSED: {all_ok} ({len(results)} items) -> {manifest_path}")
    return 0 if all_ok else 1


def cmd_sync(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    track = args.track.upper()
    if track not in TRACK_DIRS:
        print(f"Unknown track {track!r}; expected one of {list(TRACK_DIRS)}", file=sys.stderr)
        return 2
    dst_dir = TRACK_DIRS[track]
    specs = [s for s in REGISTRY.values() if track in s.track_sync_targets]
    if not specs:
        print(f"No sync-managed figures configured for Track {track}.")
        return 0
    for spec in specs:
        src = out_dir / f"{spec.fig_id}.pdf"
        dst = dst_dir / f"{spec.fig_id}.pdf"
        if not src.exists():
            assert spec.renderer is not None
            if not args.dry_run:
                spec.renderer(src, preview_png=False, write_receipt=False)
        action = "[DRY-RUN] would copy" if args.dry_run else "[SYNC] copied"
        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"{action} {src.name} -> {dst}")
    return 0


def cmd_showcase(args: argparse.Namespace) -> int:
    """Build a single 3-page showcase PDF containing all three tracks' Hero Figure 1s."""
    out_pdf = Path(args.out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig1_track0_paired_estimands", fig1_track0_paired_estimands.build_figure),
        ("fig1_trackA_scars_and_phases", fig1_trackA_scars_and_phases.build_figure),
        ("fig1_trackB_trainable_recursion", fig1_trackB_trainable_recursion.build_figure),
    ]
    with PdfPages(out_pdf) as pdf:
        for name, fn in builders:
            fig = fn()
            rep = audit_figure(fig, name, allowed_widths=None)
            if not rep.passed:
                plt.close(fig)
                raise AssertionError(f"QA failed for {name}: {rep.violations}")
            pdf.savefig(fig)
            plt.close(fig)
    font_errs, fonts = audit_pdf_fonts(out_pdf)
    if font_errs:
        raise AssertionError(f"PDF font QA failed for {out_pdf.name}: {font_errs}")
    print(f"[SHOWCASE] wrote 3-page PDF -> {out_pdf} (fonts={len(fonts)}, type3_errors=0)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m tools.icml_figs", description="ICML 2027 unified figure toolkit")
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all registered ICML 2027 figures")
    p_list.add_argument("--track", choices=["0", "A", "B", "a", "b"], default=None, help="Filter by manuscript track")
    p_list.set_defaults(func=cmd_list)

    p_build = sub.add_parser("build", help="Render figure(s) with automated QA and PNG previews")
    p_build.add_argument("fig_ids", nargs="*", help="Specific figure IDs to build")
    p_build.add_argument("--all", action="store_true", help="Build all registered buildable figures")
    p_build.add_argument("--track", choices=["0", "A", "B", "a", "b"], default=None, help="Filter by track")
    p_build.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for PDF/PNG/QA receipts")
    p_build.add_argument("--no-png", action="store_true", help="Skip 200 dpi PNG preview generation")
    p_build.add_argument("--no-receipt", action="store_true", help="Skip per-figure .qa.json receipt")
    p_build.add_argument("--include-audit", action="store_true", help="Also audit external/WITHHELD figures")
    p_build.set_defaults(func=cmd_build)

    p_audit = sub.add_parser("audit", help="Audit external & WITHHELD figures (incl. --selftest)")
    p_audit.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for previews/manifest")
    p_audit.set_defaults(func=cmd_audit)

    p_sync = sub.add_parser("sync", help="Copy rendered PDFs into a track's figs/ directory")
    p_sync.add_argument("--track", required=True, choices=["0", "A", "B", "a", "b"], help="Target track")
    p_sync.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Source directory of rendered PDFs")
    p_sync.add_argument("--dry-run", action="store_true", help="Print planned copies without modifying files")
    p_sync.set_defaults(func=cmd_sync)

    p_show = sub.add_parser("showcase", help="Build combined 3-page Hero Figure 1 showcase PDF")
    p_show.add_argument(
        "--out-pdf",
        default=str(DEFAULT_OUT_DIR / "icml27_three_tracks_fig1_showcase.pdf"),
        help="Destination path for combined 3-page PDF",
    )
    p_show.set_defaults(func=cmd_showcase)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
