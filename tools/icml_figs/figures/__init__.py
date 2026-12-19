"""Canonical ICML 2027 Matplotlib figure renderers (one module per claim).

Every module exposes:
    render(out_pdf: Path, *, preview_png: bool = True, write_receipt: bool = True) -> QAReport
"""
from . import (
    c1_three_inheritances,
    c2_obs1_identity,
    c4_eps_inversion,
    c5_sudoku_decomp,
    c6_zrank_refutation,
    c7_cg_skeleton,
    fig1_track0_paired_estimands,
    fig1_trackA_scars_and_phases,
    fig1_trackB_trainable_recursion,
)

__all__ = [
    "c1_three_inheritances",
    "c2_obs1_identity",
    "c4_eps_inversion",
    "c5_sudoku_decomp",
    "c6_zrank_refutation",
    "c7_cg_skeleton",
    "fig1_track0_paired_estimands",
    "fig1_trackA_scars_and_phases",
    "fig1_trackB_trainable_recursion",
]
