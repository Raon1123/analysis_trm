# `tools/icml_figs` — ICML 2027 Unified Matplotlib Figure Kit

ICML 2027 3개 원고 트랙(`Track 0`, `Track A`, `Track B`) 공용 Figure 렌더링·자동 QA 패키지입니다.
시각화 규칙 및 주장별 상세 카탈로그 정본: `lab/25_figures/11_lab-curated/2026-12-14_icml27-figure-style-and-claim-catalog.md`.

## 패키지 구조

```text
tools/icml_figs/
├── style.py          # ICML 치수(3.25/6.75in), Okabe-Ito 팔레트, rcParams, Clopper-Pearson 반전
├── qa.py             # 자동 QA (치수, >=7.0pt, 금지어, 캔버스 클리핑, pdffonts Type-3, PNG 미리보기)
├── registry.py       # 3-트랙 전체 Figure 선언형 레지스트리 (Claim, Track, Status, Provenance)
├── cli.py            # 통합 CLI (list / build / audit / sync)
├── __main__.py       # `python -m tools.icml_figs` 진입점
└── figures/          # 주장별 단일 책임 Figure 모듈 (각 모듈은 render(out_pdf, ...) 노출)
    ├── c1_three_inheritances.py
    ├── c2_obs1_identity.py
    ├── c4_eps_inversion.py
    ├── c5_sudoku_decomp.py
    ├── c6_zrank_refutation.py
    └── c7_cg_skeleton.py
```

### 레거시 Figure 디렉터리와의 경계
- `tools/icml_figs/` **(현행 정본)**: ICML 2027 3-트랙 원고용 통합 Matplotlib 패키지.
- `lab/23_reports/.../tex_*/figs/`: 트랙별 thin wrapper(`fig_sudoku_decomp.py`, `make_fig_cg.py`)와 `WITHHELD` 확증 빈 틀(`fig_main.py`, `fig_cube.py`, `fig_phases.py`).
- `tools/figures/` *(레거시, Nov 2026)*: reader-first 탐색 파일럿 파이프라인 (`tests/test_figures_*.py` 유지용, 수정 금지).
- `analysis/` *(레거시, Jun–Oct 2026)*: 초기 탐색·진단 스크립트 모음.

## 자주 쓰는 CLI 명령

```bash
# 1. 등록된 모든 Figure 목록·상태 확인
CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs list

# 2. 전체 신규·통합 Figure 빌드 + WITHHELD/외부 Figure 감사 (reports/figures/2026-12-14_icml27-claim-figures/)
CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs build --all --include-audit

# 3. 특정 Figure 또는 특정 트랙만 빌드
CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs build fig_obs1_identity fig_eps_inversion
CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs build --track A

# 4. Track A / B 원고 figs/ 디렉터리로 안전하게 동기화 (dry-run 선확인)
CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs sync --track B --dry-run
CUDA_VISIBLE_DEVICES="" uv run python -m tools.icml_figs sync --track B

# 5. 단위·스모크 테스트
CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_icml_fig_kit.py -q
```

## 새 Claim Figure 추가 절차 (3단계)
1. `tools/icml_figs/figures/<claim_slug>.py`에 `render(out_pdf: Path, *, preview_png=True, write_receipt=True) -> QAReport` 작성 (`apply_icml_style()` + `finalize_figure()` 사용).
2. `tools/icml_figs/figures/__init__.py`와 `tools/icml_figs/registry.py`의 `REGISTRY`에 항목 등록.
3. `python -m tools.icml_figs build <fig_id>` 실행 후 생성된 `*.png` 미리보기를 육안 확인하고 `tests/test_icml_fig_kit.py` 실행.
