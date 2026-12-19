"""Offline smoke tests for tools/api_seats (no API calls). doc_lint*.py are frozen; never edited here."""
import ast
import importlib
import json
from pathlib import Path

import pytest

SEATS = Path(__file__).resolve().parents[1]


def test_frozen_files_exist_and_schema_parses():
    for n in ("doc_lint.py", "doc_lint_prompt.md", "doc_lint_schema.json", "doc_lint_score.py"):
        assert (SEATS / n).is_file(), n
    schema = json.loads((SEATS / "doc_lint_schema.json").read_text(encoding="utf-8"))
    assert isinstance(schema, dict) and schema.get("type") == "object"


def _price_from_source() -> dict:
    tree = ast.parse((SEATS / "doc_lint.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PRICE" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("PRICE not found")


def _check_price(price: dict) -> None:
    for m in ("claude-sonnet-5-5", "claude-opus-5-5"):
        v = price[m]
        assert len(v) == 4 and all(isinstance(x, float) and x > 0 for x in v), (m, v)


def test_price_shape_from_source():       # does not need the anthropic SDK
    _check_price(_price_from_source())


def test_doc_lint_imports_and_price():
    pytest.importorskip("anthropic")      # doc_lint imports the SDK at module level
    dl = importlib.import_module("tools.api_seats.doc_lint")
    _check_price(dl.PRICE)
    assert dl.SCHEMA and dl.PROMPT


def test_doc_lint_score_imports_and_jaccard():
    pytest.importorskip("yaml")
    sc = importlib.import_module("tools.api_seats.doc_lint_score")
    assert sc.jaccard(set(), set()) == 1.0
    assert sc.jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert sc.jaccard({"a"}, set()) == 0.0
    assert set(sc.LABEL_TO_VERSION) == set(sc.RETURN_OF)
