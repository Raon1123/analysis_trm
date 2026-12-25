"""The fast paths of dataset/build_sudoku_dataset.py must match the reference code byte for byte."""
import hashlib
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset"))
import build_sudoku_dataset as sudoku  # noqa: E402

HEADER = "source,question,answer,rating"


def _rows(n, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        answer = "".join(map(str, rng.integers(1, 10, 81)))
        question = "".join(c if rng.random() < 0.4 else "." for c in answer)
        rows.append(f"src{i % 3},{question},{answer},{rng.integers(0, 100)}")
    return rows


def _text(rows, newline="\n", end=True):
    return newline.join([HEADER] + rows) + (newline if end else "")


def _run(tmp_path, monkeypatch, name, csv_text, reference, **options):
    """Build both splits. Returns (error, output files, random state afterwards)."""
    source = tmp_path / f"{name}.csv"
    source.write_bytes(csv_text.encode())
    out = tmp_path / name
    with monkeypatch.context() as m:
        m.setattr(sudoku, "hf_hub_download", lambda *args, **kwargs: str(source))
        if reference:
            m.setattr(sudoku, "_parse_fast", lambda *args: None)
        config = sudoku.DataProcessConfig(output_dir=str(out), **options)
        np.random.seed(1234)
        np.random.standard_normal()  # Leaves a cached Gaussian, which must survive
        error = None
        try:
            sudoku.convert_subset("train", config)
            sudoku.convert_subset("test", config)
        except Exception as e:
            error = type(e)
        state = np.random.get_state()
    files = {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}
    return error, files, (state[1].tobytes(),) + tuple(state[2:])


def _assert_same(tmp_path, monkeypatch, csv_text, **options):
    fast = _run(tmp_path, monkeypatch, "fast", csv_text, reference=False, **options)
    ref = _run(tmp_path, monkeypatch, "ref", csv_text, reference=True, **options)
    assert fast == ref
    return fast


@pytest.mark.parametrize("options", [
    {},
    {"num_aug": 7},
    {"subsample_size": 5, "num_aug": 30},
    {"subsample_size": 1000, "num_aug": 2},
    {"min_difficulty": 50, "num_aug": 3},
    {"subsample_size": 4, "min_difficulty": 20},
])
def test_matches_reference(tmp_path, monkeypatch, options):
    error, files, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(40)), **options)
    assert error is None
    assert len(files) == 13
    test_rows = np.load(tmp_path / "fast" / "test" / "all__inputs.npy")
    assert test_rows.dtype == np.uint8  # The test split is never augmented


def test_fast_path_is_used(tmp_path, monkeypatch):
    if sudoku.numba is None:
        pytest.skip("numba not available")

    def fail(*args):
        raise AssertionError("reference path used")

    monkeypatch.setattr(sudoku, "_build_reference", fail)
    error, _, _ = _run(tmp_path, monkeypatch, "fast", _text(_rows(20), end=False), reference=False, num_aug=5)
    assert error is None


def _two_boards_per_call(monkeypatch):
    monkeypatch.setattr(sudoku, "_boards_per_call", lambda num_augments: 2)


def test_many_calls_match_reference(tmp_path, monkeypatch):
    _two_boards_per_call(monkeypatch)
    error, _, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(7)), num_aug=30)
    assert error is None


def test_short_random_buffer_is_retried():
    if sudoku.numba is None:
        pytest.skip("numba not available")
    boards = np.ones((1, 81), dtype=np.uint8)
    out = np.empty((11, 81), dtype=np.int64)
    np.random.seed(0)
    raw = np.random.get_bit_generator().random_raw(20)
    assert sudoku._augment_raw(raw, boards, boards, 10, out, out.copy()) == -1


def test_overrun_retry_matches_reference(tmp_path, monkeypatch):
    if sudoku.numba is None:
        pytest.skip("numba not available")
    kernel = sudoku._augment_raw
    calls = []

    def overrun_every_first_call(raw, *args):
        calls.append(len(raw))
        return -1 if len(calls) % 2 else kernel(raw, *args)

    monkeypatch.setattr(sudoku, "_augment_raw", overrun_every_first_call)
    _two_boards_per_call(monkeypatch)
    fast = _run(tmp_path, monkeypatch, "fast", _text(_rows(4)), reference=False, num_aug=30)
    ref = _run(tmp_path, monkeypatch, "ref", _text(_rows(4)), reference=True, num_aug=30)
    assert fast == ref and fast[0] is None
    assert calls[1] == 2 * calls[0]


@pytest.mark.parametrize("options", [{"num_aug": 3}, {"min_difficulty": 0}])
def test_no_trailing_newline_matches_reference(tmp_path, monkeypatch, options):
    error, _, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(20), end=False), **options)
    assert error is None


@pytest.mark.parametrize("csv_text", [
    _text(_rows(10), newline="\r\n"),
    _text(['"a,b",' + row.split(",", 1)[1] for row in _rows(10)]),
    _text(_rows(10)).replace("src0", "s\u00e9"),
], ids=["crlf", "quoted", "non_ascii"])
def test_unusual_csv_uses_reference(tmp_path, monkeypatch, csv_text):
    error, files, _ = _assert_same(tmp_path, monkeypatch, csv_text, num_aug=2)
    assert error is None and files


def _broken(row_edit, index=7):
    rows = _rows(12)
    rows[index] = row_edit(rows[index].split(","))
    return _text(rows)


@pytest.mark.parametrize("csv_text, options", [
    (_broken(lambda f: ",".join(f[:3])), {}),
    (_broken(lambda f: ",".join(f + ["x"])), {}),
    (_broken(lambda f: ""), {}),
    (_broken(lambda f: ",".join([f[0], f[1][:-1], f[2], f[3]])), {}),
    (_broken(lambda f: ",".join([f[0], f[1][:-1], f[2] + "1", f[3]])), {}),
    (_broken(lambda f: ",".join(f[:3] + ["hard"])), {"min_difficulty": 1}),
    (_broken(lambda f: ",".join([f[0], "x" + f[1][1:], f[2], f[3]])), {"num_aug": 2}),
    (_broken(lambda f: ",".join([f[0], f[1], "." + f[2][1:], f[3]])), {}),
], ids=["3_fields", "5_fields", "blank", "short_q", "shifted", "bad_rating", "bad_char", "dot_in_answer"])
def test_bad_rows_fail_as_before(tmp_path, monkeypatch, csv_text, options):
    error, files, _ = _assert_same(tmp_path, monkeypatch, csv_text, **options)
    assert error is not None and not files


def test_nothing_selected_fails_as_before(tmp_path, monkeypatch):
    error, files, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(5)), min_difficulty=1000)
    assert error is not None and not files


@pytest.mark.parametrize("wrong_part", ["last_row", "first_row_of_last_call", "final_state", "exception"])
def test_wrong_fast_output_falls_back(tmp_path, monkeypatch, capsys, wrong_part):
    if sudoku.numba is None:
        pytest.skip("numba not available")
    real = sudoku._augment_fast

    def wrong(*args):
        inputs, labels, states = real(*args)  # 4 boards, 2 per call, 31 rows per board
        if wrong_part == "last_row":
            inputs[-1, 0] ^= 1
        elif wrong_part == "first_row_of_last_call":
            labels[2 * 31 + 1, 80] ^= 1
        elif wrong_part == "final_state":
            np.random.random_sample()
            states[-1] = np.random.get_bit_generator().state
        else:
            raise RuntimeError("broken kernel")
        return inputs, labels, states

    monkeypatch.setattr(sudoku, "_augment_fast", wrong)
    _two_boards_per_call(monkeypatch)
    error, _, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(4)), num_aug=30)
    assert error is None
    assert "using the slow loop" in capsys.readouterr().out


def test_correct_fast_output_passes_the_check(tmp_path, monkeypatch, capsys):
    if sudoku.numba is None:
        pytest.skip("numba not available")
    for num_aug, boards in [(1, 70), (7, 1), (600, 23), (11000, 1)]:  # Including one and many boards per call
        error, _, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(boards)), num_aug=num_aug)
        assert error is None
        assert "WARNING" not in capsys.readouterr().out


# sha256 of what the original all-Python builder wrote for _fixed_rows() and seed 2024.
GOLDEN = {
    "train/all__inputs.npy": "9fcc25b9700905685e05bbd3e82eebd970dd2379bf1ba7eb43e73275d89c9ddd",
    "train/all__labels.npy": "c5597a46360cbbfd09b4e61c7607eccb0fb548c1cbb3ba6993ef1f9a5fe3f5c2",
    "test/all__inputs.npy": "dc34d9ae902bfe97637ec31b6159fd30d12660745f81397cf05938b0722d4f70",
    "random_state": "f322c26bd405e798b6455a44ade028450b2c1f48fbf73f37b057135d0e6d0645",
}


def _fixed_rows():
    rows = []
    for i in range(12):
        answer = "".join(str((i + 7 * j + j // 9) % 9 + 1) for j in range(81))
        question = "".join(c if (i + j) % 3 == 0 else "." for j, c in enumerate(answer))
        rows.append(f"s,{question},{answer},{i * 10}")
    return rows


@pytest.mark.parametrize("reference", [False, True], ids=["fast", "reference"])
def test_golden_output(tmp_path, monkeypatch, reference):
    """Catches a change in numpy, numba or either copy of the augmentation."""
    source = tmp_path / "in.csv"
    source.write_text(_text(_fixed_rows()))
    monkeypatch.setattr(sudoku, "hf_hub_download", lambda *args, **kwargs: str(source))
    if reference:
        monkeypatch.setattr(sudoku, "_parse_fast", lambda *args: None)
    elif sudoku.numba is not None:
        monkeypatch.setattr(sudoku, "_build_reference", None)  # Fails if the fast path gives up
        real = sudoku._build_fast

        def only_fast(*args):
            results = real(*args)
            assert results is not None
            return results

        monkeypatch.setattr(sudoku, "_build_fast", only_fast)
    config = sudoku.DataProcessConfig(output_dir=str(tmp_path / "out"), subsample_size=6,
                                      min_difficulty=20, num_aug=25)
    np.random.seed(2024)
    sudoku.convert_subset("train", config)
    sudoku.convert_subset("test", config)

    state = np.random.get_state()
    got = {name: hashlib.sha256((tmp_path / "out" / name).read_bytes()).hexdigest()
           for name in GOLDEN if name != "random_state"}
    got["random_state"] = hashlib.sha256(state[1].tobytes() + str(state[2]).encode()).hexdigest()
    assert got == GOLDEN


def test_unwritable_numba_cache_compiles_uncached(tmp_path, monkeypatch):
    if sudoku.numba is None:
        pytest.skip("numba not available")
    njit = sudoku.numba.njit

    def no_cache_locator(*args, cache=False, **kwargs):
        if cache:
            raise RuntimeError("cannot cache: no locator available")
        return njit(*args, **kwargs)

    try:
        with monkeypatch.context() as m:
            m.setattr(sudoku.numba, "njit", no_cache_locator)
            importlib.reload(sudoku)
        assert sudoku.numba is not None
        error, files, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(5)), num_aug=3)
        assert error is None and files
    finally:
        importlib.reload(sudoku)


def test_without_numba(tmp_path, monkeypatch):
    try:
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "numba", None)  # Makes "import numba" raise ImportError
            importlib.reload(sudoku)
        assert sudoku.numba is None
        error, files, _ = _assert_same(tmp_path, monkeypatch, _text(_rows(10)), num_aug=3)
        assert error is None and files
    finally:
        importlib.reload(sudoku)
