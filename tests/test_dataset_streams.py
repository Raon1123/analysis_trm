"""`puzzle_dataset_streams` / `pretrain_streams`: independent data streams per (seed, block).

CPU only, small synthetic datasets, no training.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import puzzle_dataset
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig
from puzzle_dataset_streams import PuzzleDatasetStreams, block_bit_generator

REPO = Path(__file__).resolve().parents[1]
ORIGINAL_SHA = {
    "puzzle_dataset.py": "2da1c939f424abcf06aa11a989373adf01529755ce63a5bb31402173704341ca",
    "pretrain.py": "db4de92275d71d75e76f43977066ff388fec8269ae005271c8ff648efb9f9bdc",
}


def make_dataset(root: Path, groups: int, puzzles_per_group: int, seq: int = 6, seed: int = 0) -> Path:
    """One example per puzzle; the example index is written into the input tokens."""
    n = groups * puzzles_per_group
    d = root / "train"
    d.mkdir(parents=True, exist_ok=True)
    inputs = np.zeros((n, seq), dtype=np.int32)
    inputs[:, 0], inputs[:, 1] = np.arange(n) // 1000, np.arange(n) % 1000
    np.save(d / "all__inputs.npy", inputs)
    np.save(d / "all__labels.npy", np.random.default_rng(seed).integers(1, 9, (n, seq), dtype=np.int32))
    np.save(d / "all__puzzle_identifiers.npy", np.zeros(n, dtype=np.int32))
    np.save(d / "all__puzzle_indices.npy", np.arange(n + 1, dtype=np.int32))
    np.save(d / "all__group_indices.npy", np.arange(0, n + 1, puzzles_per_group, dtype=np.int32))
    (d / "dataset.json").write_text(json.dumps(dict(
        pad_id=0, ignore_label_id=0, blank_identifier_id=0, vocab_size=1000, seq_len=seq,
        num_puzzle_identifiers=1, total_groups=groups, mean_puzzle_examples=1.0, total_puzzles=n, sets=["all"])))
    return root


def loader(cls, path, seed, batch=8, epochs=3):
    return cls(PuzzleDatasetConfig(seed=seed, dataset_paths=[str(path)], global_batch_size=batch, test_set_mode=False,
                                   epochs_per_iter=epochs, rank=0, num_replicas=1), split="train")


def blocks(ds, n_blocks):
    """[block][batch, row] = example index."""
    out = []
    for _ in range(n_blocks):
        rows = [b["inputs"][:, 0].numpy() * 1000 + b["inputs"][:, 1].numpy() for _s, b, _n in ds]
        out.append(np.stack(rows))
    return out


@pytest.fixture
def grouped(tmp_path):
    return make_dataset(tmp_path / "d", groups=20, puzzles_per_group=7)


def test_original_files_are_unchanged():
    for name, sha in ORIGINAL_SHA.items():
        assert hashlib.sha256((REPO / name).read_bytes()).hexdigest() == sha, name


def test_original_class_replays_neighbouring_seeds(grouped):
    """The property that motivates this module, including the draws made inside _sample_batch."""
    a, b = blocks(loader(PuzzleDataset, grouped, 21), 5), blocks(loader(PuzzleDataset, grouped, 22), 5)
    for i in range(4):
        assert np.array_equal(b[i], a[i + 1])
    assert not np.array_equal(a[0], b[0])


def test_streams_class_does_not_replay(grouped):
    runs = {s: blocks(loader(PuzzleDatasetStreams, grouped, s), 5) for s in (20, 21, 22, 23)}
    digests = [x.tobytes() for r in runs.values() for x in r]
    assert len(set(digests)) == len(digests) == 20


def test_no_shared_stream_for_seeds_0_to_200_and_blocks_1_to_25():
    keys, draws = set(), set()
    pairs = [(s, i) for s in range(201) for i in range(1, 26)]
    for s, i in pairs:
        bg = block_bit_generator(s, i)
        keys.add(tuple(int(x) for x in bg.state["state"]["key"]))
        draws.add(np.random.Generator(bg).permutation(5000).tobytes())
    assert len(keys) == len(draws) == len(pairs) == 5025
    # the additive scheme has 225 distinct generators for the same 5025 pairs
    assert len({s + i for s, i in pairs}) == 225


def test_deterministic(grouped):
    a, b = (blocks(loader(PuzzleDatasetStreams, grouped, 7), 3) for _ in range(2))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_loop_equals_the_parent_when_given_the_parents_generator(grouped):
    """The copied loop differs from the parent in the generator only: same generator, same batches."""
    class Legacy(PuzzleDatasetStreams):
        def _block_rng(self, block):
            return np.random.Generator(np.random.Philox(seed=self.config.seed + block))

    for batch in (8, 13):  # 13 leaves a partial batch, which must be dropped
        a = blocks(loader(PuzzleDataset, grouped, 21, batch=batch), 4)
        b = blocks(loader(Legacy, grouped, 21, batch=batch), 4)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        assert a[0].shape == (20 * 3 // batch, batch)


def test_same_sampling_distribution(grouped):
    """Each epoch visits every group once; the puzzle within a group and the position are uniform."""
    counts = {}
    for cls in (PuzzleDataset, PuzzleDatasetStreams):
        puzzle, position = np.zeros(7), np.zeros((20, 20))
        for seed in range(0, 4000, 100):  # far apart, so the parent's blocks are distinct too
            for block in blocks(loader(cls, grouped, seed, batch=10, epochs=2), 5):
                for epoch in block.reshape(2, 20):
                    assert sorted(epoch // 7) == list(range(20))
                    np.add.at(puzzle, epoch % 7, 1)
                    np.add.at(position, (np.arange(20), epoch // 7), 1)
        counts[cls] = (puzzle, position)
        for obs, df in ((puzzle, 6), (position, 19 * 19)):
            chi2 = ((obs - obs.mean()) ** 2 / obs.mean()).sum()
            assert abs(chi2 - df) < 4.5 * np.sqrt(2 * df), (cls.__name__, chi2, df)
    assert counts[PuzzleDataset][0].sum() == counts[PuzzleDatasetStreams][0].sum() == 40 * 5 * 40


def test_out_of_range_seed_and_block_are_refused():
    for s, i in ((-1, 1), (2**32, 1), (0, 0)):
        with pytest.raises(ValueError):
            block_bit_generator(s, i)


def test_persistent_worker_advances_the_block(grouped):
    """pretrain.py iterates one DataLoader with a persistent worker once per block."""
    from torch.utils.data import DataLoader
    dl = DataLoader(loader(PuzzleDatasetStreams, grouped, 5), batch_size=None, num_workers=1, persistent_workers=True)
    direct = blocks(loader(PuzzleDatasetStreams, grouped, 5), 3)
    assert all(np.array_equal(x, y) for x, y in zip(blocks(dl, 3), direct))


def test_entry_swaps_only_the_dataset_class():
    code = ("import pretrain, inspect; before = dict(vars(pretrain)); import pretrain_streams, puzzle_dataset;"
            "from puzzle_dataset_streams import PuzzleDatasetStreams as S;"
            "changed = [k for k, v in vars(pretrain).items() if before.get(k) is not v];"
            "assert changed == ['PuzzleDataset'], changed; assert pretrain.PuzzleDataset is S;"
            "assert puzzle_dataset.PuzzleDataset is not S")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert puzzle_dataset.PuzzleDataset is PuzzleDataset


def test_entry_resolves_the_same_config_as_pretrain():
    outs = []
    for entry in ("pretrain.py", "pretrain_streams.py"):
        r = subprocess.run([sys.executable, entry, "arch=trm", "seed=1000", "--cfg", "job"], cwd=REPO, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout)
    assert outs[0] == outs[1] and "seed: 1000" in outs[0]
