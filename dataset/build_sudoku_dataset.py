from typing import Optional
import os
import csv
import json
import numpy as np

from argdantic import ArgParser
from pydantic import BaseModel
from tqdm import tqdm
from huggingface_hub import hf_hub_download

from common import PuzzleDatasetMetadata

try:
    import numba
except Exception:  # Without a working numba the original Python loop is used.
    numba = None


cli = ArgParser()


class DataProcessConfig(BaseModel):
    source_repo: str = "sapientinc/sudoku-extreme"
    output_dir: str = "data/sudoku-extreme-full"

    subsample_size: Optional[int] = None
    min_difficulty: Optional[int] = None
    num_aug: int = 0


def shuffle_sudoku(board: np.ndarray, solution: np.ndarray):
    # Create a random digit mapping: a permutation of 1..9, with zero (blank) unchanged
    digit_map = np.pad(np.random.permutation(np.arange(1, 10)), (1, 0))
    
    # Randomly decide whether to transpose.
    transpose_flag = np.random.rand() < 0.5

    # Generate a valid row permutation:
    # - Shuffle the 3 bands (each band = 3 rows) and for each band, shuffle its 3 rows.
    bands = np.random.permutation(3)
    row_perm = np.concatenate([b * 3 + np.random.permutation(3) for b in bands])

    # Similarly for columns (stacks).
    stacks = np.random.permutation(3)
    col_perm = np.concatenate([s * 3 + np.random.permutation(3) for s in stacks])

    # Build an 81->81 mapping. For each new cell at (i, j)
    # (row index = i // 9, col index = i % 9),
    # its value comes from old row = row_perm[i//9] and old col = col_perm[i%9].
    mapping = np.array([row_perm[i // 9] * 9 + col_perm[i % 9] for i in range(81)])

    def apply_transformation(x: np.ndarray) -> np.ndarray:
        # Apply transpose flag
        if transpose_flag:
            x = x.T
        # Apply the position mapping.
        new_board = x.flatten()[mapping].reshape(9, 9).copy()
        # Apply digit mapping
        return digit_map[new_board]

    return apply_transformation(board), apply_transformation(solution)


# --- Fast path ----------------------------------------------------------------
# Same outputs and same use of the global numpy random state as the code using
# csv.reader and shuffle_sudoku, which stays as the reference and the fallback.

def _parse_fast(path: str, min_difficulty: Optional[int]):
    """Locate q and a of the selected rows in a plain CSV.

    Returns (file bytes, q offsets, a offsets), or None if anything is unusual
    (quotes, CR, non-ASCII, a row the reference reader would reject, ...).
    """
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0 or buf.max() >= 128 or np.any(buf == ord('"')) or np.any(buf == ord("\r")):
        return None

    newlines = np.flatnonzero(buf == ord("\n"))
    if buf[-1] != ord("\n"):
        newlines = np.append(newlines, buf.size)
    starts, ends = newlines[:-1] + 1, newlines[1:]  # Data rows; the header is skipped
    if len(starts) == 0 or (ends - starts).max() >= csv.field_size_limit():
        return None

    # Every row must have exactly 4 fields.
    commas = np.flatnonzero(buf == ord(","))
    commas = commas[np.searchsorted(commas, starts[0]):]
    if commas.size != 3 * len(starts):
        return None
    c0, c1, c2 = commas.reshape(-1, 3).T
    if np.any(c0 < starts) or np.any(c2 >= ends):
        return None

    selected = slice(None)
    if min_difficulty is not None:
        first = c2 + 1
        width = ends - first
        if width.min() < 1 or width.max() > 18:
            return None
        rating = np.zeros(len(starts), dtype=np.int64)
        for k in range(width.max()):
            rows = np.flatnonzero(width > k)
            digit = buf[first[rows] + k] - np.uint8(ord("0"))  # Non-digits wrap to > 9
            if digit.max() > 9:
                return None
            rating[rows] = rating[rows] * 10 + digit
        selected = rating >= min_difficulty

    c0, c1, c2 = c0[selected], c1[selected], c2[selected]
    if len(c0) == 0 or np.any(c1 - c0 != 82) or np.any(c2 - c1 != 82):
        return None
    return buf, c0 + 1, c1 + 1


def _gather_boards(buf: np.ndarray, offsets: np.ndarray, blank_dot: bool) -> np.ndarray:
    boards = np.empty((len(offsets), 81), dtype=np.uint8)
    for s in range(0, len(offsets), 65536):  # Chunked to bound the index array
        chunk = buf[offsets[s:s + 65536, None] + np.arange(81)]
        if blank_dot:
            chunk[chunk == ord(".")] = ord("0")
        boards[s:s + 65536] = chunk - np.uint8(ord("0"))
    return boards


try:  # Fails without numba or a writable compile cache
    @numba.njit(cache=True)
    def _shuffle_raw(x, raw, p):
        # np.random.shuffle on raw MT19937 words (masked rejection sampling).
        # Returns the new position, or -1 if raw is exhausted.
        for i in range(len(x) - 1, 0, -1):
            mask = i
            mask |= mask >> 1
            mask |= mask >> 2
            mask |= mask >> 4
            while True:
                if p >= len(raw):
                    return -1
                j = int(raw[p]) & mask
                p += 1
                if j <= i:
                    break
            x[i], x[j] = x[j], x[i]
        return p

    @numba.njit(cache=True)
    def _augment_raw(raw, inputs, labels, num_augments, out_inputs, out_labels):
        # shuffle_sudoku for every board, in order. Returns the number of words
        # consumed, or -1 if raw is too short.
        digit_map = np.zeros(10, dtype=np.int64)
        order = np.zeros(3, dtype=np.int64)
        within = np.zeros(3, dtype=np.int64)
        row_perm = np.zeros(9, dtype=np.int64)
        col_perm = np.zeros(9, dtype=np.int64)
        p = 0
        o = 0
        for n in range(inputs.shape[0]):
            out_inputs[o] = inputs[n]
            out_labels[o] = labels[n]
            o += 1
            for _ in range(num_augments):
                for d in range(10):
                    digit_map[d] = d
                p = _shuffle_raw(digit_map[1:], raw, p)
                if p < 0 or p + 2 > len(raw):
                    return -1
                # np.random.rand()
                u = ((int(raw[p]) >> 5) * 67108864.0 + (int(raw[p + 1]) >> 6)) / 9007199254740992.0
                transpose = u < 0.5
                p += 2
                for perm in (row_perm, col_perm):
                    for i in range(3):
                        order[i] = i
                    p = _shuffle_raw(order, raw, p)
                    if p < 0:
                        return -1
                    for b in range(3):
                        for i in range(3):
                            within[i] = i
                        p = _shuffle_raw(within, raw, p)
                        if p < 0:
                            return -1
                        for i in range(3):
                            perm[b * 3 + i] = order[b] * 3 + within[i]
                for i in range(9):
                    for j in range(9):
                        r = row_perm[i]
                        c = col_perm[j]
                        src = c * 9 + r if transpose else r * 9 + c
                        out_inputs[o, i * 9 + j] = digit_map[inputs[n, src]]
                        out_labels[o, i * 9 + j] = digit_map[labels[n, src]]
                o += 1
        return p
except Exception:
    numba = None


def _augment_fast(inputs: np.ndarray, labels: np.ndarray, num_augments: int, progress=None):
    """inputs, labels: (N, 81) uint8 with values 0..9, num_augments > 0."""
    group = 1 + num_augments
    out_inputs = np.empty((len(inputs) * group, 81), dtype=np.int64)
    out_labels = np.empty_like(out_inputs)
    bit_generator = np.random.get_bit_generator()

    step = max(1, 10000 // num_augments)  # Boards per call
    for s in range(0, len(inputs), step):
        e = min(s + step, len(inputs))
        state = bit_generator.state
        size = (e - s) * num_augments * 48 + 1000  # About 32 words are used per augmentation
        while True:
            used = _augment_raw(bit_generator.random_raw(size), inputs[s:e], labels[s:e], num_augments,
                                out_inputs[s * group:e * group], out_labels[s * group:e * group])
            bit_generator.state = state
            if used >= 0:
                break
            size *= 2
        bit_generator.random_raw(used, output=False)  # Advance by exactly what was used
        if progress is not None:
            progress.update(e - s)

    return out_inputs, out_labels


def _fast_augment_works(inputs: np.ndarray, labels: np.ndarray) -> bool:
    """Compare the fast path with shuffle_sudoku on a few boards, leaving the random state untouched."""
    if numba is None:
        return False
    saved = np.random.get_state()
    try:
        inputs, labels = inputs[:3], labels[:3]
        num_augments = 32
        got = _augment_fast(inputs, labels, num_augments)
        got_next = np.random.random_sample(4)

        np.random.set_state(saved)
        ref = ([], [])
        for q, a in zip(inputs.reshape(-1, 9, 9), labels.reshape(-1, 9, 9)):
            for boards in [(q, a)] + [shuffle_sudoku(q, a) for _ in range(num_augments)]:
                ref[0].append(boards[0].reshape(81))
                ref[1].append(boards[1].reshape(81))
        ref_next = np.random.random_sample(4)

        ok = all(np.array_equal(g, np.stack(r)) for g, r in zip(got, ref)) and np.array_equal(got_next, ref_next)
        if not ok:
            print("WARNING: fast augmentation disagrees with shuffle_sudoku; using the slow loop.")
        return ok
    except Exception as error:
        print(f"WARNING: fast augmentation failed ({error!r}); using the slow loop.")
        return False
    finally:
        np.random.set_state(saved)


def _read_csv(path: str, min_difficulty: Optional[int]):
    inputs = []
    labels = []
    
    with open(path, newline="") as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # Skip header
        for source, q, a, rating in reader:
            if (min_difficulty is None) or (int(rating) >= min_difficulty):
                assert len(q) == 81 and len(a) == 81
                
                inputs.append(np.frombuffer(q.replace('.', '0').encode(), dtype=np.uint8).reshape(9, 9) - ord('0'))
                labels.append(np.frombuffer(a.encode(), dtype=np.uint8).reshape(9, 9) - ord('0'))

    return inputs, labels


def _build_reference(inputs, labels, num_augments: int):
    results = {k: [] for k in ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]}
    puzzle_id = 0
    example_id = 0
    
    results["puzzle_indices"].append(0)
    results["group_indices"].append(0)
    
    for orig_inp, orig_out in zip(tqdm(inputs), labels):
        for aug_idx in range(1 + num_augments):
            # First index is not augmented
            if aug_idx == 0:
                inp, out = orig_inp, orig_out
            else:
                inp, out = shuffle_sudoku(orig_inp, orig_out)

            # Push puzzle (only single example)
            results["inputs"].append(inp)
            results["labels"].append(out)
            example_id += 1
            puzzle_id += 1
            
            results["puzzle_indices"].append(example_id)
            results["puzzle_identifiers"].append(0)
            
        # Push group
        results["group_indices"].append(puzzle_id)
        
    # To Numpy
    def _seq_to_numpy(seq):
        arr = np.concatenate(seq).reshape(len(seq), -1)
        
        assert np.all((arr >= 0) & (arr <= 9))
        return arr + 1
    
    return {
        "inputs": _seq_to_numpy(results["inputs"]),
        "labels": _seq_to_numpy(results["labels"]),
        
        "group_indices": np.array(results["group_indices"], dtype=np.int32),
        "puzzle_indices": np.array(results["puzzle_indices"], dtype=np.int32),
        "puzzle_identifiers": np.array(results["puzzle_identifiers"], dtype=np.int32),
    }


def convert_subset(set_name: str, config: DataProcessConfig):
    # Read CSV
    path = hf_hub_download(config.source_repo, f"{set_name}.csv", repo_type="dataset")
    parsed = _parse_fast(path, config.min_difficulty)
    if parsed is None:
        inputs, labels = _read_csv(path, config.min_difficulty)
        total_samples = len(inputs)
    else:
        buf, q_offsets, a_offsets = parsed
        total_samples = len(q_offsets)

    # If subsample_size is specified for the training set,
    # randomly sample the desired number of examples.
    if set_name == "train" and config.subsample_size is not None:
        if config.subsample_size < total_samples:
            indices = np.random.choice(total_samples, size=config.subsample_size, replace=False)
            if parsed is None:
                inputs = [inputs[i] for i in indices]
                labels = [labels[i] for i in indices]
            else:
                q_offsets, a_offsets = q_offsets[indices], a_offsets[indices]

    # Generate dataset
    num_augments = config.num_aug if set_name == "train" else 0

    fast = False
    if parsed is not None:
        inputs = _gather_boards(buf, q_offsets, blank_dot=True)
        labels = _gather_boards(buf, a_offsets, blank_dot=False)
        del buf, parsed
        # Bad characters are left to the reference code, so that it fails as before.
        fast = len(inputs) > 0 and inputs.max() <= 9 and labels.max() <= 9 and (
            num_augments == 0 or (num_augments > 0 and _fast_augment_works(inputs, labels)))
        if not fast:
            inputs, labels = inputs.reshape(-1, 9, 9), labels.reshape(-1, 9, 9)

    if fast:
        num_boards = len(inputs)
        group = 1 + num_augments
        with tqdm(total=num_boards) as progress:
            if num_augments > 0:
                inputs, labels = _augment_fast(inputs, labels, num_augments, progress)
            else:
                progress.update(num_boards)
        inputs += 1
        labels += 1
        results = {
            "inputs": inputs,
            "labels": labels,

            "group_indices": np.arange(num_boards + 1, dtype=np.int32) * group,
            "puzzle_indices": np.arange(len(inputs) + 1, dtype=np.int32),
            "puzzle_identifiers": np.zeros(len(inputs), dtype=np.int32),
        }
    else:
        results = _build_reference(inputs, labels, num_augments)

    # Metadata
    metadata = PuzzleDatasetMetadata(
        seq_len=81,
        vocab_size=10 + 1,  # PAD + "0" ... "9"
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        num_puzzle_identifiers=1,
        total_groups=len(results["group_indices"]) - 1,
        mean_puzzle_examples=1,
        total_puzzles=len(results["group_indices"]) - 1,
        sets=["all"]
    )

    # Save metadata as JSON.
    save_dir = os.path.join(config.output_dir, set_name)
    os.makedirs(save_dir, exist_ok=True)
    
    with open(os.path.join(save_dir, "dataset.json"), "w") as f:
        json.dump(metadata.model_dump(), f)
        
    # Save data
    for k, v in results.items():
        np.save(os.path.join(save_dir, f"all__{k}.npy"), v)
        
    # Save IDs mapping (for visualization only)
    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)


@cli.command(singleton=True)
def preprocess_data(config: DataProcessConfig):
    convert_subset("train", config)
    convert_subset("test", config)


if __name__ == "__main__":
    cli()
