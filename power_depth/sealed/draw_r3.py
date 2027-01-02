"""Draw the sealed test set of PROTOCOL_R3.md. Usage: python draw_r3.py OUT.npz

For n in 14, 18, 22, 28: `cycle_n{n}` (uniform n-cycles) and `random_n{n}` (uniform permutations), int64, shape (1000, n), all distinct
and all from the 1 in 16 permutations that width.py never trains on. Seed from the operating system, stored inside the file.
Prints only the SHA-256 of the file, and refuses to overwrite an existing one.
"""
import hashlib, os, pathlib, secrets, sys
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "width"))
from width import held_out  # noqa: E402
from draw import random_cycle, random_permutation  # noqa: E402

SIZES, ROWS = (14, 18, 22, 28), 1000


def rows(rng, n, draw, seen):
    out = []
    while len(out) < ROWS:
        batch = np.stack([draw(rng, n) for _ in range(4096)])
        for s in batch[held_out(torch.from_numpy(batch)).numpy()]:
            if len(out) < ROWS and s.tobytes() not in seen:
                seen.add(s.tobytes()); out.append(s)
    return np.stack(out)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python draw_r3.py OUT.npz")
    seed = secrets.randbits(128)
    rng, data = np.random.default_rng(seed), {}
    for n in SIZES:
        seen = set()
        data[f"cycle_n{n}"] = rows(rng, n, random_cycle, seen)
        data[f"random_n{n}"] = rows(rng, n, random_permutation, seen)
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "wb") as f:
        np.savez(f, seed=np.array(f"{seed:032x}"), **data)
    print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
