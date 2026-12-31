"""Draw the sealed test set of PROTOCOL.md. Usage: python draw.py OUT.npz

For n in 32, 64, 128 saves `cycle_n{n}` (uniform single n-cycles) and `random_n{n}`
(uniform permutations): int64, shape (200, n), sigma[b, i] = image of item i, 0-based.
The seed comes from the operating system and is stored inside the file as hex text.
Prints only the SHA-256 of the file, and refuses to overwrite an existing one.
"""
import hashlib
import os
import secrets
import sys

import numpy as np

SIZES = (32, 64, 128)
ROWS = 200


def random_cycle(rng, n):
    """Uniform n-cycle: visit the items in a uniform random order, then close the loop."""
    order = rng.permutation(n)
    sigma = np.empty(n, dtype=np.int64)
    sigma[order] = np.roll(order, -1)
    return sigma


def random_permutation(rng, n):
    return rng.permutation(n).astype(np.int64)


def distinct_rows(rng, n, draw, seen):
    """ROWS draws, redrawing any row already in `seen` (shared by both sets of one n)."""
    rows = []
    while len(rows) < ROWS:
        sigma = draw(rng, n)
        if sigma.tobytes() not in seen:
            seen.add(sigma.tobytes())
            rows.append(sigma)
    return np.stack(rows)


def draw_all(seed):
    rng = np.random.default_rng(seed)
    data = {}
    for n in SIZES:
        seen = set()
        data[f"cycle_n{n}"] = distinct_rows(rng, n, random_cycle, seen)
        data[f"random_n{n}"] = distinct_rows(rng, n, random_permutation, seen)
    return data


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python draw.py OUT.npz")
    seed = secrets.randbits(128)
    data = draw_all(seed)
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "wb") as f:
        np.savez(f, seed=np.array(f"{seed:032x}"), **data)
    with open(sys.argv[1], "rb") as f:
        print(hashlib.sha256(f.read()).hexdigest())


if __name__ == "__main__":
    main()
