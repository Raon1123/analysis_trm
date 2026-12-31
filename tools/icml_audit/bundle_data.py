"""First-principles checks of the permutation dataset in a bundle."""

from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bundle_design import N

ARRAYS = ("inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices")
# Generator seeds tried when looking for the source stream: small numbers and dates like 20261231.
SEEDS_TRIED = (*range(20000), *(y * 10000 + m * 100 + d for y in range(2020, 2031) for m in range(1, 13)
                                for d in range(1, 32)))


def compose_power(p: np.ndarray, k: int) -> np.ndarray:
    """Row-wise k-fold composition of 0-based permutations."""
    out = np.broadcast_to(np.arange(p.shape[1]), p.shape)
    for _ in range(k):
        out = np.take_along_axis(p, out, axis=1)
    return out


def orders(p: np.ndarray) -> np.ndarray:
    """Order of each row: lcm of the return times of its points."""
    n = p.shape[1]
    ret = np.zeros(p.shape, dtype=np.int64)
    cur = p.copy()
    for t in range(1, n + 1):
        ret[(ret == 0) & (cur == np.arange(n))] = t
        cur = np.take_along_axis(p, cur, axis=1)
    return np.lcm.reduce(ret, axis=1)


@lru_cache(None)
def order_counts(n: int) -> dict[int, int]:
    """Number of permutations of n points by order (sum over cycle types)."""
    out: Counter = Counter()

    def parts(left, largest):
        if left == 0:
            yield []
        for a in range(min(left, largest), 0, -1):
            for rest in parts(left - a, a):
                yield [a, *rest]
    for c in parts(n, n):
        size = math.factorial(n)
        for length, mult in Counter(c).items():
            size //= length ** mult * math.factorial(mult)
        out[math.lcm(*c)] += size
    return dict(out)


def chi2_z(obs, exp, dof) -> float:
    """Wilson-Hilferty normal score of a chi-square statistic."""
    x = float(((obs - exp) ** 2 / exp).sum())
    return ((x / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))


def _load(base: Path, split: str, add):
    arrs = {}
    known = {"dataset.json", *(f"all__{n}.npy" for n in ARRAYS)}
    for p in sorted((base / split).iterdir()) if (base / split).is_dir() else []:
        if p.name not in known:
            add("data_file", "error", {"file": f"dataset/{base.name}/{split}/{p.name}"},
                "entry that the builder does not write", {})
    for name in ARRAYS:
        rel = f"dataset/{base.name}/{split}/all__{name}.npy"
        path = base / split / f"all__{name}.npy"
        try:
            a = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            add("data_file", "error", {"file": rel}, "array is missing or unreadable", {"error": str(exc)[:200]})
            continue
        if a.dtype != np.int32:
            add("data_dtype", "error", {"file": rel}, "array is not int32", {"dtype": str(a.dtype)})
            if not np.issubdtype(a.dtype, np.number) or not np.array_equal(a, a.astype(np.int64)):
                continue
        arrs[name] = a.astype(np.int64)
    return arrs


def _rows(idx, limit=8):
    return [int(i) for i in np.flatnonzero(idx)[:limit]]


def check_dataset(root: Path, add) -> None:
    top = root / "dataset"
    k, sizes = 5, {"train": 5000, "test": 1000}
    if not top.is_dir():
        add("data_file", "error", {"file": "dataset/"}, "folder is missing", {})
        return
    dirs = sorted(p.name for p in top.iterdir() if p.is_dir())
    if dirs != [str(k)]:
        add("data_file", "error", {"file": "dataset/"}, "power folders differ from the design", {"found": dirs})
        if str(k) not in dirs:
            if len(dirs) != 1:
                return
    base = top / (str(k) if str(k) in dirs else dirs[0])
    try:
        ident = json.loads((top / "identifiers.json").read_text())
        if ident != ["<blank>"]:
            add("data_identifiers", "error", {"file": "dataset/identifiers.json"}, "expected one blank identifier",
                {"found": str(ident)[:200]})
    except (OSError, ValueError) as exc:
        add("data_file", "error", {"file": "dataset/identifiers.json"}, "missing or unreadable", {"error": str(exc)})
    for p in base.iterdir():
        if p.name not in sizes:
            add("data_file", "error", {"file": f"dataset/{base.name}/{p.name}"}, "entry that the builder does not write", {})
    perms, labs = {}, {}
    for split, size in sizes.items():
        rel = f"dataset/{base.name}/{split}"
        _check_info(base, split, size, rel, add)
        arrs = _load(base, split, add)
        _check_index(arrs, size, rel, add)
        for name in ("inputs", "labels"):
            a = arrs.get(name)
            if a is None:
                continue
            file = f"{rel}/all__{name}.npy"
            if a.ndim != 2 or a.shape[1] != N + 1:
                add("data_shape", "error", {"file": file}, f"expected shape [{size}, {N + 1}]", {"shape": a.shape})
                continue
            if len(a) != size:
                add("data_count", "error", {"file": file}, f"expected {size} rows", {"rows": len(a)})
            if (a[:, N] != 0).any():
                add("data_padding", "error", {"file": file}, "last column must be padding 0",
                    {"rows": _rows(a[:, N] != 0), "count": int((a[:, N] != 0).sum())})
            body = a[:, :N]
            bad = (np.sort(body, axis=1) != np.arange(1, N + 1)).any(axis=1)
            if bad.any():
                add("data_permutation", "error", {"file": file}, "rows are not permutations of 1..10",
                    {"count": int(bad.sum()), "rows": _rows(bad), "example": body[bad][0].tolist(),
                     "value_range": [int(body.min()), int(body.max())]})
            (perms if name == "inputs" else labs)[split] = (body - 1, ~bad)
        if split in perms and split in labs:
            _check_labels(perms[split], labs[split], k, rel, add)
    if len(perms) == 2:
        _check_splits(perms, labs, k, f"dataset/{base.name}", add)
        _check_stream(perms, k, f"dataset/{base.name}", add)


def _check_info(base, split, size, rel, add):
    want = {"pad_id": 0, "ignore_label_id": 0, "blank_identifier_id": 0, "vocab_size": N + 1, "seq_len": N + 1,
            "num_puzzle_identifiers": 1, "total_groups": size, "mean_puzzle_examples": 1.0, "total_puzzles": size,
            "sets": ["all"]}
    file = f"{rel}/dataset.json"
    try:
        info = json.loads((base / split / "dataset.json").read_text())
    except (OSError, ValueError) as exc:
        add("data_file", "error", {"file": file}, "missing or unreadable", {"error": str(exc)[:200]})
        return
    for key in {**want, **info}:
        if key not in want:
            add("data_metadata", "warning", {"file": file, "field": key}, "unknown field", {"value": info[key]})
        elif info.get(key) != want[key]:
            add("data_metadata", "error", {"file": file, "field": key}, "metadata differs from the design",
                {"found": info.get(key), "expected": want[key]})


def _check_index(arrs, size, rel, add):
    for name, want in (("puzzle_identifiers", np.zeros(size)), ("puzzle_indices", np.arange(size + 1)),
                       ("group_indices", np.arange(size + 1))):
        a = arrs.get(name)
        if a is None:
            continue
        if a.shape != want.shape:
            add("data_index", "error", {"file": f"{rel}/all__{name}.npy"}, "wrong length",
                {"shape": a.shape, "expected": want.shape})
        elif (a != want).any():
            add("data_index", "error", {"file": f"{rel}/all__{name}.npy"},
                "values differ from " + ("zeros" if name == "puzzle_identifiers" else "0..N"),
                {"count": int((a != want).sum()), "rows": _rows(a != want), "found": a[a != want][:5].tolist()})


def _check_labels(inp, lab, k, rel, add):
    (p, okp), (q, okq) = inp, lab
    if len(p) != len(q):
        add("data_count", "error", {"file": rel}, "inputs and labels have different lengths",
            {"inputs": len(p), "labels": len(q)})
        m = min(len(p), len(q))
        p, okp, q, okq = p[:m], okp[:m], q[:m], okq[:m]
    ok = okp & okq
    idx = np.flatnonzero(ok)
    p, q = p[ok], q[ok]
    if not len(p):
        return
    bad = (compose_power(p, k) != q).any(axis=1)
    if not bad.any():
        return
    pb, qb = p[bad], q[bad]
    inv = np.argsort(pb, axis=1)
    fits = {f"sigma^{j}": int((compose_power(pb, j) == qb).all(axis=1).sum()) for j in range(0, 12) if j != k}
    fits |= {f"sigma^-{j}": int((compose_power(inv, j) == qb).all(axis=1).sum()) for j in range(1, 8)}
    truth = compose_power(p, k)
    where = {tuple(r): i for i, r in enumerate(truth.tolist())}
    other = [where.get(tuple(r)) for r in qb.tolist()]
    add("data_labels", "error", {"file": f"{rel}/all__labels.npy"}, f"labels are not the {k}-fold composition",
        {"count": int(bad.sum()), "of": len(p), "rows": idx[bad][:8].tolist(),
         "explained_by": {a: b for a, b in sorted(fits.items(), key=lambda x: -x[1])[:3] if b},
         "label_belongs_to_another_row": int(sum(o is not None for o in other)),
         "wrong_positions_per_row": round(float((truth[bad] != qb).sum(1).mean()), 2)})


def _codes(p):
    return p @ (N ** np.arange(p.shape[1], dtype=np.int64))


def _check_splits(perms, labs, k, rel, add):
    clean = {s: p[ok] for s, (p, ok) in perms.items()}
    if not all(len(p) for p in clean.values()):
        return
    code = {s: _codes(p) for s, p in clean.items()}
    for s, c in code.items():
        rep = [v for v, n in Counter(c.tolist()).items() if n > 1]
        if rep:
            add("data_duplicates", "error", {"file": f"{rel}/{s}/all__inputs.npy"},
                "permutations occur more than once in the split",
                {"count": len(rep), "rows": np.flatnonzero(c == rep[0])[:5].tolist()})
        o = orders(clean[s])
        low = o <= k
        if low.any():
            add("data_order_filter", "error", {"file": f"{rel}/{s}/all__inputs.npy"},
                f"permutations of order <= {k} are present (the filter keeps order > {k})",
                {"count": int(low.sum()), "rows": _rows(low), "orders": Counter(o[low].tolist())})
        if (np.diff(c) > 0).all() or (np.diff(_codes(clean[s][:, ::-1])) > 0).all():
            add("data_sorted", "warning", {"file": f"{rel}/{s}/all__inputs.npy"}, "rows are sorted, not random", {})
    both = np.isin(code["test"], code["train"])
    if both.any():
        add("data_overlap", "error", {"file": f"{rel}/test/all__inputs.npy"}, "test permutations are also in train",
            {"count": int(both.sum()), "rows": _rows(both)})
    # Related, not identical, permutations. Chance alone gives a handful per relation.
    te, n = clean["test"], N
    rel_maps = {"inverse": np.argsort(te, axis=1), "read backwards": te[:, ::-1], "values complemented": n - 1 - te,
                "relabelled by i -> 11-i": (n - 1 - te)[:, ::-1], "shifted by one position": np.roll(te, 1, axis=1),
                "shifted by one value": (te + 1) % n}
    rel_maps |= {f"power {j}": compose_power(te, j) for j in (2, 3, 4, 5, 6, 7)}
    pool = sum(c for o, c in order_counts(N).items() if o > k)
    lam = len(te) * len(clean["train"]) / pool
    links = {f"{name} of the test row": np.isin(_codes(img), code["train"]) & (img != te).any(axis=1)
             for name, img in rel_maps.items()}
    links |= {f"power {j} of the training row": np.isin(code["test"], _codes(compose_power(clean["train"], j)))
              for j in range(2, 8)}
    for name, hit in links.items():
        hit = hit & ~both
        limit = lam + 6 * math.sqrt(lam) + 4
        if hit.sum() > limit:
            add("data_overlap_related", "error" if hit.sum() > 2 * limit else "warning",
                {"file": f"{rel}/test/all__inputs.npy"},
                f"test and training permutations are linked ({name}) more often than chance",
                {"count": int(hit.sum()), "expected_by_chance": round(lam, 2), "rows": _rows(hit)})
    lookup = set(code["train"].tolist())
    w = N ** np.arange(N, dtype=np.int64)
    base = code["test"]
    near = np.zeros(len(te), dtype=bool)  # one transposition away from a training row
    for i in range(N):
        for j in range(i + 1, N):
            c = base + (te[:, j] - te[:, i]) * (w[i] - w[j])
            near |= np.fromiter((x in lookup for x in c.tolist()), bool, len(c))
    lam2 = 45 * lam
    dist = int((near & ~both).sum())
    if dist > lam2 + 6 * math.sqrt(lam2) + 5:
        add("data_overlap_related", "error" if dist > 2 * lam2 else "warning",
            {"file": f"{rel}/test/all__inputs.npy"},
            "test permutations are one swap away from training permutations more often than chance",
            {"count": dist, "expected_by_chance": round(lam2, 1), "rows": _rows(near)})
    _check_structure(clean, code, k, rel, add)
    # Uniform sampling: distribution of orders and of the value at each position.
    cnt = {o: c for o, c in order_counts(N).items() if o > k}
    keys = sorted(cnt)
    prob = np.array([cnt[o] for o in keys]) / pool
    for s, p in clean.items():
        o = orders(p)
        o = o[o > k]
        obs = np.array([(o == x).sum() for x in keys])
        exp = prob * max(len(o), 1)
        z = chi2_z(obs, exp, len(keys) - 1)
        pos = np.stack([np.bincount(p[:, i], minlength=N) for i in range(N)])
        z2 = chi2_z(pos, len(p) / N, (N - 1) ** 2)
        absent = [x for x, e, b in zip(keys, exp, obs) if b == 0 and e > 25]
        if z > 6 or absent:
            add("data_order_distribution", "error" if z > 9 or absent else "warning",
                {"file": f"{rel}/{s}/all__inputs.npy"},
                "orders are not distributed as in uniform sampling with the registered filter",
                {"z": round(z, 1), "absent_orders": absent, "observed": dict(zip(keys, obs.tolist())),
                 "expected": dict(zip(keys, np.round(exp).astype(int).tolist()))})
        # The filter removes no more than a mild share of permutations, so positions stay near uniform.
        if z2 > 9:
            add("data_position_distribution", "error" if z2 > 14 else "warning",
                {"file": f"{rel}/{s}/all__inputs.npy"}, "values are not uniform over positions", {"z": round(z2, 1)})


def cycle_types(p):
    """Code of the multiset of cycle lengths of each row."""
    n = p.shape[1]
    ret = np.zeros(p.shape, dtype=np.int64)
    cur = p.copy()
    for t in range(1, n + 1):
        ret[(ret == 0) & (cur == np.arange(n))] = t
        cur = np.take_along_axis(p, cur, axis=1)
    return (np.sort(ret, axis=1) * (n + 1) ** np.arange(n, dtype=np.int64)).sum(1), ret


@lru_cache(None)
def type_table(n):
    """{code: (number of permutations, order)} for every cycle type."""
    out = {}

    def parts(left, largest):
        if left == 0:
            yield []
        for a in range(min(left, largest), 0, -1):
            for rest in parts(left - a, a):
                yield [a, *rest]
    for c in parts(n, n):
        size = math.factorial(n)
        for length, mult in Counter(c).items():
            size //= length ** mult * math.factorial(mult)
        v = np.sort(np.repeat(c, c))
        out[int((v * (n + 1) ** np.arange(n, dtype=np.int64)).sum())] = (size, math.lcm(*c), tuple(c))
    return out


def _upper_poisson(lam, tail=1e-9):
    """Smallest count whose Poisson upper tail is below ``tail`` (Chernoff)."""
    x = lam + 1
    while x * math.log(x / lam) - (x - lam) < -math.log(tail):
        x += 1
    return x


def _check_structure(clean, code, k, rel, add):
    """Is the pool a uniform sample of the admissible permutations, and are the splits independent of each other?"""
    table = {c: v for c, v in type_table(N).items() if v[1] > k}
    pool = sum(v[0] for v in table.values())
    whole = np.concatenate([clean["train"], clean["test"]])
    n_train = len(clean["train"])
    file = {s: {"file": f"{rel}/{s}/all__inputs.npy"} for s in clean}
    for s, p in clean.items():
        ty, ret = cycle_types(p)
        keep = np.isin(ty, list(table))
        obs = np.array([(ty == c).sum() for c in table])
        exp = np.array([v[0] for v in table.values()]) / pool * keep.sum()
        big = exp >= 5
        o, e = np.append(obs[big], obs[~big].sum()), np.append(exp[big], exp[~big].sum())
        o, e = o[e > 0], e[e > 0]
        z = chi2_z(o, e, len(o) - 1)
        absent = [v[2] for v, a, b in zip(table.values(), obs, exp) if a == 0 and b > 25]
        if z > 6 or absent:
            add("data_cycle_types", "error" if z > 8 or absent else "warning", file[s],
                "cycle types are not distributed as in uniform sampling with the registered filter",
                {"z": round(z, 1), "absent": absent[:6]})
        odd = ((N - (1.0 / ret).sum(1).round().astype(int)) % 2)[keep].mean()
        want = sum(v[0] for v in table.values() if (N - len(v[2])) % 2) / pool
        z = (odd - want) / math.sqrt(want * (1 - want) / keep.sum())
        if abs(z) > 6:
            add("data_parity", "error" if abs(z) > 8 else "warning", file[s], "odd and even permutations are not in proportion",
                {"share_odd": round(float(odd), 4), "expected": round(want, 4), "z": round(float(z), 1)})
        # joint distribution of the values at two positions, for all pairs of positions
        worst = (0.0, 0, 0)
        for i in range(N):
            for j in range(i + 1, N):
                h = np.bincount(p[:, i] * N + p[:, j], minlength=N * N)
                off = np.delete(h, np.arange(N) * (N + 1))
                worst = max(worst, (chi2_z(off, len(p) / len(off), len(off) - 1), i, j))
        if worst[0] > 10:
            add("data_pair_distribution", "error" if worst[0] > 16 else "warning", file[s],
                "values at two positions are not jointly uniform", {"z": round(worst[0], 1), "positions": worst[1:]})
        # order of the rows: the generator draws independently, so nothing may trend along the file
        o = orders(p).astype(float)
        idx = np.arange(len(p))
        trend = {"order of the permutation": o, "first value": p[:, 0], "number of fixed points": (p == np.arange(N)).sum(1),
                 "parity": (N - (1.0 / ret).sum(1).round()) % 2}
        for word, v in trend.items():
            v = v - v.mean()
            sd = float(np.sqrt((v ** 2).mean()))
            if sd == 0:
                continue
            z1 = abs(float((v * (idx - idx.mean())).sum())) / (sd * math.sqrt(((idx - idx.mean()) ** 2).sum()))
            z2 = abs(float((v[1:] * v[:-1]).sum())) / (sd ** 2 * math.sqrt(len(v)))
            if max(z1, z2) > 6.5:
                add("data_row_order", "error" if max(z1, z2) > 9 else "warning", file[s], f"rows are ordered by the {word}",
                    {"z_trend": round(z1, 1), "z_neighbours": round(z2, 1)})
    # Relations between rows of the whole pool: more partners than chance means the pool was built from fewer draws.
    codes = np.concatenate([code["train"], code["test"]])
    side = np.arange(len(whole)) >= n_train
    inverse = np.argsort(whole, axis=1)
    images = {"inverse": inverse, "read backwards": whole[:, ::-1], "values complemented": N - 1 - whole,
              "relabelled by i -> 11-i": (N - 1 - whole)[:, ::-1]}
    images |= {f"power {j}": compose_power(whole, j) for j in (2, 3, 4)}
    for i in range(1, N):
        images[f"positions rotated by {i}"] = np.roll(whole, i, axis=1)
        images[f"values rotated by {i}"] = (whole + i) % N
        images[f"relabelled by a rotation of {i}"] = np.roll((whole + i) % N, i, axis=1)
    lam = len(whole) ** 2 / pool
    for word, img in images.items():
        c = _codes(img)
        hit = np.isin(c, codes) & (c != codes)
        limit = _upper_poisson(2 * lam)
        if hit.sum() > limit:
            add("data_related_rows", "error" if hit.sum() > 1.5 * limit else "warning", {"file": rel},
                f"rows come in related pairs ({word}) more often than independent draws would",
                {"count": int(hit.sum()), "expected_by_chance": round(lam, 1), "of": len(whole),
                 "in_test": int(hit[side].sum())})
    # One fixed permutation that carries many rows of one split to rows of the other: a shifted copy.
    for word, left, right in (("values", clean["test"], np.argsort(clean["train"], axis=1)),
                              ("positions", np.argsort(clean["test"], axis=1), clean["train"])):
        w = N ** np.arange(N, dtype=np.int64)
        q = np.concatenate([(np.take(t, right, axis=0)) @ w for t in left[:400]])
        v, m = np.unique(q, return_counts=True)
        top = int(m.argmax())
        lam = len(q) / math.factorial(N)
        if m[top] > _upper_poisson(max(lam, 0.2), 1e-13):
            add("data_translated_split", "error", file["test"],
                f"one fixed permutation of the {word} maps many training rows to test rows",
                {"rows": int(m[top]), "of_test_rows_checked": min(400, len(left)), "expected_at_most": round(
                    _upper_poisson(max(lam, 0.2), 1e-13), 1)})


def _check_stream(perms, k, rel, add):
    """If a small seed of the repository's generator explains the rows, compare every row with it."""
    p = np.concatenate([perms[s][0] for s in ("train", "test")])
    codes = _codes(p)
    pool = set(codes.tolist())
    w = N ** np.arange(N, dtype=np.int64)
    for seed in SEEDS_TRIED:
        rng = np.random.default_rng(seed)
        if any(int(rng.permutation(N) @ w) in pool for _ in range(3)) and sum(
                int(rng.permutation(N) @ w) in pool for _ in range(6)) >= 3:
            break
    else:
        return
    rng = np.random.default_rng(seed)
    stream, seen = [], set()
    while len(stream) < len(p):
        block = np.stack([rng.permutation(N) for _ in range(1000)])
        for c, o in zip(_codes(block).tolist(), orders(block).tolist()):
            if o > k and c not in seen and len(stream) < len(p):
                seen.add(c)
                stream.append(c)
    stream = np.array(stream)
    foreign = ~np.isin(codes, stream)
    moved = (codes != stream) & ~foreign
    n_train = len(perms["train"][0])
    if foreign.any():
        add("data_generator", "error", {"file": rel}, "rows do not come from the generator stream that explains the rest",
            {"seed": seed, "count": int(foreign.sum()), "rows_in_train_then_test": _rows(foreign), "train_rows": n_train})
    elif moved.any():
        cross = np.isin(codes[n_train:], stream[:n_train]).sum()
        add("data_generator", "error" if cross else "warning", {"file": rel},
            "rows are in another order than the generator writes them", {"seed": seed, "count": int(moved.sum()),
                                                                        "test_rows_from_train_part": int(cross)})
