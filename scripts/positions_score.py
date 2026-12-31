#!/usr/bin/env python3
"""Score the pos27 runs (scripts/positions_enqueue.sh) once, on permutations drawn after training.

    uv run scripts/positions_score.py --check     # list missing or incomplete runs, draw nothing
    uv run scripts/positions_score.py             # draw fresh permutations and score every run once

Rule, fixed before any pos27 run was scored:
  - each run is judged by its last checkpoint (EMA weights, as pretrain.py saves them), never its best;
  - every k gets one new draw of 20,000 permutations with ord(sigma) > k, seeded from the operating
    system at scoring time, excluding every train and test row of every k under --data-root;
  - score = share of permutations with all n outputs right;
  - a condition passes only if all of its learned-position seeds score at least 99%.
The script refuses to start while a planned run is missing, and refuses to score a second time.
Exploratory, not preregistered. Edits no existing file.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "dataset")]  # the dataset builder imports "common" from its own folder
from dataset.build_sigma_k_dataset import make_example, sample_unique_permutations  # noqa: E402
from utils.functions import load_model_class  # noqa: E402

PASS = 0.99


def run_name(arm, pos, k, seed, epochs, lrmin):
    return f"pos27_{arm}_{pos}_e{epochs}{'_lrmin' + lrmin if lrmin else ''}_h1_k{k}_s{seed}"


def last_checkpoint(run_dir):
    steps = [(int(m[1]), p) for p in run_dir.glob("step_*") if (m := re.fullmatch(r"step_(\d+)", p.name))]
    return max(steps) if steps else (0, None)


def expected_steps(cfg, data_root, k):
    meta = json.loads((data_root / str(k) / "train" / "dataset.json").read_text())
    return int(cfg["epochs"] * meta["total_groups"] * meta["mean_puzzle_examples"] / cfg["global_batch_size"])


def problems(run, cfg, data_root, k, seed, pos):
    """Why this run cannot be scored, or None."""
    if cfg is None:
        return "no all_config.yaml"
    if cfg["arch"]["pos_encodings"] != pos or cfg["seed"] != seed or Path(cfg["data_paths"][0]).name != str(k):
        return "saved config does not match the run name"
    if not cfg["ema"]:
        return "saved without EMA"
    step, path = last_checkpoint(run)
    want = expected_steps(cfg, data_root, k)
    # the loader drops incomplete batches, so a finished run can end slightly below the estimate
    if path is None or step < 0.98 * want:
        return f"last checkpoint is step {step}, expected about {want}"
    return None


def load_model(cfg, meta, path, batch, device):
    arch = {a: b for a, b in cfg["arch"].items() if a not in ("name", "loss")}
    model = load_model_class(cfg["arch"]["name"])(dict(
        arch, batch_size=batch, vocab_size=meta["vocab_size"], seq_len=meta["seq_len"],
        num_puzzle_identifiers=meta["num_puzzle_identifiers"], causal=False))
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {re.sub(r"^(_orig_mod\.)?model\.", "", name): value for name, value in state.items()}
    model.load_state_dict(state)  # strict: any missing or extra weight stops the run
    return model.to(device).eval()


@torch.inference_mode()
def exact_match(model, inputs, labels, batch, device):
    right = []
    for x, y in zip(inputs.split(batch), labels.split(batch)):
        x, y = x.to(device), y.to(device)
        b = dict(inputs=x, labels=y, puzzle_identifiers=torch.zeros(len(x), dtype=torch.int32, device=device))
        with torch.device(device):
            carry = model.initial_carry(b)
        carry, out = model(carry, b)
        assert bool(carry.halted.all()), "pos27 runs use halt_max_steps=1"
        right.append(((out["logits"].argmax(-1) == y) | (y == 0)).all(-1).cpu())
    return torch.cat(right).float().mean().item()


def seen_rows(data_root, n):
    """Every input permutation of every k and split under data_root, as sampler keys."""
    seen, files = set(), sorted(data_root.glob("*/*/all__inputs.npy"))
    for f in files:
        rows = np.load(f)[:, :n].astype(np.int64) - 1  # dtype of rng.permutation, whose bytes are the key
        seen.update(r.tobytes() for r in rows)
    return seen, len(files)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=REPO / "checkpoints/power_permutation")
    p.add_argument("--data-root", type=Path, default=REPO / "data/power_permutation/d1")
    p.add_argument("--out", type=Path, default=REPO / "reports/pos27_sealed")
    p.add_argument("--arms", nargs="+", default=["g7", "trm"])
    p.add_argument("--positions", nargs="+", default=["learned", "rope"])
    p.add_argument("--ks", nargs="+", type=int, default=[5, 6])
    p.add_argument("--seeds", nargs="+", type=int, default=[201, 202, 203, 204, 205])
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--lrmin", default="", help="LR_MIN_RATIO of the runs, for example 0.02 (default: constant rate)")
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--batch", type=int, default=2000)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()

    plan, bad = [], []
    for k in a.ks:
        for arm in a.arms:
            for pos in a.positions:
                for seed in a.seeds:
                    name = run_name(arm, pos, k, seed, a.epochs, a.lrmin)
                    file = a.runs / name / "all_config.yaml"
                    cfg = yaml.safe_load(file.read_text()) if file.exists() else None
                    why = problems(a.runs / name, cfg, a.data_root, k, seed, pos)
                    if why:
                        bad.append(f"{name}: {why}")
                    plan.append((arm, pos, k, seed, name, cfg))
    print(f"planned={len(plan)} ready={len(plan) - len(bad)}")
    print("\n".join(bad))
    if a.check or bad:
        return 1 if bad else 0

    metas = {k: json.loads((a.data_root / str(k) / "train" / "dataset.json").read_text()) for k in a.ks}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for _, _, k, _, name, cfg in plan:  # every checkpoint must load before anything is drawn or written
        load_model(cfg, metas[k], last_checkpoint(a.runs / name)[1], a.batch, "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    table = a.out / f"scores{'_lrmin' + a.lrmin if a.lrmin else ''}.csv"
    try:
        out = open(table, "x", newline="")
    except FileExistsError:
        print(f"ERROR: {table} exists; these runs were already scored", file=sys.stderr)
        return 2

    entropy = int.from_bytes(os.urandom(8), "little")
    draws, scores = {}, {}
    with out:
        w = csv.writer(out)
        w.writerow(["arm", "positions", "k", "seed", "step", "exact_match", "count", "draw_seed", "draw_sha256", "run"])
        for arm, pos, k, seed, name, cfg in plan:
            meta = metas[k]
            if k not in draws:
                n = meta["seq_len"] - 1
                seen, files = seen_rows(a.data_root, n)
                before = len(seen)
                sig = sample_unique_permutations(n, a.count, np.random.default_rng([entropy, k]), seen, k)
                assert len(seen) == before + a.count  # nothing drawn was in the project's data
                x, y = (torch.from_numpy(np.stack(v)) for v in zip(*(make_example(n, k, s) for s in sig)))
                draws[k] = (x, y, hashlib.sha256(x.numpy().tobytes()).hexdigest())
                print(f"k={k}: drew {a.count}, excluding {before} known permutations from {files} files")
            x, y, sha = draws[k]
            step, path = last_checkpoint(a.runs / name)
            s = exact_match(load_model(cfg, meta, path, a.batch, device), x, y, a.batch, device)
            scores.setdefault((k, arm, pos), []).append(s)
            w.writerow([arm, pos, k, seed, step, f"{s:.5f}", a.count, entropy, sha, name])
            out.flush()
            print(f"{name}  {s:.4f}", flush=True)

    print("\nk  arm  positions  worst   at least 99%")
    for (k, arm, pos), v in scores.items():
        verdict = "" if pos != "learned" else ("  PASS" if min(v) >= PASS else "  FAIL")
        print(f"{k}  {arm:4} {pos:9}  {min(v):.4f}  {sum(s >= PASS for s in v)}/{len(v)}{verdict}")
    print(f"written: {table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
