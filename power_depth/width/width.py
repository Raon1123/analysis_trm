"""How wide must ONE layer of the repository's transformer be to compute sigma^k, k = 2 against k = 3?

Model: models/recursive_reasoning/transformers_baseline.py, one layer, learned positions, 4 heads, no symmetry. Only the
width d changes: the MLP inner size is held at `inner` (the repository's rule would let it grow with d).
Data: half n-cycles, half uniform permutations, final answer only. One permutation in 16 (by a fixed hash) is held out of
training; every reported accuracy is on held-out permutations.
Schedule: constant step size until (a) held-out n-cycles are >= 99.9% right in two checks in a row, or (b) the training loss
has improved by less than 2% over the last `patience` steps, or (c) `cap` steps; then `decay` steps down to lr/50.
`stop` in the output says which one it was. A run stopped by `cap` has NOT been shown to fail.

python width.py --n 16 --d 64 --k 3 --seed 0 --out FILE.jsonl [--override JSON]
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "train")]
from perms import power, random_cycles, random_perms  # noqa: E402
from train_b import Model_ACTV2, forward, repo_config  # noqa: E402

CFG = dict(heads=4, inner=256, lr=3e-3, batch=128, check=500, patience=6000, cap=60000, decay=4000)
_H = torch.randint(1, 2**31, (64, 64), generator=torch.Generator().manual_seed(77))


def held_out(s):
    n = s.shape[1]
    return (_H[torch.arange(n), s].sum(1) % 1_000_003) % 16 == 0


def draw(kind, count, n, gen, held):
    out, got = [], 0
    while got < count:
        s = kind(count * (20 if held else 1) + 16, n, gen)
        s = s[held_out(s) == held]
        out.append(s); got += len(s)
    return torch.cat(out)[:count]


def main():
    ap = argparse.ArgumentParser()
    for x in ("n", "d", "k", "seed"):
        ap.add_argument("--" + x, type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--override", default="{}")
    ap.add_argument("--save", help="directory for the trained weights (added for the sealed round; changes nothing else)")
    a = ap.parse_args()
    c = {**CFG, **json.loads(a.override)}
    torch.set_num_threads(1)
    torch.manual_seed(1000 + a.seed)
    model = Model_ACTV2(repo_config(a.n, 1, a.d, c["heads"], 1.5 * c["inner"] / a.d))
    shapes = {k: tuple(p.shape) for k, p in model.named_parameters()}
    assert any(s == (a.d, c["inner"]) for s in shapes.values()), "MLP inner size is not the one asked for"
    tr, va = torch.Generator().manual_seed(2000 + a.seed), torch.Generator().manual_seed(10_000_019 + a.seed)
    val = {"cycle": draw(random_cycles, 1024, a.n, va, True), "random": draw(random_perms, 1024, a.n, va, True)}
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=(0.9, 0.95), weight_decay=0.0)

    @torch.no_grad()
    def acc(kind):
        ok = torch.cat([forward(model, s).argmax(-1) == power(s, a.k) for s in val[kind].split(256)])
        return ok.float().mean().item(), ok.all(-1).float().mean().item()

    t0, t, t_dec, stop, good, run, curve = time.time(), 0, None, None, 0, 0.0, []
    while t_dec is None or t < t_dec + c["decay"]:
        lr = c["lr"] * min(1, (t + 1) / 200) * (1 if t_dec is None else max(0.02, 1 - (t - t_dec) / c["decay"]))
        opt.param_groups[0]["lr"] = lr
        half = c["batch"] // 2
        s = torch.cat([draw(random_cycles, half, a.n, tr, False), draw(random_perms, c["batch"] - half, a.n, tr, False)])
        loss = F.cross_entropy(forward(model, s).reshape(-1, a.n), power(s, a.k).reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {t}")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); t += 1; run += loss.item()
        if t % c["check"]:
            continue
        curve.append([t, round(run / c["check"], 5), round(acc("cycle")[0], 4)]); run = 0.0
        if t_dec is None:
            good = good + 1 if curve[-1][2] >= 0.999 else 0
            w = c["patience"] // c["check"]
            best = lambda rows: min(r[1] for r in rows)
            if good >= 2:
                stop = "solved"
            elif len(curve) > w and best(curve[-w:]) > 0.98 * best(curve[:-w]):
                stop = "plateau"
            elif t >= c["cap"]:
                stop = "cap"
            if stop:
                t_dec = t
        if t % (10 * c["check"]) == 0:
            print(a.n, a.d, a.k, a.seed, *curve[-1], f"{time.time() - t0:.0f}s", flush=True)
    rec = dict(n=a.n, d=a.d, k=a.k, seed=a.seed, stop=stop, steps=t, final_loss=curve[-1][1], cycle=acc("cycle"), random=acc("random"),
               bits=round(math.log2(math.factorial(a.n - a.k)), 1) if a.k >= 3 else None, wall_s=round(time.time() - t0), cfg=c, curve=curve, torch=torch.__version__)
    if a.save:
        where = os.path.join(a.save, f"n{a.n}_d{a.d}_k{a.k}_seed{a.seed}")
        os.makedirs(where)  # refuses to overwrite a candidate
        torch.save(model.state_dict(), os.path.join(where, "state.pt"))
        with open(os.path.join(where, "config.json"), "w") as f:
            json.dump({k: rec[k] for k in ("n", "d", "k", "seed", "stop", "steps", "cfg")}, f, indent=1)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("DONE", {k: v for k, v in rec.items() if k not in ("curve", "cfg")}, flush=True)


if __name__ == "__main__":
    main()
