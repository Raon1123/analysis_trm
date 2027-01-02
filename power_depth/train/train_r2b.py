"""Round 2 procedure: train_r2.py with restarts. One rule for every cell, at the limit and past it.

One candidate = up to R attempts, each from a fresh initialisation with fresh data:
  search   phases A and B of train_r2.py for at most `budget` steps; "converged" = every validation answer right 4 checks in a row
  grow     phase C of train_r2.py, only for a converged attempt
  accept   the first grown attempt with at least 99.5% of its own validation tokens right for every kind of permutation at
           the largest training size, n = 64 and n = 128. No further attempt is made.
If no attempt is accepted: the attempt with the highest mean validation accuracy is the candidate, after phase C.
(Mean over the three kinds at the end of the search for an attempt that did not converge, over the acceptance test for one that did.)
Selection uses the run's own validation draws only.

python train_r2b.py --keys sym|pos --L 3 --k 14 --seed 140 --out DIR
"""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from perms import power
from softnet import SoftNet
from train_r2 import CFG, HERE, SIZES, accuracy, batch

CFG.update(budget=12000)
R, ACCEPT = 8, 0.995


class Attempt:
    def __init__(self, a, i):
        self.a, self.i, (self.lo, self.hi) = a, i, SIZES[a.L]
        g = lambda stream: torch.Generator().manual_seed(1_000_000 * stream + 100 * a.seed + i)
        self.gen, self.val = g(2), g(3)
        self.net_cfg = dict(c=CFG["c"], h=CFG["h"], m=CFG["m"], L=a.L, pos_keys=a.keys == "pos", init_std=CFG["init_std"])
        self.net = SoftNet(**self.net_cfg, gen=g(1))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=CFG["lrA"], betas=(0.9, 0.99))
        self.t, self.log, self.converged, self.t0 = 0, [], False, time.time()

    def step(self, phase, lr):
        g = self.opt.param_groups[0]
        g["lr"], g["eps"] = lr * min(1.0, (self.t + 1) / 200), 1e-8 if phase == "A" else 1e-6
        s = batch(phase, self.lo, self.hi, self.gen)
        n = s.shape[1]
        loss = F.cross_entropy(self.net(s).reshape(-1, n), power(s, self.a.k).reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {self.t}")
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step(); self.t += 1
        if self.t % CFG["check"]:
            return None
        v = [x[0] for x in accuracy(self.net, self.a.k, self.hi, self.val, 48).values()]
        self.log.append([self.t, phase, round(loss.item(), 4), *v])
        print(f"attempt {self.i}", *self.log[-1], f"{time.time() - self.t0:.0f}s", flush=True)
        return v

    def search(self):
        phase, since, cyc_ok, all_ok, lost = "A", 0, 0, 0, 0
        while self.t < CFG["budget"]:
            lr = CFG["lrA"] if phase == "A" else \
                CFG["lrA"] * (0.55 + 0.45 * math.cos(2 * math.pi * (self.t - since) / CFG["period"] + math.pi))
            v = self.step(phase, lr)
            if v is None:
                continue
            cyc_ok, all_ok = (cyc_ok + 1 if v[0] == 1 else 0), (all_ok + 1 if min(v) == 1 else 0)
            lost = lost + 1 if v[0] < 0.9 else 0
            if phase == "A" and cyc_ok >= 2:
                phase, all_ok, since = "B", 0, self.t
            elif phase == "B" and all_ok >= 4:
                self.converged = True
                break
            elif phase == "B" and lost >= 4:
                phase, lost = "A", 0
        self.search_steps, self.mean_val = self.t, sum(self.log[-1][3:]) / 3
        return self.converged

    def grow(self):
        for j in range(CFG["stepsC"]):
            self.step("C", CFG["lrB"] * max(0.02, 1 - j / CFG["stepsC"]))
        self.test = {}
        for n in (self.hi, 64, 128):
            self.test |= accuracy(self.net, self.a.k, n, self.val, max(16, 4096 // n))
        tok = [x[0] for x in self.test.values()]
        return min(tok) >= ACCEPT, sum(tok) / len(tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", choices=("sym", "pos"), required=True)
    for x in ("L", "k", "seed"):
        ap.add_argument("--" + x, type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    name = f"{a.keys}A_L{a.L}_k{a.k}_seed{a.seed}"
    d, t0 = f"{HERE}/{a.out}/{name}", time.time()
    assert not os.path.exists(d), "refusing to overwrite"
    best, history, accepted = None, [], False
    for i in range(R):
        x = Attempt(a, i)
        if x.search():
            accepted, x.mean_val = x.grow()
        history.append(dict(attempt=i, converged=x.converged, search_steps=x.search_steps, mean_val=round(x.mean_val, 4), accepted=accepted))
        print(name, history[-1], flush=True)
        if accepted or best is None or x.mean_val > best.mean_val:
            best = x
        if accepted:
            break
    if not best.converged:
        best.grow()
    rec = dict(run=name, k=a.k, seed=a.seed, L=a.L, cfg=CFG, R=R, sizes=SIZES[a.L], accepted=accepted, chosen=best.i, attempts=history,
               wall_s=round(time.time() - t0, 1), val_token_and_perm_acc=best.test, log=best.log, torch=torch.__version__, out=a.out)
    os.makedirs(d)
    torch.save(best.net.state_dict(), f"{d}/state.pt")
    json.dump(dict(arm="A", net=best.net_cfg, k=a.k, seed=a.seed, train=dict(recipe="train_r2b", R=R, chosen=best.i, **CFG)),
              open(f"{d}/config.json", "w"), indent=1)
    with open(f"{HERE}/results_r2b.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("DONE", name, "accepted", accepted, "attempts", len(history), json.dumps(best.test), flush=True)


if __name__ == "__main__":
    main()
