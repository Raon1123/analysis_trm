"""Round 2 trainer. Same network as round 1 (softnet.py, c=16, h=4, m=64), final answer sigma^k as the only target.

Phase A  search: step size 3e-3, small batches, half single n-cycles and half uniform permutations.
Phase B  settle: starts once every validation answer on n-cycles is right twice in a row; step size swings between lrA and
         lrA/10 (cosine, period 2000 steps), larger batches, mostly mixed cycle lengths. Falls back to A if the n-cycles are lost for 4 checks in a row.
Phase C  grow: starts once all validation answers are right 4 times in a row in B, or when `budget` steps are used up.
         Fixed length; larger n (up to n_wide) mixed in; step size falls from lrB to lrB/50.
The rule and the budget do not depend on whether the power is at the limit or past it.

python train_r2.py --keys sym|pos --L 3 --k 14 --seed 110 [--out noncandidates_r2]
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F
from perms import power, random_cycles, random_perms
from softnet import NET_KEYS, SoftNet

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)
VAL_SEED_OFFSET = 10_000_019
CFG = dict(c=16, h=4, m=64, init_std=1.0, lrA=3e-3, lrB=1e-3, batchA=4, batchB=8, budget=24000, stepsC=6000, p_wide=0.4,
           n_wide=144, period=2000, check=250)
SIZES = {1: (8, 16), 2: (12, 20), 3: (30, 34)}  # training sizes in A and B, as in round 1


def mixed_cycles(B, n, gen):
    """Cycle lengths uniform in 1..M, M log-uniform in 3..n: short cycles are common at every n."""
    rows = []
    for _ in range(B):
        M = int(round(3 * (n / 3) ** torch.rand((), generator=gen).item()))
        order = torch.rand(n, generator=gen).argsort()
        nxt, start = order.clone(), 0
        while start < n:
            l = min(n - start, int(torch.randint(1, M + 1, (1,), generator=gen)))
            nxt[start:start + l] = order[start:start + l].roll(-1)
            start += l
        rows.append(torch.empty_like(order).scatter_(0, order, nxt))
    return torch.stack(rows)


def batch(phase, lo, hi, gen):
    n = int(torch.randint(lo, hi + 1, (1,), generator=gen))
    if phase == "A":
        return torch.cat([random_cycles(2, n, gen), random_perms(CFG["batchA"] - 2, n, gen)])
    b = CFG["batchB"]
    if phase == "C" and torch.rand((), generator=gen) < CFG["p_wide"]:
        n = int(round(hi * (CFG["n_wide"] / hi) ** torch.rand((), generator=gen).item()))
        b = max(1, min(b, round(b * (32 / n) ** 3)))
        if b == 1:
            kind = int(torch.randint(4, (1,), generator=gen))
            return random_cycles(1, n, gen) if kind == 0 else random_perms(1, n, gen) if kind == 1 else mixed_cycles(1, n, gen)
    return torch.cat([random_cycles(1, n, gen), random_perms((b - 1) // 2, n, gen), mixed_cycles(b - 1 - (b - 1) // 2, n, gen)])


def accuracy(net, k, n, gen, count, kinds=("cycle", "random", "mixed")):
    draw = dict(cycle=random_cycles, random=random_perms, mixed=mixed_cycles)
    out = {}
    with torch.no_grad():
        for kind in kinds:
            s = draw[kind](count, n, gen)
            ok = torch.cat([net(t).argmax(-1) == power(t, k) for t in s.split(16)])
            out[f"{kind}_n{n}"] = [round(ok.float().mean().item(), 4), round(ok.all(-1).float().mean().item(), 4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", choices=("sym", "pos"), required=True)
    for x in ("L", "k", "seed"):
        ap.add_argument("--" + x, type=int, required=True)
    ap.add_argument("--out", default="noncandidates_r2")
    ap.add_argument("--override", default="{}")
    a = ap.parse_args()
    CFG.update(json.loads(a.override))
    (lo, hi), cfg = SIZES[a.L], CFG
    name = f"{a.keys}A_L{a.L}_k{a.k}_seed{a.seed}"
    net_cfg = dict(c=cfg["c"], h=cfg["h"], m=cfg["m"], L=a.L, pos_keys=a.keys == "pos", init_std=cfg["init_std"])
    assert set(net_cfg) == set(NET_KEYS)
    net = SoftNet(**net_cfg, gen=torch.Generator().manual_seed(1000 + a.seed))
    gen = torch.Generator().manual_seed(2000 + a.seed)
    val = torch.Generator().manual_seed(VAL_SEED_OFFSET + a.seed)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lrA"], betas=(0.9, 0.99))
    phase, since, cyc_ok, all_ok, lost, log, t0, t, tC = "A", 0, 0, 0, 0, [], time.time(), 0, None
    while tC is None or t < tC + cfg["stepsC"]:
        if tC is None and t >= cfg["budget"]:
            phase, tC, since = "C", t, t
        lr = (cfg["lrA"] if phase == "A" else
              cfg["lrA"] * (0.55 + 0.45 * math.cos(2 * math.pi * (t - since) / cfg["period"] + math.pi)) if phase == "B" else
              cfg["lrB"] * max(0.02, 1 - (t - tC) / cfg["stepsC"]))
        g = opt.param_groups[0]
        g["lr"], g["eps"] = lr * min(1.0, (t + 1) / 200), 1e-8 if phase == "A" else 1e-6
        s = batch(phase, lo, hi, gen)
        n = s.shape[1]
        loss = F.cross_entropy(net(s).reshape(-1, n), power(s, a.k).reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {t}")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); t += 1
        if t % cfg["check"] == 0:
            v = [x[0] for x in accuracy(net, a.k, hi, val, 48).values()]
            log.append([t, phase, round(loss.item(), 4), *v])
            print(name, *log[-1], f"{time.time() - t0:.0f}s", flush=True)
            cyc_ok, all_ok = (cyc_ok + 1 if v[0] == 1 else 0), (all_ok + 1 if min(v) == 1 else 0)
            lost = lost + 1 if v[0] < 0.9 else 0
            if phase == "A" and cyc_ok >= 2:
                phase, all_ok, since = "B", 0, t
            elif phase == "B" and all_ok >= 4:
                phase, tC = "C", t
            elif phase == "B" and lost >= 4:
                phase, lost = "A", 0
    final = {}
    for n in (hi, 64, 128, 256):
        final |= accuracy(net, a.k, n, val, max(4, 2048 // n))
    rec = dict(run=name, k=a.k, seed=a.seed, L=a.L, cfg=cfg, sizes=[lo, hi], grow_started=tC, by_budget=tC >= cfg["budget"], last_step=t,
               wall_s=round(time.time() - t0, 1), val_token_and_perm_acc=final, log=log, torch=torch.__version__, out=a.out)
    d = f"{HERE}/{a.out}/{name}"
    os.makedirs(d)  # refuses to overwrite
    torch.save(net.state_dict(), f"{d}/state.pt")
    json.dump(dict(arm="A", net=net_cfg, k=a.k, seed=a.seed, train=dict(recipe="train_r2", **cfg)), open(f"{d}/config.json", "w"), indent=1)
    with open(f"{HERE}/results_r2.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("DONE", name, "grow_started", tC, json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
