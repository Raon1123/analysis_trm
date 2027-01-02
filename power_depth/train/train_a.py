"""Arm A: train SoftNet on sigma -> sigma^k by gradient descent from random init.

python train_a.py --config NAME --seed S --L 1 --k 2 [--override JSON]   (all settings live in configs.py)
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
from configs import CONFIGS
from perms import power, random_cycles, random_perms
from softnet import NET_KEYS, SoftNet

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)
VAL_SEED_OFFSET = 10_000_019  # validation stream never overlaps the training generator's seed


def batch(cfg, gen, t=0, wide=None):
    lo, hi, b = cfg["n_lo"], cfg["n_hi"], cfg["batch"]
    wide = t >= cfg.get("wide_from", 0.0) * cfg["steps"] if wide is None else wide
    if cfg.get("n_wide") and wide and torch.rand((), generator=gen) < cfg["p_wide"]:
        if cfg.get("wide_log"):  # larger n, log-uniform, batch shrunk so that a step costs about the same
            n = int(round(hi * (cfg["n_wide"] / hi) ** torch.rand((), generator=gen).item()))
            b = max(1, round(b * (hi / n) ** 3))
            return random_cycles(1, n, gen) if b == 1 and torch.rand((), generator=gen) < 0.5 else mixed(b, n, cfg, gen)
        lo, hi, b = hi, cfg["n_wide"], max(2, b // 4)
    n = int(torch.randint(lo, hi + 1, (1,), generator=gen))
    return mixed(b, n, cfg, gen)


def mixed(b, n, cfg, gen):
    """Single n-cycles first, then uniform permutations; share of n-cycles 1/2 unless cyc_frac is set."""
    cyc = b - b // 2 if "cyc_frac" not in cfg else int(b * cfg["cyc_frac"])
    return torch.cat([random_cycles(cyc, n, gen), random_perms(b - cyc, n, gen)])


def evaluate(net, k, ns, gen, count, score_scale=1.0):
    """Token accuracy and whole-permutation accuracy, on single n-cycles and on uniform permutations."""
    out = {}
    with torch.no_grad():
        for n in ns:
            for kind, draw in (("cycle", random_cycles), ("random", random_perms)):
                cnt = max(4, min(count, count * 32 // n))
                s = draw(cnt, n, gen)
                ok = torch.cat([net(t, score_scale).argmax(-1) == power(t, k) for t in s.split(16)])
                out[f"{kind}_n{n}"] = [round(ok.float().mean().item(), 4), round(ok.all(-1).float().mean().item(), 4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--override", default="{}")
    a = ap.parse_args()
    cfg = {**CONFIGS[a.config], **json.loads(a.override), "L": a.L}
    init_gen = torch.Generator().manual_seed(1000 + a.seed)
    data_gen = torch.Generator().manual_seed(2000 + a.seed)
    val_gen = torch.Generator().manual_seed(VAL_SEED_OFFSET + a.seed)
    net = SoftNet(**{x: cfg[x] for x in NET_KEYS}, gen=init_gen)
    # auxiliary readouts: one linear readout per (layer, offset), used only in the loss, thrown away afterwards
    aux, aux_params = [], []
    if cfg["aux_weight"] > 0:
        for l in range(a.L - cfg.get("aux_skip_last", 0)):
            hi = min((3 ** (l + 1) + 1) // 2, a.k)
            offs = list(range(-((3 ** (l + 1) - 1) // 2), hi + 1))
            if cfg.get("aux_ends"):
                offs = [offs[0], offs[-1]] if not cfg["pos_keys"] else [2 ** (l + 1)]
            w = torch.nn.Parameter(torch.randn(cfg["c"], len(offs), generator=init_gen) * cfg["c"] ** -0.5)
            aux.append((l, offs, w)); aux_params.append(w)
    opt = torch.optim.Adam(list(net.parameters()) + aux_params, lr=cfg["lr"], betas=(0.9, cfg.get("beta2", 0.99)),
                           eps=cfg.get("eps", 1e-8))
    steps = cfg["steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / 200) * (1.0 if t < cfg["decay_from"] * steps else
                                                 max(0.02, (steps - t) / (steps * (1 - cfg["decay_from"])))))
    # two-stage recipe: constant step size until every validation answer at the training sizes is right twice in a row (or
    # `steps` run out), then `steps2` more steps with larger n mixed in and the step size falling to 2%
    stage2 = cfg.get("steps2")
    converged_at, good, total = None, 0, steps + (stage2 or 0)
    if stage2:
        start = lambda: converged_at if converged_at is not None else steps
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 200) * (
            1.0 if t < start() else cfg.get("lr2", 1.0) * max(0.02, 1 - (t - start()) / stage2)))
    t0, curve, name = time.time(), [], f"{cfg['arm']}_L{a.L}_k{a.k}_seed{a.seed}"
    for t in range(total):
        if stage2 and t >= start() + stage2:
            break
        if stage2 and t >= start():  # after convergence the second moments are tiny; a floor stops one error from a huge step
            opt.param_groups[0]["eps"] = cfg.get("eps2", 1e-8)
        aux_w = cfg["aux_weight"] * max(0.0, 1 - t / (cfg["aux_until"] * steps)) if aux else 0.0
        s = batch(cfg, data_gen, t, t >= start() if stage2 else None)
        n = s.shape[1]
        logits, states = net(s, states=True)
        main_loss = F.cross_entropy(logits.reshape(-1, n), power(s, a.k).reshape(-1))
        loss = main_loss
        if aux_w > 0:
            inv = s.argsort(-1)
            for l, offs, w in aux:
                lg = (states[l] @ w).permute(0, 1, 3, 2)  # [B, n, offsets, names]
                tg = torch.stack([power(s, o) if o >= 0 else power(inv, -o) for o in offs], -1)
                loss = loss + aux_w * F.cross_entropy(lg.reshape(-1, n), tg.reshape(-1)) / len(aux)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {t}")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if t % cfg["log_every"] == 0 or t == total - 1:
            v = evaluate(net, a.k, [cfg["n_hi"]], val_gen, 32)
            curve.append([t, round(main_loss.item(), 4), v[f"cycle_n{cfg['n_hi']}"][0], v[f"random_n{cfg['n_hi']}"][0]])
            print(name, *curve[-1], f"{time.time() - t0:.0f}s", flush=True)
            good = good + 1 if min(curve[-1][2:]) == 1.0 else 0
            if stage2 and converged_at is None and t < steps and good >= cfg.get("good", 2):
                converged_at = t
                print(name, "converged at", t, flush=True)
                if cfg.get("stage1_only"):
                    break
    val = evaluate(net, a.k, cfg["eval_ns"], val_gen, 64)
    rec = dict(converged_at=converged_at, last_step=t, run=name, config_name=a.config, k=a.k, seed=a.seed, config=cfg, wall_s=round(time.time() - t0, 1),
               val_token_and_perm_acc=val, curve=curve, torch=torch.__version__, argv=sys.argv[1:])
    d = f"{HERE}/{cfg.get('cand_dir', 'candidates')}/{name}" if cfg["candidate"] else f"{HERE}/noncandidates/{name}__{a.config}"
    os.makedirs(d, exist_ok=True)
    torch.save(net.state_dict(), f"{d}/state.pt")
    json.dump(dict(arm="A", net={x: cfg[x] for x in NET_KEYS}, k=a.k, seed=a.seed, train=cfg), open(f"{d}/config.json", "w"), indent=1)
    with open(f"{HERE}/results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("DONE", name, json.dumps(val), flush=True)


if __name__ == "__main__":
    main()
