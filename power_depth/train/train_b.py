"""Arm B: the repo's own TransformerBaseline (Model_ACTV2) on sigma -> sigma^k, final target only.

Not relabelling-symmetric: learned position and item tables, so the theorem does not strictly cover it.
python train_b.py --config B1 --seed S --k K [--override JSON] [--threads T]
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F
from configs import CONFIGS_B
from perms import power, random_cycles, random_perms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root
from models.recursive_reasoning.transformers_baseline import Model_ACTV2  # noqa: E402

VAL_SEED_OFFSET = 10_000_019


def repo_config(n, L, hidden, heads, expansion):
    return dict(batch_size=1, seq_len=n, puzzle_emb_ndim=0, num_puzzle_identifiers=1, vocab_size=n, H_cycles=1, H_layers=L,
                loops=1, hidden_size=hidden, expansion=expansion, num_heads=heads, pos_encodings="learned",
                halt_max_steps=1, halt_exploration_prob=0.0, act_enabled=False, forward_dtype="float32")


def forward(model, sigma):
    b = {"inputs": sigma, "puzzle_identifiers": torch.zeros(len(sigma), dtype=torch.long)}
    return model(model.initial_carry(b), b)[1]["logits"]


def evaluate(model, k, n, gen, count):
    out = {}
    with torch.no_grad():
        for kind, draw in (("cycle", random_cycles), ("random", random_perms)):
            s = draw(count, n, gen)
            ok = torch.cat([forward(model, t).argmax(-1) == power(t, k) for t in s.split(256)])
            out[f"{kind}_n{n}"] = [round(ok.float().mean().item(), 4), round(ok.all(-1).float().mean().item(), 4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--override", default="{}")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    cfg = {**CONFIGS_B[a.config], **json.loads(a.override)}
    torch.set_num_threads(a.threads)
    n, L = cfg["n"], cfg["L"]
    assert n * (n - 3) / 2 > cfg["hidden"], "one token could hold the whole permutation"
    torch.manual_seed(1000 + a.seed)  # the repo's initialisers draw from the global generator
    net = repo_config(n, L, cfg["hidden"], cfg["heads"], cfg["expansion"])
    model = Model_ACTV2(net)
    data_gen = torch.Generator().manual_seed(2000 + a.seed)
    val_gen = torch.Generator().manual_seed(VAL_SEED_OFFSET + a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=cfg["wd"])
    steps = cfg["steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 200) * (
        1.0 if t < cfg["decay_from"] * steps else max(0.02, (steps - t) / (steps * (1 - cfg["decay_from"])))))
    name = f"{cfg['arm']}_L{L}_k{a.k}_seed{a.seed}"
    t0, curve = time.time(), []
    for t in range(steps):
        half = cfg["batch"] // 2
        s = torch.cat([random_cycles(half, n, data_gen), random_perms(cfg["batch"] - half, n, data_gen)])
        loss = F.cross_entropy(forward(model, s).reshape(-1, n), power(s, a.k).reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {t}")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if t % cfg["log_every"] == 0 or t == steps - 1:
            v = evaluate(model, a.k, n, val_gen, 64)
            curve.append([t, round(loss.item(), 4), v[f"cycle_n{n}"][0], v[f"random_n{n}"][0]])
            print(name, *curve[-1], f"{time.time() - t0:.0f}s", flush=True)
    val = evaluate(model, a.k, n, val_gen, 1024)
    rec = dict(run=name, config_name=a.config, k=a.k, seed=a.seed, config=cfg, wall_s=round(time.time() - t0, 1),
               val_token_and_perm_acc=val, curve=curve, torch=torch.__version__, argv=sys.argv[1:])
    d = f"{HERE}/candidates/{name}" if cfg["candidate"] else f"{HERE}/noncandidates/{name}__{a.config}"
    os.makedirs(d, exist_ok=True)
    torch.save(model.state_dict(), f"{d}/state.pt")
    json.dump(dict(arm="B", net=net, k=a.k, seed=a.seed, train=cfg), open(f"{d}/config.json", "w"), indent=1)
    with open(f"{HERE}/results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("DONE", name, json.dumps(val), flush=True)


if __name__ == "__main__":
    main()
