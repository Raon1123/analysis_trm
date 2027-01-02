"""Exhaustive check of a SoftNet candidate at one n, and how sharp its attention is.

The network commutes with renaming the items, so its correctness on sigma depends only on the cycle type of sigma.
Testing one permutation per partition of n therefore covers all n! permutations, up to rounding (min_margin tells how
far the logits are from a tie; rounding noise in the logits is about 1e-5).

python verify_all.py DIR n1 n2 ...   -> one JSON line per n, appended to exhaustive.jsonl
An argument like c512 checks only the single n-cycle at n = 512 (that is all (n-1)! of them), for sizes with too many partitions.
"""
import copy, json, os, sys, time
import torch
from perms import from_cycle_type, power
from score import HERE, load

torch.set_num_threads(1)


def partitions(n, largest):
    if n == 0:
        yield ()
    for p in range(min(n, largest), 0, -1):
        for rest in partitions(n - p, p):
            yield (p, *rest)


@torch.no_grad()
def margins(net, sigma, k, score_scale):
    """logit of the right answer minus the best other logit, per token."""
    lg = net(sigma, score_scale)
    tg = power(sigma, k)[..., None]
    right = lg.gather(-1, tg)[..., 0]
    return right - lg.scatter(-1, tg, -torch.inf).amax(-1)


@torch.no_grad()
def top_attention(net, n):
    """Per layer, on the single n-cycle: over heads, the largest gap (top score - median score) and that head's top weight."""
    net = copy.deepcopy(net).double()  # float32 softmax weights underflow to 0 when the gap passes ~100
    X, pos_emb = (t.double() for t in net.embed(from_cycle_type([n])[None]))
    out = []
    for l in range(net.L):
        X, att = net.layer(l, X, pos_emb, 1.0)
        top = att[0, :, 0].amax(-1)  # [h]; token 0 stands for all tokens of the cycle
        gap = (top / att[0, :, 0].median(-1).values).log()
        a = int(gap.argmax())
        out.append([round(gap[a].item(), 2), round(top[a].item(), 4)])
    return out


if __name__ == "__main__":
    f = load(sys.argv[1])
    k = f.config["k"]
    for arg in sys.argv[2:]:
        n = int(arg.lstrip("c"))
        t0, low, wrong, count, buf = time.time(), float("inf"), 0, 0, []
        parts = [(n,)] if arg[0] == "c" else list(partitions(n, n))
        for i in range(0, len(parts), 16):
            m = margins(f.net, torch.stack([from_cycle_type(p) for p in parts[i:i + 16]]), k, 1.0)
            low, wrong, count = min(low, m.min().item()), wrong + int((m <= 0).any(-1).sum()), count + len(m)
        rec = dict(net=os.path.basename(os.path.normpath(sys.argv[1])), k=k, n=n, scope="single cycle" if arg[0] == "c" else "all permutations", cycle_types=count, wrong_cycle_types=wrong,
                   min_margin=round(low, 4), gap_and_weight_per_layer=top_attention(f.net, n),
                   wall_s=round(time.time() - t0, 1))
        print(json.dumps(rec), flush=True)
        open(f"{HERE}/exhaustive.jsonl", "a").write(json.dumps(rec) + "\n")
