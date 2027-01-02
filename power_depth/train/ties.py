"""Past the limit: are the logits of all unreachable items exactly tied? (float64, single n-cycle, every token)

Reachable offsets d (item sigma^d(i)) after L layers: -(w-1)..w with w = (3^L+1)/2; for position-only keys 0..2^L.
On a uniform n-cycle a target outside the window can then be guessed with accuracy at most 1/(number of unreachable items).
python ties.py DIR n1 n2 ...   -> one JSON line per n, appended to ties.jsonl
"""
import json, os, sys
import torch
from perms import from_cycle_type, power
from score import HERE, load

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
f = load(sys.argv[1])
f.net.double()
L, k = f.net.L, f.config["k"]
lo, hi = (0, 2**L) if f.net.pos_keys else (-((3**L - 1) // 2), (3**L + 1) // 2)
assert k > hi, "k is inside the window"
for n in map(int, sys.argv[2:]):
    assert n >= 2 * k
    s = from_cycle_type([n])[None]
    with torch.no_grad():
        lg = f.net(s)[0]
    off = list(range(hi + 1, n + lo))
    un = torch.stack([lg.gather(-1, power(s, d)[0, :, None])[:, 0] for d in off], -1)
    rec = dict(net=os.path.basename(os.path.normpath(sys.argv[1])), k=k, n=n, unreachable=len(off),
               spread=float(f"{(un.amax(-1) - un.amin(-1)).max().item():.1e}"),
               logit_range=round((lg.max() - lg.min()).item(), 2), max_accuracy_on_ncycle=round(1 / len(off), 4))
    print(json.dumps(rec))
    open(f"{HERE}/ties.jsonl", "a").write(json.dumps(rec) + "\n")
