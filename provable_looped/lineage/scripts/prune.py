"""Phase E: iterative magnitude pruning with retraining under the Phase D loss. A cut is kept only if the
retrained network is still perfect on fresh batches and its states are still saturated."""
import argparse, time, torch, torch.nn.functional as F
from model import LoopedTransformer
from data import batch
p = argparse.ArgumentParser()
for k, v in dict(ckpt='', out='', seed=0, T=6, lr=3e-3, steps=250, frac=.15, noise=.12, sat=.2, marg=1.5, secs=80.).items():
    p.add_argument('--' + k, type=type(v), default=v)
a = p.parse_args(); torch.set_num_threads(1); torch.manual_seed(a.seed + 31)
ck = torch.load(a.ckpt); m = LoopedTransformer(**ck['cfg']); m.load_state_dict(ck['sd'])
P = dict(m.named_parameters()); mask = {n: (q != 0).float() for n, q in P.items()}; t0 = time.time(); SH = [(16, 10, 32), (64, 6, 8), (32, 5, 16), (64, 8, 8)]

def tune(steps, lr):
    opt = torch.optim.Adam(m.parameters(), lr=lr, betas=(.9, .98)); bad = tot = 0; un = 0.
    for it in range(steps):
        for g in opt.param_groups: g['lr'] = lr * min(1, 2 * (1 - it / steps) + .05)
        n, W, B = SH[it % 4]; T = int(torch.randint(1, a.T + 1, (1,)))
        b = batch(B, n, T, W, dense=.3); x = m.embed(b['a'], b['s']); reg = 0.
        for t in range(T): x = m.block(x, b['bits'][:, t], a.noise); reg = reg + F.relu(a.marg - m.pre.abs()).mean() / T
        lo = m.logits(x); loss = F.softplus(-lo * b['y']).mean() + a.sat * reg
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        with torch.no_grad():
            for n_, q in P.items(): q.mul_(mask[n_])
        if it >= steps - 60: bad += ((lo * b['y'] <= 0).any(-1)).sum().item(); tot += B * n; un += float(reg) / 60
    return bad, tot, un

nn = lambda: int(sum(k.sum() for k in mask.values())); frac = a.frac; tries = 0
while time.time() - t0 < a.secs and frac * nn() >= .4:
    old = ({n: q.detach().clone() for n, q in P.items()}, {n: k.clone() for n, k in mask.items()}); c = max(1, round(frac * nn()))
    sal = torch.cat([(q.detach().abs() / (q.detach()[mask[n] > 0].pow(2).mean().sqrt() if mask[n].any() else 1.)
                      * (1 + .3 * torch.rand_like(q)) + 1e9 * (mask[n] == 0)).flatten() for n, q in P.items()])
    cut = sal.kthvalue(c).values; i = 0
    for n, q in P.items(): mask[n] = mask[n] * (sal[i:i + q.numel()] > cut).view_as(q).float(); i += q.numel(); q.data.mul_(mask[n])
    bad, tot, un = tune(a.steps, a.lr); good = bad == 0 and un < .02
    print(f'{time.time()-t0:.0f}s cut {c} -> {nn()} wrong {bad}/{tot} unsat {un:.4f}', 'keep' if good else 'revert', flush=True)
    if good: torch.save(dict(sd=m.state_dict(), cfg=ck['cfg'], origin=a.ckpt), a.out)
    else:
        for n, q in P.items(): q.data.copy_(old[0][n]); mask[n] = old[1][n]
        frac *= .6
print('end', nn())
