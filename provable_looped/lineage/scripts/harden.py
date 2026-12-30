"""Phase D: gradient descent on the same final-answer loss with harder data (more items, full address cubes,
more loops), then iterative magnitude pruning: zero the smallest weights, retrain, keep the cut if accuracy holds."""
import argparse, time, torch, torch.nn.functional as F
from model import LoopedTransformer
from data import batch
p = argparse.ArgumentParser()
for k, v in dict(ckpt='', out='', seed=0, T=8, lr=3e-3, steps=500, warm=2000, frac=.12, noise=.05, secs=300, dense=.4,
                 qk=1., acc=.0, noise2=.02).items(): p.add_argument('--' + k, type=type(v), default=v)
a = p.parse_args(); torch.set_num_threads(1); torch.manual_seed(a.seed + 99)
ck = torch.load(a.ckpt); m = LoopedTransformer(**ck['cfg']); m.load_state_dict(ck['sd'])
P = dict(m.named_parameters()); mask = {n: (q != 0).float() for n, q in P.items()}; t0 = time.time()
SHAPES = [(16, 10, 24), (64, 6, 12), (128, 7, 4), (64, 8, 12)]          # items, address bits, batch

def tune(steps, lr):
    opt = torch.optim.Adam([dict(params=[q for n, q in P.items() if n not in 'QK']), dict(params=[P['Q'], P['K']], mul=a.qk)], lr=lr, betas=(.9, .98))
    ok = []
    for it in range(steps):
        for g in opt.param_groups: g['lr'] = lr * g.get('mul', 1.) * min(1, 2 * (1 - it / steps) + .05)
        n, W, B = SHAPES[it % 4]
        b = batch(B, n, int(torch.randint(1, a.T + 1, (1,))), W, dense=a.dense)
        lo = m(b['a'], b['s'], b['bits'], a.noise)
        loss = F.softplus(-lo * b['y']).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        with torch.no_grad():
            for n_, q in P.items(): q.mul_(mask[n_])
        if it > steps - 100: ok.append(((lo * b['y'] > 0).all(-1)).float().mean().item())
    return sum(ok) / len(ok), loss.item()

nn = lambda: int(sum(k.sum() for k in mask.values()))
save = lambda: torch.save(dict(sd=m.state_dict(), cfg=ck['cfg'], origin=a.ckpt), a.out)
acc, l = tune(a.warm, a.lr); print('harden', round(acc, 5), l, nn(), flush=True); save()
frac = a.frac; a.noise = a.noise2; base, l = tune(a.warm, a.lr); print('base', round(base, 5), l, flush=True); save()
while time.time() - t0 < a.secs and frac * nn() >= .5:
    old = ({n: q.detach().clone() for n, q in P.items()}, {n: k.clone() for n, k in mask.items()})
    c = max(1, round(frac * nn()))
    sal = torch.cat([(q.detach().abs() / (q.detach()[mask[n] > 0].pow(2).mean().sqrt() if mask[n].any() else 1.)
                      + 1e9 * (mask[n] == 0) + .15 * torch.rand_like(q)).flatten() for n, q in P.items()])
    cut = sal.kthvalue(c).values; i = 0
    for n, q in P.items():
        mask[n] = mask[n] * (sal[i:i + q.numel()] > cut).view_as(q).float(); i += q.numel(); q.data.mul_(mask[n])
    acc, l = tune(a.steps, a.lr); good = acc >= max(a.acc, base - .0004); base = max(base, acc) if good else base
    print(f'{time.time()-t0:.0f}s cut {c} -> {nn()} acc {acc:.5f} loss {l:.6f}', 'keep' if good else 'revert', flush=True)
    if good: save()
    else:
        for n, q in P.items(): q.data.copy_(old[0][n]); mask[n] = old[1][n]
        frac *= .6
