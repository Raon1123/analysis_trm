"""Gradient descent only: Adam on the step loss of model.py; loops and item count grown by curriculum."""
import argparse, time, torch, torch.nn.functional as F
from model import Block, batch, step_loss


class Muon(torch.optim.Optimizer):
    """Momentum SGD whose matrix updates are orthogonalised by Newton-Schulz (Jordan et al. 2024)."""
    def __init__(s, ps, lr, mom=0.95): super().__init__(list(ps), dict(lr=lr, mom=mom))

    @torch.no_grad()
    def step(s):
        for gr in s.param_groups:
            for w in gr['params']:
                if w.grad is None: continue
                b = s.state[w].setdefault('m', torch.zeros_like(w)); b.mul_(gr['mom']).add_(w.grad)
                X = w.grad + gr['mom'] * b
                tall = X.shape[-2] > X.shape[-1]
                if tall: X = X.mT
                X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-9)
                for _ in range(5):
                    A = X @ X.mT; X = 3.4445 * X - 4.7750 * A @ X + 2.0315 * A @ (A @ X)
                if tall: X = X.mT
                w.add_(X, alpha=-gr['lr'] * max(1, w.shape[-2] / w.shape[-1]) ** .5)


p = argparse.ArgumentParser()
for k, v in dict(seed=0, B=20, K=64, scratch=40, heads=2, dh=20, hidden=400, n=24, bs=64, lr=3e-3, noise=0.,
                 minutes=1.0, near=0.5, ptr=1., reg=1., ones=0.3, mlr=0., nfirst=0, self=0.1, T0=1, n0=4, bs_items=1536, prox=0., proxT=3, resume='',  Tmax=4, init=0.02, thr=0.98, Tstep=1).items(): p.add_argument('--' + k, type=type(v), default=v)
p.add_argument('--out', default=''); p.add_argument('--threads', type=int, default=1)
a = p.parse_args(); torch.manual_seed(a.seed); torch.set_flush_denormal(True); torch.set_num_threads(a.threads)
m = Block(a.B, a.K, a.scratch, a.heads, a.dh, a.hidden, a.init)
mats = [w for w in m.parameters() if w.ndim > 1]
opts = [Muon(mats, a.mlr), torch.optim.Adam([m.bin, m.bout], a.lr)] if a.mlr else [torch.optim.Adam(m.parameters(), a.lr, betas=(.9, .98))]
def save(): torch.save(dict(cfg=m.cfg, sd=m.state_dict(), args=vars(a), T=T, n=n, step=i), a.out)
T, t0, i, ok, n = a.T0, time.time(), 0, 0, a.n0
if a.resume:
    c = torch.load(a.resume); m.load_state_dict(c['sd']); T, n = c['T'], c['n']
while time.time() - t0 < a.minutes * 60:
    ids, sg, kb = batch(a.bs_items // n, n, a.B, a.K, a.near, a.ones)
    st = torch.randint(0, n, sg.shape); idm = torch.rand(len(st)) < a.self; st[idm] = torch.arange(n)
    loss, ce, acc, pacc, bacc = step_loss(m, ids, sg, kb, T, a.noise, st, a.ptr, a.reg)
    m.zero_grad(); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); 
    for o in opts: o.step()
    if a.prox and T >= a.proxT:  # decoupled L1: soft-threshold every weight by lr*prox
        with torch.no_grad():
            for w in m.parameters(): w.copy_(F.softshrink(w, a.lr * a.prox))
    ok = ok + 1 if min(acc, pacc, bacc) > a.thr else 0
    if i % 500 == 0 and a.out: save()
    if i % 200 == 0: print(f'{i} n={n} T={T} loss={loss.item():.4f} acc={acc:.4f} ptr={pacc:.4f} bits={bacc:.4f} gn={gn:.2f} nz={sum((w!=0).sum().item() for w in m.parameters())} {time.time()-t0:.0f}s', flush=True)
    if ok >= 10 and n < a.n and (a.nfirst or T >= 2 and n < 3 * T):
        n = min(a.n, n * 2); ok = 0; print(f'--> n={n} at step {i} {time.time()-t0:.0f}s', flush=True)
    elif ok >= 10 and T < a.Tmax:
        T = min(a.Tmax, T + a.Tstep); ok = 0; print(f'--> T={T} at step {i} {time.time()-t0:.0f}s', flush=True)
    i += 1
print('end', i, 'T', T, 'loss', loss.item(), 'acc', acc)
if a.out: save()
