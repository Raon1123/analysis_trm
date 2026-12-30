"""Phase D: same final-answer loss, more loops and growing noise on the state, so that only states that the
clamp restores exactly survive."""
import argparse, time, torch, torch.nn.functional as F
from model import LoopedTransformer
from data import batch
p = argparse.ArgumentParser()
for k, v in dict(ckpt='', out='', seed=0, T0=6, T1=14, lr=5e-3, steps=6000, n0=.05, n1=.35, l1=0., gate=.8, sat=.0, marg=1.5).items(): p.add_argument('--' + k, type=type(v), default=v)
a = p.parse_args(); torch.set_num_threads(1); torch.manual_seed(a.seed + 7)
ck = torch.load(a.ckpt); m = LoopedTransformer(**ck['cfg']); m.load_state_dict(ck['sd'])
mask = [(q != 0).float() for q in m.parameters()]
opt = torch.optim.Adam(m.parameters(), lr=a.lr, betas=(.9, .98)); SH = [(16, 10, 32), (64, 6, 8), (32, 5, 16), (64, 8, 8)]; ema = 0.; t0 = time.time(); prog = 0.
for it in range(a.steps):
    lr = a.lr * min(1, 2 * (1 - it / a.steps) + .02)
    for g in opt.param_groups: g['lr'] = lr
    noise = a.n0 + (a.n1 - a.n0) * prog; Tm = round(a.T0 + (a.T1 - a.T0) * prog)
    n, W, B = SH[it % 4]; T = int(torch.randint(1, Tm + 1, (1,)))
    b = batch(B, n, T, W, dense=.3); x = m.embed(b['a'], b['s']); reg = 0.
    for t in range(T):
        x = m.block(x, b['bits'][:, t], noise); reg = reg + F.relu(a.marg - m.pre.abs()).mean() / T
    lo = m.logits(x)
    loss = F.softplus(-lo * b['y']).mean()
    tot = loss + a.sat * prog * reg
    opt.zero_grad(); tot.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    with torch.no_grad():
        for q, k in zip(m.parameters(), mask):
            q.mul_(k)
            if a.l1: q.copy_(q.sign() * (q.abs() - lr * a.l1).clamp(min=0))
    ema = .99 * ema + .01 * ((lo * b['y'] > 0).all(-1)).float().mean().item()
    if ema > a.gate: prog = min(1., prog + 1 / (.5 * a.steps))      # raise the bar only while it copes
    if it % 500 == 499: print(it + 1, f'acc {ema:.4f} noise {noise:.2f} T {Tm} loss {loss.item():.5f} unsat {float(reg):.4f} {time.time()-t0:.0f}s', flush=True); torch.save(dict(sd=m.state_dict(), cfg=ck['cfg'], origin=a.ckpt), a.out)
