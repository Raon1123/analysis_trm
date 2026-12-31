"""Train the block with step supervision, by gradient descent from a dense random start.

After every loop the state is compared with the input encoding of the updated problem (sigma^2, k >> 1,
answer so far): cross-entropy on answer, pointer and bits of k, and squared error on the state. One Adam run:
  learn   lr up, dense weights                          (share s1 of the steps)
  sparse  decoupled L1, and small weights fixed at zero (share s2)
  round   the forward pass uses weights rounded to 1/den, straight-through, lr decays to 0
"""
import argparse, math, time, torch, torch.nn.functional as F
from model import Block, batch, codes, power
p = argparse.ArgumentParser()
for k, v in dict(seed=0, B=20, K=64, scratch=20, heads=4, dh=20, hidden=384, n=8, n0=4, bs_items=1024, T=2, T0=1, lr=3e-3, init=0.06, prox=0.1, cut=0.15, keep=0.99,
                 noise=0.1, den=64, steps=4000, s1=0.4, s2=0.35, near=0.7, ones=0.3, self=0.1, mse0=0.03, wce=1., threads=1, out='', resume='').items(): p.add_argument('--' + k, type=type(v), default=v)
a = p.parse_args(); torch.manual_seed(a.seed); torch.set_flush_denormal(True); torch.set_num_threads(a.threads)
m = Block(a.B, a.K, a.scratch, a.heads, a.dh, a.hidden, a.init)
if a.resume: m.load_state_dict(torch.load(a.resume)['sd'], strict=False)
ps = {k: w for k, w in m.named_parameters() if k not in ('WP', 'WR')}
opt = torch.optim.Adam(ps.values(), a.lr, betas=(.9, .98)); mask = {k: torch.ones_like(w) for k, w in ps.items()}
t0, good, n, T, hot = time.time(), .99 if a.resume else 0., a.n if a.resume else a.n0, a.T if a.resume else a.T0, 0


def rounded(): return {k: (w * a.den).round() / a.den for k, w in ps.items()}


def save(final=False):
    if a.out: torch.save(dict(cfg=m.cfg, sd=m.state_dict(), args=vars(a), step=i, final=final), a.out)


for i in range(a.steps):
    f = i / a.steps; st = 1 if f < a.s1 else 2 if f < a.s1 + a.s2 else 3; g = (f - a.s1 - a.s2) / (1 - a.s1 - a.s2)
    lr = a.lr * min(1, (i + 1) / 100) * (1 if st == 1 else .5 if st == 2 else .25 * (1 + math.cos(math.pi * g)) + 1e-3)
    for gr in opt.param_groups: gr['lr'] = lr
    ids, sg, kb = batch(a.bs_items // n, n, a.B, a.K, a.near, a.ones)
    r = torch.randint(0, n, sg.shape); own = torch.rand(len(r)) < a.self; r[own] = torch.arange(n)
    raw = {}
    if st == 3:
        with torch.no_grad():
            for k, w in rounded().items(): raw[k] = ps[k].clone(); ps[k].copy_(w)
    x, loss, ce, aux, hit = m.embed(ids, sg, kb, r), 0., 0., 0., []
    noise, wm = (0., a.mse0) if st == 1 else (a.noise, min(1., a.mse0 + 5 * (f - a.s1) / a.s2))
    for t in range(T):
        x = m.step(x + noise * torch.randn_like(x))
        r = torch.where(kb[:, :1] > 0, sg.gather(1, r), r); sg = sg.gather(1, sg); kb = torch.cat([kb[:, 1:], -torch.ones(len(kb), 1)], 1)
        goal = m.embed(ids, sg, kb, r)
        loss = loss + (x - goal).pow(2).mean((0, 1)).sum() / a.B
        ptr = x[..., a.B:2 * a.B] @ codes(ids, a.B).mT; bits = x[..., 3 * a.B:3 * a.B + a.K] * kb[:, None]
        aux = aux + F.cross_entropy(ptr.flatten(0, 1), sg.flatten()) + F.softplus(-2 * bits).mean()
        phit = (ptr.argmax(-1) == sg).float().mean().item()
        lg = m.logits(x, ids); ce = ce + F.cross_entropy(lg.flatten(0, 1), r.flatten()); hit.append((lg.argmax(-1) == r).float().mean().item())
    m.zero_grad(); ((wm * loss + a.wce * (ce + aux)) / T).backward(); gn = torch.nn.utils.clip_grad_norm_(ps.values(), 1.0)
    with torch.no_grad():
        for k, w in raw.items(): ps[k].copy_(w)
        opt.step(); err = (x - goal).abs(); good = .95 * good + .05 * min(hit[-1], phit); hot = hot + 1 if good > .95 else 0
        if hot > 50 and (n < a.n or T < a.T): n, T, hot = (min(a.n, 2 * n), T, 0) if n < a.n else (n, T + 1, 0)
        if st == 2 and good > a.keep:  # both penalties pause while accuracy is below `keep`
            for w in ps.values(): w.copy_(F.softshrink(w, lr * a.prox))
            if i % 20 == 0:
                for k, w in ps.items(): mask[k] *= w.abs() >= a.cut * (f - a.s1) / a.s2
        for k, w in ps.items(): w.mul_(mask[k])
    if i % 200 == 0:
        print(f'{i} st{st} n={n} T={T} mse={loss.item()/T:.4f} ce={ce.item()/T:.4f} hit={hit[-1]:.4f} ptr={phit:.4f} maxerr={err.max():.2f} gn={gn:.2f} nz={sum((w != 0).sum().item() for w in ps.values())} {time.time()-t0:.0f}s', flush=True)
        save()
        if good > .995 and a.out: torch.save(torch.load(a.out), a.out + '.best')
with torch.no_grad():
    for k, w in rounded().items(): ps[k].copy_(w)
    save(True); torch.manual_seed(999)
    for n in (4, 10, 60):
        ids, sg, kb = batch(max(1, 1500 // n), n, a.B, a.K, a.near, 0.)
        ok = (m(ids, sg, kb, a.K).argmax(-1) == power(sg, kb, a.K)).float().mean((1, 2))
        print(f'rounded, noise-free, n={n}: worst accuracy over loops 1..{a.K} = {ok.min():.4f}, last {ok[-1]:.4f}', flush=True)
