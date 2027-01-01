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
for k, v in dict(seed=0, B=20, K=64, scratch=20, heads=4, dh=20, hidden=384, n=8, n0=4, bs_items=1024, T=2, T0=1, lr=3e-3, init=0.06, prox=0.1, cut=0.15, keep=0.99, keepmask=0,
                 noise=0.5, mid=0.6, soft=0.3, n2=0, pl1=0., qk1=0.1, decay=0, lr0=3e-3, hp=0.15, need=0., wr=1., prox1=0., npow=0.25, forget=0., den=64, steps=4000, s1=0.4, s2=0.35, near=0.7, ones=0.3, self=0.1, mse0=0.03, wce=1., threads=1, out='', resume='').items(): p.add_argument('--' + k, type=type(v), default=v)
a = p.parse_args(); torch.manual_seed(a.seed); torch.set_flush_denormal(True); torch.set_num_threads(a.threads)
m = Block(a.B, a.K, a.scratch, a.heads, a.dh, a.hidden, a.init)
if a.forget:  # start with the residual stream cancelled (own names excepted): the block keeps only what it learns to write
    with torch.no_grad():
        for j in range(m.D - a.B): m.Win[j] = 0; m.Win[j, a.B + j] = 1 / a.forget; m.bin[j] = 0; m.Wout[:, j] = 0; m.Wout[a.B + j, j] = -a.forget
if a.resume: m.load_state_dict(torch.load(a.resume)['sd'], strict=False)
ps = {k: w for k, w in m.named_parameters() if k not in ('WP', 'WR')}
opt = torch.optim.Adam(ps.values(), a.lr, betas=(.9, .98)); mask = {k: (w != 0).float() if a.keepmask else torch.ones_like(w) for k, w in ps.items()}
free = (torch.arange(m.D) >= a.B).float()  # no noise on an item's own name: the network never has to rewrite it
slot = torch.ones(m.D); slot[2 * a.B:3 * a.B] = a.wr  # weight of the answer slot in the squared error
cut = False
t0, good, n, T, hot = time.time(), .99 if a.resume else 0., a.n if a.resume else a.n0, a.T if a.resume else a.T0, 0


def rounded(): return {k: (w * a.den).round() / a.den for k, w in ps.items()}


def save(final=False):
    if a.out: torch.save(dict(cfg=m.cfg, sd=m.state_dict(), args=vars(a), step=i, final=final), a.out)


for i in range(a.steps):
    f = i / a.steps; st = 1 if f < a.s1 else 2 if f < a.s1 + a.s2 else 3; g = (f - a.s1 - a.s2) / (1 - a.s1 - a.s2)
    lr = a.lr * min(1, (i + 1) / 100) * ((1 if not a.decay else .05 + .95 * .5 * (1 + math.cos(math.pi * f / a.s1))) if st == 1 else .5 if st == 2 else .25 * (1 + math.cos(math.pi * g)) + 1e-3)
    if f < .25 * a.s1 and not a.resume: lr = min(lr, a.lr0)  # gentler while the lookups are being found
    for gr in opt.param_groups: gr['lr'] = lr
    if st > 1 and a.n2: n = a.n2
    ids, sg, kb = batch(a.bs_items // n, n, a.B, a.K, a.near, a.ones)
    r = torch.randint(0, n, sg.shape); own = torch.rand(len(r)) < a.self; r[own] = torch.arange(n)
    if a.hp and not cut and f > a.hp and good > .97:  # prune to the best head per role; training goes on
        with torch.no_grad():
            qk = torch.stack([m.WQ[h].T @ m.WK[h] for h in range(m.H)]); s = lambda j: qk[:, j:j + a.B, :a.B].diagonal(dim1=1, dim2=2).amin(1)
            hp, hr = s(a.B).argmax().item(), s(2 * a.B).argmax().item(); cut = hp != hr
            if cut:
                print(f'step {i}: keep heads {hp} (pointer) and {hr} (answer)', flush=True); T = 1
                for k in ('WQ', 'WK', 'WV', 'WO'): mask[k][[h for h in range(m.H) if h not in (hp, hr)]] = 0
    if a.need and not cut and f > a.need:  # both lookups should be learned by now; the caller draws a new random start
        print(f'step {i}: lookups not learned, giving up on this start', flush=True); raise SystemExit(3)
    raw = {}
    if st == 3:
        with torch.no_grad():
            for k, w in rounded().items(): raw[k] = ps[k].clone(); ps[k].copy_(w)
    x, loss, ce, aux, hit = m.embed(ids, sg, kb, r), 0., 0., 0., []
    # squared error and state noise: small while the lookups are being found (first quarter), then ramped to full
    ramp = 1. if a.resume else min(1., max(0., (f - .25 * a.s1) / (.25 * a.s1)))
    noise, wm = a.noise * ramp, a.mse0 + (1 - a.mse0) * ramp
    used = 0
    for t in range(T):
        if t and (x - goal).pow(2).mean().sqrt() > .3: break  # do not train on states that are already lost
        used += 1
        x = x.detach() if ramp > 0 else x  # one-loop gradient once the lookups are learned
        jig = lambda: noise * torch.rand(len(x), 1, 1).pow(a.npow) * (2 * torch.rand_like(x) - 1) * free
        soft = 1 - ramp * (1 - a.soft) * torch.rand(len(x), 1, 1, 1)
        x = m.step(x + jig(), soft, a.mid * jig())
        r = torch.where(kb[:, :1] > 0, sg.gather(1, r), r); sg = sg.gather(1, sg); kb = torch.cat([kb[:, 1:], -torch.ones(len(kb), 1)], 1)
        goal = m.embed(ids, sg, kb, r)
        loss = loss + ((x - goal).pow(2) * slot).mean((0, 1)).sum() / a.B
        ptr = x[..., a.B:2 * a.B] @ codes(ids, a.B).mT; bits = x[..., 3 * a.B:3 * a.B + a.K] * kb[:, None]
        aux = aux + F.cross_entropy(ptr.flatten(0, 1), sg.flatten()) + F.softplus(-2 * bits).mean()
        phit = (ptr.argmax(-1) == sg).float().mean().item()
        lg = m.logits(x, ids); ce = ce + F.cross_entropy(lg.flatten(0, 1), r.flatten()); hit.append((lg.argmax(-1) == r).float().mean().item())
    if a.pl1:  # L1 on what each head actually reads and writes, so that bits are not smeared over many coordinates
        loss = loss + used * ramp * a.pl1 * sum((m.WO[h] @ m.WV[h]).abs().sum() + a.qk1 * (m.WQ[h].T @ m.WK[h]).abs().sum() for h in range(m.H)) / a.B
    m.zero_grad(); ((wm * loss + a.wce * (ce + aux)) / used).backward(); gn = torch.nn.utils.clip_grad_norm_(ps.values(), 1.0)
    with torch.no_grad():
        for k, w in raw.items(): ps[k].copy_(w)
        opt.step(); err = (x - goal).abs(); good = .95 * good + .05 * min(hit[-1], phit); hot = hot + 1 if good > .95 else 0
        if hot > 50 and (n < a.n or T < a.T): n, T, hot = (min(a.n, 2 * n), T, 0) if n < a.n else (n, T + 1, 0)
        if st == 1 and a.prox1 and ramp == 1.:
            for w in ps.values(): w.copy_(F.softshrink(w, lr * a.prox1))
        if st == 2 and good > a.keep:  # both penalties pause while accuracy is below `keep`
            for w in ps.values(): w.copy_(F.softshrink(w, lr * a.prox))
            if i % 20 == 0:
                for k, w in ps.items(): mask[k] *= w.abs() >= a.cut * (f - a.s1) / a.s2
        for k, w in ps.items(): w.mul_(mask[k])
    if i % 200 == 0:
        print(f'{i} st{st} n={n} T={used}/{T} mse={loss.item()/used:.4f} ce={ce.item()/used:.4f} hit={hit[-1]:.4f} ptr={phit:.4f} maxerr={err.max():.2f} gn={gn:.2f} nz={sum((w != 0).sum().item() for w in ps.values())} {time.time()-t0:.0f}s', flush=True)
        save()
        if good > .995 and a.out: torch.save(torch.load(a.out), a.out + '.best')
with torch.no_grad():
    for k, w in rounded().items(): ps[k].copy_(w)
    save(True); torch.manual_seed(999)
    for n in (4, 10, 60):
        ids, sg, kb = batch(max(1, 1500 // n), n, a.B, a.K, a.near, 0.)
        ok = (m(ids, sg, kb, a.K).argmax(-1) == power(sg, kb, a.K)).float().mean((1, 2))
        print(f'rounded, noise-free, n={n}: worst accuracy over loops 1..{a.K} = {ok.min():.4f}, last {ok[-1]:.4f}', flush=True)
