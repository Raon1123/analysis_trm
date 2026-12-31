"""Certified fine-tuning (interval bound propagation) of a trained checkpoint, then rounding.

Invariant to be learned: the state is the input encoding of (sigma^(2^t), k >> t, answer so far), every entry within h.
Own-name entries are exact. The loss is a differentiable upper bound of the worst entry after one loop, over sampled
sign patterns and ALL errors of size h, plus the attention margin the softmax bound needs, plus the step loss of
trace.py on real permutations. h grows by schedule; decoupled L1 keeps the weights sparse. Adam throughout.
Before that, as in ordinary pruning: keep the best head per role, drop dead hidden units, no writes to own-name entries.
"""
import argparse, math, time, torch, torch.nn.functional as F
from model import Block, batch, codes, power
p = argparse.ArgumentParser()
for k, v in dict(ckpt='', out='', h0=0.03, h=0.25, slack=0.7, gap=10., steps=3000, lr=1e-3, prox=0.1, cut=0.02, den=64, S=32, n=16, bs_items=512, noise=0.7, soft=0.3,
                 near=0.7, wstep=1., s2=0.3, sm=0.2, grow=0, ginit=0.3, t0=0.1, seed=0, threads=1).items(): p.add_argument('--' + k, type=type(v), default=v)
a = p.parse_args(); torch.manual_seed(a.seed); torch.set_flush_denormal(True); torch.set_num_threads(a.threads)
c = torch.load(a.ckpt); m0 = Block(**c['cfg']); m0.load_state_dict(c['sd']); m0.requires_grad_(False)
B, K, D = m0.B, m0.K, m0.D; X, P, R, Kb, Sc = slice(0, B), slice(B, 2*B), slice(2*B, 3*B), slice(3*B, 3*B+K), slice(3*B+K, D)
qk = torch.stack([m0.WQ[h].T @ m0.WK[h] for h in range(m0.H)])
strength = lambda sl: qk[:, sl, X].diagonal(dim1=1, dim2=2).amin(1)
hp, hr = strength(P).argmax().item(), strength(R).argmax().item(); assert hp != hr, (strength(P), strength(R))
live = (m0.Wout.abs().sum(0) > 0) & (m0.Win.abs().sum(1) > 0)
m = Block(**{**m0.cfg, 'heads': 2, 'hidden': int(live.sum()) + a.grow}); m.requires_grad_(False)
for k in ('WQ', 'WK', 'WV', 'WO'): getattr(m, k).copy_(getattr(m0, k)[[hp, hr]])
L = int(live.sum())  # the first L units are the trained ones; `grow` fresh random units may follow
m.Win.copy_(torch.cat([m0.Win[live], torch.randn(a.grow, D) * a.ginit])); m.bin.copy_(torch.cat([m0.bin[live], torch.randn(a.grow) * a.ginit])); m.Wout.copy_(torch.cat([m0.Wout[:, live], torch.randn(D, a.grow) * .01], 1)); m.bout.copy_(m0.bout); m.WU.copy_(m0.WU); m.requires_grad_(True)
ps = {k: w for k, w in m.named_parameters() if k not in ('WP', 'WR')}
mask = {k: torch.ones_like(w) for k, w in ps.items()}; mask['Wout'][X] = 0; mask['bout'][X] = 0; mask['WO'][:, X] = 0
print('kept heads: pointer', hp, 'answer', hr, '| hidden units', int(live.sum()), 'of', len(live), '| x rows zeroed, largest was',
      max(m.Wout[X].abs().max().item(), m.WO[:, X].abs().max().item(), m.bout[X].abs().max().item()))
opt = torch.optim.Adam(ps.values(), a.lr, betas=(.9, .98))
sgn = lambda *s: (torch.rand(*s) < .5).float() * 2 - 1


def attention_margin(h):
    """Per head: score gap per differing bit (B values) and N0, worst case over all errors of size h."""
    mag = torch.full((D,), 1. + h); mag[X] = 1.; mag[Sc] = h
    dif = torch.full((D,), 2 * (1. + h)); dif[X] = 0.; dif[Kb] = 2 * h; dif[Sc] = 2 * h
    out = []
    for z, sl in ((0, P), (1, R)):
        M = m.WQ[z].T @ m.WK[z]; d = M[sl, X].diagonal()
        other = (M[:, X].abs() * mag[:, None]).sum(0) - d.abs() * (1 + h)
        out.append((2 * (d * (1 - h) - other), (M.abs() * mag[:, None] * dif).sum()))
    return out


def bound(h, S, sm=0.):
    """Centre error + radius of every state entry after one loop, for S random sign patterns: (S, D)."""
    x, pt, rt, p2, cc = [sgn(S, B) for _ in range(5)]; kb = sgn(S, K); z = torch.zeros(S, D - 3*B - K); u = torch.zeros(S, B)
    own = torch.cat([x, pt, rt, kb, z], 1); tp = torch.cat([pt, p2, u, kb, z], 1); tr = torch.cat([rt, cc, u, kb, z], 1)
    goal = torch.cat([x, p2, torch.where(kb[:, :1] > 0, cc, rt), kb[:, 1:], -torch.ones(S, 1), z], 1)
    e = torch.full((D,), h); e[X] = 0.; et = e.clone(); et[R] = 1. + h
    Op, Or = m.WO[0] @ m.WV[0], m.WO[1] @ m.WV[1]; (gp, Np), (gr, Nr) = attention_margin(h)
    leak = 0.
    for O, g, N in ((Op, gp, Np), (Or, gr, Nr)):
        delta = (N.clamp(max=20.).exp() * ((torch.exp(-g.clamp(min=-3.)) + 1).log().sum().clamp(max=20.).exp() - 1)).clamp(max=1.)
        leak = leak + delta * 2 * (O.abs() @ (own.abs().amax(0) + et))
    y = own + tp @ Op.T + tr @ Or.T; ry = e + Op.abs() @ et + Or.abs() @ et + leak
    c0 = y @ m.Win.T + m.bin; rad = m.Win.abs() @ e + (m.Win @ Op).abs() @ et + (m.Win @ Or).abs() @ et + m.Win.abs() @ leak
    lo, hi = c0 - rad, c0 + rad; fl, fh = lo.clamp(-1, 1), hi.clamp(-1, 1)
    s = ((fh - fl) / (hi - lo).clamp(min=1e-6))  # chord slope; hardtanh stays within s*z + mid +- dev on [lo, hi]
    v = torch.stack([fl - s * lo, F.hardtanh(torch.minimum(torch.maximum(lo, -torch.ones_like(lo)), hi)) - s * torch.minimum(torch.maximum(lo, -torch.ones_like(lo)), hi),
                     F.hardtanh(torch.minimum(torch.maximum(lo, torch.ones_like(lo)), hi)) - s * torch.minimum(torch.maximum(lo, torch.ones_like(lo)), hi), fh - s * hi])
    mid, dev = (v.amax(0) + v.amin(0)) / 2, (v.amax(0) - v.amin(0)) / 2
    A = torch.eye(D) + torch.einsum('cm,sm,md->scd', m.Wout, s, m.Win)
    centre = y + (s * c0 + mid) @ m.Wout.T + m.bout
    r = A.abs() @ (e + leak) + (A @ Op).abs() @ et + (A @ Or).abs() @ et + dev @ m.Wout.abs().T
    return ((centre - goal).pow(2) + (sm * h) ** 2).sqrt() + r, gp, gr, Np, Nr


def readout_margin(h):
    mag = torch.full((D,), 1. + h); mag[X] = 1.; mag[Sc] = h
    d = m.WU[:, R].diagonal(); return d * (1 - h) - ((m.WU.abs() * mag).sum(1) - d.abs() * (1 + h))


def step_loss():
    ids, sg, kb = batch(a.bs_items // a.n, a.n, B, K, a.near, .3); r = torch.randint(0, a.n, sg.shape); tot = 0.
    x = m.embed(ids, sg, kb, r); free = (torch.arange(D) >= B).float()
    x = m.step(x + a.noise * (2 * torch.rand_like(x) - 1) * free, 1 - (1 - a.soft) * torch.rand(len(x), 1, 1, 1))
    r = torch.where(kb[:, :1] > 0, sg.gather(1, r), r); goal = m.embed(ids, sg.gather(1, sg), torch.cat([kb[:, 1:], -torch.ones(len(kb), 1)], 1), r)
    lg = m.logits(x, ids); return (x - goal).pow(2).mean((0, 1)).sum() / B + F.cross_entropy(lg.flatten(0, 1), r.flatten()), (lg.argmax(-1) == r).float().mean().item()


tic = time.time(); worst, rnd, r0, prune = 9., False, 0, False
for i in range(a.steps):
    f = i / a.steps; h = a.h0 + (a.h - a.h0) * min(1., f / .3)
    prune = prune or (f > .35 and worst < .95) or f > 1 - 1.5 * a.s2      # fix small weights at zero once the bound holds
    if not rnd and ((prune and f > .4 and worst < .85) or f > 1 - a.s2): rnd, r0 = True, i; print('rounding starts at', i, flush=True)
    if rnd and i - r0 > a.s2 * a.steps: break
    for g in opt.param_groups: g['lr'] = a.lr * min(1, (i + 1) / 50) * (max(.15, .5 * (1 + math.cos(math.pi * f / (1 - a.s2)))) if not rnd else .1 * max(.02, 1 - (i - r0) / (a.s2 * a.steps)))
    raw = {}
    if rnd:
        with torch.no_grad():
            for k, w in ps.items(): raw[k] = w.clone(); w.copy_((w * a.den).round() / a.den)
    b, gp, gr, Np, Nr = bound(h, a.S, a.sm); ex = F.relu(b[:, B:] / h - a.slack); ex = ex * (1 + 3 * (ex >= ex.amax(1, keepdim=True) * .7))
    cert = (ex.clamp(max=1e4).add(1).log()).sum(1).mean() / B + ex.amax(0).add(1).log().mean()
    att = (F.relu(a.gap - gp).mean() + F.relu(a.gap - gr).mean()) * .1 + (Np + Nr).add(1).log() * .3
    ro = F.relu(.4 - readout_margin(h)).mean(); st, hit = step_loss()
    m.zero_grad(); (cert + att + ro + a.wstep * st).backward(); gn = torch.nn.utils.clip_grad_norm_(ps.values(), 1.0); now = (b[:, B:].max() / h).item(); worst = .95 * worst + .05 * now
    with torch.no_grad():
        for k, w in raw.items(): ps[k].copy_(w)
        opt.step()
        if worst < .95:  # sparsity only while the bound holds
            for w in ps.values(): w.copy_(F.softshrink(w, opt.param_groups[0]['lr'] * a.prox))
            if i % 50 == 0 and prune:
                for k, w in ps.items(): mask[k] *= w.abs() >= a.cut
        for k, w in ps.items(): w.mul_(mask[k])
    if i % max(1, a.steps // 20) == 0 or i == a.steps - 1:
        ws = b.amax(0).detach() / h; print(f'{i} h={h:.3f} p {ws[P].max():.2f} r {ws[R].max():.2f} k {ws[Kb].max():.2f} s {ws[Sc].max():.2f} worst/h={now:.3f} cert={cert.item():.4f} gap={min(gp.min().item(), gr.min().item()):.2f} N0={(Np + Nr).item():.2f} read={readout_margin(h).min().item():.2f} hit={hit:.4f} gn={gn:.2f} nz={sum((w != 0).sum().item() for w in ps.values())} {time.time()-tic:.0f}s', flush=True)
with torch.no_grad():
    unrounded = {k: w.detach().clone() for k, w in ps.items()}
    for w in ps.values(): w.copy_((w * a.den).round() / a.den)
    moved = max((ps[k] - w).abs().max().item() for k, w in unrounded.items()); print(f'rounding moved no weight by more than {moved:.5f} (grid {1 / a.den})')
    b, gp, gr, Np, Nr = zip(*[bound(a.h, 200) for _ in range(20)]); w = max((x[:, B:].max() / a.h).item() for x in b)
    print(f'rounded: worst entry / h over 4000 sign patterns = {w:.4f} (must stay below 1), gap {min(gp[0].min(), gr[0].min()):.2f}, N0 {Np[0]:.3f} {Nr[0]:.3f}, readout {readout_margin(a.h).min():.2f}')
    for n in (10, 60):
        ids, sg, kb = batch(max(1, 1500 // n), n, B, K, a.near, 0.); ok = (m(ids, sg, kb, K).argmax(-1) == power(sg, kb, K)).float().mean((1, 2)); print(f'rounded n={n}: worst accuracy over loops {ok.min():.4f}')
torch.save(dict(cfg=m.cfg, sd=m.state_dict(), args=vars(a), parent=c.get('args'), worst=w, unrounded=unrounded, moved=moved), a.out)
