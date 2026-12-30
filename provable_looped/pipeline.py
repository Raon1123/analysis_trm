"""One command from random dense weights to small rational weights that pass certify.py.

    python3 pipeline.py --seed 0 --out runs/pipe_0

The network is told only the right final answer sigma^k(i), never what its state should be in between.
  1 scratch  curriculum on the number of loops, 1..6; an initialisation that stops progressing is abandoned and
             the next one is drawn from the same random stream (at most --inits of them)
  2 harden   loops 4..7, growing state noise, and a penalty on state entries that are not pushed past the clamp
  3 thin     a short spell of soft thresholding (L1), which sets weights nothing needs to exactly 0
  4 prune    cut the smallest weights, retrain, keep the cut only if fresh batches show no error
  5 round    multiples of 1/S, the coarsest S that certify.py accepts for at least a million items (max_W >= 20);
             at that S, the most pruned network that passes
Every decision is a count of iterations or errors, never the clock, so a seed always gives the same weights
on the same machine and torch version. The last line printed is a JSON record of the run."""
import argparse, contextlib, io, json, time, torch, torch.nn.functional as F
from certify import certify, quantise, to_json
from data import batch
from model import LoopedTransformer

GRID = (1, 2, 3, 4, 5, 6, 8, 16, 32, 64)
SHAPES = [(16, 10, 32), (64, 6, 8), (32, 5, 16), (64, 8, 8)]           # items, address bits, batch


def step(m, opt, lr, n, W, B, T, noise, dense, sat=0., mask=None, l1=0., marg=1.5):
    """One Adam step. Returns wrong tokens, tokens, and how far the state is from saturating the clamp."""
    for g in opt.param_groups: g['lr'] = lr
    b = batch(B, n, T, W, dense=dense)
    pre = torch.stack([b['a'], b['s']], -1) @ m.E.T + m.e0             # the start state before its clamp
    short = [F.relu(marg - pre.abs()).mean()]
    x = m.embed(b['a'], b['s'])
    for t in range(T):
        x = m.block(x, b['bits'][:, t], noise); short.append(F.relu(marg - m.pre.abs()).mean())
    lo = m.logits(x); unsat = torch.stack(short).mean()
    loss = F.softplus(-lo * b['y']).mean() + (sat * unsat if sat else 0.)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    if mask:
        with torch.no_grad():
            for k, q in m.named_parameters(): q.mul_(mask[k])
    if l1:
        with torch.no_grad():
            for q in m.parameters(): q.copy_(q.sign() * (q.abs() - lr * l1).clamp(min=0))
    return int((lo * b['y'] <= 0).any(-1).sum()), B * n, unsat.item()


adam = lambda m, lr: torch.optim.Adam(m.parameters(), lr=lr, betas=(.9, .98))


def scratch(a, say):
    for i in range(1, a.inits + 1):
        m = LoopedTransformer(a.c, a.heads, a.dk, a.dv, a.dff); opt = adam(m, a.lr); T, acc, last, it = 1, 0., 0, 0
        while it - last <= a.patience:
            W, n = (8, 16) if it % 2 else (6, 32); it += 1
            t = int(torch.randint(1, T + 1, (1,))) if it % 4 < 2 else T           # half the batches revisit fewer loops
            bad, tot, _ = step(m, opt, a.lr, n, W, 32, t, .05, .6)
            if t == T: acc = .97 * acc + .03 * (1 - bad / tot)
            if acc > .93:
                if T == 6: say(f'init {i} solved 6 loops, it {it}'); return m, i, it
                T += 1; acc = 0.; last = it
        say(f'init {i} stuck at {T} loops, acc {acc:.2f}, it {it}')
    return None, a.inits, it


def harden(m, a, say):
    opt = adam(m, 5e-3); prog = bad = tot = un = 0.; acc = 0.
    for it in range(1, a.harden + 1):
        T = int(torch.randint(1, round(4 + 3 * prog) + 1, (1,))); n, W, B = SHAPES[it % 4]
        b, t, u = step(m, opt, 5e-3 * (1 - .7 * prog), n, W, B, T, .05 + .1 * prog, .3, .2 * min(1, it / 2000))
        acc = .99 * acc + .01 * (1 - b / t); bad += b; tot += t; un += u / 500
        if acc > .85: prog = min(1., prog + 1 / 4000)
        if it % 500 == 0:
            say(f'harden {it} wrong {bad:.0f}/{tot:.0f} unsat {un:.4f} noise {.05 + .1 * prog:.2f}')
            if prog == 1 and bad == 0 and un < .02: return it
            if it == 5000 and acc < .7: return None
            bad = tot = un = 0.
    return None


def thin(m, a, say):
    opt = adam(m, 3e-3); un = 0.
    for it in range(a.thin):
        n, W, B = SHAPES[it % 4]
        b, t, u = step(m, opt, 3e-3, n, W, B, int(torch.randint(1, 8, (1,))), .12, .3, 1., l1=.2)
        if it >= a.thin - 100: un += u / 100
    say(f'thin -> {sum(int((q != 0).sum()) for q in m.parameters())} unsat {un:.4f}'); return un


def prune(m, a, say, slack):
    P = dict(m.named_parameters()); mask = {k: (q != 0).float() for k, q in P.items()}
    nnz = lambda: int(sum(k.sum() for k in mask.values())); frac, miss = .2, 0; shield = {k: torch.ones_like(q) for k, q in P.items()}; keep = [{k: q.detach().clone() for k, q in P.items()}]
    for r in range(a.rounds):
        if miss == 8: break
        old = {k: q.detach().clone() for k, q in P.items()}, {k: v.clone() for k, v in mask.items()}; cut = max(1, round(frac * nnz()))
        size = torch.cat([(q.detach().abs() / (q.detach()[mask[k] > 0].pow(2).mean().sqrt() if mask[k].any() else 1.)
                           * shield[k] * (1 + .3 * torch.rand_like(q)) + 1e9 * (mask[k] == 0)).flatten() for k, q in P.items()])
        at = size.kthvalue(cut).values; i = 0
        for k, q in P.items(): mask[k] = mask[k] * (size[i:i + q.numel()] > at).view_as(q); i += q.numel(); q.data.mul_(mask[k])
        opt = adam(m, 3e-3); bad = tot = un = 0.
        for it in range(250):
            n, W, B = SHAPES[it % 4]
            b, t, u = step(m, opt, 3e-3 * min(1, 2 * (1 - it / 250) + .05), n, W, B, int(torch.randint(1, 8, (1,))), .12, .3, 1., mask)
            if it >= 190: bad += b; tot += t; un += u / 60
        good = bad == 0 and un < .05 + slack; say(f'prune {r} cut {cut} -> {nnz()} wrong {bad:.0f}/{tot:.0f} unsat {un:.4f}', 'keep' if good else 'undo')
        if good: keep.append({k: q.detach().clone() for k, q in P.items()}); frac, miss = frac * 1.25, 0
        else:
            for k, q in P.items(): shield[k][old[1][k] > mask[k]] *= 2; q.data.copy_(old[0][k]); mask[k] = old[1][k]   # look elsewhere next
            frac, miss = frac * .5, miss + 1
    return keep


def rounding(keep, say):
    why = {}
    for S in GRID:
        for back, sd in enumerate(reversed(keep)):
            q, mv = quantise(sd, S); w = to_json(q, S); out = io.StringIO()
            with contextlib.redirect_stdout(out): cert = certify(w)
            if cert and cert['max_W'] >= 20:
                say(f'certified at S = {S}, {back} cuts undone')
                return w, cert, dict(S=S, undone=back, moved=max(v.max().item() for v in mv.values()), nonzero=sum(int((v != 0).sum()) for v in q.values()),
                                     gap=str(cert['gap']), delta=str(cert['delta']), max_W=cert['max_W'], phi=cert['phi'])
            if back == 0: why[S] = out.getvalue().strip() or f"max_W {cert['max_W']}"
    return None, None, dict(why=why)


def run(a, say=print):
    t0 = time.time(); torch.set_num_threads(1); torch.manual_seed(a.seed); rec = dict(seed=a.seed, certified=False)
    m, rec['inits'], it = scratch(a, say); rec['seconds_scratch'] = round(time.time() - t0)
    def done(**k): rec.update(k, seconds=round(time.time() - t0)); return rec
    if m is None: return done(failed='scratch'), None
    rec.update(iterations_scratch=it, parameters=sum(q.numel() for q in m.parameters())); save = lambda sd, tag: torch.save(dict(sd=sd, cfg=m.cfg, seed=a.seed), f'{a.out}_{tag}.pt')
    save(m.state_dict(), 'scratch'); h = harden(m, a, say); save(m.state_dict(), 'hard')
    if h is None: return done(failed='harden'), None
    rec['iterations_harden'] = h; keep = prune(m, a, say, thin(m, a, say)); save(keep[-1], 'pruned'); w, cert, r = rounding(keep, say)
    return done(certified=bool(w), failed=None if w else 'certificate', **r), w


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k, v in dict(seed=0, out='runs/pipe', c=5, heads=1, dk=1, dv=2, dff=12, lr=1e-2, inits=16, patience=1200, harden=12000, thin=1000, rounds=32).items():
        p.add_argument('--' + k, type=type(v), default=v)
    a = p.parse_args(); rec, w = run(a, lambda *s: print(*s, flush=True))
    if w: json.dump(w, open(a.out + '_weights.json', 'w'), indent=1)
    print(json.dumps(rec))
