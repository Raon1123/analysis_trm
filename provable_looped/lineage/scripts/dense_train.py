"""Train the looped transformer by gradient descent, from random dense weights, on final answers only.

Phase A  curriculum on the number of loops T = 1..Tmax. The loss sees only sigma^k(i) after the last loop;
         nothing says what the state should be in between.
Phase B  the same loss, plus soft-thresholding (proximal L1), which drives unused weights to exactly 0.
Phase C  L1 off, zeros frozen, a little noise on the state: margins grow back.
"""
import argparse, json, time, torch, torch.nn.functional as F
from model import LoopedTransformer
from data import batch

p = argparse.ArgumentParser()
for k, v in dict(seed=0, W=8, c=8, heads=2, dk=4, dv=4, dff=16, n=16, B=64, lr=5e-3, l1=.05, Tmax=4, TB=5,
                 A=8000, Bs=12000, C=3000, noise=.1, dense=.7, th=.9, qk=3., tag='run', threads=1, out='runs', resume='').items():
    p.add_argument('--' + k, type=type(v), default=v)
a = p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
m = LoopedTransformer(a.c, a.heads, a.dk, a.dv, a.dff)
qk = [m.Q, m.K]; rest = [q for q in m.parameters() if all(q is not z for z in qk)]
opt = torch.optim.Adam([dict(params=rest, mul=1.), dict(params=qk, mul=a.qk)], lr=a.lr, betas=(.9, .98))
log = open(f'{a.out}/{a.tag}.log', 'w', buffering=1); t0 = time.time()
def say(*s): print(*s, file=log)
say(json.dumps(vars(a)), 'params', sum(q.numel() for q in m.parameters()))
nnz = lambda: {n: int((q != 0).sum()) for n, q in m.named_parameters()}
def save(name): torch.save(dict(sd=m.state_dict(), cfg=m.cfg, args=vars(a)), f'{a.out}/{a.tag}_{name}.pt')

def step(T, lr, l1=0., noise=0., mask=None):
    for g in opt.param_groups: g['lr'] = lr * g['mul']
    b = batch(a.B, a.n, T, a.W, dense=a.dense)
    lo = m(b['a'], b['s'], b['bits'], noise)
    loss = F.softplus(-lo * b['y']).mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    with torch.no_grad():
        if l1:
            for q in m.parameters(): q.copy_(q.sign() * (q.abs() - lr * l1).clamp(min=0))
        if mask:
            for q, k in zip(m.parameters(), mask): q.mul_(k)
    return loss.item(), ((lo * b['y'] > 0).all(-1)).float().mean().item()

T, ema, it = 1, 0., 0
if a.resume: m.load_state_dict(torch.load(a.resume)['sd'])
while not a.resume:
    l, ok = step(T, a.lr * min(1, 2 - 1.8 * it / a.A)); ema = .97 * ema + .03 * ok; it += 1
    if it % 500 == 0: say('A', it, 'T', T, f'loss {l:.4f} acc {ema:.3f} {time.time()-t0:.0f}s')
    if ema > a.th:
        say('A', it, 'T', T, 'solved'); ema = 0.
        if T == a.Tmax: break
        T += 1
    if it >= a.A: say('FAIL A'); save('failA'); raise SystemExit
save('A')
for it in range(1, a.Bs + 1):
    f = it / a.Bs
    l, ok = step(1 + it % a.TB, a.lr * .6 * min(1, 1.05 - f), a.l1 * min(1, 3 * f), a.noise)
    ema = .98 * ema + .02 * ok
    if it % 500 == 0: say('B', it, f'loss {l:.4f} acc {ema:.3f} {time.time()-t0:.0f}s nnz', sum(nnz().values()), nnz())
save('B'); mask = [(q != 0).float() for q in m.parameters()]
for it in range(1, a.C + 1):
    l, ok = step(1 + it % a.TB, a.lr * .3 * (1.05 - it / a.C), 0., a.noise, mask); ema = .98 * ema + .02 * ok
    if it % 500 == 0: say('C', it, f'loss {l:.5f} acc {ema:.4f} {time.time()-t0:.0f}s')
save('C'); say('DONE', nnz())
