"""Many short runs from random dense weights, with state noise from the first step, so that the first solution
found is already digital (the clamp restores the state at every loop). Keeps every run that reaches T=8."""
import sys, time, random, torch, torch.nn.functional as F
from model import LoopedTransformer
from data import batch
torch.set_num_threads(1); wid = int(sys.argv[1]); secs = float(sys.argv[2]); rnd = random.Random(wid); t00 = time.time(); r = 0
while time.time() - t00 < secs:
    r += 1; seed = wid * 1000 + r
    c = rnd.choice([6, 8, 12]); H = rnd.choice([1, 1, 2]); dk = rnd.choice([1, 2]); dv = rnd.choice([2, 4]); dff = rnd.choice([12, 24]); lr = rnd.choice([5e-3, 1e-2]); nz = rnd.choice([.2, .3, .4])
    torch.manual_seed(seed); m = LoopedTransformer(c, H, dk, dv, dff); opt = torch.optim.Adam(m.parameters(), lr=lr, betas=(.9, .98))
    T, ema, best, t0 = 1, 0., 0, time.time()
    for it in range(9000):
        for g in opt.param_groups: g['lr'] = lr * min(1, 1.6 - it / 8000)
        W, n = (8, 16) if it % 2 else (6, 32)
        b = batch(32, n, T, W, dense=.6 if it % 4 < 2 else 0.); lo = m(b['a'], b['s'], b['bits'], nz); loss = F.softplus(-lo * b['y']).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        ema = .97 * ema + .03 * ((lo * b['y'] > 0).all(-1)).float().mean().item()
        if ema > .92:
            if T == 8: break
            T += 1; ema = 0.; best = it
        if it - best > 2000: break
    print(seed, dict(c=c, H=H, dk=dk, dv=dv, dff=dff, lr=lr, nz=nz), 'T', T, f'acc {ema:.2f} it {it} {time.time()-t0:.0f}s loss {loss.item():.4f}', flush=True)
    if T >= 5: torch.save(dict(sd=m.state_dict(), cfg=m.cfg, seed=seed, lr=lr, nz=nz), f'runs/sw_{seed}.pt')
