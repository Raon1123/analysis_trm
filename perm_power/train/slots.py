"""Where does the state error live? RMS and max error per slot after each loop, on clean input, and gain on added noise."""
import sys, torch
from model import *
c = torch.load(sys.argv[1]); m = Block(**c['cfg']); m.load_state_dict(c['sd']); m.requires_grad_(False); torch.manual_seed(3)
B, K = m.B, m.K; sl = dict(x=(0, B), p=(B, 2*B), r=(2*B, 3*B), k=(3*B, 3*B+K), s=(3*B+K, m.D))
ids, sg, kb = batch(200, 8, B, K, .5, 0.); r = torch.randint(0, 8, sg.shape); x = m.embed(ids, sg, kb, r)
for t in range(5):
    r = torch.where(kb[:, :1] > 0, sg.gather(1, r), r); sg = sg.gather(1, sg); kb = torch.cat([kb[:, 1:], -torch.ones(len(kb), 1)], 1)
    x = m.step(x); g = m.embed(ids, sg, kb, r); e = (x - g)
    print('loop', t + 1, ' '.join(f'{n}: rms {e[..., i:j].pow(2).mean().sqrt():.3f} max {e[..., i:j].abs().max():.2f}' for n, (i, j) in sl.items()))
    if t == 0:
        for n, (i, j) in sl.items(): print('   ', n, 'mean value*sign per coord', ((x * g.sign())[..., i:j].mean((0, 1)) if n != 's' else x[..., i:j].abs().mean((0, 1))).numpy().round(2)[:24])
        z = m.embed(ids, sg, kb, r)
for n, (i, j) in sl.items():
    d = torch.zeros_like(z); d[..., i:j] = .05 * torch.randn_like(d[..., i:j]); o = m.step(z + d) - m.step(z)
    print('noise in', n, 'gain to', ' '.join(f'{q}: {(o[..., a:b].pow(2).sum(-1).mean() / d.pow(2).sum(-1).mean()).sqrt():.2f}' for q, (a, b) in sl.items()))
