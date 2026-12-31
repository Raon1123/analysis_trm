"""Gain of a +-0.2 error in each answer bit when the current bit of k is 0 (hold) or 1 (load), per bit."""
import sys, torch
from model import *
c = torch.load(sys.argv[1]); m = Block(**c['cfg']); m.load_state_dict(c['sd']); m.requires_grad_(False); torch.manual_seed(1); B = m.B
ids, sg, kb = batch(300, 8, B, m.K, .5, 0.); r = torch.randint(0, 8, sg.shape); x = m.embed(ids, sg, kb, r); base = m.step(x); torch.set_printoptions(precision=2, sci_mode=False, linewidth=200)
g = torch.stack([(m.step(x + .2 * torch.eye(m.D)[2*B+q]) - base)[..., 2*B+q].abs() / .2 for q in range(B)], -1)
print('hold', g[kb[:, 0] < 0].mean((0, 1)), 'load', g[kb[:, 0] > 0].mean((0, 1)))
if len(sys.argv) > 2:  # stopping rule: exit code 0 when every answer bit cleans up well enough
    w = max(g[kb[:, 0] < 0].mean((0, 1)).max().item(), g[kb[:, 0] > 0].mean((0, 1)).max().item()); print('worst gain %.3f' % w); sys.exit(0 if w < float(sys.argv[2]) else 1)
