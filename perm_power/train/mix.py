"""How concentrated the heads are: largest coefficient against sum of absolute coefficients per written coordinate."""
import sys, torch
from model import *
c = torch.load(sys.argv[1]); m = Block(**c['cfg']); m.load_state_dict(c['sd']); m.requires_grad_(False); B = m.B
qk = torch.stack([m.WQ[h].T @ m.WK[h] for h in range(m.H)])
for nm, j in (('pointer', B), ('answer', 2 * B)):
    h = qk[:, j:j+B, :B].diagonal(dim1=1, dim2=2).amin(1).argmax().item(); O = (m.WO[h] @ m.WV[h]).abs(); w = O.sum(1); r = w > .1
    print(nm, 'head', h, 'rows written', int(r.sum()), 'largest', round(O[r].amax(1).mean().item(), 2), 'sum', round(w[r].mean().item(), 2), 'total L1', round(w.sum().item(), 1), '| p rows sum', w[B:2*B].numpy().round(1))
