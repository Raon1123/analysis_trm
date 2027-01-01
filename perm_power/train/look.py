"""Print how each head reads and writes: signed diagonals per slot pair, against off-diagonal noise."""
import torch, sys
from model import *
c = torch.load(sys.argv[1]); m = Block(**c['cfg']); m.load_state_dict(c['sd']); m.requires_grad_(False)
B = m.B; sl = [('x', 0, B), ('p', B, 2*B), ('r', 2*B, 3*B), ('k', 3*B, 3*B+m.K), ('s', 3*B+m.K, m.D)]
def tab(M, rows=sl):
    for a, i, j in rows:
        r = []
        for b, k, l in sl:
            X = M[i:j, k:l]
            if j-i == l-k and a+b not in ('kk','ss'): d = X.diag(); r.append(f'{d.min():6.2f}..{d.max():5.2f}/{(X-torch.diag(d)).abs().max():.2f}')
            else: r.append(f'     max {X.abs().max():.2f}  ')
        print('   ', a, ' '.join(r))
print('T', c['T'], 'n', c['n'], ' columns x p r k s; diag min..max / largest off-diagonal')
for h in range(m.H):
    print('head', h, 'QK'); tab(m.WQ[h].T @ m.WK[h]); print('  OV (row written, col read)'); tab(m.WO[h] @ m.WV[h])
print('WU'); tab(m.WU, sl[:1])
for k, w in m.named_parameters(): print(k, tuple(w.shape), 'max %.2f' % w.abs().max(), 'nonzero', (w != 0).sum().item(), '>.05', (w.abs() > .05).sum().item())
