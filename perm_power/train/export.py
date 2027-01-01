"""Round a trained checkpoint to integers over a common denominator and write SPEC.md's net.txt.

usage: export.py ckpt.pt den out.txt [T]       prints how far rounding moved the weights
"""
import sys, torch
from model import Block


def write(m, den, path, T):
    out, moved, B, K, D, H, E = [], 0., m.B, m.K, m.D, m.H, m.dh
    M = m.Win.shape[0]
    out += ['perm-power-net 1'] + [f'{a} {b}' for a, b in zip('B K D H E M T den'.split(), (B, K, D, H, E, M, T, den))]
    nz = tot = 0
    for name in 'WQ WK WV WO Win bin Wout bout WU'.split():
        w = getattr(m, name).detach().double(); z = (w * den).round()
        moved = max(moved, (z / den - w).abs().max().item()); tot += w.numel()
        for ix in z.nonzero().tolist():
            out.append(' '.join([name, *map(str, ix), str(int(z[tuple(ix)]))])); nz += 1
    open(path, 'w', newline='\n').write('\n'.join(out) + '\n')
    return dict(moved=moved, nonzero=nz, total=tot)


if __name__ == '__main__':
    c = torch.load(sys.argv[1]); m = Block(**c['cfg']); m.load_state_dict(c['sd'], strict=False)
    print(write(m, int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else m.K))
