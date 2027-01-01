import sys, torch, runpy
sys_show = sys.argv[3:]; sys.argv = ['certify.py', '--ckpt', sys.argv[1], '--steps', '0', '--out', '/dev/null', '--h', sys.argv[2]]
torch.set_printoptions(precision=2, sci_mode=False, linewidth=180)
src = open('certify.py').read().split("tic = time.time()")[0]; exec(src)
with torch.no_grad():
    b, gp, gr, Np, Nr = bound(a.h, 600); w = b.amax(0) / a.h
    print('worst/h p', w[P]); print('r', w[R]); print('k', w[Kb]); print('s', w[Sc]); print('gaps', gp, gr)
    j = 2 * B + int(w[R].argmax()); names = ['x%d' % i for i in range(B)] + ['p%d' % i for i in range(B)] + ['r%d' % i for i in range(B)] + ['k%d' % i for i in range(K)] + ['s%d' % i for i in range(D)]
    row = lambda v, n=names, t=.03: ' '.join(f'{n[i]}:{v[i]:+.2f}' for i in range(len(v)) if abs(v[i]) > t)
    Op, Or = m.WO[0] @ m.WV[0], m.WO[1] @ m.WV[1]
    for jj in ([names.index(q) for q in sys_show] or [j]):
        print('coordinate', names[jj], 'written by pointer head', row(Op[jj]), '| answer head', row(Or[jj]), '| bias', m.bout[jj].item())
        for u in m.Wout[jj].nonzero()[:, 0].tolist(): print(f'   unit {u} out {m.Wout[jj, u]:+.2f} bias {m.bin[u]:+.2f} in', row(m.Win[u]))
        need = (m.Win[m.Wout[jj].nonzero()[:, 0]].abs().sum(0) > 0).nonzero()[:, 0].tolist()
        for q in need:
            if q != jj: print('   reads', names[q], '= pointer head', row(Op[q]), '| answer head', row(Or[q]))
