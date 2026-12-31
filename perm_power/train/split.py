import sys, torch
ck, h = sys.argv[1], sys.argv[2]; sys_q = sys.argv[3:]; sys.argv = ['certify.py', '--ckpt', ck, '--steps', '0', '--out', '/dev/null', '--h', h]
torch.set_printoptions(precision=2, sci_mode=False, linewidth=180)
src = open('certify.py').read().split("tic = time.time()")[0]
src = src.replace("return d + r, gp, gr, Np, Nr", "return (centre - goal).abs(), A.abs() @ (e + leak), (A @ Op).abs() @ et, (A @ Or).abs() @ et, dev @ m.Wout.abs().T, kb[:, 0], cc, rt")
QS = [int(z) for z in sys_q]
exec(src)
with torch.no_grad():
    ce, ae, ap, ar, dv, k0, cc, rt = bound(a.h, 2000); tot = ce + ae + ap + ar + dv
    for bit in (-1, 1):
        for same in (True, False):
            for q in QS:
                sel = (k0 == bit) & ((cc[:, q] == rt[:, q]) == same); j = 2 * B + q
                print(f'r{q} k0={bit:+d} C{"=" if same else "!"}=R: total/h {tot[sel, j].mean()/a.h:.2f} max {tot[sel, j].max()/a.h:.2f} | centre {ce[sel, j].mean()/a.h:.2f} own noise {ae[sel, j].mean()/a.h:.2f} pointer-head noise {ap[sel, j].mean()/a.h:.2f} answer-head noise {ar[sel, j].mean()/a.h:.2f} bends {dv[sel, j].mean()/a.h:.2f}')
    Or = m.WO[1] @ m.WV[1]; j = 2 * B; print('answer head writes r0 from', [(i, round(v, 2)) for i, v in enumerate(Or[j].tolist()) if abs(v) > .05]); print('V reads of answer head from r slot, max', Or[:, R].abs().max().item(), 'from p, max', Or[:, P].abs().max().item())
