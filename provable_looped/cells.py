"""Reachable cell states under ideal (one-hot) attention to token p(i): exact dynamics of one address bit."""
import cert, numpy as np, itertools, sys
def reach(w, maxn=3000, depth=14):
    E,e0,D=w['E'],w['e0'],w['D']; key=lambda v: tuple(np.round(v,7)+0.)
    S={}
    for a,p in itertools.product([-1,1],repeat=2):
        S.setdefault((a,p,a),set()).add(key(np.clip(E@np.array([a,p])+e0,-1,1)))
    for d in range(depth):
        new={k:set(v) for k,v in S.items()}
        for g in (0,1):
            for (a,p,r),vs in S.items():
                for (a2,p2,r2),us in S.items():
                    if a2!=p: continue
                    for v in vs:
                        for u in us:
                            h=np.array(v)+D[g]; t=np.array(u)+D[g]
                            y=h+w['O'][0]@(w['V'][0]@t)
                            z=np.clip(y+w['W2']@np.maximum(w['W1']@y+w['c1'],0)+w['c2'],-1,1)
                            new.setdefault((a,p2,r2 if g else r),set()).add(key(z))
        n=sum(map(len,new.values())); ch=n!=sum(map(len,S.values())); S=new
        if not ch or n>maxn: break
    return S,ch,d
if __name__=='__main__':
    np.set_printoptions(precision=2,suppress=True,linewidth=160)
    w=cert.load(sys.argv[1]); S,ch,d=reach(w); print('states',sum(map(len,S.values())),'closed',not ch,'depth',d)
    for k in sorted(S):
        for v in list(S[k])[:4]:
            v=np.array(v); q=[w['Q'][0]@(v+w['D'][g]) for g in(0,1)]; ky=[w['K'][0]@(v+w['D'][g]) for g in(0,1)]
            print('a p r',k,'x',v,'query',np.concatenate(q),'key',np.concatenate(ky),'logit %.1f'%(w['U']@v+w['u0'])[0])
