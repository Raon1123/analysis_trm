# Exact (no rounding) random members of AttnNet over Z/p, p=2^31-1: msg(x,y)(s)=h(score)*F(x_s,y_s), score=sum_s <Qx_s,Ky_s>, h nonlinear;
# upd nonlinear with name-sum and name-power-sum pooling; blanks. fixed=True: weight sees x and the position of u only.
import numpy as np, time
p=2**31-1
def mm(A,B): # matrix product mod p, safely
    A=A%p;B=B%p; Ah,Al=A>>16,A&0xffff
    out=0
    for c in range(B.shape[-2]):
        b=B[...,c,:][...,None,:]; out=(out+((Ah[...,c][...,None]*b%p)<<16)%p+Al[...,c][...,None]*b)%p
    return out
def mul(a,b): return (((a>>16)*b%p<<16)+(a&0xffff)*b)%p
def nl(x): return mul(mul(x,x),(x+12345)%p)
def run(s,L,seed,b=0,c=4,fixed=False,h=2):
    r=np.random.default_rng(seed); R=lambda *z:r.integers(0,p,z,dtype=np.int64); n=len(s); I=np.eye(n,dtype=np.int64)
    X=(I[:,:,None]*R(c)+I[s][:,:,None]*R(c)+R(c))%p
    if b: X=np.concatenate([X,np.repeat(R(b,1,c),n,1)],0)
    T=n+b
    for l in range(L):
        D=0
        for _ in range(h):
            q,qb=R(c,1),R(b if b else 1,1)
            if fixed:
                sc=mm(X,q)[...,0]                      # (T,n): x_t at the position u
                if b: sc=np.concatenate([sc,mm(sc.sum(1,keepdims=True)%p,qb.T)],1)
            else: sc=mm(nl(mm(X,R(c,c))).reshape(T,-1),nl(mm(X,R(c,c))).reshape(T,-1).T)
            A=nl((sc+int(R(1)[0]))%p)                                # T,T
            V=nl(mm(X,R(c,c)))                                      # T,n,c
            if fixed: D=(D+mm(A,V.reshape(T,-1)).reshape(T,n,c))%p
            else:
                G=nl(mm(X,R(c,c)))
                D=(D+mm(A,V.reshape(T,-1)).reshape(T,n,c)+mul(G,mm(nl((A+7)%p),V.reshape(T,-1)).reshape(T,n,c)))%p
        Z=np.concatenate([X,D],-1); Z=nl((mm(Z,R(2*c,c))+R(c))%p)
        pool=nl(mm(np.concatenate([Z.sum(1)%p,nl(Z).sum(1)%p],-1),R(2*c,c)))
        X=nl((mm(Z,R(c,c))+mul(mm(Z,R(c,c)),pool[:,None]) + pool[:,None])%p)
    return X
def test(cyc,L,b,fixed,seeds):
    n=sum(cyc); lo,hi=(0,2**L) if fixed else (-(3**L-1)//2+0,(3**L+1)//2)
    if not fixed: lo=-((3**L-1)//2)
    o_same=o_ch=i_same=i_ch=0
    for sd in range(seeds):
        r=np.random.default_rng(1000+sd); P=r.permutation(n); s=np.empty(n,int); a=0
        for ln in cyc: o=P[a:a+ln]; s[o]=np.roll(o,-1); a+=ln
        i=P[0]; win={int(P[d%cyc[0]]) for d in range(lo,hi+1)}
        Xi=run(s,L,sd,b,fixed=fixed)[i]
        pairs=[(x,y) for x in range(n) for y in range(x)]
        if len(pairs)>70:
            out=[q for q in pairs if not(q[0] in win or q[1] in win)]; ins=[q for q in pairs if q not in out]
            edge=[(int(P[hi%cyc[0]]),x) for x in range(n) if x not in win]+[(int(P[lo%cyc[0]]),x) for x in range(n) if x not in win]
            pairs=out[:10]+edge[:10]+[ins[j] for j in r.permutation(len(ins))[:50]]
        for x,y in pairs:
            if x==y: continue
            g=np.arange(n); g[x],g[y]=y,x; t=np.empty(n,int); t[g]=g[s]
            same=(run(t,L,sd,b,fixed=fixed)[i]==Xi).all()
            if x in win or y in win: i_same+=same; i_ch+=not same
            else: o_same+=same; o_ch+=not same
    return dict(cyc=cyc,L=L,b=b,fixed=fixed,outside=(int(o_same),int(o_ch)),inside_same_changed=(int(i_same),int(i_ch)))
if __name__=="__main__":
    tot=np.zeros(4,int)
    for a in [([6],1,0,0,8),([7],1,2,0,8),([12],2,0,0,4),([13],2,2,0,4),([30],3,0,0,2),([31],3,1,0,2),([6,6],1,1,0,3),([3,3,3],1,0,0,3),([4,4,4],1,1,0,3),([6,6],2,0,0,3),([12,12],2,0,0,2),([12,3,2,1],2,1,0,2),([5,5,5],2,1,0,2),([1]*6,2,0,0,2),([2]*5,2,1,0,2),
      ([5],1,0,1,8),([6],1,2,1,8),([7],2,0,1,6),([9],2,2,1,4),([11],3,0,1,4),([12],3,1,1,4),([19],4,0,1,2),([7,7],2,1,1,2),([4,4],1,0,1,3)]:
        t=time.time(); d=test(a[0],a[1],a[2],bool(a[3]),a[4]); tot+=[*d['outside'],*d['inside_same_changed']]; print(d,round(time.time()-t,1),flush=True)
    print('TOTAL outside same/changed, inside same/changed',tot)
