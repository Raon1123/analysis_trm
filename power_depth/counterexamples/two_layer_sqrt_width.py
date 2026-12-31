"""No symmetry, width about 4*sqrt(n), two softmax layers, computes sigma^6 (the symmetric law stops at 5).

Found by an independent reviewer. Shows that the law does NOT hold for general transformers of width sqrt(n).
Item token t is also used as a scratch pad for the pair (P, Q) of blocks of sqrt(n) names.
"""
# D: non-equivariant, n item tokens + 1 blank, width O(sqrt n), O(log n)-bit numbers, 2 softmax layers, k=6 (law allows 5)
import numpy as np
rng=np.random.default_rng(1)
def pw(s,k):
    r=np.arange(len(s))
    for _ in range(k): r=s[r]
    return r
def soft(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def run(w,sig,beta=60.):
    n=w*w; pos=np.arange(n); it=sig.astype(float)
    # layer 1, softmax look-ups with quadratic scores (key (x^2,x,1), query (1,2y,..)): d_head 3
    look=lambda q,key,val: np.rint(soft(-beta*(q[:,None]-key[None])**2)@val)
    fwd2=look(it,pos,it)                       # sigma^2(i)
    P=(pos//w)[:,None]*w+np.arange(w); Q=(pos%w)[:,None]*w+np.arange(w)   # token (P,Q): two blocks
    col=lambda B,key,val: np.stack([look(B[:,h],key,val) for h in range(w)],1)
    Pn=col(P,pos,it); Pp=col(P,it,pos); Qn=col(Q,pos,it); Qp=col(Q,it,pos)
    # MLP: slot h holds (pred of r=P_h, sigma(r') ) if some r' in Q has pred(r')=succ(r)
    valid=np.zeros((n,w),bool); out=np.zeros((n,w))
    for h in range(w):
        m=Qp==Pn[:,h:h+1]; valid[:,h]=m.any(1); out[:,h]=(m*Qn).sum(1)
    # layer 2: w heads, reader asks for name sigma^2(i); blank token has score -beta/2, value 0
    y=np.zeros(n)
    for h in range(w):
        sc=-beta*(fwd2[:,None]-Pp[:,h][None])**2-beta*1e0*(~valid[:,h])[None]
        sc=np.concatenate([sc,-beta/2*np.ones((n,1))],1)
        y+=soft(sc)@np.append(out[:,h]+1,0)
    return np.rint(y)-1
for w in(3,4,6,10):
    n=w*w; bad=0; T=60
    for t in range(T):
        s=rng.permutation(n)
        if t==0: s=np.roll(np.arange(n),-1)
        if t==1: s=np.arange(n)
        if t==2: s=np.arange(n)^1 if n%2==0 else s
        bad+=(run(w,s)!=pw(s,6)).sum()
    print('n',n,'width~4w+const',4*w+4,'wrong tokens',bad,'of',T*n)
