"""Run the SPEC forward pass itself on the failing construction, with the query matrix Q scaled down so that the
threshold falls at a width that fits in memory. eps_s = exp(-(187/8)*scale)."""
import json, itertools, numpy as np
from math import log, exp
w=json.load(open('/home/user/analysis_trm/provable_looped/weights/weights.json')); S=w['S']
A=lambda k: np.array(w[k],float)/S
H=w['heads'][0]; Q,K,V,O=[np.array(H[k],float)/S for k in 'QKVO']
clamp=lambda z: np.clip(z,-1,1)
def bits(a,W): return ((a[:,None]>>np.arange(W))&1)*2.-1
def forward(addr,sig,W,digits,scale):
    x=clamp(np.stack([bits(addr,W),bits(addr[sig],W)],-1)@A('E').T+A('e0'))
    for g in digits:
        h=x+A('D')[g]; q=(h@Q.T*scale).reshape(len(addr),-1); k=(h@K.T).reshape(len(addr),-1)
        s=q@k.T; s-=s.max(1,keepdims=True); a=np.exp(s); a/=a.sum(1,keepdims=True)
        y=h+np.einsum('ij,jbv->ibv',a,h@V.T)@O.T
        x=clamp(y+np.maximum(0,y@A('W1').T+A('c1'))@A('W2').T+A('c2'))
    return x@A('U')+w['u0']/S
def build(W,s):
    near=[sum(1<<i for i in c) for r in range(s+1) for c in itertools.combinations(range(W),r)]
    full=(1<<W)-1; addr=np.array(near+[full^a for a in near]); n=len(near)
    sig=np.arange(2*n)
    for j,a in enumerate(near):
        if a and not a&1: sig[j]=n+j; sig[n+j]=j
    return addr,sig
def power(sig,k):
    r=np.arange(len(sig)); p=sig.copy()
    while k: 
        if k&1: r=p[r]
        p=p[p]; k>>=1
    return r
W,s,T=11,3,48; addr,sig=build(W,s); assert len(set(addr))==len(addr)
eps0=(486/439)**(1/W)-1
for f in (0.90,0.97,0.99,1.01,1.03,1.1):
    eps=eps0*f; scale=-log(eps)/(187/8); k=2**T-1
    out=forward(addr,sig,W,[1]*T,scale); want=bits(addr[power(sig,k)],W)
    bad=(out*want<=0); Z=sum(eps**bin(int(a)).count('1') for a in addr)
    print(f"eps/eps*={f}: Z(item0)={Z:.6f} threshold {486/439:.6f}  wrong items {bad.any(1).sum()} of {len(addr)}, item0 bit0 wrong: {bad[0,0]}")
