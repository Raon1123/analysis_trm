"""Order information breaks the law while everything stays symmetric under renaming and first-order, with width O(n).

Found by an independent reviewer. A: heads indexed by pairs of names (the softmax normaliser is then a pair-indexed
number). B: one-sided distance bias, one layer. C: causal mask, two layers. All read sigma^k past the law's limit.
"""
import numpy as np, itertools
rng=np.random.default_rng(0)
def pw(s,k):
    r=np.arange(len(s))
    for _ in range(k): r=s[r]
    return r
def softmax(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
# A: n^2 heads permuted by names, token width 2n (one-hot pos, item): one layer, sigma^3
def A(s,beta=6.):
    n=len(s); P=np.eye(n); I=np.eye(n)[s]      # rows tokens
    y=np.zeros((n,n))
    for r in range(n):
        for q in range(n):
            key=P[:,r]+I[:,q]+P[:,q]
            al=softmax(beta*np.outer(I[:,r],key))   # score = <query,key>, bilinear
            y+=al@I
    return y
def testA(n,perms):
    # is target entry separable? pattern: compare with all others; print worst gaps for generic long cycles
    ok=tot=0
    for s in perms:
        s=np.array(s); y=A(s); t=pw(s,3)
        ok+=(y.argmin(1)==t).sum(); tot+=n
    return ok,tot
n=9
cyc=(np.arange(n)+1)%n
print('A n-cycle n=9 argmin==s^3:',testA(n,[cyc]), 'row0',np.round(A(cyc)[0],3))
# all cycle types: can an equivariant upd decode? check via colour separation incl own pos/item & rounded values
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'exhaustive'))
import decide as d
sig=[np.array(d.perm_of(p)) for p in d.partitions(n)]
R=set();W=set()
for s in sig:
    y=np.round(A(s),7); t=pw(s,3)
    for i in range(n):
        col=[(float(y[i,q]),q==i,q==s[i]) for q in range(n)]; g=tuple(sorted(col))
        for q in range(n): (R if q==t[i] else W).add((g,col[q]))
print('A all cycle types n=9, k=3, L=1 decodable by equivariant readout:',not(R&W), len(R))
# B: ALiBi, otherwise equivariant; one layer; receiver last token/any token with signed distance bias
def B(n,k,lam):
    s=rng.permutation(n); ok=0
    for i in range(n):
        al=softmax(-lam*(n+i-np.arange(n))*1.0)     # reader i placed after the items
        a=al; b=np.zeros(n); b[s]=al                 # sum al_j e_j , sum al_j e_{s(j)}
        a=np.round(a*n**3)/n**3; b=np.round(b*n**3)/n**3   # O(log n) bits
        # decode sigma: s(j)=q iff a[j]==b[q]  (equivariant!)
        S=np.abs(a[:,None]-b[None]).argmin(1); ok+=pw(S,k)[i]==pw(s,k)[i]
    return ok/n
print('B one-sided distance bias, 1 layer, width 2n:',[B(n,k,1/n) for n,k in((20,7),(50,25),(100,49))])
# C: causal mask, otherwise equivariant, 2 layers (readers after the items)
def C(n,k):
    s=rng.permutation(n); r=np.zeros(n)
    for m in range(n):
        v=np.zeros(n); v[:m+1]=1/(m+1)   # causal uniform average of one-hot positions
        r[m]=np.count_nonzero(v)         # invariant of the state
    a=r/n; b=np.zeros(n); b[s]=r/n       # layer 2 uniform average of r e_m and r e_{s(m)}
    S=np.abs(a[:,None]-b[None]).argmin(1)
    return (pw(S,k)==pw(s,k)).mean()
print('C causal mask, 2 layers, width O(n):',[C(n,k) for n,k in((20,7),(50,25),(100,49))])
