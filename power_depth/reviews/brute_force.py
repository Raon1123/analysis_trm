# Exact decision by explicit enumeration of all (sigma, token) and all renamings g in S_n.
# States are ids of distinct reachable states; messages = counts of G-orbits (min over ALL g) of explicit (state_t,state_u,s).
import itertools, sys, json, time
import numpy as np
def run(n,b,fixed,kmax,Lmax=6):
    P=[tuple(p) for p in itertools.permutations(range(n))]; idx={p:i for i,p in enumerate(P)}
    S=np.array(P); m=len(P); T=n+b
    G=S if n<=6 else np.array([[j if x==i else i if x==j else x for x in range(n)] for i in range(n) for j in range(i)])
    # conj[g][sigma]= index of g sigma g^-1
    pw=n**np.arange(n)
    codes=S@pw; order=np.argsort(codes); sc=codes[order]
    def conj(g):
        r=np.empty_like(S); r[:,g]=g[S]; return order[np.searchsorted(sc,r@pw)]
    C=[conj(g) for g in G]
    gt=[np.concatenate([g,np.arange(n,T)]) for g in G]
    # initial state ids: item (i,sigma i), blank t
    st=np.empty((m,T),dtype=np.int64)
    st[:,:n]=np.arange(n)*n+S
    for t in range(b): st[:,n+t]=n*n+t
    def compact(x):
        u,first,inv=np.unique(x.reshape(len(x),-1) if x.ndim>1 else x,axis=0 if x.ndim>1 else None,return_index=True,return_inverse=True)
        return first,inv.reshape(-1)
    def orbit(code, nodes_first, act):
        """code: node id per occurrence; act(g_index, occurrences)-> node id of image. min over all g."""
        k=len(nodes_first)
        if n<=6:
            best=np.arange(k)
            for gi in range(len(G)): np.minimum(best,act(gi,nodes_first),out=best)
            return best
        acts=[act(gi,nodes_first) for gi in range(len(G))]; lab=np.arange(k)
        while True:   # G here = all transpositions (self-inverse); min-label propagation to the fixed point
            new=lab
            for a in acts: new=np.minimum(new,new[a])
            new=new[new]
            if (new==lab).all(): return lab
            lab=new
    pows=[]; cur=np.tile(np.arange(n),(m,1))
    for k in range(kmax): cur=np.take_along_axis(S,cur,1); pows.append(cur.copy())
    _,inv=compact(st.reshape(-1)); st=inv.reshape(m,T)
    least={}
    ncl=[]
    for L in range(Lmax+1):
        q=st.max()+1; ncl.append(int(q))
        f=st[:,:n].reshape(-1)
        for k in range(1,kmax+1):
            if k in least: continue
            y=pows[k-1].reshape(-1); rep=np.zeros(q,np.int64); rep[f]=y
            if (rep[f]==y).all(): least[k]=L
        if len(ncl)>1 and ncl[-1]==ncl[-2]: break
        def orb3(kind):
            # occurrences (sigma,t,u,s) ; kind 'full': (st_t,st_u,s); 'key': (st_t,u); 'val': (st_u,s)
            if kind=='full':
                enc=lambda sg,t,u,s: (st[sg,t]*q+st[sg,u])*n+s; shape=(m,T,T,n)
            elif kind=='key': enc=lambda sg,t,u: st[sg,t]*T+u; shape=(m,T,T)
            else: enc=lambda sg,t,s: st[sg,t]*n+s; shape=(m,T,n)
            gr=np.indices(shape).reshape(len(shape),-1)
            code=enc(*gr); un,first,inv=np.unique(code,return_index=True,return_inverse=True)
            occ=gr[:,first]
            def act(gi,_):
                o=[C[gi][occ[0]],gt[gi][occ[1]],gt[gi][occ[2]]]
                if kind=='full': o.append(G[gi][occ[3]])
                r=enc(*o); p=np.searchsorted(un,r); assert (un[p]==r).all(); return p
            o=orbit(code,first,act); return o[inv].reshape(shape)
        if not fixed:
            M=orb3('full')
        else:
            A=orb3('key'); B=orb3('val'); M=A[:,:,:,None]*(B.max()+1)+B[:,None,:,:]
        M=np.sort(M,axis=2).transpose(0,1,3,2).reshape(m*T,n*T)  # per s: multiset over u
        full=np.concatenate([st.reshape(-1,1),M],1)
        # exact dedupe through bytes
        full=np.ascontiguousarray(full); v=full.view(np.dtype((np.void,full.dtype.itemsize*full.shape[1]))).reshape(-1)
        _,inv=np.unique(v,return_inverse=True); st=inv.reshape(m,T)
        del full,M,v
    return least,ncl
if __name__=="__main__":
    res=[]
    for n in range(1 if len(sys.argv)<2 else int(sys.argv[1]),(6 if len(sys.argv)<3 else int(sys.argv[2]))+1):
        for fixed in (False,True):
            for b in ((0,1,2) if n<=5 else (0,1) if n==6 else (0,)):
                t=time.time(); l,c=run(n,b,fixed,12)
                print(n,b,fixed,l,c,round(time.time()-t,1),flush=True)
                res+= [dict(n=n,k=k,fixed_keys=fixed,blank=b,least=l.get(k)) for k in range(1,13)]
                json.dump(res,open(f"mine_{sys.argv[1] if len(sys.argv)>1 else 1}.json","w"))
