from mpmath import *
mp.dps=40
g=mpf(187)/8; e=exp(-g)
print('eps',e,'1/eps',1/e)
x=log(mpf(486)/439)/log(1+e); print('N*',nstr(x,20)); N=int(floor(x))
xp=log(mpf(90)/77)/log(1+e); print('pointer thr',nstr(xp,20))
print('old proven 2^26',2**26, 'ratio',nstr(x/2**26,8))
def need(M):
    lam=(1+e)**(-M); rho=mpf(1)
    for n in range(1,100000):
        rm=lam*rho-1+lam
        rho=max(-1,min(1,mpf(243)/128*rm-mpf(17)/32))
        if rho<=-mpf(1)/92: return n+1   # +1 for the first loop
for M in (N+1,N+2,N+10,int(1.0001*N),int(1.001*N),int(1.01*N),int(1.05*N),int(1.1*N),int(1.2*N)): print(M,M/N,need(M))
