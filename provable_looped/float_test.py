import sys,torch; sys.path.insert(0, '.'); from model import *; from data import codes
torch.manual_seed(5); torch.set_num_threads(3)
def ev(path,dtype=torch.float64):
    ck=torch.load(path); m=LoopedTransformer(**ck['cfg']); m.load_state_dict(ck['sd']); m=m.to(dtype)
    for n,W,T,B in [(16,8,6,64),(256,8,16,8),(1024,10,64,2),(2048,20,64,1)]:
        with torch.no_grad():
            p=torch.argsort(torch.rand(B,n),-1); k=torch.randint(0,2,(B,T)); r=torch.arange(n).expand(B,n); q=p
            for t in range(T): r=torch.where(k[:,t:t+1]==1,torch.gather(q,1,r),r); q=torch.gather(q,1,q)
            lo=m(codes(torch.arange(n).expand(B,n),W).to(dtype),codes(p,W).to(dtype),k); y=codes(r,W)
            print(path,'n',n,'W',W,'T',T,'wrong tokens',int(((lo*y)<=0).any(-1).sum()),'/',B*n,'min margin %.2f'%(lo*y).min().item())
    return m
if __name__=='__main__':
    for f in sys.argv[1:]: ev(f)
