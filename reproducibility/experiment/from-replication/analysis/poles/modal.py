# every released memory: poles and residues from eigenvectors (matrix pencil on the block Hankel of the discharge), ROC, modal energy, delays, and where the missing bits are
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from base import *
import collections
NB=24; F=T.episode_fields(Fc,Pc,NB,torch.zeros_like(Fc))[:,:4+NB]; tn=tabs.to(dev); on=pos; Lh=10
hold=(torch.arange(6144,device=dev)//256)%3==0; res=collections.defaultdict(list); rec=[]
def additive(X,byaddr=True):
    """keep only the sum of the four writes' separate effects; byaddr False: one payload effect per age, shared by all addresses"""
    X=X.reshape(24,256,32); out=torch.zeros_like(X); eff={}
    for k in range(24):
        m=X[k].mean(0); out[k]+=m
        for i in range(4):
            r=int(on[k,i]); eff[k,i]=torch.stack([X[k][tn[:,r]==s].mean(0)-m for s in range(4)])
    if not byaddr: pooled={i:torch.stack([eff[k,i] for k in range(24)]).mean(0) for i in range(4)}
    for k in range(24):
        for i in range(4):
            r=int(on[k,i]); out[k]+=(eff[k,i] if byaddr else pooled[i])[tn[:,r]]
    return out.reshape(6144,32)
for f,v,s in arc.inventory():
    p=arc.build(f,v,s,dev); raw=respond(p,F)[:,3:].double(); sc=published[p.id]['s']; S=raw.reshape(24,256,NB+1,32); mu=S.mean(1,keepdim=True); Y=(S-mu).reshape(6144,NB+1,32)
    tot=Y.pow(2).sum((0,2)); H0=torch.cat([Y[~hold][:,i:i+Lh].reshape(-1,Lh*32) for i in (0,4,8)]); H1=torch.cat([Y[~hold][:,i+1:i+1+Lh].reshape(-1,Lh*32) for i in (0,4,8)])
    G=H0.T@H0; ev,Q=torch.linalg.eigh(G); ev,Q=ev.flip(0),Q.flip(1); r=min(40,int((torch.cumsum(ev,0)/ev.sum()<1-1e-5).sum())+1); Q=Q[:,:r]; A=torch.linalg.lstsq(H0@Q,H1@Q).solution.T                  # x_{n+1}=A x_n in pencil coordinates
    lam,VV=torch.linalg.eig(A); Vi=torch.linalg.inv(VV); x0=(Y[hold][:,:Lh].reshape(-1,Lh*32)@Q).to(VV.dtype); amp=x0@Vi.T; C=Q[:32].to(VV.dtype)@VV                    # residues = amplitude x mode shape
    pred=torch.stack([((amp*lam**n)@C.T).real for n in range(NB+1)],1); true=Y[hold]; err=float((pred-true)[:,Lh:].pow(2).sum()/true[:,Lh:].pow(2).sum()); rho=float(lam.abs().max())
    pw=(amp.abs()**2).mean(0)*(C.abs()**2).sum(0); w=(pw/pw.sum()).cpu().numpy(); ang=np.abs(np.degrees(np.angle(lam.cpu().numpy())))
    Emod=float(sum(((amp*lam**n)@C.T).real.pow(2).sum() for n in range(NB+1))); Etrue=float(true.pow(2).sum()); age=float((torch.arange(NB+1,device=dev)*tot).sum()/tot.sum())
    O0,O4=raw[:,0],raw[:,4]; ob=bits(O4.float(),sc,.1)
    W=torch.linalg.lstsq(torch.cat([Y[~hold][:,n] for n in range(0,20)]),torch.cat([Y[~hold][:,n+4] for n in range(0,20)])).solution; dis=(Y[:,0]@W).reshape(24,256,32)+S[:,:,4].mean(1,keepdim=True); bd=bits(dis.reshape(6144,32).float(),sc,.1)   # true state after the writes, linear discharge
    ba=bits(additive(O4).float(),sc,.1); bn=bits(additive(O4,False).float(),sc,.1)
    res[p.id.rsplit('-seed',1)[0]].append((r,rho,err,Emod/Etrue,age,float(w[ang>1].sum()),ob,bd,ba,bn)); rec.append({'id':p.id,'lam':[[float(z.real),float(z.imag)] for z in lam],'w':w.tolist()})
json.dump(rec,open('modal.json','w'))
print('%-22s order  ROC |z|> | unseen error | modal/true energy | mean age | carrier share || observed | linear discharge | writes add up | one effect for all tags'%'variant')
for k,q in sorted(res.items()): m=np.mean(q,0); print('%-22s %4.1f  %.3f | %.4f | %.4f | %5.2f | %.2f || %.2f | %.2f | %.2f | %.2f'%((k,)+tuple(m)))
