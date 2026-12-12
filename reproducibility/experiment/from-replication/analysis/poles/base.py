"""Shared set-up: original banks, streams, port and estimator of the shared-coordinate campaign (tagged_identify.py), on the GPU."""
import sys, json, math, itertools, numpy as np, torch
R=__import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','..'))+'/'
sys.path.insert(0,R+'code/memory-channel/distilled-echo/05-tagged-channel'); sys.path.insert(0,R+'code/archived-producer-source/distilled-echo/06-r2-tagged')
import tagged_identify as I, r2_archive
T=I.T; dev='cuda'; I.TAG[0]='confirmatory'
E=T.embedding(); arc=r2_archive.open_archive(R+'data/params/r2-archived-inputs-20261115')
g=I.gen('ident/train'); tr=I.ident_fields(g,128,torch.ones(128))
amps=torch.tensor([0.5,1.0,2.0]).repeat_interleave(22)[:64]; va=I.ident_fields(I.gen('ident/validation'),64,amps)
Fc,Pc,oc=I.tagged_cases(); cases={d:T.episode_fields(Fc,Pc,d,torch.zeros_like(Fc))[:,:4+d] for d in I.DELAYS}
gm=I.gen('ident/mc'); case=torch.randint(0,6144,(8192,),generator=gm); xi=torch.randn(8192,32,generator=gm)
case_g,xi_g=case.to(dev),xi.to(dev).double()
tabs=torch.tensor(list(itertools.product(range(4),repeat=4)))
onehot=torch.stack([torch.nn.functional.one_hot(tabs[:,r],4).double() for r in range(4)]).to(dev)
pos=T_orders=torch.tensor(list(itertools.permutations(range(4)))).to(dev)
def bits(D,s,sigma,per_write=False):
    """Same estimator, cases and noise as mutual_info() in the original script."""
    Dn=(D.to(dev).double()/s).reshape(24,256,-1); H=[];W=[]
    for c0 in range(0,8192,1024):
        cs=case_g[c0:c0+1024]; Z=Dn.reshape(6144,-1)[cs]+sigma*xi_g[c0:c0+1024,:Dn.shape[-1]]
        ll=-((Z[:,None]-Dn[cs//256])**2).sum(-1)/(2*sigma**2); lp=ll-torch.logsumexp(ll,1,keepdim=True); p=lp.exp(); H.append(-(p*lp).sum(1)/math.log(2))
        if per_write:
            pr=torch.einsum('mt,rtv->mrv',p,onehot).clamp_min(1e-300); hr=-(pr*pr.log2()).sum(-1); W.append(torch.gather(hr,1,pos[cs//256]))
    H=torch.cat(H); v=8-float(H.mean())
    return (v,(2-torch.cat(W).mean(0)).tolist()) if per_write else v
def partition(x,tol=1e-5):
    x=x.to(dev).double().reshape(24,256,-1); out=[]
    for k in range(24):
        link=torch.cdist(x[k],x[k],compute_mode='donot_use_mm_for_euclid_dist')<tol; lab=torch.arange(256,device=dev)
        while True:
            new=torch.where(link,lab[None],256).min(-1).values
            if torch.equal(new,lab): break
            lab=new
        p=torch.unique(lab,return_counts=True)[1].double()/256; out.append(float(-(p*p.log2()).sum()))
    return float(np.mean(out))
def respond(prod,fields): return I.respond(prod,I.port(fields,E).to(dev))
def endpoint(prod,fields,reset=False): return I.final_view(prod,fields.to(dev),E,reset_before_writes=reset)[0]
published={}
for l in open(R+'data/rows/tagged-confirmatory-20261114/identification/rows.jsonl'):
    r=json.loads(l)
    if r.get('cell')=='producer': published[r['id']]=r
