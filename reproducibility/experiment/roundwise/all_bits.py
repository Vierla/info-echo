"""Supplementary all-eight-bit comparisons, fixed public order 0123."""
from terminal import *
from scipy.spatial.distance import squareform
import gzip

def intrinsic(mu,sigma,tag,categorical=False):
    # Same read law for all eight bit targets. Exact for greedy outputs; Monte Carlo for Gaussian records.
    if categorical:
        _,ix,counts=np.unique(mu,return_inverse=True,return_counts=True)
        weight=counts[:,None]/256
        sums=np.zeros((len(counts),8))
        np.add.at(sums,ix,CLEAN_PROB)
        post=sums/counts[:,None]
        K=(mu[:,None]==mu[None,:]).astype(float)
    else:
        r=rng("supplemental-posterior",*tag)
        z=mu[r.integers(256,size=128)]+sigma*r.normal(size=(128,mu.shape[-1]))
        post=softmax(-cdist(z,mu,'sqeuclidean')/(2*sigma**2),axis=1)@CLEAN_PROB
        weight=np.full((128,1),1/128)
        # Exact Gaussian RBF mean embedding between two equal-covariance conditional record laws.
        dist=cdist(mu,mu,'sqeuclidean')
        h2=max(np.median(dist[np.triu_indices(256,1)])+2*mu.shape[-1]*sigma**2,1e-12)
        K=(1+2*sigma**2/h2)**(-mu.shape[-1]/2)*np.exp(-dist/(2*(h2+2*sigma**2)))
    contrast=.8*(2*BITS-1)/128
    mmd=np.sum(contrast*(K@contrast),axis=0)
    p=post.clip(0,1)
    return dict(JS_bits=(weight*bit_information(p)).sum(0),
                TV=(weight*abs(2*p-1)).sum(0),
                pearson_joint_product=(weight*(2*p-1)**2).sum(0),
                hellinger2=(weight*(1-2*np.sqrt(p*(1-p)))).sum(0),
                KL_one_to_zero_bits=(weight*2*p*np.log2(p/(1-p))).sum(0),
                population_RBF_or_delta_MMD2=mmd)


def all_tests(bank,sigma,tag,categorical=False):
    """96 independent episodes. Random-label permutations preserve group counts independently per bit."""
    r=rng("allbit-shuffle",*tag);n=96;R=255
    code=r.integers(256,size=n)
    clean=BITS[code]^(r.random((n,8))<.1)
    read=bank[code]
    if categorical:
        K=(read[:,None]==read[None,:]).astype(float);J=K
    else:
        read=read+sigma*r.normal(size=read.shape)
        d=pdist(read,"sqeuclidean")
        K=np.exp(-squareform(d)/(2*max(np.median(d),1e-14)))
        d=cdist(read,bank[np.arange(0,256,17)],'sqeuclidean')
        p=softmax(-d/max(np.median(d),1e-14),axis=1)
        J=1-cdist(p,p,'jensenshannon')**2/np.log(2)
        if not np.isfinite(J).all():
            mid=(p[:,None]+p[None,:])/2
            J=1-(rel_entr(p[:,None],mid)+rel_entr(p[None,:],mid)).sum(2)/(2*np.log(2))
    H=center(K);eig,U=np.linalg.eigh(H);eig=np.maximum(0,eig)
    index=np.vstack([np.arange(n),*[r.permutation(n) for _ in range(R)]]).T
    labels=clean[index].astype(float)
    n1=clean.sum(0);n0=n-n1
    assert min(n1)>0 and min(n0)>0
    W=(labels/n1-(1-labels)/n0).reshape(n,-1)
    def scores(M):return np.sum(W*(M@W),axis=0).reshape(R+1,8)
    pearson=(((U.T@W)**2).T@(eig/(eig+n*.05))).reshape(R+1,8)*(n1*n0/n)
    out={}
    for name,A in [('MMD2',scores(K)),('JS_kernel_MMD2',scores(J)),('ridge_Pearson',pearson)]:
        out[name]=A[0];out[name+'_p']=(1+(A[1:]>=A[0]-1e-12).sum(0))/(1+R)
    return out


def work_bits(task):
    series,name,seed=task
    arms=['/'.join(pair) for pair in ARMS] if series=='junction' else T.FRESH
    steps=[0,500,1000] if series=='original' and name=='tiny-jepa' else range(0,1001,50)
    base=initial(name,seed)
    sigma=.1*np.sqrt(np.mean(materialize(base)[8][0].astype(float)**2))
    file=PARTS/f"{series}-{name}-{seed}-allbits.csv.gz"
    tmp=file.with_suffix('.tmp');writer=None
    with gzip.open(tmp,'wt') as stream:
        for step in steps:
            for arm in arms if step else ['initial']:
                net=branch_weights(name,seed,arm,step,series)
                h,a,_=path(net)
                for t in range(13):
                    mu=np.zeros_like(h[:,0]) if t==0 else h[:,t-1]
                    records=[('state',mu,False)]
                    if t>=9:records.append(('greedy_prefix',a[:,:t-8]@(4**np.arange(t-9,-1,-1)),True))
                    for port,bank,cat in records:
                        key=(series,name,seed,arm,step,t,port)
                        vals=intrinsic(bank,sigma,key,cat);vals.update(all_tests(bank,sigma,key,cat))
                        for bit in range(8):
                            row=dict(series=series,model=name,seed=seed,arm=arm,updates=step,clock=t,
                                     port=port,bit=bit,**{k:float(v[bit]) for k,v in vals.items()})
                            # Dense primary bit-0 KALE and DrMMD already exist. Here add all bits at the final fit.
                            if step==1000:
                                row.update(original_tests(bank,sigma,(*key,bit),categorical=cat,bit_index=bit))
                            else:
                                row.update(dict(drmmd='',drmmd_p='',kale='',kale_p=''))
                            if writer is None:
                                writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                            writer.writerow(row)
    tmp.replace(file)
    return str(file.name)


if __name__=='__main__':
    import csv
    tasks=[(s,m,k) for k in range(6) for s in ['original','junction'] for m in (MODELS if s=='junction' else ('archived-gru','tiny-jepa'))]
    with ProcessPoolExecutor(10) as pool:
        for x in pool.map(work_bits,tasks):print(x,flush=True)
