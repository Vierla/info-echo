"""Reconstruct the joint state/answer channel on CPU. No training."""
import os, sys, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiment/roundwise'))
import sweep as s
import junction as j
from scipy.special import xlogy, softmax
from scipy.spatial.distance import cdist
import torch, numpy as np, pandas as pd
j.OUT=ROOT/'data/4.1-main'
B=np.array(list(itertools.product([0,1],repeat=8)))
C=np.prod(np.where(B[:,None]==B[None,:],.9,.1),axis=2)
S=np.eye(4)[s.TABLE].reshape(256,16)
OUT=Path('recomputed')

def H(p):
    return -xlogy(p,p).sum(-1)/np.log(2)

def answer(code):
    # For each order sum clean posterior masses within each greedy answer class.
    groups,inv,n=np.unique(code,return_inverse=True,return_counts=True)
    joint=np.zeros((len(groups),256))
    np.add.at(joint,inv,C)
    return 8-n@H(joint/n[:,None])/256

def verify():
    ceiling=8*(1-H(np.array([.1,.9])))
    assert abs(answer(np.arange(256))-ceiling)<1e-12
    assert abs(answer(np.zeros(256)))<1e-12
    parity=B[:,0]^B[:,1]
    info=answer(parity)
    assert np.isclose(info,1-H(np.array([.18,.82])))
    assert np.allclose(C[parity==1].mean(0)@B,.5)
    assert np.allclose(C,s.CHANNEL)
    a=np.array([0,0,1,1])
    # Two histories yield each answer. A constant recording adds zero.
    ll=np.zeros((4,4))
    assert np.array_equal(softmax(np.where(a[:,None]==a,ll,-np.inf),axis=1),.5*(a[:,None]==a))
    print('constant 0, identity',ceiling,'parity',info,'single bits 0, constant recording adds 0',flush=True)

def measure(mu,code,sigma,key):
    # Stratify by all orders and received tables. Repeat independent Gaussian recordings.
    answers=np.mean([answer(c) for c in code])
    repeats=[]
    for r in range(4):
        rand=s.rng('balanced-v1',*key,r)
        estimates=[]
        for order,bank,a in zip(s.ORDERS,mu,code):
            z=bank+sigma*rand.normal(size=bank.shape)
            ll=-cdist(z,bank,'sqeuclidean')/(2*sigma**2)
            state=softmax(ll,axis=1)@C
            paired=softmax(np.where(a[:,None]==a,ll,-np.inf),axis=1)@C
            symbol=2-H((state@S).reshape(256,4,4)).mean(0)
            estimates.append([8-H(state).mean(),8-H(paired).mean(),*symbol[order]])
        repeats.append(np.mean(estimates,axis=0))
    state,both,*writes=np.mean(repeats,axis=0)
    return dict(state=state,answer=answers,both=both,adds=both-answers,
                se=np.std(np.array(repeats)[:,1],ddof=1)/2,
                **{f'write{i+1}':v for i,v in enumerate(writes)},
                **{f'adds{i+1}':v[1]-answers for i,v in enumerate(repeats)})

def historical(mu,code,sigma,key):
    # Recreate the old draws, including the seven earlier clocks, for a like-for-like audit.
    rand=s.rng('lookback',*key)
    estimates=[]
    for bank,a in zip(mu,code):
        g=rand.integers(256,size=128)
        noise=rand.standard_normal((8,128,bank.shape[1]))[-1]
        if key[0]=="tiny-bert": rand.standard_normal((128,256))  # legacy cache draw
        ll=-cdist(bank[g]+sigma*noise,bank,'sqeuclidean')*(.5/sigma**2)
        mask=np.where(a[g,None]==a,0.,-np.inf)
        estimates.append((H(softmax(mask,axis=1)@C)-H(softmax(mask+ll,axis=1)@C)).mean())
    return np.mean(estimates)

@torch.no_grad()
def run(task):
    name,seed=task
    net=s.initial(name,seed)
    sigma=.1*np.sqrt(np.mean(s.materialize(net)[8][0].astype(float)**2))
    weights=torch.load(j.folder(name,seed)/'step-1000.pt',weights_only=True)
    rows=[]
    for arm,w in zip([*map('/'.join,j.ARMS),'untrained'],[*weights,None],strict=True):
        if w is None:
            torch.manual_seed(s.T.stream(seed,f'random-baseline/{name}')%(2**31))
            net=j.Reader(name)
        else:
            net.load_state_dict(w)
        ports=s.materialize(net)
        mu,code=ports[8][0],ports[12][1]
        key=(name,seed,arm)
        rec=measure(mu,code,sigma,key)
        rows.append(dict(model=name,seed=seed,arm=arm,legacy=historical(mu,code,sigma,key),**rec))
    print('checked',task,flush=True)
    return rows

if __name__=='__main__':
    verify()
    if '--control' not in sys.argv:
        OUT.mkdir(exist_ok=True)
        with ProcessPoolExecutor(6) as pool:
            rows=list(pool.map(run,itertools.product(j.MODELS,range(6))))
        df=pd.DataFrame(sum(rows,[]))
        df.to_csv(OUT/'paired.csv',index=False)
        look=ROOT/'results/lookback'
        old=pd.concat([pd.read_csv(look/f'lookback{tag}.csv') for tag in ('','-untrained')])
        ids=['model','seed','arm']
        saved=old[(old.clock==8)&(old.observer=='answers')]
        check=df.merge(saved,on=ids,validate='1:1')
        exact=df.merge(pd.read_csv(j.OUT/'endpoint-seeds.csv'),on=ids,validate='1:1')
        assert len(check)==264 and len(exact)==240
        print('historical max errors',abs(check.legacy-check.residual_bits_F).max(),abs(exact.answer_x-exact.answer_y).max())
        assert abs(check.legacy-check.residual_bits_F).max()<1e-6 and abs(exact.answer_x-exact.answer_y).max()<1e-6
