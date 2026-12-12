"""Complete within-run measurements for every selected junction, clock and retained checkpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from junction import Reader, from_public, MODELS, ARMS, folder
from evaluate import *
from tiny_jepa import load_net
import json
import pandas as pd

PARTS=OUT/"measured-seeds"


def initial(name,seed,role="receiver"):
    net=Reader(name)
    if name in ("archived-gru","tiny-jepa"):
        root=RAW if name=="archived-gru" else Path(__file__).resolve().parents[2]/"data/4.1-main"/"jepa-checkpoints"/f"seed{seed}"
        from_public(net,torch.load(root/f"{role}-seed{seed}.pt",weights_only=True))
    else:net.load_state_dict(torch.load(folder(name,seed)/f"prepared-{role}.pt",weights_only=True))
    return net.eval()


@torch.no_grad()
def materialize(net, mask=False, clear=False):
    # Causal inputs under one native free-running prefix per history.
    writes=T.write_fields(tabs,orders)
    if mask:
        # Erase the high bit of role 0 only, retaining both the clock and the address field.
        writes[:,:,4]*=(orders!=0)
    prefix=torch.zeros(len(tabs),4,dtype=torch.long)
    pre=torch.cat([writes,T.blank_fields((len(tabs),),4)],1)
    for j in range(4):
        fields=torch.cat([pre,T.query_fields(prefix)[:,:j+1]],1)
        h,logits=net(fields,clear=clear)
        prefix[:,j]=logits[:,-1].argmax(-1)
    means=h.numpy().reshape(24,256,12,-1)
    codes=prefix.numpy().reshape(24,256,4)
    ports=[(np.zeros_like(means[:,:,0]),None)]
    for t in range(12):
        code=None if t<8 else (codes[:,:,:t-7] @ 4**np.arange(t-8,-1,-1))
        ports.append((means[:,:,t],code))
    return ports


def one_branch(ports,sigma,name,seed,arm,step,all_tests=True):
    rows=[];slow=[];geometry=[]
    samples=48 if step in (0,1000) else 12
    reference=[]
    for t,(mu,code) in enumerate(ports):
        key=(name,seed,arm,step,t)
        base=dict(model=name,seed=seed,arm=arm,updates=step,clock=t,event=CLOCKS[t],sigma=sigma)
        total,se,bits=noisy_information(mu,sigma,key,samples)
        _,_,fixed=noisy_information(mu[:1],sigma,(*key,"order0123"),128)
        state=dict(base,port="state",joint_bits=total,mc_se=se,role0_high_JS_order0123=fixed[0],**dict(zip(BIT_COLS,bits)))
        for row,bank,cat in [(state,mu[0],False)]:
            row.update(permtests(bank,sigma,key,cat))
            rows.append(row)
            if all_tests:slow.append(dict(base,port=row["port"],**original_tests(bank,sigma,key,categorical=cat)))
        if code is not None:
            total,bits=exact_output(code)
            _,fixed=exact_output(code[:1])
            answer=dict(base,port="greedy_prefix",joint_bits=total,mc_se=0.,role0_high_JS_order0123=fixed[0],**dict(zip(BIT_COLS,bits)))
            answer.update(permtests(code[0],0,key,True));rows.append(answer)
            if all_tests:slow.append(dict(base,port="greedy_prefix",**original_tests(code[0],0,key,categorical=True)))
        if 1<=t<=8:reference.append(center_gram(mu[0]))
    mu,code=ports[-1]
    terminal=center_gram(mu[0]);answer=center((code[0,:,None]==code[0,None,:]).astype(float))
    accumulated=np.mean(reference,axis=0)
    rec=dict(model=name,seed=seed,arm=arm,updates=step,episode_to_state=alignment(accumulated,terminal),
             episode_to_answer=alignment(accumulated,answer),blank4_to_answer=alignment(reference[-1],answer))
    return rows,slow,rec,(reference[-1],terminal,answer)


def work(task):
    name,seed,series=task
    PARTS.mkdir(exist_ok=True)
    net=initial(name,seed)
    base=materialize(net)
    sigma=.1*float(np.sqrt(np.mean(base[8][0].astype(float)**2)))
    rows=[];slow=[];geom=[];sums={};counts=defaultdict(int)
    if series=="junction":
        steps=list(range(0,1001,50))
    elif name=="archived-gru":
        steps=list(range(0,1001,50))
    else:steps=[0,500,1000]
    for upd in steps:
        if upd==0:
            banks=[("initial",None)]
        elif series=="junction":
            states=torch.load(folder(name,seed)/f"step-{upd}.pt",weights_only=True)
            banks=[(m+"/"+c,state) for (m,c),state in zip(ARMS,states)]
        else:
            src=RAW if name=="archived-gru" else OUT/"jepa-checkpoints"/f"seed{seed}"
            ck=torch.load(src/f"students-step{upd}.pt",weights_only=True)
            banks=[(a,ck['fresh'][i]) for i,(k,a) in enumerate(ck["fresh_slots"]) if k==(seed if name=="archived-gru" else 0)]
        for arm,state in banks:
            if state:
                if series=="junction":net.load_state_dict(state)
                else:from_public(net,state)
            ports=base if upd==0 else materialize(net)
            r,s,g,(K,terminal,answer)=one_branch(ports,sigma,name,seed,arm,upd)
            rows.extend(r);slow.extend(s);geom.append(g)
            if upd==0: initial_gram=K.copy()
            elif upd<1000:
                if arm not in sums:sums[arm]=initial_gram.copy();counts[arm]=1
                sums[arm]+=K;counts[arm]+=1
            else:
                trajectory=sums[arm]/counts[arm]
                g.update(training_to_state=alignment(trajectory,terminal),training_to_answer=alignment(trajectory,answer),
                         training_checkpoints=counts[arm])
    tag=f"{series}-{name}-{seed}"
    for suffix,data in [('rounds',rows),('fdiv',slow),('alignment',geom)]:
        for row in data:row['series']=series
        final=PARTS/f"{tag}-{suffix}.csv";tmp=final.with_suffix('.tmp')
        pd.DataFrame(data).to_csv(tmp,index=False);tmp.replace(final)
    return tag


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--series',choices=['junction','original'],required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--models',nargs='+',choices=MODELS)
    a=parser.parse_args()
    models=a.models or (MODELS if a.series=='junction' else ('archived-gru','tiny-jepa'))
    tasks=[(m,s,a.series) for s in range(6) for m in models]
    with ProcessPoolExecutor(a.workers) as pool:
        for tag in pool.map(work,tasks): print(tag,flush=True)
