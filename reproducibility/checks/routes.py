"""No-write inference and exact preceding-token leakage on fresh episodes."""
from replay import *
from junction import from_public

def leaked(q,role):
    # q[g,a] = probability of previous token a given received table g.
    given=(C@q).reshape(256,4)
    law=np.array([given[s.TABLE[:,role]==v].mean(0) for v in range(4)])
    return H(law.mean(0))-H(law).mean()

@torch.no_grad()
def prefix(task):
    name,seed=task
    net=s.initial(name,seed)
    rows=[]
    for i,order in enumerate(s.ORDERS):
        g=s.tabs[:256]
        pre=torch.cat([s.T.write_fields(g,s.orders[i*256:(i+1)*256]),s.T.blank_fields((256,),4)],1)
        law=np.ones((256,1))
        for k in range(3):
            tokens=torch.zeros(4**k,256,4,dtype=torch.long)
            if k:
                tokens[:,:,:k]=torch.tensor(list(itertools.product(range(4),repeat=k)))[:,None]
            fields=torch.cat([pre.repeat(4**k,1,1),s.T.query_fields(tokens.flatten(0,1))[:,:k+1]],1)
            p=net(fields)[1][:,-1].double().softmax(-1).numpy().reshape(-1,256,4)
            joint=law[:,:,None]*p.transpose(1,0,2)
            law=joint.reshape(256,-1)
            rows.append(dict(model=name,seed=seed,order=i,query=k+2,bits=leaked(joint.sum(1),k+1)))
    return rows

@torch.no_grad()
def fixed():
    src=pd.read_csv(j.OUT.parent/'4.5-weights/memory-transmission/stable_tables.csv')
    records=[]
    for step in [0,500,1000]:
        if step:
            ck=torch.load(s.RAW/f'students-step{step}.pt',weights_only=True)
        for seed in range(6):
            base=torch.randint(0,4,(1,4),generator=s.T.gen(seed,'stable/world'))
            for arm in ['C1','C2','C3','C4']:
                tab=base if arm in ('C1','C3') else 3-base
                net=s.initial('archived-gru',seed)
                if step:
                    weights=ck['stable'][ck['stable_slots'].index((seed,arm))]
                    from_public(net,weights)
                    if arm=='C3': other=weights
                    if arm=='C4': assert all(torch.equal(weights[k],other[k]) for k in weights)
                generated=torch.zeros_like(tab)
                for k in range(4):
                    logits=net(s.T.query_fields(generated)[:,:k+1])[1]
                    generated[:,k]=logits[0,-1].argmax()
                def loss(x):
                    lp=net(s.T.query_fields(x))[1].log_softmax(-1)
                    return -lp.gather(-1,x[...,None]).mean().item()/np.log(2)
                records.append(dict(seed=seed,row=arm,step=step,greedy_table_exact=float(torch.equal(tab,generated)),
                                    nll_own=loss(tab),nll_complement=loss(3-tab)))
    new=pd.DataFrame(records)
    keys=['seed','row','step']
    errors=(new.set_index(keys)-src[new.columns].set_index(keys)).abs().max()
    print(errors)
    assert len(new)==len(src)==72 and errors.max()<1e-5
    return new

if __name__=='__main__':
    assert abs(leaked(np.ones((256,4))/4,1))<1e-12
    assert abs(leaked(np.eye(4)[s.TABLE[:,1]],1)-s.CEILING/4)<1e-12
    assert not leaked(np.eye(4)[s.TABLE[:,0]],1)>1e-12
    print('uninformed prefix 0, same-symbol copy',s.CEILING/4,'other symbol 0',flush=True)
    if '--control' not in sys.argv:
        OUT.mkdir(exist_ok=True)
        fixed().to_csv(OUT/'fixed.csv',index=False)
        with ProcessPoolExecutor(6) as pool:
            df=pd.DataFrame(sum(pool.map(prefix,itertools.product(j.MODELS,range(6))),[]))
        df.to_csv(OUT/'prefix.csv',index=False)
        print(df.groupby(['model','query']).bits.agg(['mean','max']))
