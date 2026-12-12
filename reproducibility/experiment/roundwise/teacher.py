from sweep import *


@torch.no_grad()
def reference(task):
    name,seed=task
    records=[];prep=[]
    tables,order=T.draw(T.gen(seed,'eval/bank'),8192)
    fl=T.flips_of(T.gen(seed,'eval/bsc'),(8192,))
    for role in ["teacher","receiver"]:
        n=initial(name,seed,role)
        for k,noise in [('clean',None),('noisy',fl)]:
            fields=T.episode_fields(tables,order,4,tables,noise)
            lp=n(fields)[1][:,-4:].double().log_softmax(-1)
            greedy=native(n,fields[:,:8])
            prep.append(dict(model=name,seed=seed,network=role,view=k,true_prefix_bits_per_tag=
                           float(-lp.gather(-1,tables[...,None]).mean()/np.log(2)),native_accuracy=float((greedy==tables).double().mean())))
    n=initial(name,seed,'teacher')
    sigma=.1*np.sqrt(np.mean(materialize(n)[8][0].astype(float)**2))
    for arm in ['intact','cleared']:
        for t,(mu,code) in enumerate(materialize(n,clear=arm=='cleared')):
            for port,bank,cat in [('state',mu[0],False)]+([('greedy_prefix',code[0],True)] if code is not None else []):
                key=('teacher',name,seed,arm,t,port)
                if cat:
                    val,bits=exact_output(code,True);se=0.
                else:val,se,bits=noisy_information(mu,sigma,key,64,True)
                if arm=='cleared' and t>=5:assert abs(val)<1e-8
                records.append(dict(model=name,seed=seed,teacher=arm,clock=t,event=CLOCKS[t],port=port,
                    joint_bits=val,mc_se=se,**dict(zip(BIT_COLS,bits)),**permtests(bank,sigma,key,cat,flip_rate=0),
                    **original_tests(bank,sigma,key,categorical=cat,flip_rate=0)))
    return records,prep


def native(net,pre):
    from junction import native_prefix
    return native_prefix(net,pre)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:
        results=list(p.map(reference,[(m,s) for s in range(6) for m in MODELS]))
    save('teacher-ports.csv',[r for batch,q in results for r in batch])
    save('preparation.csv',[r for batch,q in results for r in q])
