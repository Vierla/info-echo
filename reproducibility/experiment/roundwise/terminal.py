"""Same-model Gram-of-Grams, matched holdout prediction and stochastic native-output bits."""
from sweep import *
from scipy.linalg import solve
from scipy.special import rel_entr


def branch_weights(name,seed,arm,step,series):
    if step==0:return initial(name,seed)
    net=Reader(name)
    if series=="junction":
        states=torch.load(folder(name,seed)/f"step-{step}.pt",weights_only=True)
        net.load_state_dict(states[ARMS.index(tuple(arm.split('/')))])
    else:
        src=RAW if name=="archived-gru" else OUT/"jepa-checkpoints"/f"seed{seed}"
        ck=torch.load(src/f"students-step{step}.pt",weights_only=True)
        i=ck['fresh_slots'].index((seed if name=='archived-gru' else 0,arm))
        from_public(net,ck['fresh'][i])
    return net


@torch.no_grad()
def path(net):
    f=torch.tensor(TABLE);o=torch.tensor([0,1,2,3]).expand_as(f)
    pre=torch.cat([T.write_fields(f,o),T.blank_fields((256,),4)],1)
    prefix=torch.zeros_like(f)
    probs=[]
    for j in range(4):
        features=torch.cat([pre,T.query_fields(prefix)[:,:j+1]],1)
        h,logits=net(features)
        p=logits[:,-1].softmax(-1);probs.append(p.numpy());prefix[:,j]=p.argmax(-1)
    return h.numpy(),prefix.numpy(),np.column_stack(probs)/4


@torch.no_grad()
def sampled_bits(net):
    """Exact P(A1..Aj | F,Π=0123): sum over all received G and all native prefix branches."""
    f=torch.tensor(TABLE)
    order=torch.tensor([0,1,2,3]).expand_as(f)
    pre=torch.cat([T.write_fields(f,order),T.blank_fields((256,),4)],1)
    law=np.ones((256,1))
    out=[]
    for j in range(4):
        prefixes=list(itertools.product(range(4),repeat=j))
        probs=[]
        for start in range(0,len(prefixes),8):
            batch=prefixes[start:start+8];k=len(batch)
            pfx=torch.zeros(k,256,4,dtype=torch.long)
            if j:pfx[:,:,:j]=torch.tensor(batch)[:,None,:]
            queries=T.query_fields(pfx.reshape(-1,4))[:,:j+1]
            fields=torch.cat([pre.repeat(k,1,1),queries],1)
            q=net(fields)[1][:,-1].double().softmax(-1)
            probs.append(q.reshape(k,256,4).numpy().transpose(1,0,2))
        law=(law[:,:,None]*np.concatenate(probs,1)).reshape(256,-1)
        assert np.max(abs(law.sum(1)-1))<1e-10
        given_f=CHANNEL @ law
        marginal=given_f.mean(0)
        joint=float(entropy(marginal)-entropy(given_f).mean())
        # The posterior of each clean bit is a sum over source rows conditional on the prefix.
        bit=((BITS.T@given_f)/256)/marginal
        js=bit_information(bit)@marginal
        out.append((j+1,joint,js))
    return out,law


def cosine_gram(gr):
    vec=np.asarray([k.flatten() for k in gr])
    norm=np.linalg.norm(vec,axis=1)
    unit=vec/np.maximum(norm[:,None],1e-14)
    M=unit@unit.T
    M[norm<1e-14,:]=np.nan;M[:,norm<1e-14]=np.nan
    return M


def holdout(K,h,answers):
    # Label-free K is computed on the known finite population. Only training labels are fitted.
    ix=rng("fixed-id-split-v1").permutation(256)
    train,test=ix[:192],ix[192:]
    ridge=K[np.ix_(train,train)]+.01*np.eye(len(train))
    read=K[np.ix_(test,train)]
    y=np.eye(4)[answers].reshape(256,-1)
    combined=np.column_stack([h,y])
    mean=combined[train].mean(0)
    pred=read@solve(ridge,combined[train]-mean,assume_a="pos")+mean
    p=pred[:,h.shape[1]:].reshape(-1,4,4).argmax(2)
    err=np.sum((h[test]-pred[:,:h.shape[1]])**2)
    base=np.sum((h[test]-mean[:h.shape[1]])**2)
    return dict(state_R2=1-err/base if base>1e-14 else np.nan,tag_agreement=np.mean(p==answers[test]),
                constant_agreement=np.mean(mean[h.shape[1]:].reshape(4,4).argmax(1)==answers[test]))


def run(task):
    series,name,seed=task
    arms=['/'.join(pair) for pair in ARMS] if series=="junction" else T.FRESH
    prefix=f'{series}-{name}-{seed}'
    steps=[0,500,1000] if series=="original" and name=="tiny-jepa" else list(range(0,1001,50))
    metrics=[]; laws=[]; arrays={}
    for arm in arms:
        gr=[]
        for t in steps:
            net=branch_weights(name,seed,arm,t,series)
            h,a,p=path(net)
            gr.append(center_gram(h[:,7]))
        states=[center_gram(h[:,i]) for i in range(12)]
        answer=center((a[:,None]==a[None]).all(-1).astype(float))
        Kjs=1-cdist(p,p,'jensenshannon')**2/np.log(2)
        if not np.isfinite(Kjs).all():
            mid=(p[:,None]+p[None,:])/2
            Kjs=1-(rel_entr(p[:,None],mid)+rel_entr(p[None,:],mid)).sum(2)/(2*np.log(2))
        soft=center(Kjs)
        # Equal-weight earlier-write/blank Gram; no query observations enter this response predictor.
        K=np.mean(states[:8],axis=0);train_acc=np.mean(gr[:-1],axis=0)
        meta=dict(series=series,model=name,seed=seed,arm=arm,order="0123")
        metrics.append(dict(meta,episode_state=alignment(K,states[-1]),episode_greedy=alignment(K,answer),
                       episode_soft=alignment(K,soft),training_state=alignment(train_acc,states[-1]),
                       training_soft=alignment(train_acc,soft),**holdout(K,h[:,-1],a)))
        prefix_information, conditional_law=sampled_bits(net)
        # True stochastic sequence law given each received table, including every possible native prefix.
        full_output=center(1.-cdist(conditional_law,conditional_law,"jensenshannon")**2/np.log(2))
        if not np.isfinite(full_output).all():
            for i in range(256):
                mid=.5*(conditional_law[i]+conditional_law)
                full_output[i]=1.-(rel_entr(conditional_law[i],mid)+rel_entr(conditional_law,mid)).sum(1)/(2*np.log(2))
            full_output=center(full_output)
        metrics[-1].update(episode_full_law_js=alignment(K,full_output),
                           training_full_law_js=alignment(train_acc,full_output))
        for n,val,bit in prefix_information:
            laws.append(dict(meta,query=n,sampled_prefix_bits=val,**dict(zip(BIT_COLS,bit))))
        key=arm.replace('/','_')
        arrays[key+'_episode_gram_of_grams']=cosine_gram(states+[answer,soft,full_output]).astype('f4')
        arrays[key+'_training_gram_of_grams']=cosine_gram(gr+[answer,soft,full_output]).astype('f4')
        arrays[key+'_accumulated_history_gram']=K.astype('f4')
        arrays[key+'_greedy_path_js_gram']=soft.astype('f4')
        arrays[key+'_output_js_gram']=full_output.astype('f4')
    d=OUT/'same-run-kernels';d.mkdir(exist_ok=True)
    final=d/(prefix+'.npz')
    temp=final.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**arrays);temp.replace(final)
    save(f'measured-seeds/{prefix}-terminal.csv',metrics)
    save(f'measured-seeds/{prefix}-sampled.csv',laws)
    return prefix


if __name__=="__main__":
    tasks=[(s,m,k) for k in range(6) for s in ['original','junction'] for m in (MODELS if s=='junction' else ('archived-gru','tiny-jepa'))]
    with ProcessPoolExecutor(5) as pool:
        for x in pool.map(run,tasks):print(x,flush=True)
