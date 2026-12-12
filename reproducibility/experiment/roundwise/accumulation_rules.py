"""Sensitivity of final within-run alignment to a fixed ruler and temporal accumulation rule."""
from terminal import *

def fixed_gram(x,width2):
    return center(np.exp(-cdist(x,x,'sqeuclidean')/(2*width2)))

def rules(task):
    series,name,seed=task
    old=initial(name,seed)
    h,_,_=path(old)
    ruler=np.median(pdist(h[:,7],'sqeuclidean'))
    assert ruler>0
    answers=[]
    groups=ARMS if series=='junction' else T.FRESH
    with np.load(OUT/'same-run-kernels'/f'{series}-{name}-{seed}.npz') as archive:
        for g in groups:
            arm='/'.join(g) if series=='junction' else g
            net=branch_weights(name,seed,arm,1000,series)
            h,a,_=path(net)
            grams=np.stack([fixed_gram(h[:,i],ruler) for i in range(8)])
            Kout=archive[arm.replace('/','_')+'_output_js_gram']
            Kstate=fixed_gram(h[:,-1],ruler)
            weights=.7**np.arange(7,-1,-1);weights/=weights.sum()
            for typ,K in [('mean_grams_fixed_width',grams.mean(0)),
                          ('lag_weight_0.7',np.tensordot(weights,grams,axes=1)),
                          ('kernel_of_mean_state',fixed_gram(h[:,:8].mean(1),ruler))]:
                answers.append(dict(series=series,model=name,seed=seed,arm=arm,rule=typ,
                   prepared_bandwidth=np.sqrt(ruler),CKA_full_output_law=alignment(K,Kout),
                   CKA_query4_state=alignment(K,Kstate),**holdout(K,h[:,-1],a)))
    return answers

if __name__=='__main__':
    tasks=[(s,m,k) for k in range(6) for s in ['original','junction'] for m in (MODELS if s=='junction' else ('archived-gru','tiny-jepa'))]
    with ProcessPoolExecutor(3) as pool:rows=[x for group in pool.map(rules,tasks) for x in group]
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'results/accumulation-rules.csv',index=False)
