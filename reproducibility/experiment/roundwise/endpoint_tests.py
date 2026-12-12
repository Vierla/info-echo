"""Independent higher-budget repeat of endpoint dependence tests, fixed order and original bit."""
from terminal import *
from scipy.stats import chi2
from report import holm

def test(task):
    name,seed=task
    sigma=.1*np.sqrt(np.mean(materialize(initial(name,seed))[8][0].astype(float)**2))
    rows=[]
    for condition in ['intact','cleared']:
        arm='forward_kl/'+condition
        net=branch_weights(name,seed,arm,1000,'junction')
        ports=materialize(net)
        for port,bank in [('state',ports[8][0][0]),('greedy_prefix',ports[12][1][0])]:
            key=('endpoint-repeat',name,seed,arm,port)
            cat=port!='state'
            # Use separately keyed permutation blocks to cap eigensolver memory.
            # Same group samples/permutation law as original_tests; .05 is fixed in advance.
            d=original_tests(bank,sigma,key,n=128,perms=199,categorical=cat)
            d.update(permtests(bank,sigma,key,n=256,permutations=999,categorical=cat))
            rows.append(dict(model=name,seed=seed,arm=arm,port=port,**d))
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:r=[x for rows in p.map(test,[(m,s) for s in range(6) for m in MODELS]) for x in rows]
    df=pd.DataFrame(r)
    df.to_csv(OUT/'results/endpoint-kernel-repeat.csv',index=False)
    rows=[]
    for name,g in df.groupby(['model','arm','port']):
        for t in ['mmd2','pearson_ridge','js_kernel_mmd2','drmmd','kale']:
            vals=g[t+'_p'];assert len(vals)==6
            rows.append(dict(model=name[0],arm=name[1],port=name[2],test=t,min_p=min(vals),max_p=max(vals),
                             combined_p=chi2.sf(-2*np.log(vals).sum(),12)))
    out=pd.DataFrame(rows);out['holm_over_80']=holm(out.combined_p)
    out.to_csv(OUT/'results/endpoint-kernel-repeat-summary.csv',index=False)
