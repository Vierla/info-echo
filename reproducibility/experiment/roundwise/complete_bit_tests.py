"""Fill KALE and DrMMD for all eight tags at every earlier stored update, with final-grid budgets."""
from all_bits import *
import time


def fill(task):
    series,name,seed=task
    file=PARTS/f"{series}-{name}-{seed}-allbits.csv.gz"
    data=pd.read_csv(file)
    if data['kale_p'].notna().all():return file.name
    data=data.set_index(['updates','arm','clock','port','bit'])
    sigma=.1*np.sqrt(np.mean(materialize(initial(name,seed))[8][0].astype(float)**2))
    steps=data.index.get_level_values('updates').unique()
    added=[]
    for step in steps:
        if step==1000:continue
        arms=data.xs(step,level='updates').index.get_level_values('arm').unique()
        for arm in arms:
            net=branch_weights(name,seed,arm,step,series)
            h,a,_=path(net)
            for t in range(13):
                records=[('state',h[:,t-1] if t else np.zeros_like(h[:,0]),False)]
                if t>=9:records.append(('greedy_prefix',a[:,:t-8]@(4**np.arange(t-9,-1,-1)),True))
                for port,bank,cat in records:
                    # All eight bit tests have the same n, ridge, permutation count and conditioning order.
                    key=(series,name,seed,arm,step,t,port)
                    for bit in range(8):
                        values=original_tests(bank,sigma,(*key,bit),categorical=cat,bit_index=bit)
                        added.append(dict(updates=step,arm=arm,clock=t,port=port,bit=bit,**values))
    extra=pd.DataFrame(added).set_index(data.index.names)
    data.update(extra)
    assert data[['drmmd','kale','drmmd_p','kale_p']].notna().all().all()
    temp=file.with_suffix('.complete.tmp')
    data.reset_index().to_csv(temp,index=False,compression='gzip')
    temp.replace(file)
    return file.name


if __name__=='__main__':
    tasks=[(s,m,k) for k in range(6) for s in ['original','junction'] for m in (MODELS if s=='junction' else ('archived-gru','tiny-jepa'))]
    with ProcessPoolExecutor(12) as p:
        for f in p.map(fill,tasks):print(f,flush=True)
