from replay import *
from scipy.stats import t
def share(x):
    return 100*x.astype(float).var(1).mean()/np.mean(x.astype(float)**2)
assert share(np.ones((1,2,1)))==0 and share(np.array([[[-1],[1]]]))==100
if __name__=='__main__':
    rows=[]
    for seed in range(6):
        for i in range(11):
            net=s.student(seed,f'F{i}',1000 if i else 0)
            states=list(s.gru_ports(net))
            x=states[8][0]
            arm=['start']+['intact']*4+['memoryless']*4+['labels','wrong content']
            rows.append(dict(seed=seed,arm=arm[i],share=share(x),
                             answer=np.mean([answer(a) for a in states[12][1]])))
    df=pd.DataFrame(rows).groupby(['seed','arm']).mean().reset_index()
    df.to_csv(OUT/'imprint.csv',index=False)
    for arm,q in df.groupby('arm'):
        print(arm,q.share.mean(),t.interval(.95,5,loc=q.share.mean(),scale=q.share.sem()),q.answer.mean())
