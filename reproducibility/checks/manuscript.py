"""Cross-check the numerical table bodies against underlying observations."""
from pathlib import Path
import pandas as pd, numpy as np, re
from scipy.stats import t
root=Path(__file__).resolve().parents[1]
paper=root.parent/'paper'
D=root/'data'
T=paper/'tables'
for name in ['table-lookback.tex','delay.tex']:
    assert (T/name).read_bytes()==(Path('recomputed')/name).read_bytes()
p=pd.read_csv('recomputed/paired.csv')
e=pd.read_csv(D/'4.1-main/endpoint-seeds.csv')
sc=pd.read_json(root/'results/rref/r_allobj.json')
models=['archived-gru','tiny-jepa','tiny-bert','tiny-rnn']
objectives=['forward_kl','reverse_kl','js','sampled_teacher','state_match']
def lines(name):
    return [x for x in (T/name).read_text().splitlines() if '&' in x]
a=lines('table2-body-rref.tex')
b=lines('table-perseed.tex')
assert len(a)==20 and len(b)==40
for i,row in enumerate(a):
    model=models[i//5]
    def arm(df,status):
        return df[(df.model==model)&(df.arm==objectives[i%5]+'/'+status)].sort_values('seed')
    means=[]
    for j,cond in enumerate(['cleared','intact']):
        v=arm(e,cond)
        u=arm(sc,cond)
        assert len(u)==len(v)==6
        printed=np.array(re.findall(r'\d+\.\d+',b[2*i+j]),float)
        assert np.allclose(printed,v[['precise_state','answer']].values.ravel(),atol=.005001)
        means.extend([v.precise_state.mean(),u.bits_R.mean()])
        if j==0:
            x=arm(p,cond).legacy
            means.extend([u.bits_C.mean(),v.answer.mean(),x.mean(),*t.interval(.95,5,loc=x.mean(),scale=x.sem()),v.state_minus_random.mean()])
        else:
            means.append(v.answer.mean())
    printed=np.array(re.findall(r'-?\d+\.\d+',row.replace('$-$','-')),float)
    assert np.allclose(printed,means,atol=.005001),(i,printed,means)
print('Matched tables 5, 6, 10 and 11.')
import json
g=json.loads((D/'4.3-evidence-order/gaussian/05/summary.json').read_text())
summary={(r['memory'],r['N'],r['alpha']):r for r in g['final']}
for name in ['table-snapshot.tex','table-snapshot-main.tex']:
    main=name.endswith('main.tex')
    for i,line in enumerate(lines(name)):
        k=i if main else i//4
        alpha=.7 if main else [.5,.7,.9,1][i%4]
        m=['linear','gru','lstm'][k%3]
        r=summary[m,8 if k<3 else 16,alpha]
        vals=[100*r['raw_acc'][0],100*r['slice_acc'][0]]
        if not main: vals.extend([100*r['with_outcome_acc'][0],100*r['untrained_slice_acc'][0]])
        if m=='linear': vals.append(r['reference_R'])
        vals.extend([r['ramp_R'][0],r['direct_slice_R'][0],r['slice_R'][0]])
        printed=re.findall(r'\d+\.\d+',line)
        if not main:printed=printed[1:-1]
        assert len(vals)==len(printed)
        for x,y in zip(vals,printed):
            assert abs(x-float(y))<.5001*10**(-len(y.split('.')[1])),(name,i,x,y)
print('Matched Gaussian accuracy and evidence cells in tables 4 and 15.')
