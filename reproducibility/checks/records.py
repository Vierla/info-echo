"""Independent checks on stored observations, without retraining."""
from pathlib import Path
import pandas as pd, numpy as np, json
from scipy.stats import beta,t,chi2
from scipy.special import xlogy
root=Path(__file__).resolve().parents[1]
D=root/'data'
M=D/'4.1-main'
G=D/'4.3-evidence-order/gaussian'
def ci(x):
    return np.round([x.mean(),*t.interval(.95,len(x)-1,loc=x.mean(),scale=x.sem())],6)
def h(p):return -(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2)
ceil=8*(1-h(.1))
e=pd.read_csv(M/'endpoint-seeds.csv')
ids=['model','arm','seed']
assert len(e)==240 and not e.duplicated(ids).any() and not e.isna().any().any()
r=pd.read_csv(M/'roundwise.csv.gz')
assert len(r)==104652 and not r.duplicated(ids+['updates','clock','port','series']).any()
assert r.joint_bits.between(-1e-8,ceil+1e-8).all()
print('max SE endpoint, series, final',e.mc_se.max(),r.mc_se.max(),r[r.updates==1000].mc_se.max())
c=e[e.arm.str.endswith('/cleared')&~e.arm.str.startswith('state_match')]
scales=pd.read_json(root/'results/rref/r_allobj.json')
z=c.merge(scales,on=ids,validate='1:1')
assert len(z)==96
for col in ['precise_state','bits_R','bits_C']:
    print('minimum gap',col,(z[col]-z.answer).min())
    assert (z[col]>z.answer).all()
p=pd.read_csv('recomputed/paired.csv')
print('balanced forward KL')
print(p[p.arm.str.startswith('forward_kl')|p.arm.eq('untrained')].groupby(['model','arm']).mean().iloc[:,2:11].round(4))
x=p[p.arm.str.endswith('/cleared')]
print('minimum repeated estimate',x.filter(regex=r'adds\d').min().min(),'smallest mean and SE',x.loc[x['adds'].idxmin(),['adds','se']].values)
for k,q in x.groupby(['model','arm']):
    if k[0]=='archived-gru': print(k,ci(q['adds']),ci(q.legacy))
print('range of SE',x.se.min(),x.se.max())
f=pd.read_csv('recomputed/fixed.csv').query('step==1000')
assert f.query('row in ["C1","C2"]').greedy_table_exact.sum()==12
assert f.query('row in ["C3","C4"]').greedy_table_exact.sum()==0
print('fixed contrast',ci((f.nll_complement-f.nll_own)[f.row.isin(['C1','C2'])].groupby(f.seed).mean()))
b=D/'4.2-buildup/frozen-160'
a=pd.read_csv(b/'channel/per_age_bits.csv')
m=pd.read_csv(b/'tagged-r1-analysis/identification_all_conditions.csv')
assert len(a)==160 and np.allclose(a.noiseless_reset,2) and np.isclose(a.noiseless_memory,8).sum()==140
assert np.isclose(a.noiseless_memory,4.061278).sum()==20
assert len(m)==960 and (m.observed>m.write_reset).all()
print('frozen',len(a),len(m))
L=G.parent/'reset-schedules/r2-cloud-20261115'
d=pd.read_csv(L/'transmission.csv')
refs=pd.read_csv(L/'reference-transmission.csv').assign(family='reference',qualification_passed=True)
assert d.observed_bits.notna().all() and (d.prediction_accepted.isna()==d.family.eq('gru')).all()
recovery=json.loads((root/'provenance/recovered-gru-switching.json').read_text())
for v in d[d.family=='gru'].itertuples():
    a=recovery['by_seed'][str(v.seed)]['periods']['inf' if np.isinf(v.period) else str(int(v.period))]
    assert abs(a['info_observed'][v.scenario]['bits']-v.observed_bits)<1e-10
d=pd.concat([d,refs],ignore_index=True)
print('qualification',d.groupby('family').qualification_passed.mean())
sel=d[d.scenario.str.match(r'S[12]/amp1.0/d(0|8)/sigma0.1$')].copy()
# A write i survives iff no reset occurs in the following 4-i+d steps.
sel['budget']=[sum(max(0,1-(i+int(v.scenario.split('/')[2][1:]))/v.period) for i in range(4))*(2 if v.scenario.startswith('S1') else 2.5) for v in sel.itertuples()]
sel['err']=abs(sel.observed_bits-sel.budget)
print('reset nonzero',sel[sel.budget>0].groupby('family').err.agg(['mean','max','size']))
print('qualified GRU',sel.query('budget>0 and family=="gru" and qualification_passed').err.mean())
g=pd.DataFrame(json.loads(l) for l in open(G/'05-slice-everywhere-run2/rows.jsonl'))
keys=['N','memory','alpha','k','view','target']
assert len(g)==25920 and not g.duplicated(keys+['seed']).any() and g.groupby(keys).size().eq(10).all()
q=g.query('view=="slice" and target=="FEAT" and memory=="linear" and N==16 and k>1').groupby(['alpha','k']).mean(numeric_only=True)
def evidence(alpha,k):
    weights=alpha**np.arange(k-1)
    return 1+weights.sum()**2/(weights@weights)
pred=np.array([evidence(a,k) for a,k in q.index])
assert np.allclose(pred,q.reference_R)
print('linear 60 cells',abs(q.direct_R_y-pred).mean())
g8=g.query('view=="slice" and target=="FEAT" and memory=="linear" and N==8 and k==8 and alpha==.7')
print('N=8',evidence(.7,8),g8.direct_R_y.mean(),g8.R_y.mean())
u=pd.read_csv(G/'channel-reanalysis-20261114/historical_fact_information_bounds.csv')
assert len(u)==2640
lower=beta.ppf(.05/len(u),u.correct,u.n_test-u.correct+1)
assert np.allclose(lower,u.accuracy_lower) and np.allclose(1-h(np.maximum(lower,.5)),u.information_lower_bits)
print('fact sums',u.query('alpha==.7 and N==8').groupby('memory').information_lower_bits.sum()/10)
k=pd.read_csv(D/'4.4-controls/all-bit-channels.csv.gz')
k=k[(k.series=='junction')&(k.updates>0)]
by=['model','arm','updates']
ratio=k.query('clock==12 and port=="greedy_prefix"').groupby(by).JS_bits.mean()/k.query('clock==8 and port=="state"').groupby(by).JS_bits.mean()
fac=pd.read_csv(root/'results/kernel-law/contraction.csv').set_index(by).sort_index()
assert len(fac)==800 and np.allclose(ratio,fac.JS_bits)
for frame in (fac,fac[fac.index.get_level_values('arm').str.endswith('cleared')]):
    print('calibration',frame.corr(method='spearman').JS_bits.iloc[1:6].round(4).tolist())
for model,v in k.query('updates==1000 and arm=="forward_kl/cleared" and port=="state"').groupby('model'):
    stat=v.groupby(['clock','bit']).MMD2_p.agg(lambda x:-2*np.log(x).sum())
    assert len(stat)==104
    p=pd.Series(chi2.sf(stat,12),index=stat.index).sort_values()
    holm=(p*np.arange(104,0,-1)).cummax()
    print('MMD',model,(holm<.05).groupby(level=0).sum().loc[[4,8]].tolist())
print('four further families')
xx=pd.read_csv(next((D/'from-replication/out').glob('*/*.csv')))
print(xx.groupby(['family','arm'])[['state_bits_noisy','state_bits_noisy_centred','answer_bits_exact']].mean().round(4).to_string())
assert np.isclose(sel.query('budget>0 and family=="gru"').err.mean(),.01223,atol=.000005)
assert np.isclose(g8.R_y.mean(),5.274347,atol=1e-6)
assert np.isclose(fac.JS_bits.corr(fac.ridge_Pearson_bits,method='spearman'),.9444,atol=.00005)
assert abs(x.filter(regex=r'adds\d').min().min()-.0115455)<1e-6
prefix=pd.read_csv('recomputed/prefix.csv')
assert len(prefix)==4*6*24*3
assert np.allclose(prefix[prefix.model=='archived-gru'].groupby('query').bits.mean(),[.005329,.003188,.001594],atol=1e-6)
import hashlib
assert hashlib.sha256((root/'experiment/roundwise/inputs/raw/tagged-students-dense/checkpoints/students-step1000.pt').read_bytes()).hexdigest()==json.loads((root/'provenance/fixed-summary.json').read_text())['inputs']['students_step1000_sha256']
for stem in ['paired','fixed','prefix','imprint','endpoint-bounded']:
    original=pd.read_csv(root/'reference'/f'{stem}.csv')
    actual=pd.read_csv(Path('recomputed')/f'{stem}.csv')
    pd.testing.assert_frame_equal(original,actual,atol=1e-6,rtol=1e-6)
print('Matched all five numerical reference files.')
