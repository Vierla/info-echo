"""Merge validated seed files and report the matched effects without pooling model kernels."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2,t as tdist,spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
DATA=HERE/'results'
PARTS=HERE/'measured-seeds'
CHECKS=HERE/'replay-checks'
NAMES=['archived-gru','tiny-jepa','tiny-bert','tiny-rnn']
SHORT=['Archived GRU','Tiny JEPA','Tiny BERT-style','Tiny RNN']
KEY=['series','model','seed','arm','updates','clock','port']
TESTS=['mmd2','pearson_ridge','js_kernel_mmd2','drmmd','kale']
CONF=.95
def combine(kind):
    files=sorted(PARTS.glob('*-'+kind+'.csv'))
    assert len(files)==36,(kind,len(files))
    return pd.concat([pd.read_csv(p) for p in files],ignore_index=True)

def holm(p):
    p=np.array(p);o=np.argsort(p);out=np.empty(len(p))
    out[o]=np.minimum(1.,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)))
    return out

def ci(x):
    x=np.array(x)
    assert len(x)==6
    m=x.mean(); half=tdist.ppf(.975,5)*x.std(ddof=1)/np.sqrt(6)
    return (m,m-half,m+half)

def csv(df,name):
    df.to_csv(DATA/name,index=False,float_format="%.10g")

def main():
    DATA.mkdir(exist_ok=True)
    r=combine('rounds');f=combine('fdiv')
    assert not r.duplicated(KEY).any()
    r=r.merge(f[KEY+['drmmd','drmmd_p','kale','kale_p']],on=KEY,validate='one_to_one')
    assert len(r)==17*(6*(1+20*10)+6*(1+2*10)+4*6*(1+20*10))
    assert np.isfinite(r[['joint_bits','mc_se','role0_high_JS_order0123']+TESTS]).all().all()
    assert r.joint_bits.between(-1e-9,4.248035252).all()
    assert np.abs(r.query('clock==0').joint_bits).max()<1e-10
    r.to_csv(DATA/'roundwise.csv.gz',index=False,float_format="%.10g",compression='gzip')
    # Distinct experiments sharing input seeds are never counted as additional independent seeds.
    cell=['series','model','arm','updates','port','clock']
    rej=[]
    for test in TESTS:
        cs=r.groupby(cell,sort=False)[test+'_p'].agg(['size',lambda v:-2*np.log(v).sum()]).reset_index()
        assert (cs['size']==6).all()
        cs['p_fisher']=chi2.sf(cs.iloc[:,-1],12)
        cs['holm_clocks']=cs.groupby(cell[:-1]).p_fisher.transform(holm)
        cs['test']=test
        rej.append(cs[cell+['test','p_fisher','holm_clocks']])
    evidence=pd.concat(rej,ignore_index=True)
    evidence['holm_all']=holm(evidence.p_fisher)
    csv(evidence,'kernel-evidence.csv.gz')
    corr=[]
    for (model,port),d in r.query('series=="junction" and updates==1000').groupby(['model','port']):
        for test in TESTS:
            corr.append(dict(model=model,port=port,test=test,n_cells_with_seed=len(d),spearman_r=
                  spearmanr(d['role0_high_JS_order0123'],d[test]).statistic))
    csv(pd.DataFrame(corr),'kernel-calibration.csv')
    geom=combine('alignment');csv(geom,'checkpoint-alignment.csv.gz')
    terminal=combine('terminal');sampled=combine('sampled')
    csv(terminal,'terminal-kernels.csv');csv(sampled,'sampled-output.csv')
    assert len(sampled)==(4*10+2*10)*6*4
    assert sampled.sampled_prefix_bits.between(-1e-8,4.248035252).all()
    assert (sampled.groupby(['series','model','arm','seed']).sampled_prefix_bits.diff().dropna()>=-1e-9).all()
    j=r.query('series=="junction" and updates>0')
    k=['model','seed','arm','updates']
    state=j.query('port=="state" and clock==8')[k+['joint_bits']].rename(columns={'joint_bits':'state'})
    ans=j.query('port=="greedy_prefix" and clock==12')[k+['joint_bits']].rename(columns={'joint_bits':'answer'})
    paired=state.merge(ans,on=k,validate='one_to_one')
    end=pd.read_csv(CHECKS/'endpoint-noise.csv').query('ruler=="prepared" and eta==.1')
    end=end.rename(columns={'state_bits':'precise_state'})
    ep=paired.query('updates==1000').merge(end[['model','seed','arm','precise_state','mc_se']],on=k[:3])
    ep=ep.merge(sampled.query('series=="junction" and query==4')[['model','seed','arm','sampled_prefix_bits']],on=k[:3])
    ep['gap']=ep.precise_state-ep.answer
    base=pd.read_csv(CHECKS/'network-controls.csv').query('arm=="untrained" and clock==8 and port=="state"')
    ep=ep.merge(base[['model','seed','joint_bits']].rename(columns={'joint_bits':'random_state'}),on=['model','seed'])
    ep['state_minus_random']=ep.precise_state-ep.random_state
    csv(ep,'endpoint-seeds.csv')
    summaries=[]
    for (m,a),group in ep.groupby(['model','arm']):
        row=dict(model=m,arm=a,positive_seed_gaps=int((group.gap>0).sum()))
        for field in ['precise_state','answer','sampled_prefix_bits','gap','state_minus_random']:
            for suffix,value in zip(['','_lo','_hi'],ci(group[field])):row[field+suffix]=value
        summaries.append(row)
    summary=pd.DataFrame(summaries)
    csv(summary,'endpoint-summary.csv')
    paired['gap']=paired.state-paired.answer
    across=paired.groupby(['model','arm','updates']).gap.agg(['mean','min','max']).reset_index()
    csv(across,'training-gap.csv')
    controls=pd.read_csv(CHECKS/'teacher-ports.csv')
    assert len(controls)==4*6*2*17
    assert abs(controls.query('teacher=="cleared" and clock>=5').joint_bits).max()<1e-9
    for file in ['normal-channel','pole-channel','network-controls','teacher-ports','preparation','endpoint-noise','stable-worlds']:
        source=pd.read_csv(CHECKS/(file+'.csv'));csv(source,file+'.csv')
    # Same seed/arm only: verify all Gram-of-Grams are symmetric PSD on the nonconstant systems.
    bank=HERE/'same-run-kernels';files=list(bank.glob('*.npz'))
    assert len(files)==36
    min_eig=0;count=0
    for file in files:
        with np.load(file) as z:
            assert len(z.files)==50
            for key in z.files:
                if 'gram_of_grams' in key:
                    count+=1
                    a=z[key];ok=np.isfinite(np.diag(a));a=a[np.ix_(ok,ok)]
                    assert np.max(abs(a-a.T))<1e-5
                    min_eig=min(min_eig,float(np.linalg.eigvalsh(a).min()))
    assert min_eig>=-2e-5
    verification=json.loads((CHECKS/'verification.json').read_text())
    verification.update(student_port_cells=len(r),kernel_tests=len(r)*len(TESTS),
                        test_families=TESTS,teacher_port_cells=len(controls),seed_level_endpoints=len(ep),
                        same_run_branches=len(terminal),gram_of_grams_count=count,worst_float32_gram_eigenvalue=min_eig,
                        gaussian_endpoint_largest_mc_se=end.mc_se.max(),minimum_clean_history_ceiling=4.248035251285749)
    (DATA/'verification.json').write_text(json.dumps(verification,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(11,6.8),sharex=True,sharey=True,layout='constrained')
    colors={'intact':'#116b77','cleared':'#ad4328'}
    for ax,name,title in zip(axes.flat,NAMES,SHORT):
        for cond in ['intact','cleared']:
            grp=j[(j.model==name)&(j.updates==1000)&(j.arm=='forward_kl/'+cond)]
            for port,style in [('state','-'),('greedy_prefix','--')]:
                line=grp[grp.port==port].groupby('clock').joint_bits.agg(['mean','std'])
                x=line.index.to_numpy(); y=line['mean'].to_numpy();e=tdist.ppf(.975,5)*line['std'].to_numpy()/np.sqrt(6)
                ax.plot(x,y,linestyle=style,color=colors[cond],lw=2,marker='o' if port=='greedy_prefix' else None,ms=3,
                        label=f'{cond} teacher · '+('state' if port=='state' else 'answers'))
                ax.fill_between(x,y-e,y+e,color=colors[cond],alpha=.09)
        ax.axvline(4.5,color='.7',lw=.7);ax.axvline(8.5,color='.7',lw=.7)
        ax.set_title(title,loc='left');ax.set_xticks([0,1,4,5,8,9,12],['pre','W1','W4','B1','B4','Q1','Q4'])
        ax.set_ylim(-.12,4.53);ax.spines[['top','right']].set_visible(False)
    for ax in axes[:,0]:ax.set_ylabel('Clean history information (bits)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.suptitle('History recoverability after 1,000 forward-KL updates',fontsize=15)
    fig.savefig(DATA/'roundwise-channel.png',dpi=180);plt.close(fig)
    print(json.dumps({k:verification[k] for k in ['student_port_cells','kernel_tests','same_run_branches','teacher_port_cells','gaussian_endpoint_largest_mc_se']}))
if __name__=='__main__':main()
