"""Validate all bit/port/clock keys, then stream a single result file and adjusted tests."""
from pathlib import Path
import gzip
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from report import DATA,PARTS,KEY,holm

def main():
    files=sorted(PARTS.glob('*-allbits.csv.gz'))
    assert len(files)==36
    result=DATA/'all-bit-channels.csv.gz'
    tmp=result.with_suffix('.tmp')
    keys=KEY+['bit']
    primary=pd.read_csv(DATA/'roundwise.csv.gz',usecols=KEY).set_index(KEY)
    total=0;null_js=0.;null_mmd=0.;tables=[]
    pcols=['MMD2_p','ridge_Pearson_p','JS_kernel_MMD2_p','drmmd_p','kale_p']
    with gzip.open(tmp,'wt') as out:
        for f in files:
            r=pd.read_csv(f)
            assert not r.duplicated(keys).any() and r.groupby(KEY).size().eq(8).all()
            assert r.set_index(KEY).index.isin(primary.index).all()
            assert np.isfinite(r[pcols]).all().all() and r[pcols].gt(0).all().all() and r[pcols].le(1).all().all()
            assert r.JS_bits.between(-1e-9,.531004407).all()
            assert r['population_RBF_or_delta_MMD2'].min()>-1e-9
            not_written=r[(r.clock<=4)&(r.bit>=2*r.clock)]
            null_js=max(null_js,not_written.JS_bits.abs().max())
            null_mmd=max(null_mmd,not_written.population_RBF_or_delta_MMD2.abs().max())
            tables.append(r[keys+pcols])
            r.to_csv(out,index=False,header=(total==0),float_format='%.11g');total+=len(r)
    assert total==8*len(primary) and null_js<1e-9 and null_mmd<1e-9
    tmp.replace(result)
    cols=[x for x in keys if x!='seed']
    p=pd.concat(tables,ignore_index=True)
    assert p.groupby(cols).size().eq(6).all()
    p[pcols]=-2*np.log(p[pcols])
    z=p.groupby(cols,sort=False)[pcols].sum().reset_index()
    out=[]
    for col in pcols:
        v=z[cols].copy();v['test']=col[:-2];v['p_fisher']=chi2.sf(z[col],12)
        v['holm_clock_bit']=v.groupby(['series','model','arm','updates','port']).p_fisher.transform(holm)
        out.append(v)
    q=pd.concat(out,ignore_index=True)
    q['holm_all']=holm(q.p_fisher)
    q.to_csv(DATA/'all-bit-kernel-evidence.csv.gz',index=False,float_format='%.10g')
    receipt=DATA/'all-bit-verification.json'
    receipt.write_text(json.dumps(dict(rows=total,kernel_tests=5*total,number_of_sources=len(files),
        max_unwritten_js_bits=null_js,max_unwritten_population_mmd2=null_mmd,
        output_sha256=hashlib.sha256(result.read_bytes()).hexdigest()),indent=2))
    print(receipt.read_text(),flush=True)
if __name__=='__main__':main()
