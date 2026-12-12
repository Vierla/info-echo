"""Rebuild Table 6 from the balanced replay, with the archived cache-plus-answer comparison."""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
p=pd.read_csv('recomputed/paired.csv')
l=pd.concat([pd.read_csv(root/f'results/lookback/lookback{suffix}.csv') for suffix in ('','-untrained')])
l=l[(l.clock==8)&(l.observer=='answers+keys_values')]
rows=[]
for name,label in [('archived-gru','GRU'),('tiny-jepa','JEPA-style GRU'),('tiny-bert','Attention'),('tiny-rnn','RNN')]:
    if rows: rows.append(r'\addlinespace')
    for cond in ['untrained','cleared','intact']:
        arm='forward_kl/'+cond if cond!='untrained' else cond
        q=p[(p.model==name)&(p.arm==arm)]
        assert len(q)==6
        v=q.mean(numeric_only=True)
        cache=l[l.arm==arm].observer_bits_F.mean()
        vals=[label if cond=='untrained' else '',cond,v.answer,v.state,v.both,v['adds'],4.24803525128575-v.both,
              cache if name=='tiny-bert' else '--',*v[['write1','write2','write3','write4']]]
        rows.append(' & '.join(x if isinstance(x,str) else f'{max(x,0):.3f}' for x in vals)+r' \\')
Path('recomputed/table-lookback.tex').write_text('\n'.join(rows)+'\n')
d=pd.read_csv(root/'data/from-replication/results/01_summary.csv')
lines=[]
for teacher in ['intact teacher','cleared teacher','wrong-content teacher']:
    for scale in ['uncentred','centred']:
        sub=d[(d.group==teacher)&(d.scale==scale)&(d.noise==.1)].sort_values('delay')
        assert sub.delay.tolist()==[0,1,2,4,8,16,32]
        name=teacher.split()[0].replace('wrong-content','donor') if scale=='uncentred' else ''
        lines.append(' & '.join([name,scale,*[f'{x:.3f}' for x in sub.state_bits]])+r' \\')
Path('recomputed/delay.tex').write_text('\n'.join(lines)+'\n')
