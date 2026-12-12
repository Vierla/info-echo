"""Independent finite-channel sanity checks, archive joins, and seed-level controls."""
from sweep import *
import hashlib


@torch.no_grad()
def run():
    refs=pd.read_csv(ROOT/"data/results/16_dynamics_seed.csv")
    audits=[]
    for s in range(6):
        old=student(s,"F1",1000); new=Reader('archived-gru');from_public(new,old.state(0))
        a=list(gru_ports(old));b=materialize(new)
        delta=max(float(np.max(np.abs(oldport[0]-newport[0]))) for oldport,newport in zip(a,b))
        assert delta<1e-4
        disagreements=np.count_nonzero(a[-1][1]!=b[-1][1])
        audits.append(dict(seed=s,float32_port_max_abs=delta,final_argmax_differences=int(disagreements)))
    a=pd.concat([pd.read_csv(p) for p in PARTS.glob("original-archived-gru-*-rounds.csv")])
    s=a.query('updates>0 and clock==12 and port=="greedy_prefix"').merge(refs,on=['seed','arm','updates'],validate="one_to_one")
    assert len(s)==1200 and max(abs(s.answer_bits-s.joint_bits))<.002

    # Independent canonical examples for Pearson ridge, information and the Jensen-Shannon kernel.
    full=np.tile(np.arange(256),(24,1))
    constant=full*0
    assert abs(exact_output(full)[0]-CEILING)<1e-10
    assert abs(exact_output(constant)[0])<1e-10
    assert np.max(abs(exact_output(full)[1]-CEILING/8))<1e-10
    c=permtests(np.zeros(256,int),0,('null',),True)
    assert c['mmd2_p']==c['pearson_ridge_p']==c['js_kernel_mmd2_p']==1
    # Prior label consists only of the first sign vs emitted sign (with .1 source flips).
    c=permtests(BITS[:,0],0,('positive',),True)
    assert max(c[x] for x in c if x.endswith('_p'))<=.05
    mask=pd.read_csv(OUT/'replay-checks/network-controls.csv').query('arm=="role0_high_bit_masked"')
    assert len(mask)==96 and (mask.oldest_high_JS_order0123==0.).all()
    assert abs(CEILING-4.248035251285749)<1e-10
    raw=ROOT/"raw/tagged-students/artifacts"
    fixed=[]
    for step in (0,500,1000):
        orig=torch.load(raw/f'eval-step{step}.pt',weights_only=True)
        for i,(seed,arm) in enumerate(orig['stable_slots']):
            fixed.append(dict(model="archived-gru",seed=int(seed),arm=arm,updates=step,
                              own_bits_per_tag=float(orig['stable']['nll_own_table'][i].mean()/4),
                              complement_bits_per_tag=float(orig['stable']['nll_complement_table'][i].mean()/4)))
    for p in (OUT/'jepa-checkpoints').glob('seed*/campaign.jsonl'):
        for l in p.read_text().splitlines():
            row=json.loads(l)
            if row.get('cell')=='eval_stable':
                fixed.append(dict(model="tiny-jepa",seed=row["seed"],arm=row["row"],updates=row["step"],
                                  own_bits_per_tag=row['nll_own_bits_per_tag'],
                                  complement_bits_per_tag=row['nll_complement_bits_per_tag']))
    save('stable-worlds.csv',fixed)
    # Checksum the actual frozen inputs and imported implementations, never the containing trees.
    used=list(RAW.glob('students-step*.pt'))+list(RAW.glob('receiver-seed*.pt'))
    used+=list((raw/'checkpoints').glob('teacher-seed*.pt'))+[raw/f'eval-step{t}.pt' for t in [0,500,1000]]
    # Archived independent teachers for junction.py are read from dense preparation folder.
    used+=list(RAW.glob('teacher-seed*.pt'))+[CODE/'05-tagged-channel/tagged_learning.py',CODE/'06-r2-tagged/r2_fdiv.py']
    manifest=[dict(file=str(p.relative_to(ROOT)),bytes=p.stat().st_size,
                   sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(set(used))]
    (OUT/'replay-checks/verification.json').write_text(json.dumps(dict(ceiling=CEILING,seed_replay_checks=audits,
                 public_float64_rows_compared=len(s),public_greedy_max_difference_bits=max(abs(s.answer_bits-s.joint_bits)),
                 masked_controls=len(mask),fixed_world_rows=len(fixed),torch=torch.__version__,numpy=np.__version__,
                 sources=manifest),indent=2))
if __name__=='__main__':run()
