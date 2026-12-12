import argparse
from collections import defaultdict
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from channel import *
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
BIT_COLS = [f"role{r}_{b}_JS_bits" for r in range(4) for b in ("high", "low")]


def center_gram(x):
    K=np.exp(-cdist(x,x,"sqeuclidean") / max(2*np.median(pdist(x,"sqeuclidean")),1e-15))
    return center(K)


def center(K):
    return K-K.mean(0)-K.mean(1)[:,None]+K.mean()


def alignment(K,L):
    denom=np.linalg.norm(K)*np.linalg.norm(L)
    return np.nan if denom<1e-12 else np.sum(K*L)/denom


def measure(ports, sigma, name, seed, arm, step, detailed):
    rec, slow, geom = [], [], []
    grams=[]
    for t,(mu,code) in enumerate(ports):
        key=(name,seed,arm,step,t)
        base=dict(model=name,seed=seed,arm=arm,updates=step,clock=t,event=CLOCKS[t],sigma=sigma)
        total,se,bits=noisy_information(mu,sigma,key,64 if detailed else 12)
        row=dict(base,port="state",joint_bits=total,mc_se=se,**dict(zip(BIT_COLS,bits)))
        row.update(permtests(mu[0],sigma,key))
        rec.append(row)
        if detailed:
            grams.append(center_gram(mu[0]))
            slow.append(dict(base,port="state",**original_tests(mu[0],sigma,key)))
        if code is not None:
            total,bits=exact_output(code)
            answer=dict(base,port="greedy_prefix",joint_bits=total,mc_se=0.,**dict(zip(BIT_COLS,bits)))
            answer.update(permtests(code[0],0,key,True))
            rec.append(answer)
            if detailed:
                slow.append(dict(base,port="greedy_prefix",**original_tests(code[0],0,key,categorical=True)))
                if t==12:
                    Y=center((code[0,:,None]==code[0,None,:]).astype(float))
                    # Only write/blank Grams enter the predictor. All queries are held out in time.
                    prior=np.mean(grams[1:9],axis=0)
                    geom.append(dict(base,order="0123",state_cka=alignment(prior,grams[-1]),
                                     output_cka=alignment(prior,Y),last_blank_output_cka=alignment(grams[8],Y)))
    return rec,slow,geom


@lru_cache(maxsize=8)
def base_sigma(seed):
    h=list(gru_ports(student(seed,'F1',0)))[8][0]
    return .1*float(np.sqrt(np.mean(h.astype(float)**2)))


def gru_job(task):
    seed,arm,step=task
    return measure(gru_ports(student(seed,arm,step)),base_sigma(seed),"GRU",seed,arm,step,step in (0,1000))


def save(filename,rows):
    if not rows:return
    # Seed shards have explicit subpaths. Preliminary replay and control outputs stay together.
    final=OUT/filename if "/" in filename else OUT/"replay-checks"/filename
    final.parent.mkdir(exist_ok=True,parents=True)
    tmp=final.with_suffix(".tmp")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(final)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    tasks=[(s,"initial",0) for s in range(6)]
    tasks += [(s,a,t) for t in [1000]+list(range(50,1000,50)) for s in range(6) for a in T.FRESH]
    results=[[],[],[]]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,batch in enumerate(pool.map(gru_job,tasks,chunksize=1),1):
            for dst,rows in zip(results,batch):dst.extend(rows)
            if i in (6,66) or i%120==0 or i==len(tasks):
                print(i,len(tasks),flush=True)
                for suffix,rows in zip(["rounds","fdiv","alignment"],results):save("gru-"+suffix+".csv",rows)
if __name__=="__main__":main()
