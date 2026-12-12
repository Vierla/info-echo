"""Masked joint-embedding preparation plugged into the original tagged-channel campaign, CPU only."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from evaluate import *

WIDTH=16
PRETRAIN=2000
ADAPT=1000
BATCH=128
MODELS=OUT/"jepa-checkpoints"
CLASSES=torch.arange(4)
import torch.nn.functional as F


def masked_prediction(net, target, predict, writes, clean, positions, components):
    """Hide one bipolar component of one write. Predict its clean single-event EMA encoding."""
    rows=torch.arange(writes.shape[1])
    masked=writes.clone()
    masked[:,rows,positions,4+components]=0
    chosen=clean[:,rows,positions]
    h,_=net.run(T.port(masked,E))
    query=torch.cat([h, chosen[..., :4], torch.ones_like(h[...,:1])],-1)
    pred=torch.bmm(query,predict)
    with torch.no_grad():
        gold,_=target.run(T.port(chosen[:,:,None,:],E))
    return F.normalize(pred,dim=-1),F.normalize(gold,dim=-1),chosen


def prepare(seeds, steps, batch, embedding, dev, timing, folder):
    seed,=seeds
    names=[(seed,"receiver"),(seed,"teacher")]
    net=T.Nets.init([T.stream(seed,f"init/{role}")%(2**31) for _,role in names],"cpu")
    target=net.clone()
    predict=torch.randn(2,WIDTH+5,WIDTH,generator=T.gen(seed,"jepa/predict"))/np.sqrt(WIDTH)
    params=net.params()+[predict]
    for p in params:p.requires_grad_(True)
    opt=torch.optim.Adam(params,lr=.001)
    data=[]
    for _,role in names:
        gen=T.gen(seed,f"pretrain/{role}/data")
        clean,order=T.draw(gen,steps*batch)
        flip=T.flips_of(gen,(steps*batch,)) & (torch.rand(steps*batch,generator=gen)<.5)[:,None,None]
        corrupt=torch.rand(steps*batch,generator=gen)<.5
        prefix=torch.where(corrupt[:,None],torch.randint(4,(steps*batch,4),generator=gen),clean)
        data.append([x.reshape(steps,batch,*x.shape[1:]) for x in (clean,order,flip,prefix)])
    data=[torch.stack(x,dim=1) for x in zip(*data)]
    gen=T.gen(seed,"jepa/mask")
    diag=[]
    for i in range(steps):
        clean,order,flip,prefix=[x[i] for x in data]
        writes=T.write_fields(clean,order,flip)
        q=T.query_fields(prefix)
        d=0 if i%2==0 else 4
        fields=torch.cat([writes,T.blank_fields(clean.shape[:-1],d),q],-2)
        logp=T.answer_logp(net,fields,E)
        ce=-logp.gather(-1,clean[...,None]).mean(dim=(1,2,3))
        pos=torch.randint(4,(batch,),generator=gen)
        comp=torch.randint(2,(batch,),generator=gen)
        pred,gold,_=masked_prediction(net,target,predict,writes,T.write_fields(clean,order),pos,comp)
        latent=((pred-gold)**2).sum(-1).mean(-1)
        loss=ce+.25*latent
        opt.zero_grad(set_to_none=True);loss.sum().backward();opt.step()
        with torch.no_grad():
            for a,b in zip(target.params(),net.params()):a.lerp_(b,.01)
        diag.append(loss.detach())
    for p in params:p.requires_grad_(False)
    torch.save(dict(predict=predict,target=[target.state(0),target.state(1)]),folder/"latent-predictor.pt")
    # Held-out payload variation within the same role and public order gives a noncollapse check.
    with torch.no_grad():
        f=torch.tensor(TABLE)[None].expand(2,-1,-1)
        order=torch.tensor([0,1,2,3]).expand_as(f)
        clean=T.write_fields(f,order)
        z=torch.zeros(256,dtype=torch.long)
        pred,gold,_=masked_prediction(net,target,predict,clean,clean,z,z)
        # Flip the *visible* low bit, keep the masked high bit and role fixed.
        donor=torch.arange(256)^64
        metrics=dict(correct_cos=(pred*gold).sum(-1).mean(-1).tolist(),
                     flipped_visible_cos=(pred*gold[:,donor]).sum(-1).mean(-1).tolist(),
                     target_sd_across_tables=gold.std(1).mean(-1).tolist())
        (folder/"latent-check.json").write_text(json.dumps(metrics))
    return net,names,torch.stack(diag)


def train(seed):
    T.H=WIDTH
    folder=MODELS/f"seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(device="cpu",seed_start=seed,seeds=1,pretrain_steps=PRETRAIN,
                         adapt_steps=ADAPT,batch=BATCH,bank=8192,eval=8192)
    # This process owns its import. Source files and public checkpoints are opened only for reading.
    T.pretrain=partial(prepare,folder=folder)
    with TemporaryDirectory(dir=folder) as scratch:
        tmp=Path(scratch)
        with (folder/"campaign.jsonl").open("w") as f:
            T.run(args,tmp,lambda row:f.write(json.dumps(row,allow_nan=False)+"\n"))
        for file in (tmp/"checkpoints").iterdir():shutil.move(file,folder/file.name)
        shutil.move(tmp/"timing.json",folder/"timing.json")
    return seed


def load_net(seed,arm,step):
    T.H=WIDTH
    folder=MODELS/f"seed{seed}"
    if step==0:
        state=torch.load(folder/f"receiver-seed{seed}.pt",weights_only=True)
    else:
        ck=torch.load(folder/f"students-step{step}.pt",weights_only=True)
        state=ck['fresh'][ck['fresh_slots'].index((0,arm))]
    return T.Nets.stack([state],"cpu")


def evaluated(seed):
    base=load_net(seed,"initial",0)
    sigma=.1*float(np.sqrt(np.mean(list(gru_ports(base))[8][0].astype(float)**2)))
    results=[[],[],[]]
    for step,arms in [(0,["initial"]),(500,T.FRESH),(1000,T.FRESH)]:
        for arm in arms:
            net=load_net(seed,arm,step)
            for dest, batch in zip(results,measure(gru_ports(net),sigma,'tiny-JEPA',seed,arm,step,True)):
                dest.extend(batch)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["train","evaluate"]);p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.phase=="train":
            for seed in pool.map(train,range(6)):print("trained seed",seed,flush=True)
        else:
            results=[[],[],[]]
            for batch in pool.map(evaluated,range(6)):
                for dst,rows in zip(results,batch):dst.extend(rows)
            for suffix,rows in zip(["rounds","fdiv","alignment"],results):save("jepa-"+suffix+".csv",rows)
