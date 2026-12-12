"""Five paired junction objectives on four architectures. No hardware or cloud data used."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import math
from pathlib import Path

from channel import *
from evaluate import save

import torch.nn.functional as F
from torch import nn

OUT=Path(__file__).resolve().parents[2]/"data/4.1-main"
MODELS=("archived-gru","tiny-jepa","tiny-bert","tiny-rnn")
METHODS=("forward_kl","reverse_kl","js","sampled_teacher","state_match")
ARMS=tuple((method,teacher) for method in METHODS for teacher in ("intact","cleared"))
WIDTH={"archived-gru":32,"tiny-jepa":16,"tiny-bert":16,"tiny-rnn":16}
STEPS=1000
BATCH=128


class Reader(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name=name
        h=WIDTH[name]
        if name=="tiny-bert":
            # One encoder block. Triangular masking makes the last row at each prefix equal to
            # that read in a separate bidirectional one-block encoder on the visible prefix.
            self.input=nn.Linear(32,h)
            self.position=nn.Parameter(torch.randn(12,h)*.02)
            self.qkv=nn.Linear(h,3*h)
            self.attn_out=nn.Linear(h,h)
            self.norm1=nn.LayerNorm(h)
            self.norm2=nn.LayerNorm(h)
            self.ff=nn.Sequential(nn.Linear(h,2*h),nn.GELU(),nn.Linear(2*h,h))
        elif name=="tiny-rnn":
            self.body=nn.RNN(32,h,batch_first=True)
        else:
            self.body=nn.GRU(32,h,batch_first=True)
        self.read=nn.Linear(h,4)

    def forward(self,f,clear=False):
        x=f @ E.T
        B,L,_=x.shape
        if self.name=="tiny-bert":
            x=self.input(x)+self.position[:L]
            q,k,v=self.qkv(x).reshape(B,L,3,2,-1).permute(2,0,3,1,4).unbind(0)
            if clear:
                a=v
            else:
                a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            x=self.norm1(x+self.attn_out(a.transpose(1,2).reshape(B,L,-1)))
            h=self.norm2(x+self.ff(x))
        elif clear:
            h=self.body(x.reshape(B*L,1,32))[0].reshape(B,L,-1)
        else:
            h=self.body(x)[0]
        return h,self.read(h)


def from_public(net,s):
    with torch.no_grad():
        for key,param,bias in [("Wi",net.body.weight_ih_l0,net.body.bias_ih_l0),
                               ("Wh",net.body.weight_hh_l0,net.body.bias_hh_l0),
                               ("Wo",net.read.weight,net.read.bias)]:
            param.copy_(s[key][:-1].T);bias.copy_(s[key][-1])


def folder(name,seed):
    return OUT/"junction-checkpoints"/name/f"seed{seed}"


def prepare(name,seed,role,out):
    torch.manual_seed(T.stream(seed,f"junction/{name}/{role}")%(2**31))
    net=Reader(name)
    if name in ("archived-gru","tiny-jepa"):
        base=RAW if name=="archived-gru" else OUT/"jepa-checkpoints"/f"seed{seed}"
        from_public(net,torch.load(base/f"{role}-seed{seed}.pt",weights_only=True))
    else:
        # Same task preparation and named data streams as the public protocol.
        gen=T.gen(seed,f"pretrain/{role}/data")
        clean,order=T.draw(gen,2000*BATCH)
        flips=T.flips_of(gen,(2000*BATCH,)) & (torch.rand(2000*BATCH,generator=gen)<.5)[:,None,None]
        corrupt=torch.rand(2000*BATCH,generator=gen)<.5
        prefix=torch.where(corrupt[:,None],torch.randint(4,(2000*BATCH,4),generator=gen),clean)
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        for i in range(2000):
            sl=slice(i*BATCH,(i+1)*BATCH)
            fields=T.episode_fields(clean[sl],order[sl],4*(i%2),prefix[sl],flips[sl])
            logits=net(fields)[1][:,-4:]
            loss=F.cross_entropy(logits.reshape(-1,4),clean[sl].reshape(-1))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        torch.save(net.state_dict(),out/f"prepared-{role}.pt")
    return net


@torch.no_grad()
def native_prefix(net,pre,u=None):
    n=pre.shape[0]
    prefix=torch.zeros(n,4,dtype=torch.long)
    for j in range(4):
        fields=torch.cat((pre,T.query_fields(prefix)[:,:j+1]),dim=1)
        p=net(fields)[1][:,-1].softmax(-1)
        prefix[:,j]=p.argmax(-1) if u is None else (p.cumsum(-1)<u[:,j,None]).sum(-1).clamp_max(3)
    return prefix


def objective(method,states,logits,teacher_states,teacher_logp,teacher_sample):
    if method=="state_match":
        # Direct mean squared pre-query latent matching, no answer labels or head loss.
        return F.mse_loss(states[:,7],teacher_states[:,7])
    x=logits[:,-4:].log_softmax(-1)
    if method=="sampled_teacher":
        return -x.gather(-1,teacher_sample[...,None]).squeeze(-1).sum(-1).mean()
    if method=="forward_kl": d=teacher_logp.exp()*(teacher_logp-x)
    if method=="reverse_kl": d=x.exp()*(x-teacher_logp)
    if method=="js":
        mix=torch.logaddexp(x,teacher_logp)-math.log(2)
        d=.5*(x.exp()*(x-mix)+teacher_logp.exp()*(teacher_logp-mix))
    return d.sum((-1,-2)).mean()


def adapt(task):
    name,seed=task
    torch.use_deterministic_algorithms(True)
    out=folder(name,seed);out.mkdir(parents=True,exist_ok=True)
    base=prepare(name,seed,"receiver",out);teacher=prepare(name,seed,"teacher",out)
    models=[deepcopy(base) for arm in ARMS]
    opt=torch.optim.Adam([p for m in models for p in m.parameters()],lr=.001)
    clean,orders=T.draw(T.gen(seed,"adapt/bank"),8192)
    inds=torch.randint(8192,(STEPS,BATCH),generator=T.gen(seed,"adapt/schedule"))
    flips=T.flips_of(T.gen(seed,"adapt/bsc"),(STEPS,BATCH))
    replay_u=torch.rand(STEPS,BATCH,4,generator=T.gen(seed,"adapt/uniforms"))
    hard_u=torch.rand(STEPS,BATCH,4,generator=T.gen(seed,"junction/hard_teacher"))
    trace=[]
    for i in range(STEPS):
        ix=inds[i];f,order=clean[ix],orders[ix]
        w=T.write_fields(f,order,flips[i])
        pre=torch.cat((w,T.blank_fields((BATCH,),4)),1)
        with torch.no_grad():
            pfx=native_prefix(base,pre,replay_u[i])
            clean_fields=T.episode_fields(f,order,4,pfx)
            targets={}
            for cond in ("intact","cleared"):
                ht,lt=teacher(clean_fields,clear=(cond=="cleared"));lp=lt[:,-4:].log_softmax(-1)
                sampled=(lp.exp().cumsum(-1)<hard_u[i,:,:,None]).sum(-1).clamp_max(3)
                targets[cond]=(ht,lp,sampled)
        fields=torch.cat([pre,T.query_fields(pfx)],1)
        opt.zero_grad(set_to_none=True)
        losses=[]
        for net,(method,cond) in zip(models,ARMS):
            h,l=net(fields)
            loss=objective(method,h,l,*targets[cond])
            loss.backward()
            losses.append(loss.detach())
        opt.step()
        if (i+1)%50==0:
            assert torch.isfinite(torch.stack(losses)).all()
            trace.append([i+1,*[float(x) for x in losses]])
            torch.save([m.state_dict() for m in models],out/f"step-{i+1}.pt")
    (out/"training.json").write_text(json.dumps(dict(arms=ARMS,loss_trace=trace,
        parameter_count=sum(p.numel() for p in base.parameters()),preparation_steps=2000,
        adaptation_steps=STEPS,batch=BATCH,seed=seed)))
    return task


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=8)
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS);args=p.parse_args()
    tasks=[(m,s) for s in range(6) for m in args.models]
    with ProcessPoolExecutor(args.workers) as pool:
        for task in pool.map(adapt,tasks,chunksize=1):print("trained",task,flush=True)
