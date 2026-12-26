"""Do two learned rules still work together? Matched new-rule exposure, unseen symbol sets."""
import argparse
import copy
import itertools
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .extended_cases import OUT, ROOT, read, save

HOME=OUT/"rules"
SEEDS=(101,102,103,104,105)
CHECKS=(0,10,20,40,60,80,120,160,240,320,400,480)
ARMS=("only","atomic","combined","mixed")
OPS=read(ROOT/"datasets/character_pilot/rules.json")
OPS.update(D=[1,2,3,4,0],E=[4,0,1,2,3])
RULES=torch.tensor([OPS[k] for k in "ABCDE"])
OLD=(0,1,3,4)
PAIRS=list(itertools.permutations(OLD,2))
AB=[(0,1),(1,0)]


def disjoint():
    groups=list(itertools.combinations(range(8),5))
    random.Random(951).shuffle(groups)
    def expand(g):
        return torch.tensor([x for s in g for x in itertools.permutations(s)])
    train,dev,test=expand(groups[:42]),expand(groups[42:48]),expand(groups[48:])
    signatures=lambda x:{tuple(sorted(row)) for row in x.tolist()}
    assert not signatures(train).intersection(signatures(dev)|signatures(test))
    assert not signatures(dev).intersection(signatures(test))
    return train,dev,test


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(8,32)
        self.position=nn.Parameter(torch.randn(5,32))
        self.op=nn.Embedding(5,32)
        block=nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True)
        self.encoder=nn.TransformerEncoder(block,2,enable_nested_tensor=False)
        self.head=nn.Linear(32,8)

    def forward(self,x,ops):
        z=self.token(x)
        for op in ops:
            z=self.encoder(z+self.position+self.op(op)[:,None,:])
        return self.head(z)


def targets(x,ops):
    for op in ops:
        x=x.gather(1,RULES[op])
    return x


def sample(pool,ops,g,n=64):
    x=pool[torch.randint(len(pool),(n,),generator=g)]
    choices=torch.tensor(ops)
    orders=choices[torch.randint(len(ops),(n,),generator=g)].T
    return x,orders


def loss(model,x,ops):
    y=targets(x,ops)
    return F.cross_entropy(model(x,ops).transpose(1,2),y)


@torch.no_grad()
def exact(model,x,op):
    ops=torch.tensor(op)[:,None].expand(-1,len(x))
    model.eval()
    return float((model(x,ops).argmax(2)==targets(x,ops)).all(1).float().mean())


@torch.no_grad()
def score(model,x,depth=2):
    """Oracle single steps, end-to-end hidden composition, and discrete re-entry."""
    model.eval()
    orders=torch.tensor([(p*((depth+1)//2))[:depth] for p in AB])
    ops=orders.repeat_interleave(len(x),0).T
    z=x.repeat(2,1)
    gold=pred=z
    singles=torch.ones(len(z),dtype=torch.bool)
    for j,op in enumerate(ops):
        nxt=gold.gather(1,RULES[op])
        out=model(gold,[op]).argmax(2)
        singles&=(out==nxt).all(1)
        pred=out if j==0 else model(pred,[op]).argmax(2)
        gold=nxt
    end=(model(z,ops).argmax(2)==gold).all(1)
    multi=(pred==gold).all(1)
    assert not (singles&~multi).any()
    return torch.stack([singles,end,multi],1)


def pretrain(seed,train,dev,path):
    torch.manual_seed(seed)
    net=Net()
    if path.exists():
        obj=torch.load(path,weights_only=True,map_location="cpu")
        net.load_state_dict(obj["weights"])
        return net,obj["steps"],obj["val"]
    g=torch.Generator().manual_seed(seed*31)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=0.)
    for step in range(1,2001):
        net.train()
        tasks=([(k,) for k in OLD], PAIRS, [(0,),(1,)], AB)[step%4]
        error=loss(net,*sample(train,tasks,g,128))
        opt.zero_grad(set_to_none=True)
        error.backward()
        opt.step()
        if step%200==0:
            val=float(score(net,dev).all(1).float().mean())
            if val>=.98:
                break
    torch.save(dict(weights=net.state_dict(),steps=step,val=val),path)
    return net,step,val


def metrics(mask):
    return dict(single=int(mask[:,0].sum()),joint=int(mask[:,1].sum()),
                discrete=int(mask[:,2].sum()),both=int(mask.all(1).sum()),
                single_only=int((mask[:,0]&~mask[:,1]).sum()),n=len(mask))


def run(seed,train,dev,test):
    folder=HOME/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    tic=time.perf_counter()
    base,initial_steps,val=pretrain(seed,train,dev,folder/"start.pt")
    base_masks={n:score(base,test,n) for n in (2,3,5)}
    valid=base_masks[2].all(1)
    initial=int(valid.sum())
    meta=dict(seed=seed,initial_steps=initial_steps,validation=val,
              base={n:metrics(v) for n,v in base_masks.items()},initial=initial,
              parameters=sum(p.numel() for p in base.parameters()))
    print(seed,"initial",initial,"dev",round(val,4),"step",initial_steps,flush=True)
    records=[]
    arrays={f"base{n}":v.numpy() for n,v in base_masks.items()}
    for arm in ARMS:
        net=copy.deepcopy(base)
        # Identical sequence of new-rule minibatches in every arm. Only rehearsal varies.
        g=torch.Generator().manual_seed(seed*117)
        extra=torch.Generator().manual_seed(seed*213)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0.)
        crossing=None
        stack=[]
        for step in range(CHECKS[-1]+1):
            if step:
                net.train()
                new=loss(net,*sample(train,[(2,)],g))
                if arm=="only":
                    error=new
                else:
                    level=arm if arm!="mixed" else ("atomic" if step%2 else "combined")
                    tasks=[(0,),(1,)] if level=="atomic" else AB
                    error=new+loss(net,*sample(train,tasks,extra))
                opt.zero_grad(set_to_none=True)
                error.backward()
                opt.step()
            if step not in CHECKS:
                continue
            c_dev=exact(net,dev,[2])
            matched=crossing is None and c_dev>=.8 and step>0
            if matched:
                crossing=step
            cur=score(net,test)
            stack.append(cur.numpy())
            if step==0:
                assert torch.equal(cur,base_masks[2])
            good=int((valid&cur.all(1)).sum())
            broken=int((valid&cur[:,0]&~cur[:,1]).sum())
            atomic=int((valid&~cur[:,0]).sum())
            assert good+broken+atomic==initial
            depth={}
            if matched or step==CHECKS[-1]:
                for n in (3,5):
                    deep=score(net,test,n)
                    depth[n]=metrics(deep)
                    arrays[f"{arm}_{step}_{n}"]=deep.numpy()
            records.append(dict(seed=seed,arm=arm,step=step,C_dev=c_dev,C_test=exact(net,test,[2]),
                old_D=exact(net,test,[3]),old_E=exact(net,test,[4]),matched=matched,
                initial=initial,retained=good,combo_loss=broken,atomic_loss=atomic,
                depth=depth,**metrics(cur)))
        arrays[arm]=np.stack(stack)
        torch.save(net.state_dict(),folder/f"{arm}.pt")
        last=records[-1]
        print(seed,arm,"C80",crossing,"C_end",round(last["C_test"],3),"kept",
              last["retained"],"combo lost",last["combo_loss"],"time",round(time.perf_counter()-tic),flush=True)
    np.savez_compressed(folder/"traces.npz",**arrays)
    save(folder/"done.json",dict(**meta,seconds=time.perf_counter()-tic,rows=records))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    train,dev,test=disjoint()
    save(HOME/"setup.json",dict(ops=OPS,checkpoints=CHECKS,
        train=train.tolist(),dev=dev.tolist(),test=test.tolist()))
    for seed in args.seeds:
        if not (HOME/str(seed)/"done.json").exists():
            run(seed,train,dev,test)
