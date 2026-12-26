"""A second, more stringent composition test with equal rule applications.

For a two-operation example X -> Y -> Z, 'split' trains X -> Y and Y -> Z
on gold intermediate symbols. 'joined' optimizes X -> Z without decoding Y.
Both run the same two operations and see identical new-rule minibatches.
'partners' changes which rules are paired, while keeping their frequencies.
"""
import argparse
import copy
import time

import numpy as np
import torch

from .extended_cases import OUT, save
from .extended_rules import (Net, disjoint, score, sample, loss, exact, targets, metrics,
                             RULES, OLD, PAIRS, CHECKS)

HOME=OUT/"rules_matched"
SEEDS=(201,202,203,204,205)
ARMS=("split","joined","partners","blend")


def prepare(seed,train,dev,path):
    torch.manual_seed(seed)
    net=Net()
    if path.exists():
        r=torch.load(path,weights_only=True,map_location="cpu")
        net.load_state_dict(r["weights"])
        return net,r["steps"],r["dev"]
    g=torch.Generator().manual_seed(seed*17)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=0.)
    for step in range(1,2001):
        net.train()
        tasks=([(i,) for i in OLD],PAIRS,[(i,) for i in OLD],[(0,1),(1,0)])[step%4]
        error=loss(net,*sample(train,tasks,g,128))
        opt.zero_grad(set_to_none=True)
        error.backward()
        opt.step()
        if step%200==0:
            valid=[float(score(net,dev).all(1).float().mean()),exact(net,dev,[3]),exact(net,dev,[4])]
            if min(valid)>=.98:
                break
    torch.save(dict(weights=net.state_dict(),steps=step,dev=valid),path)
    return net,step,valid


def old_batch(train,g):
    # 16 examples of each direction of each pair. Every rule occurs 32 times.
    x=train[torch.randint(len(train),(64,),generator=g)]
    ab=torch.tensor([(0,1),(1,0),(3,4),(4,3)]).repeat_interleave(16,0).T
    cross=torch.tensor([(0,3),(3,0),(1,4),(4,1)]).repeat_interleave(16,0).T
    return x,ab,cross


def split_loss(net,x,ops):
    middle=targets(x,ops[:1])
    return loss(net,torch.cat([x,middle]),ops.reshape(1,-1))


def run(seed,train,dev,test,root=HOME,arms=ARMS):
    folder=root/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    tic=time.perf_counter()
    base,steps,val=prepare(seed,train,dev,folder/"start.pt")
    start=score(base,test)
    valid=start.all(1)
    print(seed,"pretraining",steps,"dev",val,"entry",int(valid.sum()),flush=True)
    data=[]
    raw={"initial":start.numpy()}
    for arm in arms:
        net=copy.deepcopy(base)
        g=torch.Generator().manual_seed(seed*303)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0.)
        history=[]
        for step in range(CHECKS[-1]+1):
            if step:
                net.train()
                c=loss(net,*sample(train,[(2,)],g))
                x,ab,cross=old_batch(train,g)
                if arm=="split":
                    replay=split_loss(net,x,ab)
                elif arm=="joined":
                    replay=loss(net,x,ab)
                elif arm=="partners":
                    replay=loss(net,x,cross)
                else:
                    replay=(loss(net,x[::2],ab[:,::2])+split_loss(net,x[1::2],ab[:,1::2]))*.5
                opt.zero_grad(set_to_none=True)
                (c+replay).backward()
                opt.step()
            if step not in CHECKS:
                continue
            cur=score(net,test)
            history.append(cur.numpy())
            if step==0:
                assert torch.equal(cur,start)
            record=dict(seed=seed,step=step,arm=arm,C=exact(net,test,[2]),C_dev=exact(net,dev,[2]),
                        D=exact(net,test,[3]),E=exact(net,test,[4]),initial=int(valid.sum()),
                        retained=int((valid&cur.all(1)).sum()),
                        combo_loss=int((valid&cur[:,0]&~cur[:,1]).sum()),
                        atomic_loss=int((valid&~cur[:,0]).sum()),**metrics(cur))
            if step in (0,CHECKS[-1]):
                for depth in (3,5):
                    deep=score(net,test,depth)
                    raw[f"{arm}_{step}_{depth}"]=deep.numpy()
                    record[f"depth{depth}"]=int(deep[:,1].sum())
            data.append(record)
        raw[arm]=np.stack(history)
        torch.save(net.state_dict(),folder/(arm+".pt"))
        print(seed,arm,round(record["C"],4),record["retained"],record["combo_loss"],
              "seconds",round(time.perf_counter()-tic),flush=True)
    np.savez_compressed(folder/"traces.npz",**raw)
    save(folder/"done.json",dict(seed=seed,steps=steps,validation=val,rows=data,
                                 seconds=time.perf_counter()-tic))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    # Distinct from D and from its inverse, avoiding a trivial DE identity.
    RULES[4]=torch.tensor([3,0,2,1,4])
    train,dev,test=disjoint()
    save(HOME/"setup.json",dict(rules=RULES.tolist(),checkpoints=CHECKS,arms=ARMS))
    for seed in args.seeds:
        if not (HOME/str(seed)/"done.json").exists():
            run(seed,train,dev,test)
