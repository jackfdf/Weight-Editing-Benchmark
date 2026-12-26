"""Saved numerical patches versus a fixed repair procedure across model versions.

Natural version changes (new training seeds) and function-preserving channel
relabelings are separate tests. Alignment uses unlabeled support features only.
"""
import argparse
import copy
import time

import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from .extended_cases import OUT,save
from .extended_vision import (DOMAINS,ARCHS,SEEDS,HOME as VISION,raw,split,make,
                              diagnose,permute,features,add_bias,idx_for,as_csv)

HOME=OUT/"transfer"


def flatten_perm(perm, width):
    return torch.arange(width).view(len(perm),-1)[perm].flatten()


@torch.no_grad()
def reorder_model(m,permutation):
    """Relabel the last set of hidden units and compensate in the output layer."""
    other=copy.deepcopy(m)
    layers=list(other.children())
    idx=max(i for i,layer in enumerate(layers[:-1]) if isinstance(layer,(nn.Conv2d,nn.Linear)))
    prev=layers[idx]
    prev.weight.copy_(prev.weight[permutation])
    if prev.bias is not None:
        prev.bias.copy_(prev.bias[permutation])
    for bn in layers[idx+1:-1]:
        if isinstance(bn,nn.BatchNorm2d):
            for t in (bn.weight,bn.bias,bn.running_mean,bn.running_var):
                t.copy_(t[permutation])
    flat=flatten_perm(permutation,other[-1].in_features)
    other[-1].weight.copy_(other[-1].weight[:,flat])
    return other,flat


def align(source,target,num_channels):
    """Column matching from responses on the same images. Last constant column is the bias."""
    def fingerprint(x):
        a=x[:,:-1].reshape(len(x),num_channels,-1).permute(1,0,2).reshape(num_channels,-1)
        return F.normalize(a,dim=1)
    similarity=fingerprint(target)@fingerprint(source).T
    match=linear_sum_assignment(-similarity.numpy())[1]
    return flatten_perm(torch.from_numpy(match).long(),source.size(1)-1)


def transport(delta,flat):
    return torch.cat([delta[:,:-1][:,flat],delta[:,-1:]],1)


def adaptation(w,h,y):
    # Same half-strength, protected adaptation as arm D in the order experiment.
    z=torch.cat([h[4][:,:-1],h[0][:,:-1]])
    fit=torch.linalg.solve(z@z.T+10*torch.eye(len(z)),z)[:len(y)]
    delta=torch.zeros_like(w)
    delta[:,:-1]=.5*(10*F.one_hot(y,10).float()-h[4]@w.T).T@fit
    return delta


def head(m):
    return torch.cat([m[-1].weight,m[-1].bias[:,None]],dim=1)


def repair(w,h,y):
    q,_=diagnose(w,h@w.T,y,"matching")
    return w[q]


def score(target,w,clean):
    t,gold=target["t"],target["gold"]
    pred=(t[0]@w.T).argmax(1)
    before=(t[0]@clean.T).argmax(1)
    shifted=(t[4]@w.T).argmax(1)
    return dict(correct=int((pred==gold).sum()),shifted=int((shifted==gold).sum()),
        agreement=int((pred==before).sum()),lost=int(((pred!=gold)&(before==gold)).sum()),
        exact=int(torch.allclose(w,clean,rtol=1e-5,atol=1e-6)))


def compare(src,tgt,kind,rows,known_perm=None):
    # Each target is scored against its own healthy predictions, never against the source.
    sw,tw=src["w"],tgt["w"]
    info=dict(domain=src["domain"],arch=src["arch"],seed=src["seed"],target=tgt["seed"],kind=kind)
    src_broken=sw[permute("swap38")]
    src_fixed=repair(src_broken,src["h"][0],src["y"])
    src_delta=src_fixed-src_broken
    known_src=int(torch.equal(src_fixed,sw))
    src_adapt=adaptation(sw,src["h"],src["y"])
    aligned=align(src["h"][0],tgt["h"][0],src["width"])
    for fault in ("swap38","swap69","healthy"):
        damaged=tw[permute(fault)]
        strategies={"unchanged":damaged, "raw":damaged+src_delta,
                    "aligned":damaged+transport(src_delta,aligned),
                    "fixed_swap":damaged[permute("swap38")],
                    "program":repair(damaged,tgt["h"][0],tgt["y"])}
        if known_perm is not None:
            strategies["oracle"]=damaged+transport(src_delta,known_perm)
        for method,new in strategies.items():
            rows.append(dict(**info,task="repair",fault=fault,source_ok=known_src,method=method,
                             **score(tgt,new,tw)))
    programs={"unchanged":tw,"raw":tw+src_adapt,"aligned":tw+transport(src_adapt,aligned),
              "program":tw+adaptation(tw,tgt["h"],tgt["y"])}
    if known_perm is not None:
        programs["oracle"]=tw+transport(src_adapt,known_perm)
    for method,new in programs.items():
        rows.append(dict(**info,task="adapt",fault="healthy",source_ok=known_src,method=method,
                         **score(tgt,new,tw)))


@torch.no_grad()
def run(domain,arch,seeds):
    folder=HOME/f"{domain}_{arch}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"done.json").exists():
        return
    start=time.perf_counter()
    x,y,idx,_=split(domain)
    selected=idx.flatten()[idx_for(201,10)]
    xs=x[selected].clone()
    ys=y[selected]
    del x,y
    test,gold=raw(domain,False)
    models=[]
    checks=[]
    rows=[]
    for seed in seeds:
        model=make(domain,arch).eval()
        path=VISION/f"{domain}_{arch}_{seed}"/"model.pt"
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        width=96 if arch=="mlp" or domain=="CIFAR10" else 20
        sample=dict(domain=domain,arch=arch,seed=seed,width=width,w=head(model),y=ys,gold=gold,
                h={d:add_bias(features(model,xs,"cpu",d)) for d in (0,4)},
                t={d:add_bias(features(model,test,"cpu",d)) for d in (0,4)})
        models.append(sample)
        compare(sample,sample,"same",rows)
        rng=torch.Generator().manual_seed(8800+seed)
        perm=torch.randperm(width,generator=rng)
        target,flat=reorder_model(model,perm)
        def change(g):
            return {d:add_bias(t[:,:-1][:,flat]) for d,t in g.items()}
        changed=dict(**{**sample,"w":head(target),"h":change(sample["h"]),"t":change(sample["t"])})
        # Check every clean test prediction by actually running the two networks.
        z=sample["t"][0]@sample["w"].T
        from_net=torch.cat([target(batch.float()/255) for batch in test.split(256)])
        diffs=int((z.argmax(1)!=from_net.argmax(1)).sum())
        clean_agreement=int(((changed["t"][0]@changed["w"].T).argmax(1)==from_net.argmax(1)).sum())
        checks.append(dict(seed=seed,relabel_flips=diffs,cache_agreement=clean_agreement,
                          max_abs_logit_change=float((z-from_net).abs().max()),
                          aligned_features=int((align(sample["h"][0],changed["h"][0],width)==flat).sum()),
                          features=len(flat),permutation=perm.tolist()))
        assert clean_agreement>=9999 and diffs<=1
        compare(sample,changed,"permuted",rows,flat)
    for source in models:
        for target in models:
            if source["seed"]!=target["seed"]:
                compare(source,target,"independent",rows)
    as_csv(folder/"results.csv",rows)
    save(folder/"done.json",dict(checks=checks,rows=len(rows),seconds=time.perf_counter()-start))
    print(domain,arch,len(rows),"rows",sum(t["relabel_flips"] for t in checks),"flips",
          round(time.perf_counter()-start),"seconds",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--domains",nargs="+",choices=DOMAINS,default=DOMAINS)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    for domain in args.domains:
        for arch in ARCHS:
            run(domain,arch,SEEDS)
