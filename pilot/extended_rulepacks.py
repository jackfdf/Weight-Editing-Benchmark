"""Replicate the split versus joined contrast on five other rule families."""
import argparse
import itertools
import random
import torch
from .extended_cases import OUT, save
from .extended_rules import disjoint, RULES, CHECKS, OPS
from .extended_rules_control import run

SEEDS=(301,302,303)
ARMS=("split","joined")
HOME=OUT/"rulepacks"


def generate():
    rng=random.Random(12737)
    identity=tuple(range(5))
    omitted={tuple(v) for v in OPS.values()}|{identity,(3,0,2,1,4)}
    pool=[p for p in itertools.permutations(identity) if p not in omitted]
    def followed(a,b):
        return tuple(a[i] for i in b)
    result=[]
    for _ in range(5):
        while True:
            a,b,c,d,e=rng.sample(pool,5)
            ab,ba=followed(a,b),followed(b,a)
            if len({identity,a,b,c,d,e,ab,ba})!=8:
                continue
            if c in {followed(i,j) for i,j in itertools.permutations([a,b,d,e],2)}:
                continue
            break
        pack=[a,b,c,d,e]
        result.append(pack)
        pool=[p for p in pool if p not in pack]
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    train,dev,test=disjoint()
    packs=generate()
    save(HOME/"setup.json",dict(packs=packs,checkpoints=CHECKS,seeds=SEEDS,arms=ARMS))
    for seed in args.seeds:
        for i,pack in enumerate(packs,1):
            home=HOME/f"pack{i}"
            if (home/str(seed)/"done.json").exists():
                continue
            RULES.copy_(torch.tensor(pack))
            print("pack",i,"seed",seed,flush=True)
            run(seed,train,dev,test,root=home,arms=ARMS)
