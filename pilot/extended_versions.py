"""Two conflicting updates to the same subject. Compare obsolete and latest deletion.

Each subject begins at a fresh GPT-2. A and B are two different synthetic target
answers for the same English prompt. Only the specified version order is scored.
"""
import argparse
import random
import time
from collections import defaultdict

import torch

from . import internal as e
from .extended_cases import ROOT,OUT,read,save,cases
from .extended_stream import snapshot,restore,evaluate,target_at,encode

HOME=OUT/"versions"


def alternate_words(data):
    """Use single-token answers observed in the same CounterFact relation."""
    relation={r["case_id"]:r["requested_rewrite"]["relation_id"]
              for r in read(ROOT/"datasets/CounterFact/counterfact.json")}
    choices=defaultdict(set)
    for t in e.tasks:
        choices[relation[t["id"]]].add(t["new"])
    rng=random.Random(861)
    result=[]
    for t in data:
        available=sorted(choices[t["relation"]]-{t["new"],t["old"]})
        target=rng.choice(available)
        y=[e.tok.encode(" "+s) for s in (t["old"],t["new"],target)]
        assert all(len(a)==1 for a in y) and len(set(a[0] for a in y))==3
        result.append(dict(case=t["id"],old=t["old"],A=t["new"],B=target,
                           tokens=[a[0] for a in y]))
    return result


def simulate(method,i,version,stats):
    line=e.data[i]
    batch=encode(line["prompts"])
    def edit(text):
        with target_at(i,text):
            e.locate([i],method=="ROME",stats)
    def check():
        return evaluate(batch)
    def subtract(state,old):
        return {k:state[k]-(old[k]-e.clean[k]) for k in state}
    e.reset()
    r=dict(case=line["id"],base=check())
    assert r["base"][0]==version["tokens"][0]
    edit(version["A"])
    a=snapshot()
    r["A"]=check()
    edit(version["A"])
    r["AA"]=check()
    restore(a)
    edit(version["B"])
    ab=snapshot()
    r["AB"]=check()
    restore(subtract(ab,a))
    r["AB_drop_A"]=check()
    restore({k:ab[k]-(ab[k]-a[k]) for k in a})
    r["AB_drop_B"]=check()
    restore(ab)
    edit(version["A"])
    r["ABA"]=check()
    e.reset()
    edit(version["B"])
    b=snapshot()
    r["B"]=check()
    restore({k:b[k]+(a[k]-e.clean[k]) for k in a})
    r["sum"]=check()
    restore(b)
    edit(version["A"])
    ba=snapshot()
    r["BA"]=check()
    restore(subtract(ba,b))
    r["BA_drop_B"]=check()
    restore({k:ba[k]-(ba[k]-b[k]) for k in a})
    r["BA_drop_A"]=check()
    return r


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--methods",nargs="+",choices=["ROME","MEMIT"],default=["ROME","MEMIT"])
    args=parser.parse_args()
    pool=cases()
    versions=alternate_words(pool)
    if (HOME/"cases.json").exists():
        assert versions==read(HOME/"cases.json")
    save(HOME/"cases.json",versions)
    stats=e.moments()
    e.data[:]=pool
    start=time.perf_counter()
    for method in args.methods:
        f=HOME/(method+".json")
        rows=read(f) if f.exists() else []
        assert [r["case"] for r in rows]==[v["case"] for v in versions[:len(rows)]]
        for i in range(len(rows),len(versions)):
            rows.append(simulate(method,i,versions[i],stats))
            save(f,rows)
            if (i+1)%10==0 or i+1==len(versions):
                hits=sum(r["AB"][0]==v["tokens"][2] for r,v in zip(rows,versions))
                keep=sum(r["AB_drop_A"][0]==v["tokens"][2] for r,v in zip(rows,versions))
                print(method,len(rows),"AB",hits,"drop old",keep,
                      "seconds",round(time.perf_counter()-start),flush=True)
