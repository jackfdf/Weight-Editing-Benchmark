"""Independent consistency and checkpoint replay tests for the extended study."""
import argparse
import csv
import platform
import sys

import numpy as np
import torch
from .extended_cases import OUT, PRIOR, ORDERS, LAGS, cases, read, save


def tables(name):
    with (OUT/"tables"/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def language():
    data=cases()
    assert data==read(OUT/"cases.json")
    assert len(data)==91
    subjects={r["subject"] for r in data}
    assert len(subjects)==91 and len({r["new"] for r in data})==48
    common=read(PRIOR/"common.json")
    for model in ("bert-tiny","gpt2","Qwen3-0.6B"):
        assert set(common[100:])<=set(read(PRIOR/(model+"_screen.json"))["known"])
    ref=read(OUT/"stream"/"setup.json")
    assert not set(ref["background"])&set(common)
    total=0
    assert len(tables("lm_runs"))==55
    for row in tables("lm_runs"):
        name,method,seed=row["model"],row["method"],int(row["seed"])
        full=method in ("ROME","MEMIT")
        path=OUT/"stream" if full else OUT/"readout"/name
        setup=read(path/"setup.json")
        result=read(path/f"{method}_{seed}.json")
        target=setup["targets"] if full else setup["new"]
        width=8 if full else 10
        trace=result["trace"]
        terminal=result["rows"][-1]["all"] if full else result["final"]
        if not full:
            assert result["trace_end_disagreement"]==0
        assert trace[-1]==terminal[:91*width:width]
        c=dict(hit=0,installed=0,always=0,returned=0,strict=0)
        for j,i in enumerate(result["order"],1):
            status=[t[i]==target[i] for t in trace[j:]]
            c["hit"]+=status[-1]
            c["installed"]+=status[0]
            c["always"]+=all(status)
            c["returned"]+=status[-1] and status[0] and False in status
            z=width*i
            c["strict"]+=(terminal[z:z+3]==[target[i]]*3 and
                          terminal[z+3:z+8]==setup["base"][z+3:z+8])
            total+=len(status)
        assert all(int(row[k])==v for k,v in c.items())
        for u in result["undo"]:
            assert u["i"]==result["order"][-1-u["lag"]]
            if u["lag"]==0:
                assert u["replay"][:91*width:width]==trace[-2]
        if not full and method=="protected":
            assert c["always"]==91
    checks=tables("lm_check")
    assert len(checks)==9 and all(int(x["mismatch"])==0 for x in checks)
    assert len(tables("lm_undo"))==10*len(LAGS)*4+45*len(LAGS)*3
    assert len(tables("location_items"))==48*91
    assert len(tables("version_pairs"))==364
    for method in ("ROME","MEMIT"):
        runs=read(OUT/"versions"/(method+".json"))
        assert len(runs)==91
        for v,t in zip(runs,read(OUT/"versions"/"cases.json")):
            assert len(set(t["tokens"]))==3 and v["base"][0]==t["tokens"][0]
            assert all(len(z)==8 for k,z in v.items() if k!="case")
    return dict(cases=len(data),runs=55,post_write_scores=total,
                full_model_comparisons=sum(int(x["n"]) for x in checks),mismatch=0)


@torch.no_grad()
def vision():
    from .extended_vision import DOMAINS,ARCHS,SEEDS,make,raw,split,HOME,idx_for,features,add_bias,diagnose,permute
    tests=0
    swapped=0
    for domain in DOMAINS:
        x,y,idx,keep=split(domain)
        assert not set(idx.flatten().tolist())&set(keep.tolist())
        assert idx.unique().numel()==1000
        test,gold=raw(domain,False)
        assert len(test)==10000
        sub=idx.flatten()[idx_for(201,10)]
        for arch in ARCHS:
            for seed in SEEDS:
                home=HOME/f"{domain}_{arch}_{seed}"
                meta=read(home/"done.json")
                assert idx.tolist()==meta["support_ids"]
                m=make(domain,arch).eval()
                m.load_state_dict(torch.load(home/"model.pt",map_location="cpu",weights_only=True))
                predictions=torch.cat([m(z.float()/255).argmax(1) for z in test.split(256)])
                assert int((predictions==gold).sum())/len(test)==meta["clean_acc"]
                tests+=len(test)
                # Physically rewrite all rows for a three-cycle, then run the resulting model.
                original=torch.cat([m[-1].weight,m[-1].bias[:,None]],1)
                w=original[permute("cycle3")]
                support=add_bias(features(m,x[sub],"cpu"))
                order,decision=diagnose(w,support@w.T,y[sub],"matching")
                fixed=w[order]
                m[-1].weight.copy_(fixed[:,:-1])
                m[-1].bias.copy_(fixed[:,-1])
                replay=torch.cat([m(z.float()/255).argmax(1) for z in test.split(256)])
                with (home/"repair.csv").open(encoding="utf8") as f:
                    r=next(row for row in csv.DictReader(f) if row["method"]=="matching" and
                        row["sample_seed"]=="201" and row["n_per_class"]=="10" and row["fault"]=="cycle3")
                assert r["decision"]==decision and int(r["correct"])==int((replay==gold).sum())
                assert int(r["unchanged"])==int((replay==predictions).sum())
                assert int(r["exact"])==int(torch.equal(original,fixed))
                swapped+=len(test)
        print("checked",domain,flush=True)
    checks=tables("transfer_checks")
    assert len(checks)==18 and sum(int(r["relabel_flips"]) for r in checks)==0
    assert len(tables("transfer_rows"))==1440
    return dict(models=18,clean_predictions=tests,physical_repair_predictions=swapped,
                reindexed_predictions=sum(int(r["cache_agreement"]) for r in checks))


@torch.no_grad()
def rules():
    from .extended_rules import Net,score,exact,RULES,disjoint
    train,dev,test=disjoint()
    meta=read(OUT/"rules/setup.json")
    for key,values in (("train",train),("dev",dev),("test",test)):
        assert values.tolist()==meta[key]
    assert len({tuple(sorted(x)) for x in meta["test"]})==8
    total=0
    models=0
    for folder in [OUT/"rules",OUT/"rules_matched",*sorted((OUT/"rulepacks").glob("pack*"))]:
        if folder.name=="rules_matched":
            RULES.copy_(torch.tensor(read(folder/"setup.json")["rules"]))
        elif folder.name.startswith("pack"):
            pack=read(folder.parent/"setup.json")["packs"][int(folder.name[4:])-1]
            RULES.copy_(torch.tensor(pack))
        for f in sorted(folder.glob("*/done.json")):
            obj=read(f)
            masks=np.load(f.parent/"traces.npz")
            net=Net().eval()
            net.load_state_dict(torch.load(f.parent/"start.pt",map_location="cpu",weights_only=True)["weights"])
            initial=score(net,test).numpy()
            assert np.array_equal(initial,masks["base2" if folder.name=="rules" else "initial"])
            models+=1
            for r in obj["rows"]:
                if r["step"]!=480:
                    continue
                name=r["arm"]
                net.load_state_dict(torch.load(f.parent/(name+".pt"),map_location="cpu",weights_only=True))
                assert np.array_equal(score(net,test).numpy(),masks[name][-1])
                assert abs(exact(net,test,[2])-r.get("C",r.get("C_test")))<1e-6
                total+=1
        print("checked",folder.name,flush=True)
    assert models==25 and total==70,(models,total)
    return dict(models=models,trained_endpoints=total,replayed_two_step=total*2*len(test),
                unseen_inputs=len(test))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--only",nargs="+",choices=("vision","rules","language"),default=("vision","rules","language"))
    args=p.parse_args()
    torch.set_num_threads(2)
    methods=dict(vision=vision,rules=rules,language=language)
    for name in args.only:
        result=methods[name]()
        print(name,result,flush=True)
        save(OUT/"checks"/(name+".json"),result)
    save(OUT/"checks"/"environment.json",dict(python=sys.version,torch=str(torch.__version__),
         os=platform.system(),numpy=np.__version__,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None))
