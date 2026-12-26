"""Recalculate scores from predictions. Does not load a model or change experiments."""
import argparse
import re
from itertools import product

import numpy as np
import pandas as pd

from .extended_cases import OUT, ORDERS, LAGS, ordered, read

SUMMARY = OUT / "tables"
LM = ("bert-tiny", "gpt2", "Qwen3-0.6B")
LAST = ("direct","decorrelated","protected")
MIDDLE = ("ROME","MEMIT")


def emit(name, df):
    SUMMARY.mkdir(parents=True,exist_ok=True)
    df.to_csv(SUMMARY/(name+".csv"),index=False,encoding="utf-8-sig")
    return df


def index_neighbors(data):
    # A changed prediction on another intentionally edited subject is ambiguous.
    texts = [s for d in data for s in d["prompts"][3:]]
    unique = {}
    for i,s in enumerate(texts):
        if not any(re.search(r"(?<!\w)"+re.escape(t["subject"])+r"(?!\w)",s,re.I) for t in data):
            unique.setdefault(s,i)
    return np.array(list(unique.values()),dtype=int)


def transition_metrics(history):
    install = bool(history[0])
    changes = np.flatnonzero(history[1:]!=history[:-1])+1
    lost = np.flatnonzero(~history)
    return dict(installed=install,final_hit=bool(history[-1]),always=bool(history.all()),
                lost_once=install and bool(len(lost)),returned=install and bool(history[-1]) and bool(len(lost)),
                late=not install and bool(history[-1]),flips=len(changes),steps_observed=len(history),
                first_loss=int(lost[0]) if install and len(lost) else None)


def unpack(data, setup, result, info, valid_neighbors, outputs):
    n = len(data)
    width = 8 if info["method"] in MIDDLE else 10
    goal = np.asarray(setup["targets"] if width==8 else setup["new"])
    assert setup["ids"] == [r["id"] for r in data]
    def as_matrix(z):
        return np.asarray(z[:width*n]).reshape(n,width)
    base = as_matrix(setup["base"])
    old = base[:,0]
    order = result["order"]
    assert np.all(old!=goal) and order==ordered(info["seed"],n)
    trace = np.asarray(result["trace"])
    assert trace.shape==(n+1,n) and (trace[0]==old).all()
    full = result["rows"][-1]["all"] if width==8 else result["final"]
    final = as_matrix(full)
    assert int((trace[-1]!=final[:,0]).sum())==result.get("trace_end_disagreement",0)
    # Use the terminal state from the common all-prompt evaluation.
    trace[-1] = final[:,0]
    neighbor = final[:,3:8]==base[:,3:8]
    original = final[:,0]==goal
    rephrase = final[:,1:3]==goal[:,None]
    acc = dict(hit=int(original.sum()),paraphrase=int(rephrase.sum()),neighbor=int(neighbor.sum()),
               strict=int((original & rephrase.all(1) & neighbor.all(1)).sum()),
               neighbor_unique=int(neighbor.flatten()[valid_neighbors].sum()),
               unique_total=len(valid_neighbors))
    base_known=base[:,1:3]==old[:,None]
    acc.update(known_para=int(base_known.sum()),known_replaced=int((base_known&rephrase).sum()),
               preexisting=int((base[:,1:3]==goal[:,None]).sum()))
    if width==10:
        stripped = (final[:,8:10]==goal[:,None])
        extra = np.asarray(full[width*n:])==np.asarray(setup["base"][width*n:])
        assert len(extra)==200
        acc.update(stripped=int(stripped.sum()),control=int(extra.sum()),
                   norm=result["relative_norm"],without_prefix_only=int((stripped&~rephrase).sum()),
                   with_prefix_only=int((~stripped&rephrase).sum()))
        if "verify" in result:
            outputs["check"].append(dict(**info,**result["verify"]))
    outputs["scores"].append(dict(**info,**acc))
    for t,i in enumerate(order,1):
        source = data[i]
        h = trace[t:,i]==goal[i]
        outputs["items"].append(dict(**info,position=t,case=source["id"],relation=source["relation"],
            target=source["new"],**transition_metrics(h),rephrased=int(rephrase[i].sum()),
            neighbors=int(neighbor[i].sum()),strict=bool(original[i] and rephrase[i].all() and neighbor[i].all()),
            earlier_same=int((goal[order[:t-1]]==goal[i]).sum()),
            later_same=int((goal[order[t:]]==goal[i]).sum())))
        if width==8 and "alternate" in result["rows"][t-1]:
            row = result["rows"][t-1]
            assert row["i"]==i and row["alt_id"] not in (old[i],goal[i])
            for j in order[:t-1]:
                if goal[j]!=goal[i]:
                    continue
                outputs["branches"].append(dict(**info,step=t,current=source["id"],prior=data[j]["id"],
                    answer=source["new"],alt=row["alt"],same_relation=int(data[j]["relation"]==source["relation"]),
                    before=int(trace[t-1,j]==goal[j]), factual=int(trace[t,j]==goal[j]),
                    alternate=int(row["alternate"][j]==goal[j]), new_ok=int(trace[t,i]==goal[i]),
                    alt_ok=int(row["alternate"][i]==row["alt_id"])))
    assert [u["lag"] for u in result["undo"]]==list(LAGS)
    for u in result["undo"]:
        lag = u["lag"]
        i = u["i"]
        t = n-lag
        assert order[t-1]==i
        keep = np.arange(n)!=i
        start = bool(trace[t,i]==goal[i] and original[i])
        replay = as_matrix(u["replay"])
        valid = keep & original
        for strategy in ["leave","subtract","replay"] + (["write_old"] if width==8 else []):
            after = final if strategy=="leave" else as_matrix(u[strategy])
            correct = after[:,0]==goal
            restored = bool(after[i,0]==old[i])
            losses = int((valid & ~correct).sum())
            outputs["undo"].append(dict(**info,case=data[i]["id"],lag=lag,strategy=strategy,
                eligible=start,before_old=bool(trace[t-1,i]==old[i]),
                lost=losses,initial=int(valid.sum()),restored=restored,
                joint=restored and losses==0,three=bool((after[i,:3]==base[i,:3]).all()),
                all_replay=bool((after[:,:8]==replay[:,:8]).all()),
                exact_item=bool((after[i,:8]==replay[i,:8]).all()),
                replay_diffs=int((after[:,:8]!=replay[:,:8]).sum()),other_changes=int((after[keep,0]!=final[keep,0]).sum()),
                replay_old=bool(replay[i,0]==old[i]),replay_target=bool(replay[i,0]==goal[i])))


def language(partial=False):
    data = read(OUT/"cases.json")
    valid = index_neighbors(data)
    outputs={name:[] for name in ("scores","items","undo","branches","check")}
    for m,method in [("gpt2",m) for m in MIDDLE]+list(product(LM,LAST)):
        path = OUT/"stream" if method in MIDDLE else OUT/"readout"/m
        for seed in ORDERS:
            f = path/f"{method}_{seed}.json"
            if partial and not f.exists():
                continue
            result = read(f)
            assert result["method"]==method and result["seed"]==seed
            unpack(data,read(path/"setup.json"),result,dict(model=m,method=method,seed=seed),valid,outputs)
    if not partial:
        assert len(outputs["items"])==91*55 and len(outputs["check"])==9
    tables={k:emit("lm_"+k,pd.DataFrame(v)) for k,v in outputs.items() if v}
    k=["model","method"]
    items=tables["items"]
    runs=items.groupby(k+["seed"],as_index=False)[["installed","always","lost_once","returned","late"]].sum()
    full=tables["scores"].merge(runs,on=k+["seed"],validate="one_to_one")
    assert (full.hit==full.always+full.returned+full.late).all()
    emit("lm_runs",full)
    avg=emit("lm_mean",full.drop(columns="seed").groupby(k,as_index=False).mean(numeric_only=True))
    print(avg.round(2).to_string(index=False))
    stats=full.groupby(k,as_index=False).agg(n=("seed","size"),min_hit=("hit","min"),max_hit=("hit","max"),
                min_strict=("strict","min"),max_strict=("strict","max"),min_always=("always","min"),max_always=("always","max"))
    emit("lm_ranges",stats)
    undo=tables["undo"]
    valid_undo=undo[undo.eligible]
    agg=lambda z,keys:z.groupby(keys,as_index=False).agg(n=("case","size"),restored=("restored","sum"),
            joint=("joint","sum"),three=("three","sum"),initial=("initial","sum"),lost=("lost","sum"),
            agree_item=("exact_item","sum"),agree_all=("all_replay","sum"),replay_diffs=("replay_diffs","sum"),
            replay_old=("replay_old","sum"),replay_target=("replay_target","sum"))
    emit("undo_active",agg(valid_undo,k+["strategy"]))
    emit("undo_by_lag",agg(undo,k+["lag","strategy"]))
    emit("undo_all",agg(undo,k+["strategy"]))
    if "branches" in tables:
        b=tables["branches"].copy()
        b["benefit"]=((b.factual==1)&(b.alternate==0)).astype(int)
        b["harm"]=((b.factual==0)&(b.alternate==1)).astype(int)
        b["both_write"]=b.new_ok*b.alt_ok
        def branch_table(keys):
            return b.groupby(keys,as_index=False).agg(n=("prior","size"),factual=("factual","sum"),
                alternative=("alternate","sum"),only_same=("benefit","sum"),only_other=("harm","sum"),
                both_writes=("both_write","sum"))
        emit("branch_summary",branch_table(["method","before"]))
        emit("branch_runs",branch_table(["method","seed","before"]))
        emit("branch_topics",branch_table(["method","same_relation","before"]))
        emit("branch_targets",branch_table(["method","answer","before"]))


def vision(partial=False):
    paths = sorted((OUT/"vision").glob("*/done.json"))
    if not partial:
        assert len(paths)==18
    meta = pd.DataFrame([{k:v for k,v in read(p).items() if k!="support_ids"} for p in paths])
    emit("vision_models",meta)
    combined = lambda file: pd.concat([pd.read_csv(f.parent/file,dtype={"proposed":str}) for f in paths],ignore_index=True)
    repair,shift=combined("repair.csv"),combined("shift.csv")
    assert len(repair)==840*len(paths) and len(shift)==165*len(paths)
    keys=["domain","arch","seed","sample_seed","fault"]
    assert not repair.duplicated(keys+["n_per_class","method"]).any()
    assert not shift.duplicated(keys+["order"]).any()
    assert (repair.loc[repair.exact==1,"unchanged"]==10000).all()
    exact = repair[repair.expected=="edit"].copy()
    group=["domain","arch","method","n_per_class"]
    a=exact.groupby(group,as_index=False).agg(n=("exact","size"),exact=("exact","sum"),
        acc=("correct","mean"),harm=("lost","mean"))
    a["acc"]/=10000
    a["harm"]/=10000
    emit("repair_summary",a)
    emit("repair_by_fault",repair.groupby(group+["fault"],as_index=False).agg(
         n=("exact","size"),success=("success","sum"),action=("correct_decision","sum"),exact=("exact","sum")))
    emit("repair_decisions",repair.groupby(group+["expected"],as_index=False).agg(
         n=("exact","size"),success=("success","sum"),action=("correct_decision","sum")))
    rates=["acc0","acc2","acc4","acc-4"]
    bad=shift[shift.fault!="healthy"]
    scope=["domain","arch"]
    s=emit("shift_summary",bad.groupby(scope+["order"],as_index=False)[rates].mean())
    emit("shift_healthy",shift[shift.fault=="healthy"].groupby(scope+["order"],as_index=False)[rates].mean())
    paired=bad.pivot(index=keys,columns="order",values="acc4")
    by_pair=pd.DataFrame({p:paired[p]-paired[p[::-1]] for p in ["AB","AC","AD","AE"]}).reset_index()
    emit("shift_pairs",by_pair)
    by_model=by_pair.groupby(scope+["seed"],as_index=False)[["AB","AC","AD","AE"]].mean()
    emit("shift_by_model",by_model)
    for df,label in [(by_pair,"supports"),(by_model,"models")]:
        emit("shift_"+label,df.groupby(scope,as_index=False).agg(
             n=("AD","size"),advantage=("AD","mean"),low=("AD","min"),high=("AD","max"),
             positive=("AD",lambda x:int((x>0).sum())),negative=("AD",lambda x:int((x<0).sum()))))
    print(s[s.order.isin(["A","AD","DA"])].round(4).to_string(index=False))


def location(partial=False):
    rows=[]
    case_rows=[]
    data=read(OUT/"cases.json")
    n=len(data)
    clean=index_neighbors(data)
    for model in LM:
        setup=read(OUT/"readout"/model/"setup.json")
        base=np.array(setup["base"])
        expected=np.array(setup["new"])
        for scale in (1,5):
            path=OUT/("location" if scale==1 else "location_x5")/model/"done.json"
            if partial and not path.exists():
                continue
            result=read(path)
            assert result["name"]==model and len(result["rows"])==8
            for row in result["rows"]:
                meta=dict(model=model,scale=scale,site=row["site"],mode=row["mode"])
                p=np.array(row["pred"])
                pred=p[:10*n].reshape(n,10)
                baseline=base[:10*n].reshape(n,10)
                hits=pred[:,0]==expected
                para=pred[:,1:3]==expected[:,None]
                stripped=pred[:,8:10]==expected[:,None]
                neighbor=pred[:,3:8]==baseline[:,3:8]
                strict=hits&para.all(1)&neighbor.all(1)
                control=None if row["mode"]=="single" else int((base[10*n:]==p[10*n:]).sum())
                res=dict(hit=int(hits.sum()),paraphrase=int(para.sum()),stripped=int(stripped.sum()),
                         neighbor=int(neighbor.sum()),strict=int(strict.sum()),control=control)
                assert all(row[k]==v for k,v in res.items())
                rows.append(dict(**meta,**res,unique_neighbor=int(neighbor.flatten()[clean].sum()),
                                 relative_norm=row.get("relative_norm"),mean_steps=np.mean(row["steps"]) if "steps" in row else None))
                for i,info in enumerate(data):
                    case_rows.append(dict(**meta,case=info["id"],relation=info["relation"],hit=int(hits[i]),
                        paraphrase=int(para[i].sum()),stripped=int(stripped[i].sum()),neighbor=int(neighbor[i].sum()),
                        strict=int(strict[i])))
    v=emit("location",pd.DataFrame(rows))
    detail=emit("location_items",pd.DataFrame(case_rows))
    fields=["model","scale","mode","case"]
    pairs=detail[detail.site=="subject"].merge(detail[detail.site=="answer"],on=fields,
        suffixes=("_subject","_answer"),validate="one_to_one")
    ok=pairs[(pairs.hit_subject==1)&(pairs.hit_answer==1)]
    emit("location_matched",ok.groupby(fields[:-1],as_index=False).agg(
        n=("case","size"),subject=("paraphrase_subject","sum"),answer=("paraphrase_answer","sum"),
        subject_clean=("stripped_subject","sum"),answer_clean=("stripped_answer","sum"),
        subject_side=("neighbor_subject","sum"),answer_side=("neighbor_answer","sum")))
    print(v[v["mode"]=="single"].round(3).to_string(index=False))


def rules(partial=False):
    setup=read(OUT/"rules"/"setup.json")
    times=setup["checkpoints"]
    starts=[]
    stages=[]
    depths=[]
    events=[]
    for seed in range(101,106):
        folder=OUT/"rules"/str(seed)
        if partial and not (folder/"done.json").exists():
            continue
        summary=read(folder/"done.json")
        starts.append({k:v for k,v in summary.items() if k not in ("rows","base")})
        arrays=np.load(folder/"traces.npz")
        entry=arrays["base2"].all(1)
        assert entry.sum()==summary["initial"]
        for n,values in summary["base"].items():
            depths.append(dict(seed=seed,arm="initial",step=0,depth=int(n),**values))
        for row in summary["rows"]:
            stages.append({k:v for k,v in row.items() if k!="depth"})
            for n,values in row["depth"].items():
                depths.append(dict(seed=seed,arm=row["arm"],step=row["step"],depth=int(n),**values))
        for arm in ("only","atomic","combined","mixed"):
            trace=arrays[arm]
            assert trace.shape==(len(times),1920,3)
            assert np.array_equal(trace[0],arrays["base2"])
            assert not (trace[:,:,0]&~trace[:,:,2]).any()
            group=[r for r in summary["rows"] if r["arm"]==arm]
            assert [r["step"] for r in group]==times
            for r,snap in zip(group,trace):
                assert r["retained"]==int((entry&snap.all(1)).sum())
                assert r["combo_loss"]==int((entry&snap[:,0]&~snap[:,1]).sum())
                assert r["atomic_loss"]==int((entry&~snap[:,0]).sum())
            trans=trace[:,entry,:]
            first=lambda x:np.where(x.any(0),x.argmax(0),len(times))
            joint=first(~trans[:,:,1])
            atomic=first(~trans[:,:,0])
            events.append(dict(seed=seed,arm=arm,n=entry.sum(),joint_first=int((joint<atomic).sum()),
                atomic_first=int((atomic<joint).sum()),tie=int(((atomic==joint)&(joint<len(times))).sum()),
                stable=int(((atomic==joint)&(joint==len(times))).sum())))
    if not starts and partial:
        return
    emit("rules_initial",pd.DataFrame(starts))
    emit("rules_first_failure",pd.DataFrame(events))
    depth=emit("rules_depth",pd.DataFrame(depths))
    emit("rules_depth_mean",depth[(depth.step==times[-1])|(depth.step==0)].groupby(
        ["arm","depth"],as_index=False)[["single","joint","discrete","both","single_only","n"]].sum())
    stages=emit("rules_stages",pd.DataFrame(stages))
    for name,select in [("end",stages.step==times[-1]),("matched",stages.matched)]:
        overall=stages[select].groupby("arm",as_index=False).agg(seeds=("seed","size"),C=("C_test","mean"),
                     D=("old_D","mean"),E=("old_E","mean"),initial=("initial","sum"),retained=("retained","sum"),
                     combo_loss=("combo_loss","sum"),atomic_loss=("atomic_loss","sum"),
                     n=("n","sum"),single=("single","sum"),joint=("joint","sum"),discrete=("discrete","sum"))
        emit("rules_"+name,overall)
        print(name,overall.round(3).to_string(index=False))


def transfer(partial=False):
    paths=sorted((OUT/"transfer").glob("*/done.json"))
    if not partial:
        assert len(paths)==6
    traces=[]
    for p in paths:
        result=read(p)
        assert result["rows"]==240
        for r in result["checks"]:
            traces.append(dict(group=p.parent.name,**{k:v for k,v in r.items() if k!="permutation"}))
    emit("transfer_checks",pd.DataFrame(traces))
    records=pd.concat([pd.read_csv(p.parent/"results.csv") for p in paths],ignore_index=True)
    assert len(records)==240*len(paths)
    assert not records.duplicated(["domain","arch","seed","target","kind","task","fault","method"]).any()
    emit("transfer_rows",records)
    valid=records[(records.task=="repair")&(records.source_ok==1)]
    emit("transfer_valid",valid.groupby(["kind","fault","method"],as_index=False).agg(
        n=("seed","size"),exact=("exact","sum"),agreement=("agreement","mean"),
        perfect_behavior=("agreement",lambda z:int((z==10000).sum())),accuracy=("correct","mean")))
    for keys,label in [([],"summary"),(["domain","arch"],"detail")]:
        agg=records.groupby(keys+["task","fault","kind","method"],as_index=False).agg(
            n=("method","size"),valid_source=("source_ok","sum"),exact=("exact","sum"),
            accuracy=("correct","mean"),shifted=("shifted","mean"),agreement=("agreement","mean"),lost=("lost","mean"))
        for rate in ["accuracy","shifted","agreement","lost"]:
            agg[rate]/=10000
        emit("transfer_"+label,agg)
        if not keys:
            print(agg[(agg.task=="repair")&(agg.fault=="swap38")&(agg.kind!="same")].round(4).to_string(index=False))


def matched(partial=False):
    root=OUT/"rules_matched"
    stages=[]
    setup=read(root/"setup.json")
    events=[]
    for seed in range(201,206):
        folder=root/str(seed)
        if partial and not (folder/"done.json").exists():
            continue
        d=read(folder/"done.json")
        traces=np.load(folder/"traces.npz")
        valid=traces["initial"].all(1)
        for arm in setup["arms"]:
            rows=[r for r in d["rows"] if r["arm"]==arm]
            assert [r["step"] for r in rows]==setup["checkpoints"]
            mask=traces[arm]
            assert np.array_equal(mask[0],traces["initial"])
            assert not (mask[:,:,0]&~mask[:,:,2]).any()
            for snap,row in zip(mask,rows):
                assert row["atomic_loss"]==int((valid&~snap[:,0]).sum())
                assert row["combo_loss"]==int((valid&snap[:,0]&~snap[:,1]).sum())
                assert row["retained"]==int((valid&snap.all(1)).sum())
                assert row["initial"]==int(valid.sum())
                stages.append(dict(**row,pretraining_steps=d["steps"],min_dev=min(d["validation"])))
            for j in np.where(valid)[0]:
                states=mask[:,j,:]
                a=np.where(~states[:,0])[0]
                b=np.where(~states[:,1])[0]
                first=lambda z:setup["checkpoints"][z[0]] if len(z) else -1
                events.append(dict(seed=seed,arm=arm,task="AB" if j<960 else "BA",input_id=j%960,
                                  atomic_failure=first(a),combo_failure=first(b),
                                  atomic_last=int(states[-1,0]),combo_last=int(states[-1,1]),
                                  separate_last=int(states[-1,2])))
    if not stages and partial:
        return
    df=emit("matched_stages",pd.DataFrame(stages))
    emit("matched_events",pd.DataFrame(events))
    window=retention_windows(df,root,setup)
    emit("matched_windows",window)
    end=df[df.step==setup["checkpoints"][-1]]
    for name,group in [("end",end),("start",df[df.step==0])]:
        z=group.groupby("arm",as_index=False).agg(seeds=("seed","size"),C=("C","mean"),D=("D","mean"),E=("E","mean"),
              initial=("initial","sum"),retained=("retained","sum"),combo_loss=("combo_loss","sum"),
              atomic_loss=("atomic_loss","sum"),joint=("joint","sum"),discrete=("discrete","sum"),
              n=("n","sum"),depth3=("depth3","sum"),depth5=("depth5","sum"))
        emit("matched_"+name,z)
        if name=="end":
            print(z.round(4).to_string(index=False))


def retention_windows(df,root,setup):
    # Exploratory sensitivity check: common checkpoints determined only by C_dev.
    seq=setup["checkpoints"]
    worst=df.groupby("step").C_dev.min()
    starts=[0]
    for floor in (.8,.99,1.):
        eligible=[s for s in seq if (worst.loc[s:]>=floor).all()]
        if eligible and eligible[0] not in starts:
            starts.append(eligible[0])
    rows=[]
    for step in starts:
        for arm in setup["arms"]:
            all_states=[]
            for seed in sorted(df.seed.unique()):
                with np.load(root/str(seed)/"traces.npz") as masks:
                    good=masks["initial"].all(1)
                    all_states.append(masks[arm][seq.index(step):,good,:])
            obs=np.concatenate(all_states,axis=1)
            status=obs.all(2)
            sustained=status.all(0)
            def first(b):
                return np.where(b.any(0),b.argmax(0),len(seq)+1)
            a,b=first(~obs[:,:,0]),first(~obs[:,:,1])
            values=dict(step=step,arm=arm,min_C_dev=worst.loc[step:].min(),n=len(sustained),
                 n_checks=len(obs),at_start=int(status[0].sum()),at_end=int(status[-1].sum()),
                 always=int(sustained.sum()),recovered=int((status[-1]&~sustained).sum()),
                 later_lost=int((status[0]&~sustained).sum()),combo_first=int((b<a).sum()),
                 atomic_first=int((a<b).sum()),same_check=int(((a==b)&~sustained).sum()))
            assert sum(values[k] for k in ["combo_first","atomic_first","same_check","always"])==values["n"]
            rows.append(values)
    return pd.DataFrame(rows)


def versions(partial=False):
    folder=OUT/"versions"
    scenarios=read(folder/"cases.json")
    data=read(OUT/"cases.json")
    assert [r["case"] for r in scenarios]==[d["id"] for d in data]
    activities=[]
    # With an obsolete edit removed, the desired answer is still the latest one.
    goal={"A":"A","B":"B","AA":"A","AB":"B","BA":"A","ABA":"A",
          "AB_drop_A":"B","BA_drop_B":"A","AB_drop_B":"A","BA_drop_A":"B"}
    pairs=[]
    for method in MIDDLE:
        path=folder/(method+".json")
        if partial and not path.exists():
            continue
        rows=read(path)
        if not partial:
            assert len(rows)==len(data)
        for row,truth,item in zip(rows,scenarios,data):
            assert row["case"]==truth["case"]
            old,a,b=truth["tokens"]
            assert row["base"][0]==old and len({old,a,b})==3
            as_token={"A":a,"B":b}
            for action,want in goal.items():
                val=as_token[want]
                p=np.array(row[action])
                single=np.array(row[want])
                activities.append(dict(method=method,action=action,case=truth["case"],
                    hit=int(p[0]==val),para=int((p[1:3]==val).sum()),
                    neighbors=int((p[3:]==row["base"][3:]).sum()),equals_single=int(np.array_equal(p,single)),
                    equal_prompt=int(p[0]==single[0]),equal_count=int((p==single).sum())))
            for order in ("AB","BA"):
                stale,new=order
                p=np.array(row[order])
                after=np.array(row[order+"_drop_"+stale])
                target=as_token[new]
                pairs.append(dict(method=method,case=truth["case"],relation=item["relation"],order=order,
                    newest=truth[new],obsolete=truth[stale],before=int(p[0]==target),
                    first_hit=int(row[stale][0]==as_token[stale]),
                    after=int(after[0]==target),restored_old=int(after[0]==old),back_stale=int(after[0]==as_token[stale]),
                    current_only=int(row[new][0]==target),sum_hit=int(row["sum"][0]==target),
                    same_after_drop=int(np.array_equal(p,after)),drop_latest_exact=int(
                        np.array_equal(row[order+"_drop_"+new],row[stale])),
                    after_token=int(after[0]),clean_subset=int(item["relation"] in {"P17","P27","P103"})))
    if not pairs and partial:
        return
    detail=emit("version_detail",pd.DataFrame(activities))
    emit("version_actions",detail.groupby(["method","action"],as_index=False).agg(n=("case","size"),
        hit=("hit","sum"),para=("para","sum"),neighbors=("neighbors","sum"),equals_single=("equals_single","sum"),
        equal_prompt=("equal_prompt","sum"),equal_count=("equal_count","sum")))
    b=emit("version_pairs",pd.DataFrame(pairs))
    def stats(z,label):
        result=z.groupby(["method","order"],as_index=False).agg(n=("case","size"),before=("before","sum"),
             after=("after","sum"),old=("restored_old","sum"),obsolete=("back_stale","sum"),
             clean_latest=("current_only","sum"),sum_hit=("sum_hit","sum"),latest_undo=("drop_latest_exact","sum"),
             identical=("same_after_drop","sum"))
        emit("version_"+label,result)
        if label=="active":
            print(result.to_string(index=False))
    stats(b,"all")
    active=b[(b.before==1)&(b.first_hit==1)]
    stats(active,"active")
    stats(active[active.clean_subset==1],"subset")


def rulepacks(partial=False):
    home=OUT/"rulepacks"
    setup=read(home/"setup.json")
    rows=[]
    for num in range(1,len(setup["packs"])+1):
        for seed in setup["seeds"]:
            folder=home/f"pack{num}"/str(seed)
            if partial and not (folder/"done.json").exists():
                continue
            runs=read(folder/"done.json")
            arrays=np.load(folder/"traces.npz")
            valid=arrays["initial"].all(1)
            for arm in setup["arms"]:
                r=[r for r in runs["rows"] if r["arm"]==arm][-1]
                assert r["step"]==setup["checkpoints"][-1]
                mask=arrays[arm][-1]
                assert r["initial"]==int(valid.sum())
                assert r["combo_loss"]==int((valid&mask[:,0]&~mask[:,1]).sum())
                assert r["atomic_loss"]==int((valid&~mask[:,0]).sum())
                assert r["retained"]==int((valid&mask.all(1)).sum())
                rows.append(dict(pack=num,trained=runs["steps"],min_dev=min(runs["validation"]),**r))
    if not rows and partial:
        return
    df=emit("pack_runs",pd.DataFrame(rows))
    for grouping,label in [(["pack","arm"],"by_family"),(["arm"],"overall")]:
        z=df.groupby(grouping,as_index=False).agg(seeds=("seed","size"),C=("C","mean"),C_min=("C","min"),
                     D=("D","mean"),E=("E","mean"),initial=("initial","sum"),retained=("retained","sum"),
                     combo_loss=("combo_loss","sum"),atomic_loss=("atomic_loss","sum"),n=("n","sum"),
                     joint=("joint","sum"),discrete=("discrete","sum"),five=("depth5","sum"))
        emit("pack_"+label,z)
        if label=="overall":
            print(z.round(4).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    tasks=dict(lm=language,vision=vision,location=location,rules=rules,transfer=transfer,
               matched=matched,versions=versions,rulepacks=rulepacks)
    parser.add_argument("--only",choices=tasks)
    a = parser.parse_args()
    for name,fn in tasks.items():
        if not a.only or a.only==name:
            fn(a.partial)
