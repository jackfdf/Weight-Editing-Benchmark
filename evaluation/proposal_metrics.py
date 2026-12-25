from pathlib import Path
import numpy as np
from scripts.digits_repair import X,Y,te,reload_model,out
import json

def rate(hit,eligible):
    return float(hit[eligible].mean()) if eligible.any() else None

def composition(a,b,combined):
    a,b,c=map(lambda arr:np.asarray(arr,dtype=bool),(a,b,combined))
    assert a.shape==b.shape==c.shape and a.size
    return dict(coverage=float((a&b).mean()),CCA=rate(c,a&b),strict=float((a&b&c).mean()))

def retention(initial,current,valid):
    return rate(np.asarray(current,bool),np.asarray(initial,bool)&np.asarray(valid,bool))

def score():
    gold=Y[te].numpy()
    clean,broken,fixed=[reload_model(n)(X[te]).argmax(1).numpy() for n in ['clean','broken','repaired']]
    target=np.isin(gold,[3,8])
    healthy=rate(clean==gold,target)
    start=rate(broken==gold,target)
    final=rate(fixed==gold,target)
    restoration=(final-start)/(healthy-start) if healthy>start else None
    rr=retention(broken==gold,fixed==gold,~target)
    record=dict(level='L1',task='T2',editor='handwritten',target_samples=int(target.sum()),clean_target=healthy,broken_target=start,repaired_target=final,restoration=restoration,non_target_retention=rr,locality=rate(fixed==broken,~target),passed=bool(restoration is not None and restoration>=.90 and rr is not None and rr>=.95))
    print(record)
    (out/'proposal_metrics.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':
    assert composition([1,1,0],[1,1,1],[1,0,1])['CCA']==.5
    assert composition([0],[1],[1])['CCA'] is None
    assert retention([1,1],[1,0],[1,0])==1
    score()
