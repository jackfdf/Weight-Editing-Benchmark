from pathlib import Path
import json
import numpy as np
import pandas as pd
from itertools import combinations
p=Path(__file__).resolve().parents[1]/'experiments'
out=p/'paired_v1'
out.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text(encoding='utf8'))
base=read(p/'internal_v1/base.json')
goal=np.array(base['targets'])
rows=[]
for f in sorted((p/'internal_v1').glob('*_stream*.json')):
    item=read(f)
    last=item['rows'][-1]
    assert sorted(last['ids'])==list(range(100))
    for position,(i,pred) in enumerate(zip(last['ids'],last['pred'])):
        rows.append(dict(method=item['method'],seed=item.get('order_seed',11),i=i,case=base['ids'][i],position=position+1,
            hit=int(pred[0]==goal[i]),answer=pred[0],paraphrase=np.mean(np.array(pred[1:3])==goal[i]),
            stable=np.mean(np.array(pred[3:])==base['pred'][i][3:])))
d=pd.DataFrame(rows)
assert len(d)==1500
d.to_csv(out/'order_detail.csv',index=False)
res=[]
for method,g in d.groupby('method'):
    x=g.pivot(index='i',columns='seed',values='hit')
    changes=[(x[a]!=x[b]).mean() for a,b in combinations(x.columns,2)]
    pos=g.pivot(index='i',columns='seed',values='position')
    gap=pos.max(axis=1)-pos.min(axis=1)
    subjects=gap[gap>=40].index
    diff=[x.at[i,pos.loc[i].idxmax()]-x.at[i,pos.loc[i].idxmin()] for i in subjects]
    res.append(dict(method=method,all_pass=int(x.all(axis=1).sum()),some_pass=int((x.min(axis=1)!=x.max(axis=1)).sum()),
        never=int((x.max(axis=1)==0).sum()),flips=np.mean(changes),paired=len(diff),late_better=diff.count(1),early_better=diff.count(-1)))
print(pd.DataFrame(res).to_string(index=False))
pd.DataFrame(res).to_csv(out/'order.csv',index=False)
# Follow exactly the same first ten items across checkpoints within each run.
trace=[]
for f in sorted((p/'internal_v1').glob('*_stream*.json')):
    item=read(f)
    checkpoints={r['n']:r for r in item['rows']}
    for position,i in enumerate(checkpoints[10]['ids']):
        r=dict(method=item['method'],seed=item.get('order_seed',11),case=base['ids'][i],position=position+1)
        for n in [10,20,50,100]:
            assert checkpoints[n]['ids'][position]==i
            r[f'at{n}']=int(checkpoints[n]['pred'][position][0]==goal[i])
        trace.append(r)
t=pd.DataFrame(trace)
assert len(t)==150
t.to_csv(out/'cohort_detail.csv',index=False)
active=t[t.at10==1].copy()
active['always']=active[['at20','at50','at100']].min(axis=1)
active['returned']=active.at100-active.always
z=active.groupby('method')[['at10','at20','at50','at100','always','returned']].sum()
z.to_csv(out/'cohort.csv')
print(z.to_string())
