import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json
p=Path(__file__).resolve().parents[1]/'experiments/system_v1'
d=pd.read_csv(p/'metrics.csv')
stream=d.query('mode=="stream"')
single=d.query('mode=="single" and pool=="common"')
final=stream.query('n==100')
assert len(final)==162 and len(single)==12
assert not d[['hit','locality','generalize']].isna().any().any()
assert len(json.loads((p/'common.json').read_text()))>=100
g=final.query('batch==1').groupby(['model','method'])
g[['hit','generalize','locality']].agg(['mean','min','max']).to_csv(p/'final.csv')
u=pd.read_json(p/'undo.json')
u=u[u.nonzero]
print(u.groupby('method').agg({'restored':['sum','size'],'other_unchanged':'mean'}))
print(g.hit.agg(['mean','min','max']).round(3))
fig,axs=plt.subplots(2,3,figsize=(12,6),sharey=True)
for col,model in enumerate(['bert-tiny','gpt2','Qwen3-0.6B']):
    for i,key in enumerate(['hit','locality']):
        ax=axs[i,col]
        for (method,batch),df in stream.query('batch==1 and model==@model').groupby(['method','batch']):
            t=df.groupby('n')[key].agg(['mean','min','max'])*100
            line=ax.plot(t.index,t['mean'],'.-',label=method)
            ax.fill_between(t.index,t['min'].values,t['max'].values,alpha=.13,color=line[0].get_color())
        ax.set_ylim(-2,104);ax.grid(alpha=.2)
        if not col:ax.set_ylabel(['Edited facts correct (%)','Neighbor predictions stable (%)'][i])
        if i==0:ax.set_title(model)
        else:ax.set_xlabel('Number of edits')
axs[0,2].legend()
fig.tight_layout()
fig.savefig(p/'curves.png',dpi=150)
if (p/'sequence.json').exists():
    s=pd.read_json(p/'sequence.json')
    if (p/'mixed.json').exists():s=pd.concat([s,pd.read_json(p/'mixed.json')],ignore_index=True)
    assert (s.initial==s.retained+s.only_combo_lost+s.atomic_lost).all()
    t=s.groupby(['condition','replay']).agg({'seed':'size','coverage':'mean','compose':'mean','initial':'sum','retained':'sum','only_combo_lost':'sum','atomic_lost':'sum','C':'mean','old_final':'mean'})
    t.to_csv(p/'sequence_summary.csv')
    print(t.round(3).to_string())
