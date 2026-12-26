"""Recompute summaries only from saved case-level predictions."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/'experiments/paired_v1'
def read(name):return json.loads((out/(name+'.json')).read_text(encoding='utf8'))
cfg=read('setup')
base=np.array(cfg['base'])
target=np.array(cfg['targets'])
rows=[];undos=[]
for method in ['ROME','MEMIT']:
    pairs=read(method+'_pairs')
    assert len(pairs)==100
    for r in pairs:
        i,j=r['first'],r['last']
        before,after=map(np.asarray,[r['before'],r['after']])
        label=''.join('A' if k in cfg['A'] else 'B' for k in [i,j])
        one=before[0,0]==target[i]
        both=(after[:,0]==target[[i,j]]).all()
        rows.append(dict(method=method,order=label,i=i,j=j,first_correct=one,
            first_lost=bool(one and after[0,0]!=target[i]),last_correct=after[1,0]==target[j],
            both=both,shared_target=target[i]==target[j],
            paraphrase_before=(before[0,1:3]==target[i]).mean(),
            paraphrase_after=(after[0,1:3]==target[i]).mean(),
            side_before=(before[0,3:]==base[i,3:]).mean(),
            side_after=(after[0,3:]==base[i,3:]).mean()))
    histories=read(method+'_undo')
    assert len(histories)==10
    for trial,r in enumerate(histories):
        ix=np.array(r['ix'])
        others=np.arange(10)!=4
        start=np.array(r['unchanged'])
        active=r['inserted'] and start[4,0]==target[ix[4]]
        good=others&(start[:,0]==target[ix])
        assert base[ix[4],0]!=target[ix[4]]
        for strategy in ['unchanged','subtract','rewrite','replay']:
            new=np.array(r[strategy])
            restored=new[4,0]==base[ix[4],0]
            lost=int((good&(new[:,0]!=target[ix])).sum())
            undos.append(dict(method=method,trial=trial,case=cfg['case_ids'][ix[4]],active=active,
                strategy=strategy,restored=restored,initial_correct=int(good.sum()),other_lost=lost,
                other_correct=int(((new[:,0]==target[ix])&others).sum()),
                joint=restored and lost==0,all_ten=restored and (new[others,0]==target[ix[others]]).all(),
                original_three=(new[4,:3]==base[ix[4],:3]).all(),
                neighbor_matches=int((new[:,3:]==base[ix,3:]).sum()),
                matches_replay=(new==np.asarray(r['replay'])).mean()))
a=pd.DataFrame(rows);b=pd.DataFrame(undos)
assert a.groupby(['method','order']).size().eq(25).all()
for method,g in a.groupby('method'):
    ab=g[g.order=='AB']
    ba=g[g.order=='BA']
    assert list(zip(ab.i,ab.j))==list(zip(ba.j,ba.i))
    print(method,'AB vs BA different joint outcomes:',(ab.both.values!=ba.both.values).sum())
    for key,h in g.groupby('order'):
        print(key,'first lost excluding shared targets:',h.loc[~h.shared_target,'first_lost'].sum(),'/',h.loc[~h.shared_target,'first_correct'].sum())
a.to_csv(out/'pairs.csv',index=False);b.to_csv(out/'undo.csv',index=False)
q=a.groupby(['method','order'])
s=q[['first_correct','first_lost','last_correct','both','shared_target']].sum().join(q[['paraphrase_before','paraphrase_after','side_before','side_after']].mean())
s.to_csv(out/'pair_summary.csv')
c=b[b.active].groupby(['method','strategy']).agg(n=('active','size'),restored=('restored','sum'),joint=('joint','sum'),all_ten=('all_ten','sum'),initial_correct=('initial_correct','sum'),other_lost=('other_lost','sum'))
c.to_csv(out/'undo_summary.csv')
b[b.active].groupby(['method','strategy']).agg(three=('original_three','sum'),neighbor_matches=('neighbor_matches','sum'),replay_agreement=('matches_replay','mean')).to_csv(out/'undo_extra.csv')
print(s.round(3).to_string());print(c.to_string())
o=pd.read_csv(out/'order.csv').set_index('method')
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
o[['all_pass','some_pass','never']].plot.barh(stacked=True,ax=axes[0],color=['#197769','#ebb155','#cdd4db'])
axes[0].set_title('Same 100 facts, three editing orders')
axes[0].set_xlabel('Number of facts');axes[0].set_ylabel('')
axes[0].legend(['All correct','Mixed','All wrong'],loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,fontsize=9)
o[['late_better','early_better']].plot.barh(ax=axes[1],color=['#226ba1','#ed9456'])
axes[1].set_title('Same 67 facts, position gap of at least 40')
axes[1].set_xlabel('Number of facts with different outcomes');axes[1].set_ylabel('')
axes[1].legend(['Only later correct','Only earlier correct'],loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=9)
fig.tight_layout()
fig.savefig(out/'order.png',dpi=160,bbox_inches='tight')
