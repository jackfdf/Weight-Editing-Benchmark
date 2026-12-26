"""Paired interference and rollback experiments with the local GPT-2 editors."""
from . import internal as e
from .common import ROOT,read,write
import torch,random,time
out=ROOT/'experiments'/'paired_v1'
out.mkdir(parents=True,exist_ok=True)
rel={r['case_id']:r['requested_rewrite']['relation_id'] for r in read(ROOT/'datasets/CounterFact/counterfact.json')}
a,b=[[i for i,r in enumerate(e.data) if rel[r['id']]==k][:25] for k in ['P178','P27']]
assert len(a)==len(b)==25
cases=a+b
y=e.training(list(range(100)))[2].cpu()
base=e.predict(list(range(100)))
assert base.tolist()==read(e.out/'base.json')['pred']
C=e.moments()
def state():
    return {k:p.weight.detach().clone() for k,p in e.proj.items()}
@torch.no_grad()
def load(s):
    for k,v in s.items():e.proj[k].weight.copy_(v)
def edit(i):
    e.locate([i],method=='ROME',C)
def attempt(ix):
    for j in ix:edit(j)
def pred(ix):
    z=e.predict(ix)
    assert z.shape==(len(ix),8)
    return z.tolist()
write(out/'setup.json',dict(A=a,B=b,case_ids=[r['id'] for r in e.data],targets=y.tolist(),base=base.tolist()))
for method in ['ROME','MEMIT']:
    rows=[];tic=time.perf_counter()
    for pairs in [list(zip(a,b)),list(zip(a,a[1:]+a[:1])),list(zip(b,b[1:]+b[:1]))]:
        for i,j in pairs:
            for first,last in ([(i,j),(j,i)] if i in a and j in b else [(i,j)]):
                e.reset()
                edit(first)
                before=pred([first,last])
                edit(last)
                after=pred([first,last])
                rows.append(dict(first=first,last=last,before=before,after=after))
        write(out/(method+'_pairs.json'),rows)
        print(method,'pairs',len(rows),round(time.perf_counter()-tic),flush=True)
    history=[]
    for trial in range(10):
        ix=random.Random(42+trial).sample(range(100),10)
        e.reset()
        attempt(ix[:4])
        prefix=state()
        edit(ix[4])
        delta={k:v-prefix[k] for k,v in state().items()}
        inserted=pred(ix)[4][0]==int(y[ix[4]])
        attempt(ix[5:])
        final=state()
        row=dict(ix=ix,inserted=inserted,unchanged=pred(ix))
        load({k:v-delta[k] for k,v in final.items()})
        row['subtract']=pred(ix)
        load(final)
        item=e.data[ix[4]]
        original=item['new']
        try:
            item['new']=item['old']
            edit(ix[4])
        finally:item['new']=original
        row['rewrite']=pred(ix)
        load(prefix)
        attempt(ix[5:])
        row['replay']=pred(ix)
        history.append(row)
        write(out/(method+'_undo.json'),history)
        print(method,'undo',trial+1,round(time.perf_counter()-tic),flush=True)
