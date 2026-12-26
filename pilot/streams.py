"""Frozen backbone, separate editable output matrix. Exact sparse-row logits."""
from .screen import *
import csv
from torch.nn import functional as F

records=[]
undo=[]
def mean(x):return x.float().mean().item() if x.numel() else None

def run(k,tasks,common):
    start=time.perf_counter()
    if DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
    data=torch.load(out/(k+'_head.pt'),weights_only=True,map_location='cpu')
    ids=data['idx']
    h=data['h'].to(DEVICE)
    w=data['weight'].to(DEVICE)
    bias=data['bias']
    if bias is not None:bias=bias.to(DEVICE)
    target=torch.tensor([token(k,tasks[i]['new']) for i in ids],device=DEVICE)
    vocab,index=target.unique(return_inverse=True)
    # Keep all editable columns and best untouched logit per input.
    scores=[];rest=[]
    for chunk in h.split(64):
        z=F.linear(chunk,w,bias)
        sub=z[:,vocab]
        z[:,vocab]=-torch.inf
        s,j=z.max(1)
        scores.append(torch.cat([sub,s[:,None]],dim=1))
        rest.append(j)
    z=torch.cat(scores).view(len(ids),8,-1)
    rest=torch.cat(rest).view(len(ids),8)
    def decode(z,r):
        i=z.argmax(-1)
        return torch.where(i==len(vocab),r,vocab[i.clamp_max(len(vocab)-1)])
    base=decode(z,rest)
    old=torch.tensor([token(k,tasks[i]['old']) for i in ids],device=DEVICE)
    assert (base[:,0]==old).all()
    H=h.view(len(ids),8,-1)
    anchor_ids=[i for i in range(len(tasks)) if i not in set(ids)][:512]
    anchor=torch.load(out/(k+'_h.pt'),weights_only=True)[anchor_ids].to(DEVICE)
    u=F.normalize(anchor.mean(0),dim=0)
    directions={'rank1':H[:,0], 'centered':H[:,0]-(H[:,0]@u)[:,None]*u}
    cov=anchor.T@anchor/len(anchor)
    cov.diagonal().add_(cov.diagonal().mean()*.1)
    directions['ridge']=torch.linalg.solve(cov,H[:,0].T).T
    singles={};traces={}
    def metrics(p,ii):
        neighbors=p[:,3:]
        before=base[ii,3:]
        return dict(n=len(ii),hit=mean(p[:,0]==target[ii]),generalize=mean(p[:,1:3]==target[ii,None]),
            locality=mean(neighbors==before),spill=mean((neighbors==target[ii,None])&(before!=target[ii,None])))
    ar=torch.arange(len(ids),device=DEVICE)
    co=torch.tensor([ids.index(i) for i in common],device=DEVICE)
    my=ar[:500]
    for method,D in [('none',None),*directions.items()]:
        if D is None:p=base
        else:
            D=D/(D*H[:,0]).sum(1,keepdim=True)
            gap=z[:,0].amax(1)-z[ar,0,index]+1
            after=z.clone()
            after[ar,:,index]+=(H*D[:,None,:]).sum(-1)*gap[:,None]
            p=decode(after,rest)
        singles[method]=p.cpu().tolist()
        for pool,ii in [('individual',my),('common',co)]:
            records.append(dict(model=k,mode='single',pool=pool,method=method,**metrics(p[ii],ii)))
        if D is None:continue
        for seed in (11,22,33):
            order=random.Random(seed).sample(range(len(co)),len(co))
            seq=co[order]
            n=len(seq)
            for batch in sorted(set([1,5,10,25,50,n])):
                if batch>n:continue
                delta=torch.zeros((len(vocab),h.shape[1]),device=DEVICE)
                first=[];changes=[]
                def evaluate(ii,weights):
                    y=z[ii].clone()
                    y[:,:,:-1]+=H[ii]@weights.T
                    return decode(y,rest[ii])
                for pos in range(0,n,batch):
                    ii=seq[pos:pos+batch]
                    current=z[ii,0].clone()
                    current[:,:-1]+=H[ii,0]@delta.T
                    diff=(current.amax(1)-current.gather(1,index[ii,None]).flatten()+1)
                    diff=torch.where(current.argmax(1)==index[ii],0.,diff)
                    step=diff[:,None]*D[ii]
                    if batch==1:changes.append(step)
                    # One update per request, computed from the same pre-batch head.
                    delta.index_add_(0,index[ii],step)
                    end=pos+len(ii)
                    first.append(evaluate(ii,delta)[:,0]==target[ii])
                    if end not in [1,5,10,20,50,n]:continue
                    seen=seq[:end]
                    pred=evaluate(seen,delta)
                    init=torch.cat(first)
                    key=f'{method}-{seed}-{batch}-{end}'
                    traces[key]=dict(rows=seen.tolist(),answers=pred.tolist(),initial=init.tolist())
                    records.append(dict(model=k,mode='stream',pool='common',method=method,seed=seed,batch=batch,
                        immediate=mean(init),retained=mean((pred[:,0]==target[seen])[init]),**metrics(pred,seen)))
                if batch==1:
                    # Remove each still-active request separately, always from the same final state.
                    p1=evaluate(seq,delta)
                    for remove in torch.where(p1[:,0]==target[seq])[0].tolist():
                        r=seq[remove]
                        updated=delta.clone()
                        updated[index[r]]-=changes[remove][0]
                        p2=evaluate(seq,updated)
                        other=seq!=r
                        undo.append(dict(model=k,method=method,seed=seed,position=remove+1,
                            id=tasks[ids[r.item()]]['id'],nonzero=bool(changes[remove].abs().sum()),
                            restored=int(p2[remove,0]==old[r]),other_unchanged=mean(p1[other,0]==p2[other,0])))
    write(out/(k+'_details.json'),dict(ids=ids,common_rows=co.tolist(),singles=singles,traces=traces))
    print(k,len(ids),round(time.perf_counter()-start,2),flush=True)
    return dict(seconds=time.perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated() if DEVICE=='cuda' else 0)
if __name__=='__main__':
    tasks=read(out/'candidates.json')
    common=read(out/'common.json')[:100]
    timing={}
    for k in models:
        timing[k]=run(k,tasks,common)
        write(out/'cost.json',timing)
        write(out/'undo.json',undo)
        with (out/'metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(col for r in records for col in r)))
            w.writeheader();w.writerows(records)
        gc.collect();torch.cuda.empty_cache()
