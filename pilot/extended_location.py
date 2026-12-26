"""Where should an edit be keyed? A matched single- and multi-request comparison.

Use one middle FFN matrix. Only its right factor is optimized for each request.
Every token receives the same rank-one weight edit, including at training time.
No labeled reformulations are used. The multi-request arms combine the same factors.
"""
import argparse
import gc
import time
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .extended_cases import OUT, ROOT, PRIOR, read, save, cases
from .extended_readout import MODELS, DEVICE, Model, inputs, dual, probes

HOME = OUT/"location"
LAYER = {"bert-tiny":0, "gpt2":5, "Qwen3-0.6B":13}


@contextmanager
def inject(module, fn):
    hook = module.register_forward_hook(fn)
    try:
        yield
    finally:
        hook.remove()


class Middle(Model):
    def __init__(self,name):
        super().__init__(name)
        depth = LAYER[name]
        if self.bert:
            self.editable = self.net.bert.encoder.layer[depth].output.dense
        elif self.transpose:
            self.editable = self.net.transformer.h[depth].mlp.c_proj
        else:
            self.editable = self.net.model.layers[depth].mlp.down_proj
        self.batch_size=8 if name=="Qwen3-0.6B" else 16

    def batch(self,lines):
        b=self.tok([s+(" [MASK]." if self.bert else "") for s in lines],
                   return_tensors="pt",padding=True).to(DEVICE)
        pos=(b.input_ids==self.tok.mask_token_id).int().argmax(1) if self.bert else b.attention_mask.sum(1)-1
        return b,pos

    def forward_batch(self,b,pos):
        kwargs={} if self.bert else {"use_cache":False}
        h=self.net.base_model(**b,**kwargs).last_hidden_state[torch.arange(len(pos),device=DEVICE),pos]
        if self.bert:
            h=self.net.cls.predictions.transform(h)
        return self.head(h)

    @torch.no_grad()
    def extract(self,lines,subjects):
        keys,scales,preds=[],[],[]
        for offset in range(0,len(lines),self.batch_size):
            seq=lines[offset:offset+self.batch_size]
            b,pos=self.batch(seq)
            subj=[b.char_to_token(j,line.index(s)+len(s)-1)
                  for j,(line,s) in enumerate(zip(seq,subjects[offset:offset+len(seq)]))]
            assert all(p is not None for p in subj)
            loc=(torch.arange(len(seq),device=DEVICE)[:,None],
                 torch.stack([torch.tensor(subj,device=DEVICE),pos],1))
            def capture(module,args,out):
                keys.append(args[0][loc])
                scales.append(out[loc].square().mean(-1).sqrt().clamp_min(1e-4))
            with inject(self.editable,capture):
                preds.append(self.forward_batch(b,pos).argmax(1))
        return torch.cat(keys), torch.cat(scales), torch.cat(preds)

    def rank_one(self,direction,v):
        def add(module,args,out):
            alpha=(args[0]*direction[:,None,:]).sum(-1,keepdim=True)
            return out+alpha*v[:,None,:]
        return inject(self.editable,add)

    def optimize(self,lines,direction,scale,goal,multiplier):
        updates,counts=[],[]
        for offset in range(0,len(lines),self.batch_size):
            sl=slice(offset,offset+self.batch_size)
            b,pos=self.batch(lines[sl])
            d,s,y=direction[sl],scale[sl,None]*multiplier,goal[sl]
            coeff=torch.zeros((len(d),self.net.config.hidden_size),device=DEVICE,requires_grad=True)
            opt=torch.optim.Adam([coeff],lr=.05)
            done=torch.zeros(len(d),device=DEVICE,dtype=torch.bool)
            steps=torch.zeros_like(y)
            for _ in range(24):
                with self.rank_one(d,s*coeff):
                    z=self.forward_batch(b,pos)
                with torch.no_grad():
                    margin=z.gather(1,y[:,None]).flatten()-z.scatter(1,y[:,None],-torch.inf).amax(1)
                    done|=margin>=1.
                    if bool(done.all()):
                        break
                    before=coeff.detach().clone()
                    steps+=~done
                loss=F.cross_entropy(z,y,reduction="none")
                opt.zero_grad(set_to_none=True)
                loss[~done].sum().backward()
                opt.step()
                with torch.no_grad():
                    coeff.clamp_(-1.2,1.2)
                    coeff[done]=before[done]
            updates.append(coeff.detach()*s)
            counts.append(steps)
        return torch.cat(updates),torch.cat(counts)

    @torch.no_grad()
    def independent(self,lines,direction,update):
        preds=[]
        for offset in range(0,len(lines),self.batch_size):
            sl=slice(offset,offset+self.batch_size)
            b,pos=self.batch(lines[sl])
            with self.rank_one(direction[sl],update[sl]):
                preds.append(self.forward_batch(b,pos).argmax(1))
        return torch.cat(preds)

    @torch.no_grad()
    def apply(self,delta,lines):
        w=self.editable.weight
        pristine=w.clone()
        preds=[]
        try:
            w.add_(delta if self.transpose else delta.T)
            for start in range(0,len(lines),self.batch_size):
                b,pos=self.batch(lines[start:start+self.batch_size])
                preds.append(self.forward_batch(b,pos).argmax(1))
        finally:
            w.copy_(pristine)
        return torch.cat(preds)


def background_data(data):
    _,_,ids=inputs(data)
    tasks=read(PRIOR/"candidates.json")
    pool={r["case_id"]:r["requested_rewrite"]["subject"]
          for r in read(ROOT/"datasets/CounterFact/counterfact.json")}
    common=set(read(PRIOR/"common.json"))
    bg=[t for i,t in enumerate(tasks) if i not in common and i not in ids
        and pool[t["id"]] in t["prompts"][0]][:1024]
    return [r["prompts"][0] for r in bg],[pool[r["id"]] for r in bg]


def summaries(p,base,new,n):
    x=p[:10*n].view(n,10)
    hit=x[:,0]==new
    para=x[:,1:3]==new[:,None]
    side=x[:,3:8]==base[:10*n].view(n,10)[:,3:8]
    return dict(hit=int(hit.sum()),paraphrase=int(para.sum()),neighbor=int(side.sum()),
                strict=int((hit&para.all(1)&side.all(1)).sum()),
                stripped=int((x[:,8:10]==new[:,None]).sum()),
                control=int((p[10*n:]==base[10*n:]).sum()) if len(p)>10*n else None)


def run(name,data,multiplier=1):
    folder=(HOME if multiplier==1 else OUT/"location_x5")/name
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    model=Middle(name)
    lines,_,controls=inputs(data)
    n=len(data)
    ps=[r["prompts"][0] for r in data]
    subs=[r["subject"] for r in data]
    keys,scales,old=model.extract(ps,subs)
    assert torch.equal(old,model.ids([r["old"] for r in data]))
    target=model.ids([r["new"] for r in data])
    bg=model.extract(*background_data(data))[0]
    base=model.apply(torch.zeros(keys.size(-1),model.net.config.hidden_size,device=DEVICE),lines)
    compare=read(OUT/"readout"/name/"setup.json")
    assert compare["controls"]==controls and compare["ids"]==[r["id"] for r in data]
    assert base.tolist()==compare["base"]
    print(name,"base matched",len(lines),"seconds",round(time.perf_counter()-start),flush=True)
    results=[]
    for j,loc in enumerate(("subject","answer")):
        q=keys[:,j]
        u=dual(q,bg[:,j])
        gram=q.double()@u.T
        direction=(u/gram.diagonal()[:,None]).float()
        assert ((q*direction).sum(1)-1).abs().max()<.001
        v,steps=model.optimize(ps,direction,scales[:,j],target,multiplier)
        assert torch.isfinite(v).all()
        file=folder/f"{loc}_factors.pt"
        torch.save(dict(keys=q.cpu(),direction=direction.cpu(),update=v.cpu(),steps=steps.cpu(),
                        u=u.cpu(),ids=[r["id"] for r in data]),file)
        p=model.independent(lines[:n*10],direction.repeat_interleave(10,0),v.repeat_interleave(10,0))
        direct=model.apply(direction[:1].T@v[:1],lines[:10])
        assert torch.equal(direct,p[:10])
        r=dict(site=loc,mode="single",pred=p.tolist(),steps=steps.tolist(),verified=10,
               **summaries(p,base,target,n))
        print(name,loc,"single",r["hit"],r["paraphrase"],r["neighbor"],r["strict"],
              "seconds",round(time.perf_counter()-start),flush=True)
        results.append(r)
        # Combine exactly the same independently fitted edits under three constraints.
        for mode in ("sum","ridge","interpolate"):
            if mode=="sum":
                delta=direction.T@v
            else:
                a=(gram+gram.T)*.5
                if mode=="ridge":
                    a.diagonal().add_(.1*gram.diagonal().mean())
                delta=(u.T@torch.linalg.solve(a,v.double())).float()
            assert torch.isfinite(delta).all()
            p=model.apply(delta,lines)
            r=dict(site=loc,mode=mode,pred=p.tolist(),
                   relative_norm=float(delta.norm()/model.editable.weight.norm()),
                   **summaries(p,base,target,n))
            print(name,loc,mode,r["hit"],r["paraphrase"],r["neighbor"],r["strict"],
                  "seconds",round(time.perf_counter()-start),flush=True)
            results.append(r)
        save(folder/"progress.json",results)
    save(folder/"done.json",dict(name=name,layer=LAYER[name],scale=multiplier,
                               rows=results,seconds=time.perf_counter()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    parser.add_argument("--scale",type=int,default=1,choices=(1,5))
    args=parser.parse_args()
    pool=cases()
    for name in args.models:
        folder=(HOME if args.scale==1 else OUT/"location_x5")/name
        if not (folder/"done.json").exists():
            run(name,pool,args.scale)
        gc.collect()
        torch.cuda.empty_cache()
