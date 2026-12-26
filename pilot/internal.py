"""GPT-2 small: locally adapted ROME/MEMIT and layer-matched FT/LoRA."""
from pilot.common import *
import time,sys
from torch.nn import functional as F
from contextlib import contextmanager
out=ROOT/'experiments'/'internal_v1'
out.mkdir(exist_ok=True,parents=True)
prev=ROOT/'experiments/system_v1'
tasks=read(prev/'candidates.json')
ids=read(prev/'common.json')[:100]
data=[tasks[i] for i in ids]
subject={r['case_id']:r['requested_rewrite']['subject'] for r in read(ROOT/'datasets/CounterFact/counterfact.json')}
tok,m=language()
tok.pad_token=tok.eos_token
m.requires_grad_(False)
layers=[3,4,5]
proj={l:m.transformer.h[l].mlp.c_proj for l in layers}
clean={l:p.weight.clone() for l,p in proj.items()}
def reset():
    with torch.no_grad():
        for l,p in proj.items():p.weight.copy_(clean[l])

def encode(s):
    b=tok(s,padding=True,return_tensors='pt').to(DEVICE)
    return b,b.attention_mask.sum(1)-1

def forward(batch):
    b,pos=batch
    h=m.transformer(**b,use_cache=False).last_hidden_state
    return m.lm_head(h[torch.arange(len(pos),device=DEVICE),pos])

def training(ix):
    prompts=[data[i]['prompts'][0] for i in ix]
    subs=[subject[data[i]['id']] for i in ix]
    ys=[tok.encode(' '+data[i]['new'])[0] for i in ix]
    positions=[]
    for text,s in zip(prompts,subs):
        j=text.index(s)+len(s)-1
        positions.append(tok(text).char_to_token(j))
    return prompts,subs,torch.tensor(ys,device=DEVICE),positions

@contextmanager
def hook(mod,fn):
    h=mod.register_forward_hook(fn)
    try:yield
    finally:h.remove()

@torch.no_grad()
def moments():
    file=out/'moment.pt'
    if file.exists():return torch.load(file,weights_only=True,map_location=DEVICE)
    pool=[r['prompts'][0] for i,r in enumerate(tasks) if i not in ids][:1024]
    total=0
    cov={l:torch.zeros(3072,3072,device=DEVICE) for l in layers}
    for start in range(0,len(pool),32):
        batch=encode(pool[start:start+32])
        mask=batch[0].attention_mask.bool()
        total+=int(mask.sum())
        def accumulate(mod,args,res):
            l=next(k for k in layers if proj[k] is mod)
            x=args[0][mask]
            cov[l].addmm_(x.T,x)
        with hook(proj[3],accumulate),hook(proj[4],accumulate),hook(proj[5],accumulate):forward(batch)
    for l in layers:
        C=cov[l]/total
        C.diagonal().add_(.05*C.diagonal().mean())
        cov[l]=torch.cholesky_inverse(torch.linalg.cholesky(C)).contiguous()
    torch.save(cov,file)
    return cov

def latent(ix,rome):
    ps,ss,y,pos=training(ix)
    n=len(ix)
    context=[s+' is a' for s in ss]
    batch=encode(ps+context)
    positions=torch.tensor(pos+[len(tok.encode(s))-1 for s in ss],device=DEVICE)
    rr=torch.arange(2*n,device=DEVICE)
    delta=torch.zeros(n,768,device=DEVICE,requires_grad=True)
    opt=torch.optim.Adam([delta],lr=.5)
    init=[]
    def edit(mod,args,out):
        h=out[0] if isinstance(out,tuple) else out
        if not init:init.append(h[rr[:n],positions[:n]].detach())
        new=h.clone()
        new[rr,positions]+=delta.repeat(2,1)
        return (new,*out[1:]) if isinstance(out,tuple) else new
    mod=m.transformer.h[5].mlp if rome else m.transformer.h[5]
    with hook(mod,edit):
        for t in range(20):
            z=forward(batch)
            log=F.log_softmax(z[n:],1)
            if t==0:ref=log.detach()
            norm=init[0].norm(dim=1).clamp_min(.01)
            loss=F.cross_entropy(z[:n],y)+.0625*F.kl_div(log,ref,log_target=True,reduction='batchmean')+.5*(delta.norm(dim=1)/norm.square()).mean()
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():delta.mul_(((3 if rome else .75)*norm/delta.norm(dim=1).clamp_min(1e-8)).clamp_max(1)[:,None])
    return batch,positions[:n],delta.detach(),init[0]

def locate(ix,rome,C):
    batch,pos,d,init=latent(ix,rome)
    with torch.no_grad():
        for l in ([5] if rome else layers):
            buf=[]
            def capture(mod,args,out):
                val=args[0] if mod is proj[l] else (out[0] if isinstance(out,tuple) else out)
                buf.append(val[torch.arange(len(ix),device=DEVICE),pos])
            with hook(proj[l],capture),hook(m.transformer.h[5],capture):forward(batch)
            K,current=buf
            U=C[l]@K.T
            if rome:
                assert len(ix)==1
                update=U@d/(K@U).item()
            else:
                R=(init+d-current)/(6-l)
                update=U@torch.linalg.solve(K@U+2000*torch.eye(len(ix),device=DEVICE),R)
            proj[l].weight.add_(update)

def tune(ix,lora,lr=.005):
    ps,_,y,_=training(ix)
    batch=encode(ps)
    p=proj[5]
    if lora:
        A=torch.randn(3072,8,device=DEVICE).mul_(.02).requires_grad_()
        B=torch.zeros(8,768,device=DEVICE,requires_grad=True)
        handle=p.register_forward_hook(lambda mod,args,res:res+(args[0]@A)@B)
        opt=torch.optim.Adam([A,B],lr=lr)
    else:
        p.weight.requires_grad_(True)
        opt=torch.optim.Adam([p.weight],lr=.0005)
    try:
        for t in range(20):
            loss=F.cross_entropy(forward(batch),y)
            opt.zero_grad();loss.backward();opt.step()
    finally:
        if lora:handle.remove()
        p.weight.requires_grad_(False);p.weight.grad=None
    if lora:
        with torch.no_grad():p.weight.addmm_(A,B)

@torch.no_grad()
def predict(ix):
    prompts=[p for i in ix for p in data[i]['prompts']]
    return torch.cat([forward(encode(prompts[i:i+32])).argmax(1) for i in range(0,len(prompts),32)]).view(-1,8).cpu()

def metrics(ix,p):
    goal=targets[ix,None]
    assert p.shape==(len(ix),8)
    return dict(n=len(ix),hit=(p[:,:1]==goal).float().mean().item(),generalize=(p[:,1:3]==goal).float().mean().item(),
                locality=(p[:,3:]==base[ix,3:]).float().mean().item(),ids=ix,pred=p.tolist())

if __name__=='__main__':
    seed=int(os.getenv('ORDER_SEED','11'))
    base=predict(list(range(100)))
    targets=training(list(range(100)))[2].cpu()
    assert all(base[i,0]==tok.encode(' '+r['old'])[0] for i,r in enumerate(data))
    if not (out/'base.json').exists():write(out/'base.json',dict(ids=[r['id'] for r in data],pred=base.tolist(),targets=targets.tolist()))
    assert base.tolist()==read(out/'base.json')['pred']
    C=moments()
    for method in sys.argv[1:] or ['ROME','MEMIT','LoRA','FT']:
        for mode in ['single','stream','batch10','batch100']:
            if seed!=11 and mode in ('single','batch100'):continue
            if method=='ROME' and mode.startswith('batch'):continue
            torch.manual_seed(42);reset()
            torch.cuda.reset_peak_memory_stats()
            order=random.Random(seed).sample(range(100),100)
            bs=dict(single=1,stream=1,batch10=10,batch100=100)[mode]
            tic=time.perf_counter()
            rows=[];single=[]
            for t in range(0,100,bs):
                ix=order[t:t+bs]
                if mode=='single':reset()
                if method in ('ROME','MEMIT'):locate(ix,method=='ROME',C)
                elif method in ('LoRA','LoRA-low','FT'):tune(ix,method!='FT',.0005 if method=='LoRA-low' else .005)
                else:raise ValueError(method)
                if mode=='single':single.append(predict(ix))
                elif t+bs in [1,5,10,20,50,100]:rows.append(metrics(order[:t+bs],predict(order[:t+bs])))
            if single:rows.append(metrics(order,torch.cat(single)))
            result=dict(order_seed=seed,method=method,mode=mode,seconds=time.perf_counter()-tic,peak=torch.cuda.max_memory_allocated(),rows=rows)
            suffix='' if seed==11 else f'_{seed}'
            write(out/f'{method}_{mode}{suffix}.json',result)
            print(method,mode,round(result['seconds'],1),*[round(rows[-1][k],3) for k in ['hit','generalize','locality']],flush=True)
