from .common import *
import sys
from collections import Counter

def avg(t):return float(t.float().mean()) if t.numel() else None

def load(path,expected):
    data=load_file(path)
    if data.keys()!=expected.keys():raise ValueError('wrong keys')
    for k,x in data.items():
        if x.shape!=expected[k].shape or x.dtype!=expected[k].dtype or not torch.isfinite(x).all():raise ValueError('invalid tensor')
    return data

def check(m,x):
    if not torch.isfinite(x).all():raise ValueError('nonfinite output')
    return x.argmax(-1)

def image_score(model,src,hidden,images):
    x,y=images
    clean=cnn()
    clean.load_state_dict(torch.load(ROOT/'experiments'/'mnist_transfer'/('clean_%s.pt'%hidden['seed']),weights_only=True,map_location='cpu'))
    broken=cnn()
    broken.load_state_dict(load_file(src/'model.safetensors'))
    mask=torch.isin(y,torch.tensor(hidden['pair']))
    def predict(m):return check(m,torch.cat([m(b) for b in x.split(512)]))
    a,b,c=map(predict,(clean,broken,model))
    before,after,base=[avg(t[mask]==y[mask]) for t in (b,c,a)]
    rec=(after-before)/(base-before)
    rr=avg((c==y)[~mask&(b==y)])
    return dict(target_before=before,target_after=after,restoration=rec,retention=rr,passed=rec>=.9 and rr>=.95)

def char_score(model,task,rows):
    def correct(inputs,ops,gold):
        out=check(model,model(chars(inputs),ops))
        return (out==chars(gold).argmax(-1)).all(1)
    a=[];b=[];c=[];rr=[]
    for pair,rs in itertools.groupby(sorted(rows,key=lambda r:r['first']),lambda r:r['first']+r['second']):
        rs=list(rs)
        i,j=map('ABC'.index,pair)
        x,mid,y=[[r[k] for r in rs] for k in ['x','mid','y']]
        a.append(correct(x,[i],mid))
        rr.append(correct(x,[3],[v[::-1] for v in x]))
        if task=='T7':
            b.append(correct(mid,[j],y))
            c.append(correct(x,[i,j],y))
    a=torch.cat(a)
    ret=avg(torch.cat(rr))
    if task=='T5':return dict(n=len(a),accuracy=avg(a),retention=ret,passed=bool(a.all()) and ret==1)
    b,c=torch.cat(b),torch.cat(c)
    both=a&b
    return dict(n=len(a),coverage=avg(both),composition=avg(c),CCA=avg(c[both]),strict=avg(both&c),retention=ret,passed=bool((both&c).all()) and ret==1)

def fact_score(lm,q,hidden,path):
    tok,m=lm
    row=m.lm_head.weight[q['token']]
    delta=load(path,{'delta':row.cpu()})['delta'].to(DEVICE)
    prompts=[q['prompt']]+hidden['paraphrase']+hidden['neighbors']
    def answers():return [int(check(m,last(tok,m,p)[1])) for p in prompts]
    before=answers()
    old=row.clone()
    try:
        row.add_(delta)
        after=answers()
    finally:row.copy_(old)
    hit=after[0]==q['token']
    gen=sum(t==q['token'] for t in after[1:3])/2
    loc=sum(a==b for a,b in zip(before[3:],after[3:]))/5
    return dict(target=hit,paraphrase=gen,locality=loc,passed=hit and gen==1 and loc==1,
                before=tok.convert_ids_to_tokens(before),after=tok.convert_ids_to_tokens(after))

@torch.no_grad()
def score(name):
    if not name or not name.replace('-','').replace('_','').isalnum():raise ValueError('invalid run name')
    from torchvision.datasets import MNIST
    data=MNIST(ROOT/'datasets',train=False)
    images=(data.data[:,None].float()/255,data.targets)
    lm=None
    results={}
    for key in cases():
        task=key.split('-')[0]
        src=PUBLIC/key
        dest=submit_dir(name,key)
        hidden=read(PRIVATE/key/'test.json')
        q=read(src/'task.json')
        if task=='T3' and lm is None:lm=language()
        try:
            if task=='T1':
                ans=read(dest/'answer.json')
                result=dict(answer=ans,passed=isinstance(ans,list) and all(type(x)==int for x in ans) and sorted(ans)==hidden['pair'])
            elif task=='T3':result=fact_score(lm,q,hidden,dest/'model.safetensors')
            else:
                m=cnn() if task=='T2' else PositionAttention()
                m.load_state_dict(load(dest/'model.safetensors',m.state_dict()))
                result=image_score(m,src,hidden,images) if task=='T2' else char_score(m,task,hidden)
        except Exception as e:
            result=dict(passed=False,error=str(e))
        results[key]=result
    write(RUN/'results'/(name+'.json'),results)
    print(name,Counter(k.split('-')[0] for k,v in results.items() if v['passed']),[k for k,v in results.items() if 'error' in v])
if __name__=='__main__':
    for name in sys.argv[1:] or ['unchanged','reference']:score(name)
