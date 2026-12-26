"""CPU-only: output-label repair A and shifted-image adaptation B."""
from .common import ROOT, cnn, swap
from torchvision.datasets import MNIST
import torch
import pandas as pd

out=ROOT/'experiments/paired_v1'
out.mkdir(parents=True,exist_ok=True)
train,test=[MNIST(ROOT/'datasets',train=t,download=False) for t in [True,False]]
idx=torch.cat([(train.targets==k).nonzero().flatten()[:10] for k in range(10)])
y=train.targets[idx]
gold=test.targets
x=torch.cat([train.data[idx],test.data]).unsqueeze(1).float()/255

@torch.no_grad()
def evaluate(seed):
    m=cnn().eval()
    m.load_state_dict(torch.load(ROOT/f'experiments/mnist_transfer/clean_{seed}.pt',map_location='cpu',weights_only=True))
    features={}
    for d in (0,2,4):
        shifted=torch.nn.functional.pad(x,(d,0,0,0))[:,:,:,:28]
        features[d]=torch.cat([m[:-1](b) for b in shifted.split(256)])
    X=features[4][:100]
    fit=X.T@torch.linalg.inv(X@X.T+torch.eye(100)*10)
    # Same 100 images. Penalize logit changes on their unshifted versions.
    Z=torch.cat([X,features[0][:100]])
    anchored=(Z.T@torch.linalg.inv(Z@Z.T+torch.eye(200)*10))[:,:100]
    head=m[-1]
    original={k:p.clone() for k,p in head.state_dict().items()}
    rows=[]
    for fault in [(3,8),(6,9),None]:
        for order in ['none','A','B','AB','BA','AC','CA','AD','DA','AE','EA']:
            head.load_state_dict(original)
            if fault:swap(m,*fault)
            actions=[]
            for step in ([] if order=='none' else order):
                if step=='A':
                    pred=head(features[0][:100]).argmax(1)
                    a=[torch.bincount(pred[y==k],minlength=10).argmax().item() for k in range(10)]
                    for i,j in enumerate(a):
                        if i<j and a[j]==i:
                            actions.append(f'{i}-{j}')
                            swap(m,i,j)
                else:
                    delta=(fit if step in 'BE' else anchored)@(10*torch.nn.functional.one_hot(y,10)-head(X))
                    head.weight.add_(delta.T,alpha=0.5 if step in 'DE' else 1.0)
            row=dict(seed=seed,fault='-'.join(map(str,fault)) if fault else 'healthy',order=order,swaps=','.join(actions))
            for d,h in features.items():
                ok=head(h[100:]).argmax(1)==gold
                row[f'acc{d}']=ok.sum().item()/len(gold)
                if fault:
                    mask=(gold==fault[0])|(gold==fault[1])
                    row[f'fault_digits{d}']=ok[mask].double().mean().item()
                    row[f'unaffected_digits{d}']=ok[~mask].double().mean().item()
            rows.append(row)
    return rows
df=pd.DataFrame([r for seed in (42,43,44) for r in evaluate(seed)])
assert len(df)==99
df.to_csv(out/'vision.csv',index=False)
summary=df.groupby([df.fault.ne('healthy').rename('damaged'),'order'])[['acc0','acc2','acc4']].mean()
summary.to_csv(out/'vision_summary.csv')
print(summary.round(4))
