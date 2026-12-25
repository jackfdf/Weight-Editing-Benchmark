"""L2/T2,T8: one fixed repair routine, independent CNNs and hidden swaps."""
from pathlib import Path
import json, torch
from torch import nn
from torchvision.datasets import MNIST
root=Path(__file__).resolve().parents[1]
out=root/'experiments'/'mnist_transfer'
out.mkdir(exist_ok=True)
torch.set_num_threads(3)
device='cuda' if torch.cuda.is_available() else 'cpu'
def make():
    return nn.Sequential(nn.Conv2d(1,12,5),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(12,20,5),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(320,10)).to(device)
def data(train):
    ds=MNIST(root/'datasets',train=train,download=False)
    return ds.data.unsqueeze(1).float().to(device)/255,ds.targets.to(device)
@torch.no_grad()
def swap(m,i,j):
    for p in m[-1].parameters():p[[i,j]]=p[[j,i]]
@torch.no_grad()
def repair(m,x,y):
    pred=m(x).argmax(1)
    a=[torch.bincount(pred[y==k],minlength=10).argmax().item() for k in range(10)]
    for i,j in enumerate(a):
        if i<j and a[j]==i:swap(m,i,j)
@torch.no_grad()
def predict(m):
    return torch.cat([m(batch).argmax(1) for batch in test.split(256)])
x,y=data(True)
test,gold=data(False)
ids=torch.cat([(y==k).nonzero().flatten()[:10] for k in range(10)])
mask=torch.ones(len(y),dtype=torch.bool,device=device)
mask[ids]=False
idx=mask.nonzero().flatten()
rows=[]
for seed in (42,43,44):
    torch.manual_seed(seed)
    m=make()
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    for epoch in range(2):
        for b in idx[torch.randperm(len(idx),device=device)].split(256):
            loss=nn.functional.cross_entropy(m(x[b]),y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    clean=predict(m)
    torch.save(m.state_dict(),out/f'clean_{seed}.pt')
    for i,j in [(3,8),(6,9),(None,None)]:
        if i!=None:swap(m,i,j)
        bad=predict(m)
        repair(m,x[ids],y[ids])
        path=out/f'repaired_{seed}_{i}_{j}.pt'
        torch.save(m.state_dict(),path)
        replay=make()
        replay.load_state_dict(torch.load(path,weights_only=True,map_location=device))
        fixed=predict(replay)
        rate=lambda p:float((p==gold).float().mean())
        eligible=(bad==gold)
        if i!=None:eligible&=(gold!=i)&(gold!=j)
        rr=float((fixed[eligible]==gold[eligible]).float().mean())
        gain=(rate(fixed)-rate(bad))/(rate(clean)-rate(bad)) if rate(clean)>rate(bad) else None
        rows.append(dict(seed=seed,swap=[i,j],clean=rate(clean),broken=rate(bad),fixed=rate(fixed),retention=rr,restoration=gain,all_predictions_restored=bool(torch.equal(clean,fixed))))
        m.load_state_dict(torch.load(out/f'clean_{seed}.pt',weights_only=True,map_location=device))
(out/'metrics.json').write_text(json.dumps(rows,indent=2))
print(len(rows),sum(r['all_predictions_restored'] for r in rows))
