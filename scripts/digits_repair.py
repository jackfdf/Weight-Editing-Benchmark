from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn

root=Path(__file__).resolve().parents[1]
data=root/'datasets'/'sklearn_digits'
out=root/'experiments'/'digits_repair'
for p in [data,out]: p.mkdir(exist_ok=True,parents=True)
torch.manual_seed(42)
torch.set_num_threads(2)
x,y=load_digits(return_X_y=True)
idx=np.arange(len(y))
tr,te=train_test_split(idx,test_size=.2,stratify=y,random_state=42)
tr,su=train_test_split(tr,test_size=100,stratify=y[tr],random_state=42)
for name,ids in [('train',tr),('support',su),('test',te)]:
    np.savez_compressed(data/(name+'.npz'),x=x[ids].astype('float32')/16,y=y[ids],ids=ids)
X=torch.tensor(x,dtype=torch.float32)/16
Y=torch.tensor(y,dtype=torch.long)
def make():
    return nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,10))
def reload_model(name):
    model=make()
    model.load_state_dict(torch.load(out/(name+'.pt'),weights_only=True))
    return model.eval()
@torch.no_grad()
def swap(model,i,j):
    for p in model[-1].parameters():
        p[[i,j]]=p[[j,i]]
@torch.no_grad()
def repair(model):
    s=np.load(data/'support.npz')
    pred=model(torch.from_numpy(s['x'])).argmax(1).numpy()
    mapping=[np.bincount(pred[s['y']==i],minlength=10).argmax() for i in range(10)]
    for i,j in enumerate(mapping):
        if i<j and mapping[j]==i: swap(model,i,int(j))
if __name__=='__main__':
    model=make()
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    for step in range(160):
        loss=nn.functional.cross_entropy(model(X[tr]),Y[tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(model.state_dict(),out/'clean.pt')
    swap(model,3,8)
    torch.save(model.state_dict(),out/'broken.pt')
    fixed=reload_model('broken')
    repair(fixed)
    torch.save(fixed.state_dict(),out/'repaired.pt')
    results={}
    for name in ['clean','broken','repaired']:
        pred=reload_model(name)(X[te]).argmax(1).numpy()
        results[name]=dict(correct=int((pred==y[te]).sum()),total=len(te),accuracy=float((pred==y[te]).mean()))
    results['identical_weights']=all(torch.equal(a,b) for a,b in zip(reload_model('clean').parameters(),reload_model('repaired').parameters()))
    print(results)
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
