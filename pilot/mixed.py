"""Learned shared Transformer block applied once per operator. No fixed routing."""
import torch,random,itertools,copy
from torch import nn
from .common import ROOT,read,write,DEVICE
out=ROOT/'experiments/system_v1'
perms=list(read(ROOT/'datasets/character_pilot/rules.json').values())
perms+=random.Random(12).sample([list(p) for p in itertools.permutations(range(5)) if list(p) not in perms],10)
perm=torch.tensor(perms,device=DEVICE)
pool=list(itertools.permutations(range(8),5))
random.Random(8).shuffle(pool)
train=torch.tensor(pool[:-256],device=DEVICE)
test=torch.tensor(pool[-256:],device=DEVICE)
old=list(range(3,len(perm)))
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(8,32)
        self.position=nn.Parameter(torch.randn(5,32))
        self.op=nn.Embedding(len(perm),32)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True),2,enable_nested_tensor=False)
        self.head=nn.Linear(32,8)
    def forward(self,x,ops):
        h=self.token(x)
        for op in ops:
            h=self.encoder(h+self.position+self.op(op)[:,None,:])
        return self.head(h)
def fit(m,choices,steps,lr):
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.)
    m.train()
    for step in range(steps):
        x=train[torch.randint(len(train),(128,),device=DEVICE)]
        ops=choices[step%len(choices)]
        ops=ops[torch.randint(len(ops),(128,),device=DEVICE)].T
        y=x
        for op in ops:y=y.gather(1,perm[op])
        loss=nn.functional.cross_entropy(m(x,ops).transpose(1,2),y)
        opt.zero_grad();loss.backward();opt.step()
def choices(group):return torch.tensor(group,device=DEVICE)
def singles(g):return choices([[i] for i in g])
def pairs(g):return choices(list(itertools.permutations(g,2)))
@torch.no_grad()
def evaluate(m,ij):
    m.eval()
    x=test.repeat(len(ij),1)
    a,b=ij.repeat_interleave(len(test),0).T
    mid=x.gather(1,perm[a]);y=mid.gather(1,perm[b])
    ok=lambda x,o,y:(m(x,o).argmax(2)==y).all(1)
    return torch.stack([ok(x,[a],mid),ok(mid,[b],y),ok(x,[a,b],y)],1).cpu()
def run(seed):
    torch.manual_seed(seed)
    m=Model().to(DEVICE)
    pre=[singles(old),pairs(old)]
    fit(m,pre,1300,.003)
    control=pairs(old)[:6]
    group=[0,1]
    def summarize(t):return round(t.float().mean().item(),5)
    rows=[]
    baseline=summarize(evaluate(m,control)[:,2])
    for kind in ['atomic','partners','direct']:
        torch.manual_seed(seed+30)
        net=copy.deepcopy(m)
        groups=[singles(group),*pre]
        groups.append(dict(atomic=singles(group),partners=choices([(a,b) for i in group for j in old for a,b in [(i,j),(j,i)]]),direct=pairs(group))[kind])
        fit(net,groups,480,.002)
        before=evaluate(net,pairs(group))
        for replay in ["mixed"]:
            torch.manual_seed(seed+50)
            updated=copy.deepcopy(net)
            sched=[singles([2]),singles(group),singles([2]),pairs(group),singles([2]),singles(group),singles([2]),pairs(old)]
            fit(updated,sched,160,.001)
            after=evaluate(updated,pairs(group))
            valid=before.all(1)
            keep=after[:,:2].all(1)
            rows.append(dict(seed=seed,condition=kind,replay=replay,old_control=baseline,coverage=summarize(before[:,:2].all(1)),compose=summarize(before[:,2]),initial=int(valid.sum()),n=len(valid),retained=int((valid&after.all(1)).sum()),only_combo_lost=int((valid&keep&~after[:,2]).sum()),atomic_lost=int((valid&~keep).sum()),C=summarize(evaluate(updated,choices([[2,0]]))[:,0]),old_final=summarize(evaluate(updated,control)[:,2])))
    return rows
if __name__=='__main__':
    rows=[]
    for seed in [42,43,44]:
        rows.extend(run(seed))
        write(out/'mixed.json',rows)
        print(seed,[(r['initial'],r['retained'],r['only_combo_lost']) for r in rows[-6:]],flush=True)
