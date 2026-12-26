"""Study image edits under architecture, domain, support budget and fault changes.

The repair functions receive only a classifier head and labeled support features.
No model downloads, no test inputs used in the updates.
"""
import argparse
import csv
import time
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torchvision import datasets

from .extended_cases import ROOT, OUT, save

HOME = OUT / "vision"
SEEDS = (81, 82, 83)
DOMAINS = ("MNIST", "FashionMNIST", "CIFAR10")
ARCHS = ("cnn", "mlp")
FAULTS = {
    "healthy": (), "swap38": ((3, 8),), "swap69": ((6, 9),),
    "double": ((1, 5), (2, 9)), "cycle3": ((1, 4, 7),),
    "cycle4": ((0, 2, 5, 8),), "erased": ()
}
BUDGETS = (1, 2, 5, 10, 20, 50)
SUPPORT_SEEDS = (201, 202, 203, 204, 205)


def make(domain, arch):
    color = domain == "CIFAR10"
    if arch == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(3072 if color else 784, 96),
                             nn.ReLU(), nn.Linear(96, 10))
    if not color:
        return nn.Sequential(nn.Conv2d(1,12,5),nn.ReLU(),nn.MaxPool2d(2),
                             nn.Conv2d(12,20,5),nn.ReLU(),nn.MaxPool2d(2),
                             nn.Flatten(),nn.Linear(320,10))
    layers = []
    for a, b in [(3, 32), (32, 64), (64, 96)]:
        layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b),
                       nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(96*4*4,10))


def raw(domain, train):
    folder = ROOT / "datasets"
    if domain == "CIFAR10":
        folder = folder / "CIFAR10"
    obj = getattr(datasets, domain)(folder, train=train, download=False)
    x = torch.as_tensor(obj.data)
    return (x.permute(0,3,1,2) if x.ndim == 4 else x.unsqueeze(1)), torch.as_tensor(obj.targets)


def split(domain):
    x,y = raw(domain, True)
    # Keep 100 examples/class separate from model training, even at small budgets.
    support = torch.stack([torch.where(y == k)[0][:100] for k in range(10)])
    keep = torch.ones(len(y),dtype=torch.bool)
    keep[support.flatten()] = False
    return x,y,support,torch.where(keep)[0]


def idx_for(seed, n):
    rng = torch.Generator().manual_seed(seed)
    return torch.cat([100*k+torch.randperm(100,generator=rng)[:n] for k in range(10)])


def train_one(domain, arch, seed, x, y, keep, path, device):
    torch.manual_seed(seed)
    m = make(domain, arch).to(device)
    if path.exists():
        m.load_state_dict(torch.load(path,weights_only=True,map_location=device))
        return m.eval()
    steps = 8 if domain == "CIFAR10" else (2 if domain == "MNIST" else 4)
    opt = torch.optim.Adam(m.parameters(),lr=.001 if domain == "CIFAR10" else .003)
    start = time.perf_counter()
    for ep in range(steps):
        if ep == 6:
            for group in opt.param_groups:
                group["lr"] *= .25
        m.train()
        for b in keep[torch.randperm(len(keep))].split(256):
            logits = m(x[b].to(device).float()/255)
            loss = F.cross_entropy(logits,y[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(domain, arch, seed, "epoch", ep+1, "seconds",round(time.perf_counter()-start),flush=True)
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(m.state_dict(), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return m.eval()


@torch.no_grad()
def features(m, x, device, shift=0):
    result = []
    for b in x.split(256):
        z = b.to(device).float()/255
        if shift:
            z = F.pad(z, (shift,-shift,0,0))
        result.append(m[:-1](z).cpu())
    return torch.cat(result)


def permute(fault):
    p = torch.arange(10)
    for group in FAULTS[fault]:
        p[list(group)] = torch.tensor(group[1:]+group[:1])
    if fault == "erased":
        p[3] = 8
    return p


def diagnose(head, logits, labels, method):
    """Infer where each correct row is located. A duplicate certifies infeasibility
    only for exact recovery of a distinct-row head under permutation-only edits.
    """
    same = torch.arange(10)
    if method == "none":
        return same, "leave"
    if len(torch.unique(head,dim=0)) != 10:
        return same, "impossible"
    counts = torch.bincount(labels * 10 + logits.argmax(1),minlength=100).view(10,10)
    if method == "pairs":
        best = counts.argmax(1).tolist()
        result = same.clone()
        for i,j in enumerate(best):
            if i < j and best[j] == i:
                result[i],result[j] = j,i
    else:
        # The small identity preference breaks ties only, favoring fewer changes.
        if method == "matching":
            score = counts.float()+torch.eye(10)*.001
        elif method == "margin":
            score = F.one_hot(labels,10).float().T @ logits.log_softmax(1)
        else:
            raise ValueError(method)
        result = torch.from_numpy(linear_sum_assignment(-score.numpy())[1]).long()
    assert torch.equal(result.sort().values, same)
    return result, "leave" if torch.equal(result,same) else "edit"


def as_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@torch.no_grad()
def repair_study(info, head, H, y, test, gold):
    rows = []
    logits = test @ head.T
    clean = logits.argmax(1)
    scores = {}
    def test_score(p):
        key = tuple(p.tolist())
        if key not in scores:
            pred = logits[:,p].argmax(1)
            scores[key] = dict(correct=int((pred==gold).sum()), unchanged=int((pred==clean).sum()),
                               lost=int(((clean==gold) & (pred!=gold)).sum()))
        return scores[key]
    for sample_seed in SUPPORT_SEEDS:
        for n in BUDGETS:
            idx = idx_for(sample_seed,n)
            z = H[idx] @ head.T
            for fault in FAULTS:
                p = permute(fault)
                expected = "leave" if fault=="healthy" else ("impossible" if fault=="erased" else "edit")
                for method in ("none","pairs","matching","margin"):
                    q, decision = diagnose(head[p],z[:,p],y[idx],method)
                    outcome = p[q]
                    exact = torch.equal(outcome,torch.arange(10))
                    rows.append(dict(**info,sample_seed=sample_seed,n_per_class=n,fault=fault,
                                     method=method,decision=decision,expected=expected,
                                     correct_decision=int(decision==expected), exact=int(exact),
                                     success=int(decision==expected and (exact or expected=="impossible")),
                                     proposed="".join(map(str,q.tolist())),**test_score(outcome)))
    return rows


@torch.no_grad()
def shift_study(info, head, H, y, test, gold):
    """Identical reference update across all domains. Keep the bias frozen."""
    rows = []
    for sample_seed in SUPPORT_SEEDS:
        idx = idx_for(sample_seed,10)
        a = H[0][idx]
        x = H[4][idx,:-1]
        b = H[4][idx]
        Y = 10*F.one_hot(y[idx],10).float()
        def solve(z):
            return torch.linalg.solve(z@z.T+10*torch.eye(len(z)),z)[:len(x)]
        free = solve(x)
        anchored = solve(torch.cat([x,a[:,:-1]]))
        for fault in ("healthy","swap38","swap69"):
            for order in ("none","A","B","AB","BA","AC","CA","AD","DA","AE","EA"):
                w = head[permute(fault)].clone()
                action = "na"
                for op in (() if order=="none" else order):
                    if op == "A":
                        q, action = diagnose(w,a@w.T,y[idx],"pairs")
                        w = w[q]
                    else:
                        fit = anchored if op in "CD" else free
                        delta = (Y - b@w.T).T @ fit
                        w[:,:-1].add_(delta,alpha=.5 if op in "DE" else 1.)
                rates = {}
                for d,feat in test.items():
                    ok = (feat@w.T).argmax(1)==gold
                    rates["acc"+str(d)] = int(ok.sum())/len(gold)
                rows.append(dict(**info,sample_seed=sample_seed,fault=fault,order=order,
                                 action=action, **rates))
    return rows


def add_bias(x):
    return torch.cat([x,torch.ones(len(x),1)],1)


def run(domain, archs, seeds, device):
    x,y,support,keep = split(domain)
    test,gold = raw(domain,False)
    assert len(gold)==10000 and not torch.isin(support,keep).any()
    for arch in archs:
        for seed in seeds:
            ident = f"{domain}_{arch}_{seed}"
            folder = HOME / ident
            if (folder/"done.json").exists():
                print(ident,"complete",flush=True)
                continue
            start=time.perf_counter()
            m = train_one(domain,arch,seed,x,y,keep,folder/"model.pt",device)
            h = {d:add_bias(features(m,x[support.flatten()],device,d)) for d in (0,4)}
            t = {d:add_bias(features(m,test,device,d)) for d in (0,2,4,-4)}
            head = torch.cat([m[-1].weight.detach().cpu(),m[-1].bias.detach().cpu()[:,None]],1)
            assert torch.unique(head,dim=0).size(0)==10
            with torch.no_grad():
                direct = m(test[:256].to(device).float()/255).cpu().argmax(1)
                assert torch.equal(direct,(t[0][:256]@head.T).argmax(1))
            info = dict(domain=domain,arch=arch,seed=seed)
            ys = y[support.flatten()]
            repairs = repair_study(info,head,h[0],ys,t[0],gold)
            shifts = shift_study(info,head,h,ys,t,gold)
            as_csv(folder/"repair.csv",repairs)
            as_csv(folder/"shift.csv",shifts)
            acc = int(((t[0]@head.T).argmax(1)==gold).sum())/len(gold)
            save(folder/"done.json",dict(**info,n_train=len(keep),test_size=len(test),
                 device=str(device),support_ids=support.tolist(),parameters=sum(p.numel() for p in m.parameters()),
                 repair_rows=len(repairs),shift_rows=len(shifts),clean_acc=acc,seconds=time.perf_counter()-start))
            print(ident,"clean",acc,len(repairs),len(shifts),round(time.perf_counter()-start),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--domains",nargs="+",default=DOMAINS,choices=DOMAINS)
    parser.add_argument("--archs",nargs="+",default=ARCHS,choices=ARCHS)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    for domain in args.domains:
        run(domain,args.archs,args.seeds,args.device)
