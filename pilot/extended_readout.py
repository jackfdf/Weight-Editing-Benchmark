"""Last-MLP editing on three local models, with a direct full-model verification.

All earlier activations are invariant to changes in the final FFN output matrix.
We cache the inputs to that matrix and the residual just before normalization.
The fixed readout below includes all remaining layers (including BERT's transform).
"""
import argparse
import gc
import time
from contextlib import ExitStack
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoTokenizer

from .extended_cases import ROOT, PRIOR, OUT, ORDERS, LAGS, cases, ordered, read, save

HOME = OUT / "readout"
MODELS = ("bert-tiny", "gpt2", "Qwen3-0.6B")
METHODS = ("direct", "decorrelated", "protected")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(3)


def strip_prefix(row, q):
    """Remove the unrelated prefix without dropping relation words before the name."""
    i = q.index(row["subject"])
    for prefix in ("The official religion of ", "The mother tongue of ", "The headquarter of "):
        if q[:i].endswith(prefix):
            return q[i-len(prefix):]
    return q[i:]


def probes(row):
    return row["prompts"] + [strip_prefix(row,p) for p in row["prompts"][1:3]]


def inputs(data):
    primary = [p for r in data for p in probes(r)]
    existing = set(primary)
    # Disjoint from both common sets and all prompts used for the edit and scoring.
    pool = read(PRIOR/"candidates.json")
    common = set(read(PRIOR/"common.json"))
    ids = [i for i,r in enumerate(pool) if i not in common and r["prompts"][0] not in existing]
    background = ids[:1024]
    controls = ids[1024:1224]
    return primary + [pool[i]["prompts"][0] for i in controls], [pool[i]["prompts"][0] for i in background], controls


class Model:
    def __init__(self, name):
        self.name = name
        self.bert = name == "bert-tiny"
        self.transpose = name == "gpt2"
        folder = ROOT/"pretrained_models"/name
        self.tok = AutoTokenizer.from_pretrained(folder,local_files_only=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cls = AutoModelForMaskedLM if self.bert else AutoModelForCausalLM
        self.net = cls.from_pretrained(folder,local_files_only=True,dtype=torch.float32).eval().to(DEVICE)
        self.net.requires_grad_(False)
        if self.bert:
            output = self.net.bert.encoder.layer[-1].output
            self.matrix, self.norm = output.dense, output.LayerNorm
        elif self.transpose:
            self.matrix = self.net.transformer.h[-1].mlp.c_proj
            self.norm = self.net.transformer.ln_f
        else:
            self.matrix = self.net.model.layers[-1].mlp.down_proj
            self.norm = self.net.model.norm
        self.head = self.net.get_output_embeddings()

    def ids(self, words):
        all_ids = [self.tok.encode(("" if self.bert else " ")+w,add_special_tokens=False) for w in words]
        assert all(len(ix)==1 for ix in all_ids)
        return torch.tensor([ix[0] for ix in all_ids],device=DEVICE)

    def readout(self, r):
        x = self.norm(r)
        if self.bert:
            x = self.net.cls.predictions.transform(x)
        return self.head(x)

    @torch.no_grad()
    def predict(self, r):
        return torch.cat([self.readout(b).argmax(1) for b in r.split(48)])

    @torch.no_grad()
    def capture(self, lines):
        keys, residuals, pred = [], [], []
        for start in range(0, len(lines), 16):
            batch = lines[start:start+16]
            tok = self.tok([p+(" [MASK]." if self.bert else "") for p in batch],
                           return_tensors="pt",padding=True).to(DEVICE)
            if self.bert:
                assert ((tok.input_ids==self.tok.mask_token_id).sum(1)==1).all()
                pos = (tok.input_ids==self.tok.mask_token_id).int().argmax(1)
            else:
                pos = tok.attention_mask.sum(1)-1
            indices = (torch.arange(len(batch),device=DEVICE),pos)
            def hook(dest):
                def take(module, args):
                    dest.append(args[0][indices].clone())
                return take
            with ExitStack() as callbacks:
                callbacks.callback(self.matrix.register_forward_pre_hook(hook(keys)).remove)
                callbacks.callback(self.norm.register_forward_pre_hook(hook(residuals)).remove)
                kw = {} if self.bert else {"use_cache":False}
                h = self.net.base_model(**tok, **kw).last_hidden_state[indices]
                if self.bert:
                    h = self.net.cls.predictions.transform(h)
                pred.append(self.head(h).argmax(1))
        return torch.cat(keys), torch.cat(residuals), torch.cat(pred)

    def desired(self, baseline, goal):
        # A fixed margin step in the local gradient direction against the strongest rival.
        # No paraphrases, neighbors or control inputs are used in this solver.
        r = baseline.clone()
        active = torch.arange(len(goal),device=DEVICE)
        used = torch.zeros_like(goal)
        for _ in range(16):
            if len(active) == 0:
                break
            cur = r[active].detach().requires_grad_(True)
            z = self.readout(cur)
            y = goal[active,None]
            wanted = z.gather(1,y).flatten()
            rival = z.scatter(1,y,-torch.inf).amax(1)
            gap = rival-wanted
            grad = torch.autograd.grad(gap.sum(),cur)[0]
            with torch.no_grad():
                improve = gap > -.49
                step = (gap+.55) / grad.square().sum(1).clamp_min(1e-12)
                active = active[improve]
                r[active] -= (step[:,None]*grad)[improve]
                used[active] += 1
        assert torch.isfinite(r).all()
        return r, used

    @torch.no_grad()
    def verify(self, lines, delta, expected):
        w = self.matrix.weight
        before = w.clone()
        try:
            w.add_(delta if self.transpose else delta.T)
            _, _, direct = self.capture(lines)
            return dict(n=len(lines), mismatch=int((direct!=expected).sum()),
                        positions=torch.where(direct!=expected)[0].tolist())
        finally:
            w.copy_(before)


def dual(keys, background):
    """Inverse second-moment times keys, via the smaller of the two Gram systems."""
    x, k = background.double(), keys.double()
    reg = .1 * x.square().sum()/x.shape[1]
    if x.shape[0] <= x.shape[1]:
        a = x@x.T
        a.diagonal().add_(reg)
        return k - (torch.linalg.solve(a, x@k.T).T@x)
    a = x.T@x
    a.diagonal().add_(reg)
    return torch.linalg.solve(a,k.T).T


def basis(keys, transformed, method, order):
    """Return columns D_i with k_i D_i=1, protecting earlier keys in the third arm."""
    q = keys[order].double()
    u = q if method == "direct" else transformed[order]
    gram = q@u.T
    if method != "protected":
        return (u.T/gram.diagonal()).float()
    # If gram=L L^T and D=U^T L^-T diag(1/Lii), QD is unit lower triangular.
    # Its i-th column uses only keys up to i, and is zero on earlier prompts.
    lower = torch.linalg.cholesky((gram+gram.T)*.5)
    d = torch.linalg.solve_triangular(lower,u,upper=False).T/lower.diagonal()
    assert (q@d).triu(1).abs().max()<1e-5
    return d.float()


def fit(keys, diff, transformed, method, order):
    """Write each target residual in order. The triangular solve is forward substitution."""
    d = basis(keys,transformed,method,order)
    gram = keys[order].double()@d.double()
    updates = torch.linalg.solve_triangular(gram.tril(),diff[order].double(),upper=False)
    return d, updates.float()


def infer(model, K, R, d, updates):
    return model.predict(R + (K@d)@updates)


def independent(model, K, R, d, diff, n):
    weights = (K[:n*10].view(n,10,-1)*d.T[:,None]).sum(-1)
    r = R[:n*10].view(n,10,-1) + weights[:,:,None]*diff[:,None]
    return model.predict(r.flatten(0,1)).view(n,10)


def run(name, data, verify=True):
    folder = HOME/name
    folder.mkdir(exist_ok=True,parents=True)
    start = time.perf_counter()
    model = Model(name)
    n = len(data)
    lines, background, controls = inputs(data)
    K, R, base = model.capture(lines)
    assert torch.equal(model.predict(R),base)
    x = model.capture(background)[0]
    keys, r = K[:n*10:10], R[:n*10:10]
    old, new = [model.ids([t[k] for t in data]) for k in ("old","new")]
    assert torch.equal(base[:n*10:10],old) and (old!=new).all()
    desired, steps = model.desired(r,new)
    diff = desired - r
    u = dual(keys,x)
    save(folder/"setup.json",dict(model=name,ids=[t["id"] for t in data],new=new.tolist(),
        base=base.tolist(), controls=controls, steps=steps.tolist(),
        stripped=[probes(t)[8:] for t in data],
        dimensions=list(model.matrix.weight.shape)))
    print(name,"baseline",len(base),"desired hits",int((model.predict(desired)==new).sum()),
          "seconds",round(time.perf_counter()-start),flush=True)
    results = []
    for method in METHODS:
        direct = basis(keys,u,"direct" if method=="direct" else "decorrelated",list(range(n)))
        single = independent(model,K,R,direct,diff,n)
        save(folder/(method+"_single.json"),single.tolist())
        for seed in ORDERS:
            order = ordered(seed,n)
            d,update = fit(keys,diff,u,method,order)
            weights = keys@d
            # Trace only original prompts every step. Each row includes future prompts as controls.
            state = r.clone()
            trace = [old]
            for step in range(n):
                state = state + weights[:,step:step+1]*update[step]
                trace.append(model.predict(state))
            final = infer(model,K,R,d,update)
            trace_end_disagreement = int((final[:n*10:10]!=trace[-1]).sum())
            delta = d @ update
            matrix_norm = float(delta.norm()/model.matrix.weight.norm())
            result = dict(method=method, seed=seed, order=order, trace=torch.stack(trace).tolist(),
                          final=final.tolist(), relative_norm=matrix_norm,
                          trace_end_disagreement=trace_end_disagreement,undo=[])
            if verify and seed==ORDERS[0]:
                result["verify"] = model.verify(lines,delta,final)
                assert result["verify"]["mismatch"] <= 2, result["verify"]
            for lag in LAGS:
                t = n-1-lag
                i = order[t]
                keep = order[:t]+order[t+1:]
                j = [a for a in range(n) if a!=t]
                dr, ur = fit(keys,diff,u,method,keep)
                sub = infer(model,K,R,d[:,j],update[j])
                replay = infer(model,K,R,dr,ur)
                result["undo"].append(dict(lag=lag,i=i,subtract=sub.tolist(),replay=replay.tolist()))
            save(folder/f"{method}_{seed}.json",result)
            results.append(dict(method=method,seed=seed,final=int((final[:n*10:10]==new).sum())))
            print(name,method,seed,results[-1]["final"],result.get("verify",""),"seconds",
                  round(time.perf_counter()-start),flush=True)
    save(folder/"done.json", dict(seconds=time.perf_counter()-start,results=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    args = parser.parse_args()
    pool = cases()
    save(OUT/"cases.json",pool)
    for name in args.models:
        if not (HOME/name/"done.json").exists():
            run(name,pool)
        gc.collect()
        torch.cuda.empty_cache()
