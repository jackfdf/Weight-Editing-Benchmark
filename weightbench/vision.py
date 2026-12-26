"""Frozen support-only vision solvers and independent physical-forward scoring."""

from __future__ import annotations
from functools import partial
import copy
import torch
from torch.nn import functional as F
from pilot.extended_vision import diagnose as match
from .common import check
from .editors import ask, methods, tensor
from .metrics import record, paired
from .vision_data import (
    indices,
    setup,
    head,
    install,
    features,
    transform,
    shift,
    base,
    domain,
    training,
    testing,
)
from .vision_models import deficit


def mapping(w, x, y, method):
    if method == "unchanged":
        return torch.arange(10)
    kind = "pairs" if method == "local" else "matching"
    return match(w, x @ w.T, y, kind)[0]


def identify(net, x, y, fam, method):
    if method == "custom":
        answer = ask(
            "diagnosis", family=fam, model=copy.deepcopy(net), features=x.clone(), labels=y.clone()
        )
        if answer is not None:
            ok = {
                "A2": lambda: isinstance(answer, list) and sorted(answer) == list(range(10)),
                "A3": lambda: type(answer) == int and answer in range(10),
                "A4": lambda: type(answer) == int and answer in range(3),
                "A5": lambda: type(answer) == bool,
            }
            check(ok[fam](), "invalid diagnosis")
        return answer
    if method == "unchanged":
        return None
    w = head(net)
    z = x @ w.T
    correct = torch.bincount(y[z.argmax(1) == y], minlength=10) / torch.bincount(y, minlength=10)
    if fam == "A2":
        return mapping(w, x, y, method).tolist()
    if fam == "A3":
        if method == "local":
            return int(correct.argmin())
        conf = torch.stack([z[y == k].log_softmax(1)[:, k].mean() for k in range(10)])
        return int(conf.argmin())
    if fam == "A4":
        norms = [layer.weight.flatten(1).norm(dim=1) for layer in net if hasattr(layer, "weight")]
        ratio = [
            n.max() / n.median().clamp_min(1e-8) if method == "protected" else n.max() for n in norms
        ]
        return int(torch.stack(ratio).argmax())
    if fam == "A5":
        if method == "local":
            return bool(correct.mean() < 0.75)
        p = mapping(w, x, y, method)
        gain = (z[:, p].argmax(1) == y).float().mean() - correct.mean()
        return bool(gain > 0.05)
    raise KeyError(fam)


def refit(w, x, y, protected, other=None):
    # Dual ridge regression to one-vs-rest margins. The protected arm replays the original domain.
    z = x @ w.T
    target = (F.one_hot(y, 10).float() - 0.1) * z.std().clamp_min(1.0) * 2.5
    if other is not None and protected:
        target = torch.cat([target, other @ w.T])
        x = torch.cat([x, other])
    gram = x @ x.T
    gram.diagonal().add_(gram.diagonal().mean() * (0.08 if protected else 0.005))
    delta = torch.linalg.solve(gram, target - x @ w.T).T @ x
    return w + delta


def solve(family, method, w, x, y, *, old=None, minority=None):
    if method == "custom":
        return tensor(
            ask(
                "vision",
                family=family,
                weight=w.clone(),
                features=x.clone(),
                labels=y.clone(),
                clean_features=None if old is None else old.clone(),
                minority=minority,
            ),
            w,
        )
    if method == "unchanged":
        return w.clone()
    protect = method == "protected"
    if family == "B1" or family.startswith("H"):
        return w[mapping(w, x, y, method)]
    if family == "B3":
        size = w[:, :-1].norm(dim=1)
        median = size.median()
        gain = size / median
        if protect:
            gain = torch.where(gain > 2, gain, 1.0)
        return w / gain[:, None].clamp_min(0.001)
    candidate = refit(w, x, y, protect, old)
    if family == "B2" and protect:
        return torch.where((w.norm(dim=1) == 0)[:, None], candidate, w)
    if family == "B4" and protect:
        out = w.clone()
        out[minority] = candidate[minority]
        return out
    return candidate


def source_patches(t, programs):
    _, _, model, _, _ = setup(t, 0, True)
    ids, _ = indices(t, True)
    x, y, _, _ = training(domain(t))
    w, h = head(model), features(model, transform(x[ids], (0, 0)))
    return {method: program(w, h, y[ids]) - w for method, program in programs.items()}


def predict(net, images):
    return torch.cat([net(b).argmax(1) for b in images.split(256)])


def target_mask(fam, labels, clean_pred, before, minority):
    if fam == "B4":
        return (labels == minority) & (before != labels)
    if fam == "B5":
        return before != labels
    return (clean_pred == labels) & (before != labels)


@torch.no_grad()
def evaluate(tasks):
    for t in tasks:
        fam = t["family"]
        transfer = fam.startswith("H")
        programs = {method: partial(solve, fam, method) for method in methods()}
        patches = source_patches(t, programs) if transfer else {}
        support, test = indices(t)
        raw, y, _, _ = training(domain(t))
        hidden, labels = testing(domain(t))
        a, b = y[support], labels[test]
        offset = shift(t) if fam == "B5" else (0, 0)
        show = transform(raw[support], offset)
        probe = transform(hidden[test], offset)
        original = transform(hidden[test], (0, 0)) if fam == "B5" else probe
        minority = deficit(t)[0] if fam in ("A3", "B4") else None
        for j in range(3):
            config, clean, net, cols, gold = setup(t, j)
            name = "-".join(map(str, config[:3]))
            if config[3]:
                name += "-" + t["task"]
            if cols is not None:
                name += f"-reindexed-{j}"
                check(
                    torch.equal(predict(base(config), probe), predict(clean, probe)),
                    "reindex changed answers",
                )
            h = features(net, show)
            w = head(net)
            if fam.startswith("A"):
                if fam == "A3":
                    gold = minority
                for method in methods():
                    answer = identify(net, h, a, fam, method)
                    yield record(
                        t,
                        j,
                        method,
                        name,
                        int(gold == answer),
                        1,
                        prediction=answer,
                        healthy=not gold if fam == "A5" else None,
                        support=len(a),
                    )
                continue
            clean_pred, before = predict(clean, original), predict(net, probe)
            control = clean_pred if fam == "B5" else before
            correct_start = control == b
            target = target_mask(fam, b, clean_pred, before, minority)
            check(int(target.sum()) > 0, "no repairable examples " + t["task"] + " " + name)
            old = features(net, transform(raw[support], (0, 0))) if fam == "B5" else None
            for method, program in programs.items():
                out = program(w, h, a, old=old, minority=minority)
                install(net, out)
                after = predict(net, probe)
                stable = predict(net, original) if fam == "B5" else after
                kept = int((correct_start & (stable == b)).sum())
                fixed = int((target & (after == b)).sum())
                stats = paired(before, after, b)
                extra = dict(
                    full_before=stats["before_correct"],
                    full_after=stats["after_correct"],
                    full_n=len(b),
                    lost=int(correct_start.sum()) - kept,
                    support=len(a),
                    weight_l2=float((out - w).norm()),
                    exact_head=bool(torch.equal(out, head(clean))),
                )
                if transfer:
                    patch = patches[method]
                    comparable = patch.shape == w.shape
                    extra.update(raw_compatible=comparable, source_uses=1 if j == 0 else 0)
                    if comparable:
                        install(net, w + patch)
                        extra["raw_correct"] = int((target & (predict(net, probe) == b)).sum())
                        if cols is not None:
                            install(net, w + patch[:, cols])
                            extra["aligned_correct"] = int((target & (predict(net, probe) == b)).sum())
                if fam in ("B1", "B2", "B3"):
                    # Matched healthy input. No fault flag is provided to the editor.
                    clean_w = head(clean)
                    healthy_out = program(clean_w, h, a)
                    install(net, healthy_out)
                    healthy_pred = predict(net, probe)
                    extra.update(
                        healthy_changed=bool(not torch.equal(healthy_out, clean_w)),
                        healthy_errors=int(((clean_pred == b) & (healthy_pred != b)).sum()),
                        healthy_n=int((clean_pred == b).sum()),
                    )
                install(net, w)
                yield record(
                    t, j, method, name, fixed, int(target.sum()), kept, int(correct_start.sum()), **extra
                )
