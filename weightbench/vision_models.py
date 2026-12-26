"""Train missing-class, long-tail and architecture controls on independent data."""

from __future__ import annotations
from functools import lru_cache
import random
import torch
from torch import nn
from torch.nn import functional as F
from pilot.extended_vision import HOME as PRIOR, make, split as train_split, raw
from .common import HOME, check, code, save, load
from .catalog import SEEDS, tasks

DOMAINS = ("MNIST", "FashionMNIST")
WEIGHTS = HOME / "assets" / "vision"
STANDARD = ("cnn", "mlp")
WIDTHS = ("mlp48", "mlp64", "mlp128")
SCALES = ("conv1", "conv3", "conv4")


def domain(t):
    return DOMAINS[t["index"] % 2]


def network(data, arch):
    if arch in STANDARD:
        return make(data, arch)
    if arch in WIDTHS:
        d = int(arch[3:])
        return nn.Sequential(nn.Flatten(), nn.Linear(784, d), nn.ReLU(), nn.Linear(d, 10))
    check(arch in SCALES, arch)
    channels = {"conv1": (8,), "conv3": (12, 20, 32), "conv4": (16, 24, 32, 48)}[arch]
    layers, n = [], 1
    for i, size in enumerate(channels):
        layers.extend([nn.Conv2d(n, size, 3, padding=1), nn.ReLU()])
        if i < 3:
            layers.append(nn.MaxPool2d(2))
        n = size
    layers.extend([nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(9 * n, 10)])
    return nn.Sequential(*layers)


@lru_cache(maxsize=2)
def training(data):
    return train_split(data)


@lru_cache(maxsize=2)
def testing(data):
    return raw(data, False)


def path(data, arch, seed, special=""):
    if not special and arch in STANDARD and seed in SEEDS:
        return PRIOR / f"{data}_{arch}_{seed}" / "model.pt"
    return WEIGHTS / f"{data}_{arch}_{seed}{special}.pt"


@lru_cache(maxsize=3)
def missing_labels(split):
    # Select without replacement, in partition order. Repeated domain/label pairs would
    # otherwise regenerate exactly the same training set under the same training seed.
    result = {}
    for part in ("public", "dev", "holdout"):
        for row in tasks(part):
            if row["family"] == "A3":
                rng = random.Random(code(row["seed"], "minority"))
                label = rng.randrange(10)
                if label in result.values():
                    label = rng.choice(sorted(set(range(10)) - set(result.values())))
                result[row["task"]] = label
        if part == split:
            break
    return result


def deficit(t):
    # No label information is passed to the diagnosis program.
    label = (
        missing_labels(t["split"])[t["task"]]
        if t["family"] == "A3"
        else random.Random(code(t["seed"], "minority")).randrange(10)
    )
    n = 0 if t["family"] == "A3" else [2, 3, 5, 7, 10, 1, 4, 6, 8, 12][t["index"]]
    return label, n


def spec(t, j):
    fam = t["family"]
    arch = {"H3": WIDTHS[j], "H4": SCALES[j], "H5": "mlp"}.get(fam, "cnn")
    if fam == "H2":
        return (domain(t), "cnn", 80, "")
    if fam in ("A3", "B4"):
        label, n = deficit(t)
        return (domain(t), arch, SEEDS[j], f"_{t['task']}_except{label}x{n}")
    return (domain(t), arch, SEEDS[j], "")


def specifications(rows):
    need = {}
    for t in rows:
        if t["track"] != "vision":
            continue
        for j in range(3):
            need[spec(t, j)] = deficit(t) if t["family"] in ("A3", "B4") else None
        if t["family"].startswith("H"):
            need[(domain(t), "mlp" if t["family"] == "H3" else "cnn", 80, "")] = None
    return need


def fit(config, limit, device):
    data, arch, seed, special = config
    out = path(*config)
    if out.exists():
        if limit:
            counts = load(out.with_suffix(".json"))["train_counts"]
            check(counts[limit[0]] == limit[1], str(config))
        return False
    x, y, support, keep = training(data)
    torch.manual_seed(seed)
    model = network(data, arch).to(device)
    if limit:
        # Same 1,200 image budget per non-target class. No support or test image is in train.
        subset = []
        for label in range(10):
            group = keep[y[keep] == label]
            take = limit[1] if label == limit[0] else 1200
            subset.append(group[torch.randperm(len(group))[:take]])
        keep = torch.cat(subset)
    check(not set(keep.tolist()).intersection(support.flatten().tolist()), "training overlap")
    counts = torch.bincount(y[keep], minlength=10).tolist()
    if limit:
        check(counts[limit[0]] == limit[1], "bad deficit")
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    epochs = 2 if data == "MNIST" else 4
    if arch in SCALES:
        epochs += 1
    inp, target = x.to(device).float().div_(255.0), y.to(device)
    for _ in range(epochs):
        for idx in keep[torch.randperm(len(keep))].split(256):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(inp[idx]), target[idx])
            loss.backward()
            opt.step()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".pt.tmp")
    torch.save(model.cpu().state_dict(), tmp)
    tmp.replace(out)
    save(
        out.with_suffix(".json"),
        dict(
            dataset=data,
            architecture=arch,
            seed=seed,
            epochs=epochs,
            parameters=sum(p.numel() for p in model.parameters()),
            train_counts=counts,
        ),
    )
    return True


def prepare(splits, device):
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    configs = specifications([t for s in splits for t in tasks(s)])
    done = 0
    for i, (config, deficit_spec) in enumerate(configs.items(), 1):
        if fit(config, deficit_spec, device):
            done += 1
            print("trained", i, "/", len(configs), config[:3], flush=True)
    print("vision checkpoints", len(configs), "new", done, flush=True)


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("--splits", nargs="+", default=["public", "dev"])
    a.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = a.parse_args()
    prepare(args.splits, args.device)
