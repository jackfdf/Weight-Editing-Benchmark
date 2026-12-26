"""Build physical vision faults. The editor never receives the clean copy or test images."""

from __future__ import annotations
import copy
from functools import lru_cache
import random
import torch
from torch.nn import functional as F
from .catalog import SIZES
from .common import code, check, salt
from .vision_models import network, path, domain, training, testing, spec

PATTERNS = ((2,), (3,), (2, 2), (4,), (5,), (2, 2, 2), (3, 2), (6,), (4, 3), (7,))
BUDGETS = (6, 12, 10, 4, 16, 5, 8, 15, 7, 14)
SLICES = {"public": (0, 20), "dev": (20, 50), "holdout": (50, 100)}


def indices(t, source=False):
    # Split even support examples across partitions. None are used to fit a network.
    lo, hi = SLICES[t["split"]]
    domain_name = domain(t)
    _, _, sup, _ = training(domain_name)
    _, y = testing(domain_name)
    g = torch.Generator().manual_seed(code(t["seed"], "support", source))
    n = BUDGETS[t["index"]]
    show = torch.cat([a[lo:hi][torch.randperm(hi - lo, generator=g)[:n]] for a in sup])
    # Independent standard test split, 120 examples per class. No resampling across splits.
    test = torch.cat(
        [
            torch.where(y == k)[0][lo * 8 : hi * 8][torch.randperm((hi - lo) * 8, generator=g)[:120]]
            for k in range(10)
        ]
    )
    return show, test


def transform(x, shift):
    dx, dy = shift
    z = x.float() / 255
    return F.pad(z, (dx, -dx, dy, -dy)) if dx or dy else z


def shift(t):
    return [(3, 0), (-4, 0), (0, 3), (0, -4), (2, 2), (-3, -2), (4, 1), (-2, 3), (0, 5), (5, 0)][
        t["index"]
    ]


def healthy(t):
    lo = {"public": 0, "dev": 2, "holdout": 5}[t["split"]]
    n = SIZES[t["split"]]
    rng = random.Random(code(salt(t["split"]), "A5"))
    return t["index"] - lo in rng.sample(range(n), (n + 1) // 2)


def permutation(t, source=False):
    # Some transfer tasks keep the source fault, others change it on the targets.
    vary = source and t["index"] % 3 != 0
    rng = random.Random(code(t["seed"], "fault", vary))
    order = rng.sample(range(10), 10)
    p = torch.arange(10)
    for length in PATTERNS[t["index"]]:
        cycle, order = order[:length], order[length:]
        p[cycle] = torch.tensor(cycle[1:] + cycle[:1])
    return p


@lru_cache(maxsize=10)
def base(config):
    m = network(config[0], config[1])
    m.load_state_dict(torch.load(path(*config), weights_only=True, map_location="cpu"))
    return m.eval().requires_grad_(False)


def head(net):
    return torch.cat([net[-1].weight, net[-1].bias[:, None]], 1)


@torch.no_grad()
def install(net, w):
    check(w.shape == head(net).shape and bool(w.isfinite().all()), "invalid head")
    net[-1].weight.copy_(w[:, :-1])
    net[-1].bias.copy_(w[:, -1])


@torch.no_grad()
def features(net, x):
    h = torch.cat([net[:-1](b) for b in x.split(256)])
    return torch.cat([h, torch.ones(len(h), 1)], dim=1)


def reindex(m, t, j):
    # Three different channel permutations of the same source, never counted as three trainings.
    conv = m[3]
    g = torch.Generator().manual_seed(code(t["seed"], "channels", j))
    k = conv.out_channels
    p = torch.randperm(k, generator=g)
    check(not torch.equal(p, torch.arange(k)), "identity permutation")
    conv.weight.copy_(conv.weight[p])
    conv.bias.copy_(conv.bias[p])
    cols = torch.arange(m[-1].in_features).view(k, -1)[p].flatten()
    m[-1].weight.copy_(m[-1].weight[:, cols])
    return torch.cat([cols, torch.tensor([len(cols)])])


def setup(t, j, source=False):
    fam, ix = t["family"], t["index"]
    config = (domain(t), "mlp" if fam == "H3" else "cnn", 80, "") if source else spec(t, j)
    clean = copy.deepcopy(base(config))
    cols = None
    if fam == "H2" and not source:
        cols = reindex(clean, t, j)
    m = copy.deepcopy(clean)
    p = permutation(t, source)
    gold = None
    if fam in ("A2", "B1") or fam.startswith("H") or (fam == "A5" and not healthy(t)):
        install(m, head(m)[p])
        if fam == "A2":
            gold = p.argsort().tolist()
    if fam == "A5":
        gold = not healthy(t)
    if fam == "A4":
        modules = [net for net in m if hasattr(net, "weight")]
        gold = code(t["seed"], "layer") % len(modules)
        layer = modules[gold]
        n = max(1, int(layer.out_channels * (0.12 + 0.04 * ix))) if gold < 2 else (1 + ix % 5)
        g = torch.Generator().manual_seed(t["seed"])
        rows = torch.randperm(len(layer.weight), generator=g)[:n]
        layer.weight[rows] *= 8 + ix
        layer.bias[rows] *= 8 + ix
    if fam in ("B2", "B3"):
        rng = random.Random(t["seed"])
        rows = rng.sample(range(10), 1 + ix % 4)
        h = head(m)
        h[rows] *= 0.0 if fam == "B2" else (4 + ix)
        install(m, h)
    return config, clean, m, cols, gold
