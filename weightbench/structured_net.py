"""A tiny slot-conditioned ReLU MLP for the controlled, structured track.

The program supplies only an ordered list of function slots. At inference there are no
rule callbacks or target tables. Each real-valued output is the next slot's input.
"""

from __future__ import annotations
import torch
from torch import nn
from .common import check
from .editors import tensor, ask

SIZE = 64
SLOTS = 14
GRID = torch.arange(SIZE, dtype=torch.float64)


def coefficients(values):
    """Fit linear splines on integer knots, exactly equivalent to a square linear solve."""
    diffs = values.diff(dim=-1)
    return torch.cat([values[..., :1], diffs[..., :1], diffs.diff(dim=-1)], dim=-1)


class SlotNet(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        rotation = torch.linalg.qr(torch.randn(SLOTS, SLOTS, generator=g, dtype=torch.float64)).Q
        shared = 0.085 + 0.09 * torch.rand(SLOTS, 1, generator=g, dtype=torch.float64)
        code = torch.eye(SLOTS, dtype=torch.float64) + shared
        code = torch.nn.functional.normalize(code @ rotation)
        self.register_buffer("encoding", code)
        self.register_buffer("knots", GRID[:-1].clone())
        self.hidden = nn.Linear(SIZE, SLOTS, bias=False, dtype=torch.float64).requires_grad_(False)
        self.hidden.weight.zero_()

    def features(self, x):
        x = torch.as_tensor(x, dtype=torch.float64).reshape(-1, 1)
        return torch.cat([torch.ones_like(x), torch.relu(x - self.knots)], dim=1)

    def forward(self, x, ops, discrete=False):
        h = x
        for i, slot in enumerate(ops):
            if i:
                h = h.clamp(0, SIZE - 1)
            h = self.hidden(self.features(h)) @ self.encoding[slot]
            if discrete:
                h = h.round()
        return h.round().long()

    def fit(self, targets):
        self.hidden.weight.copy_(torch.linalg.solve(self.encoding, coefficients(targets.double())))
        prediction = self.hidden(self.features(GRID)) @ self.encoding.T
        check(torch.allclose(prediction.T, targets.double(), atol=1e-6), "reference fit failed")
        return self


def interpolate(x, y):
    """Only observations supplied in the request are used, including at the endpoints."""
    x, y = x.double(), y.double()
    check(len(x) >= 2 and bool((x.diff() > 0).all()), "need ordered distinct examples")
    i = torch.searchsorted(x, GRID).clamp(1, len(x) - 1)
    return y[i - 1] + (GRID - x[i - 1]) * (y[i] - y[i - 1]) / (x[i] - x[i - 1])


def edit(net, method, slot, x, y):
    if method == "unchanged":
        return
    if method == "custom":
        w = net.hidden.weight
        reply = ask(
            "structured",
            encoding=net.encoding.clone(),
            weight=w.clone(),
            slot=slot,
            x=x.clone(),
            y=y.clone(),
        )
        w.copy_(tensor(reply, w))
        return
    e = net.encoding[slot]
    # Two true rank-one edits. Both see the same input/output demonstration pairs.
    if method == "local":
        d = e / e.dot(e)
    elif method == "protected":
        d = torch.linalg.inv(net.encoding)[:, slot]
    else:
        raise ValueError(method)
    wanted = coefficients(interpolate(x, y))
    w = net.hidden.weight
    w.add_(torch.outer(d, wanted - e @ w))
    check(torch.equal(net(x, [slot]), y.long()), "failed to install examples")


def corrupt(net, slot):
    """Erase only the specified behavior; an externally introduced, physical fault."""
    d = torch.linalg.inv(net.encoding)[:, slot]
    w = net.hidden.weight
    w.sub_(torch.outer(d, net.encoding[slot] @ w))
    check(not bool(net(GRID, [slot]).any()), "corruption failed")
