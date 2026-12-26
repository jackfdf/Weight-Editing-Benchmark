"""Behavioral rule identification on trained, two-input ReLU networks."""

import torch
from torch import nn
from .common import check, code
from .editors import methods, ask
from .metrics import record

NAMES = ("x+y", "max(x,y)", "x-y", "|x-y|", "2x+y", "min(x,y)", "(x+y)/2", "x+2y", "|x+y|", "max(x-y,0)")


def candidates(z):
    x, y = z.T
    return torch.stack(
        [
            x + y,
            torch.maximum(x, y),
            x - y,
            (x - y).abs(),
            2 * x + y,
            torch.minimum(x, y),
            (x + y) / 2,
            x + 2 * y,
            (x + y).abs(),
            torch.relu(x - y),
        ],
        1,
    )


def prepare(t, j):
    g = torch.Generator().manual_seed(code(t["seed"], j))
    grid = torch.linspace(-4.0, 4.0, 17, dtype=torch.float64)
    train = torch.cartesian_prod(grid, grid)
    # A fitted last layer over independently randomized ReLU features.
    model = nn.Sequential(nn.Linear(2, 96), nn.ReLU(), nn.Linear(96, 1)).double()
    u = torch.randn((96, 2), generator=g, dtype=torch.float64)
    b = torch.randn(96, generator=g, dtype=torch.float64)
    with torch.no_grad():
        model[0].weight.copy_(u)
        model[0].bias.copy_(b)
        design = torch.cat([model[:-1](train), torch.ones_like(train[:, :1])], 1)
        gold = candidates(train)[:, t["index"]]
        coeff = torch.linalg.solve(design.T @ design + 1e-5 * torch.eye(97), design.T @ gold)
        model[-1].weight.copy_(coeff[:-1])
        model[-1].bias.copy_(coeff[-1])
    support = (
        torch.tensor(
            [[1, 1], [2, -3], [-2, 3], [-1, -2], [1, -1], [4, 2], [-3, -3], [2, 1]], dtype=torch.float64
        )
        + 0.12
    )
    hold = torch.rand(128, 2, generator=g, dtype=torch.float64) * 7 - 3.5
    return model, support, hold


def diagnose(points, output, method):
    if method == "custom":
        answer = ask("rule", x=points.clone(), y=output.clone(), candidates=NAMES)
        check(answer is None or answer in range(len(NAMES)), "rule index out of range")
        return answer
    if method == "unchanged":
        return None
    n = 1 if method == "local" else len(points)
    return int((candidates(points[:n]) - output[:n]).square().mean(0).argmin())


@torch.no_grad()
def evaluate(tasks):
    for t in tasks:
        for j in range(3):
            model, support, hold = prepare(t, j)
            gold = candidates(hold)
            y = model(hold)
            err = (gold - y).square().mean(0).sqrt()
            check(int(err.argmin()) == t["index"], "network does not implement intended rule")
            for method in methods():
                pred = diagnose(support, model(support), method)
                yield record(
                    t,
                    j,
                    method,
                    f"relu96-{t['task']}-{j}",
                    int(pred == t["index"]),
                    1,
                    identified=NAMES[pred] if pred is not None else "abstained",
                    network_rmse=float(err[t["index"]]),
                    predicted_rmse=float(err[pred]) if pred is not None else None,
                    probes={"unchanged": 0, "local": 1}.get(method, len(support)),
                )
