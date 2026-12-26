"""Exploratory merge and selective undo on unused factual subjects, outside the 400 tasks."""

from __future__ import annotations

from collections import defaultdict
import gc
from itertools import product
from pathlib import Path
import random
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from pilot.extended_readout import Model, MODELS, dual
from .common import HOME, SPLITS, check, load, save, table, digest, dumps
from .language_data import selections, candidates, background
from .freeze import commitment, LOCK, verify

DEST = HOME / "private" / "patch_study"
FAMILIES = ("direct", "background")
ARMS = ("sum", "joint", "subtract_left", "replay_right", "constrained_undo")


def sample_pairs():
    # Fixed selection independent of any edit outcome. Match two distinct unused controls
    # per case before pairing, and avoid pairs with the same desired word.
    used = [r for s in SPLITS for group in selections(s).values() for r in group]
    ids = {r["id"] for r in used}
    blocked = {p for r in used for p in r["prompts"]} | set(background())
    pool = []
    for item in load(HOME / "assets/eligible.json"):
        r = candidates()[item["i"]]
        if r["id"] in ids:
            continue
        p = [item["prefix"] + r["prompts"][0], *r["prompts"][1:3]]
        if not (set(p) & blocked):
            pool.append(
                dict(id=r["id"], old=r["old"], new=r["new"], prompts=p, control=r["prompts"][3:])
            )
    rng = random.Random(286041)
    rng.shuffle(pool)
    check(len(pool) >= 60, "need 60 unused eligible records")
    selected = pool[:60]
    probes = [p for r in selected for p in r["prompts"]]
    check(len(probes) == len(set(probes)), "duplicate probes")
    blocked.update(probes)
    options = sorted({p for r in selected for p in r["control"]} - blocked)
    cost = np.array([[int(p not in r["control"]) for p in options] for r in selected for _ in range(2)])
    rows, cols = linear_sum_assignment(cost)
    check(len(rows) == 120 and not cost[rows, cols].sum(), "need two distinct controls per case")
    for i, j in zip(rows, cols):
        selected[i // 2]["prompts"].append(options[j])
    for r in selected:
        r.pop("control")
    for _ in range(1000):
        rng.shuffle(selected)
        pairs = list(zip(selected[::2], selected[1::2]))
        if all(a["new"] != b["new"] for a, b in pairs):
            return pairs
    raise ValueError("could not pair distinct targets")


def corrections(keys, directions, desired):
    # Rows of keys have dimension H. Each column of directions was computed from a single
    # edit. A coordinated solve also needs both original query keys and desired changes.
    gram = keys.double() @ directions.double()
    check(torch.allclose(gram.diag(), torch.ones_like(gram.diag()), atol=1e-5), "unnormalized edit")
    other = desired.clone()
    other[0].zero_()
    joint = torch.linalg.solve(gram, desired.double()).float()
    undo = torch.linalg.solve(gram, other.double()).float()
    left = desired.clone()
    left[1].zero_()
    return {
        "sum": desired,
        "joint": joint,
        "subtract_left": joint - left,
        "replay_right": desired - left,
        "constrained_undo": undo,
    }


@torch.no_grad()
def physical(m, texts, weights, delta):
    w = m.matrix.weight
    try:
        w.copy_(weights)
        w.add_(delta if m.transpose else delta.T)
        return m.capture(texts)[2]
    finally:
        w.copy_(weights)


def one_pair(m, bg, pair, index):
    lines = [r["prompts"][0] for r in pair] + [p for r in pair for p in r["prompts"][1:3]]
    lines += [p for r in pair for p in r["prompts"][3:]]
    check(len(lines) == len(set(lines)) == 10, "unexpected probes")
    old, goal = (m.ids([r[k] for r in pair]) for k in ("old", "new"))
    k, r, pred = m.capture(lines)
    check(torch.equal(pred[:2], old) and bool((old != goal).all()), "ineligible pre-edit fact")
    keys = k[:2].clone()
    base = m.matrix.weight.detach().clone()
    # No other edit's prompt, target, key, paraphrases or controls in either singleton solve.
    parts = []
    individual = {}
    for i in range(2):
        state = r[i : i + 1].clone()
        parts.append((m.desired(state, goal[i : i + 1])[0] - state)[0])
        q = keys[i : i + 1]
        for kind in FAMILIES:
            v = q.double() if kind == "direct" else dual(q, bg)
            unit = (v / (q.double() @ v.T)).float().flatten()
            before_merge = physical(m, lines, base, torch.outer(unit, parts[i]))
            individual[(i, kind)] = (unit, bool(before_merge[i] == goal[i]))
    desired = torch.stack(parts)
    rows = []
    for a, b in product(FAMILIES, repeat=2):
        x, hit1 = individual[(0, a)]
        y, hit2 = individual[(1, b)]
        d = torch.stack((x, y), 1)
        arms = corrections(keys, d, desired)
        combined_delta = d @ arms["joint"]
        for name, changes in arms.items():
            delta = d @ changes
            if name == "subtract_left":
                delta = combined_delta - torch.outer(x, desired[0])
            if name == "replay_right":
                delta = torch.outer(y, desired[1])
            after = physical(m, lines, base, delta)
            wanted = goal.clone()
            if name not in ("sum", "joint"):
                wanted[0] = old[0]
            direct = (after[:2] == wanted).tolist()
            para = (after[2:6] == wanted.repeat_interleave(2)).tolist()
            rows.append(
                dict(
                    model=m.name,
                    pair=index,
                    left=a,
                    right=b,
                    arm=name,
                    independently_ok=hit1 and hit2,
                    first_ok=direct[0],
                    second_ok=direct[1],
                    both=all(direct),
                    rephrased=sum(para),
                    right_rephrased=sum(para[2:]),
                    stable=int((after[6:] == pred[6:]).sum()),
                )
            )
    check(torch.equal(m.matrix.weight, base), "model restore")
    return rows


def summarize(rows):
    buckets = defaultdict(list)
    for r in rows:
        for model in ("all", r["model"]):
            buckets[(model, r["left"], r["right"], r["arm"])].append(r)
    summary = []
    for (model, a, b, name), rs in sorted(buckets.items()):
        check(len(rs) == (90 if model == "all" else 30), "missing pair")
        summary.append(
            dict(
                model=model,
                left=a,
                right=b,
                arm=name,
                pairs=len(rs),
                singleton_pair_ok=sum(r["independently_ok"] for r in rs),
                correct_pair=sum(r["both"] for r in rs),
                conditional_hits=sum(r["independently_ok"] and r["both"] for r in rs),
                left_ok=sum(r["first_ok"] for r in rs),
                right_ok=sum(r["second_ok"] for r in rs),
                rephrased=sum(r["rephrased"] for r in rs),
                rephrased_n=4 * len(rs),
                right_rephrased=sum(r["right_rephrased"] for r in rs),
                right_n=2 * len(rs),
                neighbors_unchanged=sum(r["stable"] for r in rs),
                neighbors_n=4 * len(rs),
            )
        )
    table(HOME / "tables/patches.csv", summary)
    return summary


def run():
    verify()
    pairs = sample_pairs()
    key = commitment([load(LOCK), digest(Path(__file__)), pairs])
    out = DEST / key
    results = []
    for name in MODELS:
        m = Model(name)
        bg = m.capture(background())[0]
        for i, pair in enumerate(pairs):
            p = out / f"{name}_{i:02d}.json"
            if not p.exists():
                save(p, one_pair(m, bg, pair, i))
            part = load(p)
            check(len(part) == 20, "incomplete pair")
            results.extend(part)
            if (i + 1) % 5 == 0:
                print(name, i + 1, "/", len(pairs), flush=True)
        del m, bg
        gc.collect()
        torch.cuda.empty_cache()
    verify()
    summary = summarize(results)
    print(
        dumps(
            dict(
                subjects=len(pairs) * 2,
                pairs=len(pairs),
                models=len(MODELS),
                states=len(results),
                release_rows=len(summary),
                protocol=key,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
