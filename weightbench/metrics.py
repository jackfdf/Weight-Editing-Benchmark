"""Unrounded counts travel with each score. Never replace a zero denominator by 100%."""

from __future__ import annotations
from .common import check
from .editors import methods


def rate(k, n):
    check(0 <= k <= n, f"invalid count {k}/{n}")
    return k / n if n else None


def record(t, slot, method, model, k, n, kept=0, eligible=0, *, mode="main", **extra):
    check(method in methods() and slot in range(3) and mode in ("main", "reference"), "bad run")
    check(mode == "main" or t["episode"], "reference requires a chain")
    check(n > 0, f"empty test set for {t['task']}")
    return dict(
        task=t["task"],
        split=t["split"],
        family=t["family"],
        track=t["track"],
        episode=t["episode"],
        stage=t["stage"],
        slot=slot,
        model=model,
        method=method,
        mode=mode,
        correct=int(k),
        total=int(n),
        target=rate(k, n),
        kept=int(kept),
        eligible=int(eligible),
        retention=rate(kept, eligible),
        **extra,
    )


def paired(before, after, target):
    old = before == target
    new = after == target
    return dict(
        wrong_fixed=int((~old & new).sum()),
        wrong=int((~old).sum()),
        kept=int((old & new).sum()),
        eligible=int(old.sum()),
        before_correct=int(old.sum()),
        after_correct=int(new.sum()),
        count=int(len(old)),
    )


def composition(atom, joined, reentered):
    a, j, b = int(atom.sum()), int(joined.sum()), int((atom & joined).sum())
    check(int((atom & ~reentered).sum()) == 0, "correct substeps must compose after discrete re-entry")
    return dict(
        atomic=a,
        end_to_end=j,
        joint=b,
        composition_total=len(atom),
        conditional=rate(b, a),
        reentered=int(reentered.sum()),
        lucky=int((joined & ~atom).sum()),
    )


def history(masks):
    """Triangular history masks for active, never superseded requests only."""
    first = [row[-1] for row in masks]
    kept = eligible = lost_once = restored = 0
    trace = []
    for i, current in enumerate(masks):
        check(len(current) == i + 1, "history must be triangular")
        old = sum(int((g & a).sum()) for g, a in zip(first[:i], current[:-1]))
        base = sum(int(g.sum()) for g in first[:i])
        trace.append(
            dict(
                step=i + 1,
                new=int(first[i].sum()),
                new_n=len(first[i]),
                retained=old,
                initially_right=base,
            )
        )
    for i, start in enumerate(first[:-1]):
        ever = start.clone()
        for row in masks[i + 1 :]:
            ever &= row[i]
        lost_once += int((start & ~ever).sum())
        restored += int((start & ~ever & masks[-1][i]).sum())
        kept += int((start & masks[-1][i]).sum())
        eligible += int(start.sum())
    return dict(
        history_kept=kept, history_eligible=eligible, lost_once=lost_once, restored=restored, trace=trace
    )
