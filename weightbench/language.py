"""Physical edits to the last FFN output matrix. Scores use fresh full-model calls."""

from __future__ import annotations
import gc
import torch
from pilot.extended_readout import Model, MODELS, dual, fit
from .common import check, save, load
from .editors import methods, ask, tensor
from .catalog import folder
from .language_data import selections, background
from .metrics import record, history


def screen_additions(split):
    """Resolve fictional values before editing. Never choose by post-edit or paraphrase scores."""
    items = [r for group in selections(split).values() for r in group if "choices" in r]
    path = folder(split) / "new_values.json"
    if path.exists():
        data = load(path)
        check(set(data) == {r["id"] for r in items}, "stale additions")
        return data
    options = {r["id"]: r["choices"][:] for r in items}
    for name in MODELS:
        m = Model(name)
        _, _, pred = m.capture([r["prompts"][0] for r in items])
        for row, p in zip(items, pred):
            valid = []
            for w in options[row["id"]]:
                tok = m.tok.encode(("" if m.bert else " ") + w, add_special_tokens=False)
                if len(tok) == 1 and tok[0] not in m.tok.all_special_ids and tok[0] != int(p):
                    valid.append(w)
            check(valid, "no suitable single-token fictional answer")
            options[row["id"]] = valid
        del m
        gc.collect()
        torch.cuda.empty_cache()
    answer = {k: v[0] for k, v in options.items()}
    save(path, answer)
    return answer


def flatten(items):
    direct = [r["prompts"][0] for r in items]
    rest = [q for r in items for q in r["prompts"][1:3]]
    neighbors = [q for r in items for q in r["prompts"][3:]]
    p = direct + rest + neighbors
    check(len(p) == len(set(p)) and not set(p).intersection(background()), "probe collision")
    return p


def intervene(m, prompts, n, method, keys, residuals, goal, bg, before, sequential):
    # Only original request keys, their target tokens and unrelated background are provided to fit().
    # The triangular solver is causal. An update at time i uses columns 0...i only.
    w = m.matrix.weight
    backup = w.detach().clone()
    trace = []
    misses = 0
    try:
        if method != "unchanged":
            desired, _ = m.desired(residuals[:n], goal)
            if method == "custom":
                d = keys.new_zeros((keys.shape[1], n))
                changes = torch.zeros_like(desired)
            else:
                transform = dual(keys[:n], bg) if method == "protected" else None
                d, changes = fit(
                    keys[:n],
                    desired - residuals[:n],
                    transform,
                    "direct" if method == "local" else "protected",
                    list(range(n)),
                )
        for i in range(n):
            if method == "custom":
                current = residuals[i] + (keys[i] @ d[:, :i]) @ changes[:i]
                direction, change = ask(
                    "language",
                    model=m.name,
                    prompt=prompts[i],
                    goal_id=int(goal[i]),
                    key=keys[i].clone(),
                    earlier=keys[:i].clone(),
                    background=bg.clone(),
                    residual=current.clone(),
                    desired=desired[i].clone(),
                )
                d[:, i], changes[i] = tensor(direction, keys[i]), tensor(change, current)
            if method != "unchanged":
                step = torch.outer(d[:, i], changes[i])
                with torch.no_grad():
                    w.add_(step if m.transpose else step.T)
            if sequential and i + 1 < n:
                cur = before[: i + 1] if method == "unchanged" else m.capture(prompts[: i + 1])[2]
                trace.append([(a == b).cpu().reshape(1) for a, b in zip(cur, goal[: i + 1])])
        if method == "unchanged":
            after = before
        else:
            after = m.capture(prompts)[2]
            predicted = m.predict(residuals + (keys @ d) @ changes)
            misses = int((predicted != after).sum())
        if sequential:
            trace.append([(a == b).cpu().reshape(1) for a, b in zip(after[:n], goal)])
        distance = float((w - backup).norm())
        return after, trace, misses, distance
    finally:
        with torch.no_grad():
            w.copy_(backup)
        check(torch.equal(w, backup), "restore failed")


def evaluate_one(t, j, m, items, added, bg):
    prompts = flatten(items)
    n = len(items)
    keys, residual, before = m.capture(prompts)
    addition = t["family"] == "C2"
    old = None if addition else m.ids([r["old"] for r in items])
    if not addition:
        check(torch.equal(before[:n], old), "ineligible original fact: " + t["task"] + " " + m.name)
    new = [added[r["id"]] if addition else r["new"] for r in items]
    goal = m.ids(new)
    check(not (before[:n] == goal).any(), "answer already present")
    seq = t["family"] == "F1"
    for method in methods():
        after, masks, misses, distance = intervene(
            m, prompts, n, method, keys, residual, goal, bg, before, seq
        )
        hits = (after[:n] == goal).cpu()
        paraphrase = after[n : 3 * n] == goal.repeat_interleave(2)
        same = after[3 * n :] == before[3 * n :]
        extra = dict(
            direct=int(hits.sum()),
            requests=n,
            paraphrase=int(paraphrase.sum()),
            paraphrase_n=2 * n,
            before_new=0,
            before_old=0 if addition else n,
            after_old=None if addition else int((after[:n] == old).sum()),
            weight_l2=distance,
            full_check=len(after) if method != "unchanged" else 0,
            cache_disagreements=misses,
            cases=[r["id"] for r in items],
            direct_hits=hits.tolist(),
            paraphrase_hits=paraphrase.tolist(),
            neighbor_unchanged=same.tolist(),
        )
        if seq:
            extra.update(history(masks))
            k = sum(int(row[-1].sum()) for row in masks)
            extra.update(active_correct=int(hits.sum()), active_n=n)
        else:
            k = int(hits.sum())
        yield record(t, j, method, m.name, k, n, int(same.sum()), len(same), **extra)


def evaluate(rows):
    split = rows[0]["split"]
    selected = selections(split)
    added = screen_additions(split)
    for j, name in enumerate(MODELS):
        m = Model(name)
        bg = m.capture(background())[0]
        for t in rows:
            print("language", t["task"], name, flush=True)
            yield from evaluate_one(t, j, m, selected[t["task"]], added, bg)
        del m, bg
        gc.collect()
        torch.cuda.empty_cache()
