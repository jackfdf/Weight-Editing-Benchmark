"""Post-hoc workload control for D1/F3. Held-out outcomes never enter the optimizer."""

from pathlib import Path
from statistics import mean
import torch

from .common import HOME, SPLITS, code, check, load, save, table, digest
from .catalog import tasks
from .sequence import (
    OLD,
    NEW,
    SEEDS,
    STEPS,
    BATCH,
    disjoint,
    pretrain,
    PRIOR,
    inputs,
    prepare,
    exact,
    loss,
    repeat,
)
from .metrics import history
from .audit import collect
from .freeze import verify, commitment, LOCK


def train_twice(net, seed, examples, new_slot, rules):
    # The first minibatch exactly matches the main experiment. The second is a fresh
    # sample from the same support set instead of a rehearsal of the earlier skills.
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0)
    generators = [torch.Generator(device=examples.device).manual_seed(seed + i) for i in (0, 71)]
    net.train()
    for _ in range(STEPS):
        a, b = [
            examples[torch.randint(len(examples), (BATCH,), generator=g, device=examples.device)]
            for g in generators
        ]
        objective = loss(net, a, repeat([new_slot], a), rules) + loss(
            net, b, repeat([new_slot], b), rules
        )
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    net.eval()


def extra(t, seed, base, pool, hidden):
    model, rules, _ = prepare(t, base, pool.device)
    support = 96 + 24 * (t["index"] % 5)
    g = torch.Generator().manual_seed(t["seed"])
    examples = pool[torch.randperm(len(pool), generator=g)[:support]]
    initial = torch.cat([exact(model, hidden, [op], rules) for op in OLD])
    slots = NEW if t["family"] == "F3" else NEW[:1]
    masks = []
    for i, slot in enumerate(slots):
        train_twice(model, code(t["seed"], seed, i), examples, slot, rules)
        masks.append([exact(model, hidden, [k], rules) for k in slots[: i + 1]])
    final = torch.cat([exact(model, hidden, [op], rules) for op in OLD])
    new = torch.cat([row[-1] for row in masks])
    return dict(
        task=t["task"],
        family=t["family"],
        slot=SEEDS.index(seed),
        split=t["split"],
        method="extra_new",
        target=float(new.sum()) / len(new),
        retention=int((initial & final).sum()) / int(initial.sum()),
        active_correct=int(torch.cat(masks[-1]).sum()),
        active_n=len(new),
        **history(masks),
    )


def aggregate(data):
    results = []
    for s in SPLITS:
        for fam in ("D1", "F3"):
            paired = {}
            rows = [x for x in data if x["split"] == s and x["family"] == fam]
            for method in ("local", "extra_new", "protected"):
                part = [x for x in rows if x["method"] == method]
                scores = {
                    (x["task"], x["slot"]): (
                        x["active_correct"] / x["active_n"] if fam == "F3" else x["target"]
                    )
                    for x in part
                }
                paired[method] = scores
                n = 5 if fam == "F3" else 1
                results.append(
                    dict(
                        split=s,
                        family=fam,
                        method=method,
                        instances=len(part),
                        targets=len(scores) // 3,
                        updates=STEPS * n,
                        sequences_per_instance=STEPS * n * BATCH * (1 if method == "local" else 2),
                        immediate=mean(x["target"] for x in part),
                        final=mean(scores.values()),
                        old=mean(x["retention"] for x in part),
                    )
                )
            lhs, rhs = paired["protected"], paired["extra_new"]
            check(lhs.keys() == rhs.keys() == paired["local"].keys(), "control mismatch")
            # Paired task, not image/string, as the comparison unit.
            task_ids = sorted(set(i for i, _ in lhs))
            gap = [mean(lhs[k, j] - rhs[k, j] for j in range(3)) for k in task_ids]
            pick = results[-1]
            pick.update(
                paired_gap=mean(gap),
                task_wins=sum(x > 0 for x in gap),
                task_ties=sum(x == 0 for x in gap),
                task_losses=sum(x < 0 for x in gap),
                smallest_gap=min(gap),
                largest_gap=max(gap),
            )
    table(HOME / "tables/rehearsal.csv", results)


def run():
    verify()
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    training, dev, _ = disjoint()
    key = commitment([load(LOCK), digest(Path(__file__))])
    out = HOME / "private" / "matched_rehearsal" / key
    rows = []
    for split in SPLITS:
        rows += [x for x in collect(split) if x["family"] in ("D1", "F3") and x["method"] != "unchanged"]
        pool, hidden = [v.to(device) for v in inputs(split)]
        for seed in SEEDS:
            base, _, _ = pretrain(seed, training, dev, PRIOR / str(seed) / "start.pt")
            base.eval()
            for t in tasks(split):
                if t["family"] not in ("D1", "F3"):
                    continue
                p = out / f"{t['task']}_{seed}.json"
                if not p.exists():
                    save(p, extra(t, seed, base, pool, hidden))
                rows.append(load(p))
                print(split, t["task"], seed, flush=True)
    verify()
    aggregate(rows)
    print("supplementary trajectories", sum(x["method"] == "extra_new" for x in rows), key)


if __name__ == "__main__":
    run()
