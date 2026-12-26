"""Real gradient edits on the pretrained character Transformer, with disjoint operations."""

import copy
from functools import lru_cache
from itertools import permutations
import random
import torch
from torch import nn
from torch.nn import functional as F
from pilot.extended_rules import disjoint, pretrain, HOME as PRIOR, RULES, OLD
from .common import SPLITS, code, check
from .editors import methods, ask, tensor
from .catalog import tasks
from .metrics import record, composition, history

SEEDS = (101, 102, 103)
STEPS = 100
BATCH = 48
NEW = (2, 5, 6, 7, 8)


@lru_cache(maxsize=3)
def assignments(split):
    # Earlier assignments are independent of later splits and of the private salt.
    banned = {tuple(x) for x in RULES.tolist()} | {tuple(range(5))}
    pool = sorted(set(permutations(range(5))) - banned)
    answers = {}
    for part in SPLITS:
        for t in tasks(part):
            if t["track"] != "sequence":
                continue
            rng = random.Random(t["seed"])
            n = 5 if t["family"] == "F3" else 1
            chosen = rng.sample(pool, n)
            for p in chosen:
                pool.remove(p)
            if part == split:
                answers[t["task"]] = chosen
        if part == split:
            break
    return answers


def inputs(split):
    train, _, unseen = disjoint()
    start, stop = {"public": (0, 2), "dev": (2, 4), "holdout": (4, 8)}[split]
    a, b = {"public": (0, 8), "dev": (8, 21), "holdout": (21, 42)}[split]
    return train[a * 120 : b * 120], unseen[start * 120 : stop * 120]


def prepare(t, base, device):
    rng = torch.Generator().manual_seed(t["seed"])
    rules = torch.cat([RULES.clone(), torch.zeros(4, 5, dtype=torch.long)])
    new_ops = assignments(t["split"])[t["task"]]
    for slot, op in zip(NEW, new_ops):
        rules[slot] = torch.tensor(op)
    model = copy.deepcopy(base)
    init = torch.cat([model.op.weight.detach(), torch.randn(4, 32, generator=rng)])
    model.op = nn.Embedding.from_pretrained(init.clone(), freeze=False)
    ref = OLD[t["index"] % 4]
    alt = OLD[(t["index"] + 1) % 4]
    if t["family"] == "E1":
        chain = [ref, 2] if t["index"] % 2 == 0 else [2, ref]
    elif t["family"] == "E5":
        chain = [ref, alt]
        chain.insert(t["index"] % 3, 2)
    else:
        chain = [2]
    return model.to(device), rules.to(device), chain


def target(x, ops, rules):
    for op in ops:
        x = x.gather(1, rules[op])
    return x


def repeat(ops, x):
    return torch.tensor(ops, device=x.device)[:, None].expand(-1, len(x))


@torch.no_grad()
def exact(net, x, ops, rules):
    op = repeat(ops, x)
    return (net(x, op).argmax(2) == target(x, op, rules)).all(1).cpu()


@torch.no_grad()
def compose(net, x, ops, rules):
    order = repeat(ops, x)
    gold = free = x
    atomic = torch.ones(len(x), device=x.device, dtype=torch.bool)
    for i, op in enumerate(order):
        out = net(gold, [op]).argmax(2)
        gold = gold.gather(1, rules[op])
        free = out if not i else net(free, [op]).argmax(2)
        atomic &= (out == gold).all(1)
    final = (net(x, order).argmax(2) == gold).all(1)
    return composition(atomic, final, (free == gold).all(1))


def loss(net, x, ops, rules):
    return F.cross_entropy(net(x, ops).transpose(1, 2), target(x, ops, rules))


def teach(net, method, seed, examples, new_slot, replay, rules):
    if method == "unchanged":
        return
    if method == "custom":
        state = ask(
            "sequence",
            model=copy.deepcopy(net),
            seed=seed,
            x=examples.clone(),
            y=target(examples, repeat([new_slot], examples), rules),
            op=new_slot,
            known={k: rules[k].clone() for k in replay},
        )
        template = net.state_dict()
        check(set(state) == set(template), "checkpoint keys changed")
        net.load_state_dict({k: tensor(state[k], v) for k, v in template.items()}, strict=True)
        net.eval()
        return
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0)
    g = torch.Generator(device=examples.device).manual_seed(seed)
    old = torch.Generator(device=examples.device).manual_seed(seed + 71)
    pool = torch.tensor(replay, device=examples.device)
    net.train()
    for _ in range(STEPS):
        # Exact same sequence of new examples for both optimizers.
        batch = examples[torch.randint(len(examples), (BATCH,), generator=g, device=examples.device)]
        objective = loss(net, batch, repeat([new_slot], batch), rules)
        if method == "protected":
            ops = pool[torch.randint(len(pool), (BATCH,), generator=old, device=examples.device)][
                None, :
            ]
            objective = objective + loss(net, batch, ops, rules)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    net.eval()


def evaluate(rows):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    train, dev, _ = disjoint()
    # Keep the same training and disjoint evaluation protocol as the original backbone.
    pool, hidden = [v.to(device) for v in inputs(rows[0]["split"])]
    for j, seed in enumerate(SEEDS):
        path = PRIOR / str(seed) / "start.pt"
        path.parent.mkdir(exist_ok=True, parents=True)
        base, _, _ = pretrain(seed, train, dev, path)
        base.eval()
        for t in rows:
            print("character", t["task"], seed, flush=True)
            initial, rules, chain = prepare(t, base, device)
            support = 96 + 24 * (t["index"] % 5)
            g = torch.Generator().manual_seed(t["seed"])
            examples = pool[torch.randperm(len(pool), generator=g)[:support]]
            prev = torch.cat([exact(initial, hidden, [op], rules) for op in OLD])
            start = exact(initial, hidden, [2], rules)
            check(float(start.float().mean()) < 0.95, "new operation already known")
            for method in methods():
                net = copy.deepcopy(initial).eval()
                masks = []
                slots = NEW if t["family"] == "F3" else NEW[:1]
                for i, slot in enumerate(slots):
                    teach(net, method, code(t["seed"], seed, i), examples, slot, OLD + slots[:i], rules)
                    masks.append([exact(net, hidden, [k], rules) for k in slots[: i + 1]])
                old = torch.cat([exact(net, hidden, [op], rules) for op in OLD])
                extra = dict(
                    support=support,
                    new_before=int(start.sum()),
                    new_n=len(hidden),
                    steps=(
                        None
                        if method == "custom"
                        else (STEPS * len(slots) if method != "unchanged" else 0)
                    ),
                    replay_batches=(
                        None
                        if method == "custom"
                        else (STEPS * len(slots) if method == "protected" else 0)
                    ),
                )
                if t["family"].startswith("E"):
                    stats = compose(net, hidden, chain, rules)
                    k, n = stats["joint"], len(hidden)
                    extra.update(stats, chain=chain, direct_calls=1, reentry_calls=len(chain))
                elif t["family"] == "F3":
                    new = torch.cat([row[-1] for row in masks])
                    k, n = int(new.sum()), len(new)
                    extra.update(history(masks))
                    extra.update(active_correct=int(torch.cat(masks[-1]).sum()), active_n=n)
                else:
                    k, n = int(masks[0][0].sum()), len(hidden)
                yield record(
                    t,
                    j,
                    method,
                    f"char-transformer-{seed}",
                    k,
                    n,
                    int((old & prev).sum()),
                    int(prev.sum()),
                    **extra,
                )
