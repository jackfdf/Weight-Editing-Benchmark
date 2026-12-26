"""Extra, privileged training control. Never used to rank the editing methods."""

from __future__ import annotations
import torch
from pilot.extended_rules import HOME as PRIOR, disjoint, pretrain, OLD
from .sequence import prepare, repeat, compose, exact, inputs, loss, SEEDS
from .common import code, save, load, check, dumps, write
from .catalog import tasks, folder

LIMIT = 600
CHECK_EVERY = 60


def train_control(t, seed, base, train, dev, hidden):
    device = train.device
    net, rules, chain = prepare(t, base, device)
    gen = torch.Generator(device=device).manual_seed(code(t["seed"], seed, "control"))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.0)
    acts = torch.tensor(OLD + (2, 2, 2), device=device)
    validation = []
    n = 96
    for step in range(1, LIMIT + 1):
        net.train()
        x = train[torch.randint(len(train), (n,), generator=gen, device=device)]
        ops = acts[torch.randint(len(acts), (n,), generator=gen, device=device)][None]
        objective = loss(net, x, ops, rules) + loss(net, x, repeat(chain, x), rules)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        if step % CHECK_EVERY == 0:
            net.eval()
            result = compose(net, dev, chain, rules)
            validation.append(result["joint"] / len(dev))
            if validation[-1] >= 0.98:
                break
    net.eval()
    final = compose(net, hidden, chain, rules)
    prior = torch.cat([exact(net, hidden, [i], rules) for i in OLD])
    return dict(
        task=t["task"],
        family=t["family"],
        split=t["split"],
        seed=seed,
        iterations=step,
        validation=validation,
        control="joint_training",
        old_correct=int(prior.sum()),
        old_n=len(prior),
        **final,
    )


def run(split, resume=True):
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, dev, _ = disjoint()
    hidden = inputs(split)[1].to(device)
    rows = [t for t in tasks(split) if t["family"] in ("E1", "E5")]
    results = []
    for seed in SEEDS:
        p = PRIOR / str(seed) / "start.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        base, _, _ = pretrain(seed, train, dev, p)
        for t in rows:
            dest = folder(split) / "control" / f"{t['task']}_{seed}.json"
            if resume and dest.exists():
                item = load(dest)
            else:
                item = train_control(t, seed, base, train.to(device), dev.to(device), hidden)
                save(dest, item)
            check((item["task"], item["seed"]) == (t["task"], seed), "bad control")
            results.append(item)
            print(
                split,
                t["task"],
                seed,
                item["iterations"],
                item["joint"],
                "/",
                item["composition_total"],
                flush=True,
            )
    write(folder(split) / "control.jsonl", "".join(dumps(x) + "\n" for x in results))


if __name__ == "__main__":
    import sys

    for part in sys.argv[1:] or ["public", "dev"]:
        if part == "holdout":
            from .freeze import verify

            verify()
        run(part)
