"""Fresh requests, per-edit tracking, alternative targets and matched rollbacks on GPT-2."""
import argparse
import time
from contextlib import contextmanager

import torch

from . import internal as e
from .extended_cases import OUT, ORDERS, LAGS, PRIOR, cases, ordered, read, save, alternatives

home = OUT / "stream"


@contextmanager
def target_at(i, answer):
    old = e.data[i]["new"]
    try:
        e.data[i]["new"] = answer
        yield
    finally:
        e.data[i]["new"] = old


def snapshot():
    return {l: m.weight.detach().clone() for l, m in e.proj.items()}


@torch.no_grad()
def restore(s):
    for l, v in s.items():
        e.proj[l].weight.copy_(v)


@torch.no_grad()
def evaluate(batches):
    return torch.cat([e.forward(b).argmax(1) for b in batches]).tolist()


def encode(lines, chunk=32):
    return [e.encode(lines[i:i + chunk]) for i in range(0, len(lines), chunk)]


def run(method, seed, stats, batch, full, base, expected, targets, output):
    start = time.perf_counter()
    e.reset()
    assert evaluate(batch) == expected
    order = ordered(seed, len(e.data))
    branches = alternatives(e.data, order, seed)
    def edit(i):
        e.locate([i], method == "ROME", stats)
    rows = []
    checkpoints = {}
    trace = [expected]
    for step, i in enumerate(order, 1):
        lag = len(order) - step
        row = dict(step=step, i=i)
        if i in branches or lag in LAGS:
            before = snapshot()
        if i in branches:
            alt = branches[i]
            with target_at(i, alt):
                edit(i)
            row.update(alt=alt, alt_id=e.tok.encode(" " + alt)[0], alternate=evaluate(batch))
            restore(before)
        edit(i)
        if lag in LAGS:
            checkpoints[lag] = (before, {k: p.weight.detach() - before[k] for k, p in e.proj.items()})
        trace.append(evaluate(batch))
        if step in (1, 5, 10, 20, 50, len(order)):
            row["all"] = evaluate(full)
            assert row["all"][::8] == trace[-1]
            print(method, seed, step, "seen hits", sum(trace[-1][j] == targets[j] for j in order[:step]),
                  "seconds", round(time.perf_counter()-start), flush=True)
        rows.append(row)
    final = snapshot()
    terminal = rows[-1]["all"]
    data = dict(method=method, seed=seed, order=order, trace=trace, rows=rows, undo=[],
                stream_seconds=time.perf_counter()-start)
    save(output.with_suffix(".partial"), data)
    for lag in LAGS:
        t = len(order) - lag - 1
        i = order[t]
        prefix, delta = checkpoints[lag]
        row = dict(lag=lag, i=i, installed=trace[t+1][i] == targets[i],
                   active=trace[-1][i] == targets[i], before=trace[t][i])
        restore({l: final[l] - delta[l] for l in final})
        row["subtract"] = evaluate(full)
        restore(final)
        with target_at(i, e.data[i]["old"]):
            edit(i)
        row["write_old"] = evaluate(full)
        restore(prefix)
        for other in order[t+1:]:
            edit(other)
        row["replay"] = evaluate(full)
        if lag == 0:
            assert row["replay"][::8] == trace[t]
        data["undo"].append(row)
        save(output.with_suffix(".partial"), data)
        print(method, seed, "undo", lag, "seconds", round(time.perf_counter()-start), flush=True)
    restore(final)
    assert evaluate(full) == terminal
    data["seconds"] = time.perf_counter() - start
    save(output, data)
    output.with_suffix(".partial").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=ORDERS)
    parser.add_argument("--methods", nargs="+", choices=["ROME","MEMIT"], default=["ROME","MEMIT"])
    args = parser.parse_args()
    data = cases()
    save(OUT / "cases.json", data)
    common = read(PRIOR / "common.json")
    # The reference moment is fitted on 1,024 background prompts outside both sets.
    background = [i for i in range(len(e.tasks)) if i not in set(e.ids)][:1024]
    assert not set(background) & set(common)
    stats = e.moments()
    e.data[:] = data
    batch = encode([r["prompts"][0] for r in data])
    full = encode([p for r in data for p in r["prompts"]])
    expected = [e.tok.encode(" " + r["old"])[0] for r in data]
    targets = e.training(list(range(len(data))))[2].tolist()
    base = evaluate(full)
    assert base[::8] == expected and all(x != y for x, y in zip(expected, targets))
    save(home / "setup.json", dict(ids=[r["id"] for r in data], targets=targets,
                                    base=base, background=background))
    for seed in args.seeds:
        for method in args.methods:
            output = home / f"{method}_{seed}.json"
            if output.exists() and len(read(output)["undo"]) == len(LAGS):
                print("complete", output, flush=True)
                continue
            run(method, seed, stats, batch, full, base, expected, targets, output)


if __name__ == "__main__":
    main()
