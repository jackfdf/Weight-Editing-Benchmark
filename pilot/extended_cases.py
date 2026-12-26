"""Common pool and fixed evaluation splits for the second model-only study."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "extended_v1"
PRIOR = ROOT / "experiments" / "system_v1"
ORDERS = (11, 22, 33, 44, 55)
LAGS = (0, 1, 5, 10, 20, 50)


def load(p):
    return p.read_text(encoding="utf8")


def read(p):
    return json.loads(load(p))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


def cases():
    tasks = read(PRIOR / "candidates.json")
    common = read(PRIOR / "common.json")
    assert len(common) == 191 and len(set(common)) == 191
    pool = {r["case_id"]: r["requested_rewrite"]
            for r in read(ROOT / "datasets/CounterFact/counterfact.json")}
    result = []
    for i in common[100:]:
        row = tasks[i]
        raw = pool[row["id"]]
        result.append(dict(**row, subject=raw["subject"], relation=raw["relation_id"]))
    assert len({t["subject"] for t in result}) == len(result)
    assert all(len(r["prompts"]) == 8 and r["subject"] in r["prompts"][0] for r in result)
    assert not set(r["subject"] for r in result) & {pool[tasks[i]["id"]]["subject"] for i in common[:100]}
    return result


def ordered(seed, size):
    return random.Random(seed).sample(range(size), size)


def alternatives(data, order, seed):
    """Only branch at repeated targets. Require another plausible answer of the same relation."""
    rng = random.Random(seed + 920)
    seen = set()
    options = {}
    for ix in order:
        row = data[ix]
        if row["new"] in seen:
            allowed = sorted({r["new"] for r in data if r["relation"] == row["relation"]}
                             - {row["old"], row["new"]})
            if allowed:
                options[ix] = rng.choice(allowed)
        seen.add(row["new"])
    return options


if __name__ == "__main__":
    data = cases()
    save(OUT / "cases.json", data)
    print(len(data), len({r["new"] for r in data}))
