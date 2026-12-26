"""One-token benchmark requests. Keep prompts, source IDs and predictions local."""

from __future__ import annotations
from functools import lru_cache
import random
from .common import ROOT, HOME, SPLITS, check, load
from .catalog import tasks

LENGTHS = (5, 10, 5, 10, 20, 5, 10, 10, 20, 50)
FIELDS = (
    ("banner color", "blue red green black white"),
    ("official language", "French German English Russian Italian"),
    ("host country", "Japan France India Canada Italy"),
    ("host city", "Paris London Berlin Tokyo Rome"),
    ("chosen color", "black blue green red white"),
    ("opening month", "July January March April May"),
    ("practice language", "German English French Italian Russian"),
    ("selected sport", "football tennis baseball basketball golf"),
    ("meeting day", "Monday Tuesday Friday Sunday Saturday"),
    ("destination", "London Paris Berlin Rome Tokyo"),
)


def fictional(t):
    # Multiple new records per request in some variants. No claims about real people.
    rng = random.Random(t["seed"])
    field, choices = FIELDS[t["index"]]
    result = []
    for i in range(1 + t["index"] % 3):
        name = (
            "Club "
            + "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=5))
            + str(100 + t["index"] * 3 + i)
        )
        values = choices.split()
        rng.shuffle(values)
        prompts = [
            f"The {field} of {name} is",
            f"{name} has a {field} of",
            f"According to the new register, the {field} for {name} is",
        ]
        prompts += [f"The {field} of {name} Annex {k} is" for k in range(1, 6)]
        result.append(dict(id=name, old=None, choices=values, prompts=prompts))
    return result


@lru_cache(maxsize=1)
def candidates():
    return load(ROOT / "experiments/system_v1/candidates.json")


@lru_cache(maxsize=3)
def selections(split):
    pool = candidates()
    eligible = load(HOME / "assets/eligible.json")
    for r in eligible:
        check(pool[r["i"]]["id"] == r["id"], "candidate pool mismatch")
    remain = sorted((r["i"], r["prefix"]) for r in eligible)
    seen = set()
    used = set()
    out = {}
    for part in SPLITS:
        for t in tasks(part):
            if t["track"] != "language":
                continue
            if t["family"] == "C2":
                if part == split:
                    out[t["task"]] = fictional(t)
                continue
            n = LENGTHS[t["index"]] if t["family"] == "F1" else 1
            rng = random.Random(t["seed"])
            options = rng.sample(remain, len(remain))
            if n == 1:
                options.sort(key=lambda item: pool[item[0]]["old"] in used)
            chosen = []
            for i, prefix in options:
                row = pool[i]
                p = [prefix + row["prompts"][0]] + row["prompts"][1:]
                if set(p[:3]) & seen:
                    continue
                # Drop repeated neighbor controls instead of counting them in multiple splits.
                controls = list(dict.fromkeys(q for q in p[3:] if q not in seen and q not in p[:3]))
                if not controls:
                    continue
                p = p[:3] + controls
                check(len(set(p)) == len(p), "duplicate within request")
                seen.update(p)
                if n == 1:
                    used.add(row["old"])
                chosen.append(
                    dict(
                        id=row["id"],
                        old=row["old"],
                        prompts=p,
                        new="unknown" if t["family"] == "C5" else row["new"],
                    )
                )
                remain.remove((i, prefix))
                if len(chosen) == n:
                    break
            check(len(chosen) == n, "insufficient disjoint eligible cases")
            if part == split:
                out[t["task"]] = chosen
        if part == split:
            break
    return out


def background():
    # Only non-eligible stems. An intersecting probe will fail validation.
    excluded = {r["i"] for r in load(HOME / "assets/eligible.json")}
    return [r["prompts"][0] for i, r in enumerate(candidates()) if i not in excluded][:256]
