"""Generate a self-contained UTF-8 task browser without shipping holdout cards."""

from __future__ import annotations
import argparse
from pathlib import Path
from .common import HOME, ROOT, check, lines, dumps, read, write
from .audit import collect
from .catalog import folder

SAFE_KEYS = (
    "task",
    "group",
    "family",
    "title",
    "split",
    "episode",
    "stage",
    "track",
    "instruction",
    "models",
    "detail",
    "scoring",
)
COLUMNS = (
    "slot",
    "model",
    "mode",
    "method",
    "target",
    "retention",
    "correct",
    "total",
    "kept",
    "eligible",
    "direct",
    "requests",
    "paraphrase",
    "paraphrase_n",
    "joint",
    "atomic",
    "composition_total",
    "conditional",
    "active_correct",
    "active_n",
    "history_kept",
    "history_eligible",
    "rollback_value",
    "rollback_n",
    "guard_correct",
    "guard_n",
    "raw_correct",
    "aligned_correct",
    "trace",
    "all_pass",
)


def build(public_copy=False):
    items = []
    for s in ("public", "dev"):
        cards = lines(folder(s) / "cards.jsonl")
        results = collect(s)
        for r in cards:
            t = {k: r[k] for k in SAFE_KEYS}
            if not public_copy:
                for k in (
                    "requests",
                    "examples",
                    "first_model_examples",
                    "candidates",
                    "chain",
                    "old_examples",
                ):
                    if k in r:
                        t[k] = r[k]
            t["runs"] = [
                {k: v for k, v in x.items() if k in COLUMNS} for x in results if x["task"] == t["task"]
            ]
            check(len(t["runs"]) == (18 if t["stage"] > 1 else 9), "missing score")
            items.append(t)
    check(len(items) == len({t["task"] for t in items}) == 200, "incomplete task index")
    data = dumps({"cards": sorted(items, key=lambda t: t["task"]), "full": not public_copy})
    template = read(Path(__file__).with_name("explorer.html"))
    check(template.count("__OPEN_DATA__") == 1, "template missing")
    document = template.replace(
        "__OPEN_DATA__", data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    path = ROOT / "results/bench_v1/explorer.html" if public_copy else HOME / "综合题库与结果.html"
    write(path, document)
    print(path, len(items))
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--public-copy", action="store_true", help="omit raw requests and demonstrations")
    build(p.parse_args().public_copy)
