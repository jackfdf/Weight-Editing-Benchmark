"""Execute one track at a time. Files become visible only after complete paired runs."""

import importlib
import time
from collections import Counter
from .common import TRACKS, check, dumps, save, write, digest, lines, load
from .editors import methods
from .catalog import folder, tasks


def expected(rows):
    return {
        (t["task"], slot, method, mode)
        for t in rows
        for slot in range(3)
        for method in methods()
        for mode in (("main", "reference") if t["stage"] > 1 else ("main",))
    }


def validate(rows, results):
    want = expected(rows)
    observed = [(x["task"], x["slot"], x["method"], x["mode"]) for x in results]
    check(set(observed) == want and len(observed) == len(want), "missing or duplicate runs")
    index = {t["task"]: t for t in rows}
    for x in results:
        t = index[x["task"]]
        check(all(x[k] == t[k] for k in ("split", "family", "track", "episode", "stage")), "row mixup")
        check(
            0 <= x["correct"] <= x["total"]
            and x["total"] > 0
            and x["target"] == x["correct"] / x["total"],
            "bad numerator",
        )
        check(0 <= x["kept"] <= x["eligible"], "invalid retention")
        check(x["retention"] == (x["kept"] / x["eligible"] if x["eligible"] else None), "bad retention")
    for t in rows:
        item = [x for x in results if x["task"] == t["task"] and x["mode"] == "main"]
        check(len({x["model"] for x in item}) == 3, "not three target weight variants")
        check(len({(x["model"], x["slot"]) for x in item}) == 3, "unpaired models")
    return Counter(x["mode"] for x in results)


def execute(split, tracks=TRACKS, resume=False, output=None):
    import torch
    from .freeze import sources, commitment

    if split == "holdout":
        from .freeze import verify

        verify()
    torch.set_num_threads(3)
    rows = tasks(split)
    version = commitment([sources(), rows])
    for track in tracks:
        check(track in TRACKS, track)
        subset = [t for t in rows if t["track"] == track]
        path = (folder(split) if output is None else output / split) / "runs" / (track + ".jsonl")
        meta = path.with_suffix(".json")
        if (
            resume
            and path.exists()
            and meta.exists()
            and digest(path) == load(meta)["sha256"]
            and load(meta).get("version") == version
        ):
            validate(subset, lines(path))
            print(split, track, "verified existing", flush=True)
            continue
        print(split, track, "running", len(subset), "tasks", flush=True)
        begin = time.perf_counter()
        module = importlib.import_module("weightbench." + ("math_net" if track == "math" else track))
        results = list(module.evaluate(subset))
        counts = validate(subset, results)
        secs = time.perf_counter() - begin
        write(path, "".join(dumps(r) + "\n" for r in results))
        save(
            meta,
            dict(
                track=track,
                split=split,
                tasks=len(subset),
                runs=dict(counts),
                version=version,
                seconds=round(secs, 3),
                sha256=digest(path),
            ),
        )
        print(split, track, dict(counts), "seconds", round(secs, 2), flush=True)
    if split == "holdout":
        verify()
