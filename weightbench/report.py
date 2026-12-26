"""Read-only aggregation. Only de-identified summaries and open-case indices are released."""

from __future__ import annotations
from collections import Counter, defaultdict
from statistics import mean
from itertools import product
from .catalog import GROUPS, FAMILIES, folder, tasks
from .common import HOME, SPLITS, METHODS, TRACKS, check, save, load, digest, dumps, table, lines
from .audit import collect
from .metrics import rate

TABLES = HOME / "tables"


def avg(xs):
    xs = [v for v in xs if v is not None]
    return mean(xs) if xs else None


def grouped(rows, *fields):
    data = defaultdict(list)
    for x in rows:
        data[tuple(x[k] for k in fields)].append(x)
    for key in sorted(data):
        yield dict(zip(fields, key)), data[key]


def total(rows, field):
    return sum(x.get(field, 0) or 0 for x in rows)


def count_rate(rows, k, n):
    return rate(total(rows, k), total(rows, n))


def compare():
    rows = []
    for s in SPLITS[:2]:
        a = collect(s)
        b = collect(s, HOME / "replay")
        key = lambda x: (x["task"], x["slot"], x["mode"], x["method"])
        ref = {key(x): x for x in b}
        for track in TRACKS:
            part = [x for x in a if x["track"] == track]
            orig = folder(s) / "runs" / (track + ".jsonl")
            new = HOME / "replay" / s / "runs" / orig.name
            rows.append(
                dict(
                    split=s,
                    track=track,
                    runs=len(part),
                    byte_identical=digest(orig) == digest(new),
                    records_differ=sum(x != ref[key(x)] for x in part),
                    targets_differ=sum(x["target"] != ref[key(x)]["target"] for x in part),
                )
            )
    table(TABLES / "replay.csv", rows)
    print(
        dumps(
            dict(
                files=len(rows),
                records=total(rows, "runs"),
                byte_identical=total(rows, "byte_identical"),
                differences=total(rows, "records_differ"),
                score_changes=total(rows, "targets_differ"),
            )
        )
    )
    return rows


def headline(main):
    families = []
    for info, rs in grouped(main, "split", "method", "family"):
        f = info["family"]
        per_task = [
            dict(hit=mean(x["target"] for x in items), keep=avg(x["retention"] for x in items))
            for _, items in grouped(rs, "task")
        ]
        families.append(
            dict(
                **info,
                category=GROUPS[f[0]],
                label=FAMILIES[f][0],
                tasks=len(per_task),
                instances=len(rs),
                target=avg(v["hit"] for v in per_task),
                retention=avg(v["keep"] for v in per_task),
                retention_defined=sum(x["eligible"] > 0 for x in rs),
                n_target=total(rs, "total"),
                target_correct=total(rs, "correct"),
                n_protected=total(rs, "eligible"),
                kept=total(rs, "kept"),
            )
        )
    cats = []
    for info, rs in grouped(families, "split", "method", "category"):
        check(len(rs) == 5, "missing family for macro mean")
        cats.append(
            dict(
                **info,
                families=5,
                tasks=total(rs, "tasks"),
                instances=total(rs, "instances"),
                target=avg(v["target"] for v in rs),
                retention=avg(v["retention"] for v in rs),
            )
        )
    table(TABLES / "families.csv", families)
    table(TABLES / "categories.csv", cats)
    opened = []
    for info, rs in grouped([x for x in main if x["split"] != "holdout"], "task", "split", "method"):
        check(len(rs) == 3, "open scores")
        opened.append(
            dict(**info, target=avg(x["target"] for x in rs), retention=avg(x["retention"] for x in rs))
        )
    table(TABLES / "open_scores.csv", opened)


def language(main):
    rows = [x for x in main if x["track"] == "language"]
    fields = (
        "requests",
        "direct",
        "paraphrase",
        "paraphrase_n",
        "kept",
        "eligible",
        "full_check",
        "cache_disagreements",
        "history_kept",
        "history_eligible",
        "lost_once",
        "restored",
    )
    for filename, keys in [
        ("language", ["split", "method"]),
        ("language_by_model", ["split", "method", "model"]),
        ("language_by_family", ["split", "method", "family"]),
    ]:
        output = []
        for info, rs in grouped(rows, *keys):
            output.append(
                dict(
                    **info,
                    instances=len(rs),
                    **{k: total(rs, k) for k in fields},
                    original_final=count_rate(rs, "direct", "requests"),
                    rephrased=count_rate(rs, "paraphrase", "paraphrase_n"),
                    neighbors=count_rate(rs, "kept", "eligible"),
                )
            )
        table(TABLES / (filename + ".csv"), output)


def diagnose(main):
    healthy = []
    a = [x for x in main if x["family"] == "A5"]
    for info, rs in grouped(a, "split", "method", "healthy"):
        healthy.append(dict(**info, correct=total(rs, "correct"), instances=len(rs)))
    table(TABLES / "diagnosis.csv", healthy)
    b = [x for x in main if x["family"].startswith("B")]
    repair = []
    for info, rs in grouped(b, "split", "method", "family"):
        repair.append(
            dict(
                **info,
                instances=len(rs),
                target=avg(x["target"] for x in rs),
                retention=avg(x["retention"] for x in rs),
                **{
                    k: total(rs, k)
                    for k in (
                        "full_before",
                        "full_after",
                        "full_n",
                        "correct",
                        "total",
                        "lost",
                        "eligible",
                        "healthy_changed",
                        "healthy_errors",
                        "healthy_n",
                    )
                },
            )
        )
    table(TABLES / "repair.csv", repair)
    h = [x for x in main if x["family"].startswith("H")]
    tr = []
    for info, rs in grouped(h, "split", "method", "family"):
        tr.append(
            dict(
                **info,
                instances=len(rs),
                sources=total(rs, "source_uses"),
                compatible=total(rs, "raw_compatible"),
                adapted=avg(r["target"] for r in rs),
                raw=avg(r["raw_correct"] / r["total"] for r in rs if r["raw_compatible"]),
                aligned=avg(r["aligned_correct"] / r["total"] for r in rs if "aligned_correct" in r),
            )
        )
    table(TABLES / "transfer.csv", tr)


def trajectories(rows):
    grouped_rows = []
    for info, rs in grouped(
        [r for r in rows if r["episode"]], "split", "method", "family", "stage", "mode"
    ):
        grouped_rows.append(
            dict(
                **info,
                instances=len(rs),
                all_pass=total(rs, "all_pass"),
                target=avg(x["target"] for x in rs),
                guard=count_rate(rs, "guard_correct", "guard_n"),
                **{k: total(rs, k) for k in ("rollback_value", "rollback_n", "correct", "total")},
            )
        )
    table(TABLES / "episodes.csv", grouped_rows)
    main = [r for r in rows if r["mode"] == "main"]
    seq = []
    for info, rs in grouped(
        [r for r in main if r["family"].startswith("F")], "split", "method", "family"
    ):
        seq.append(
            dict(
                **info,
                instances=len(rs),
                new=count_rate(rs, "correct", "total"),
                active=count_rate(rs, "active_correct", "active_n"),
                history=count_rate(rs, "history_kept", "history_eligible"),
                **{
                    k: total(rs, k)
                    for k in (
                        "history_kept",
                        "history_eligible",
                        "lost_once",
                        "restored",
                        "combined_kept",
                        "combined_eligible",
                        "superseded",
                    )
                },
            )
        )
    table(TABLES / "streams.csv", seq)
    steps = []
    for r in main:
        if r["family"].startswith("F"):
            for t in r["trace"]:
                steps.append({k: r[k] for k in ("family", "method", "split")} | t)
    curves = []
    for info, rs in grouped(steps, "split", "family", "method", "step"):
        curves.append(
            dict(
                **info,
                observations=len(rs),
                new=count_rate(rs, "new", "new_n"),
                retained=count_rate(rs, "retained", "initially_right"),
                joint=count_rate(rs, "joint", "joint_n"),
                keep_prior=count_rate(rs, "protected", "initially_correct"),
            )
        )
    table(TABLES / "steps.csv", curves)


def compositions(main):
    joined = []
    for info, rs in grouped(
        [r for r in main if r["family"].startswith("E")], "split", "method", "family"
    ):
        joined.append(
            dict(
                **info,
                instances=len(rs),
                **{
                    k: total(rs, k)
                    for k in ("joint", "composition_total", "atomic", "end_to_end", "reentered", "lucky")
                },
                conditional=count_rate(rs, "joint", "atomic"),
                unconditional=count_rate(rs, "joint", "composition_total"),
            )
        )
    table(TABLES / "composition.csv", joined)
    controls = []
    for s in SPLITS:
        p = folder(s) / "control.jsonl"
        if not p.exists():
            continue
        rs = lines(p)
        required = set(
            product([t["task"] for t in tasks(s) if t["family"] in ("E1", "E5")], (101, 102, 103))
        )
        check(
            len(rs) == len(required) and {(x["task"], x["seed"]) for x in rs} == required,
            "incomplete controls",
        )
        for info, v in grouped(rs, "split", "family"):
            controls.append(
                dict(
                    **info,
                    instances=len(v),
                    joint=total(v, "joint"),
                    n=total(v, "composition_total"),
                    minimum=min(x["joint"] / x["composition_total"] for x in v),
                    updates=total(v, "iterations"),
                )
            )
    if controls:
        table(TABLES / "training_control.csv", controls)
    return total(controls, "instances")


def pair_contrasts(main):
    # Paired comparisons first collapse the three target variants inside each task.
    out = []
    for info, rs in grouped(main, "split", "family"):
        deltas = []
        for _, pair in grouped(rs, "task"):
            a, b = (avg(x["target"] for x in pair if x["method"] == m) for m in METHODS[1:])
            deltas.append(b - a)
        out.append(
            dict(
                **info,
                tasks=len(deltas),
                gap=mean(deltas),
                wins=sum(d > 1e-10 for d in deltas),
                ties=sum(abs(d) <= 1e-10 for d in deltas),
                losses=sum(d < -1e-10 for d in deltas),
            )
        )
    table(TABLES / "paired.csv", out)


def write_report():
    from .freeze import verify, commitment, LOCK

    verify()
    rows = [r for s in SPLITS for r in collect(s)]
    main = [r for r in rows if r["mode"] == "main"]
    check(len(main) == 3600 and len(rows) == 4320, "missing expected primary runs or restarts")
    headline(main)
    language(main)
    diagnose(main)
    trajectories(rows)
    pair_contrasts(main)
    extra = compositions(main)
    times = []
    for s, k in product(SPLITS, TRACKS):
        meta = load(folder(s) / "runs" / (k + ".json"))
        times.append(
            dict(split=s, track=k, wall_seconds=meta["seconds"], tasks=meta["tasks"], **meta["runs"])
        )
    table(TABLES / "times.csv", times)
    result = dict(
        **load(HOME / "audit.json"),
        protocol=commitment(load(LOCK)),
        main=len(main),
        reference=len(rows) - len(main),
        training_control=extra,
        full_model_language_checks=total(main, "full_check"),
        language_disagreements=total(main, "cache_disagreements"),
    )
    save(TABLES / "summary.json", result)
    print(dumps(result))
