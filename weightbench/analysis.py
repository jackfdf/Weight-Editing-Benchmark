"""Descriptive follow-up analyses. No optimizer is selected or changed on the holdout."""

from statistics import mean

from .common import SPLITS, METHODS, check, table
from .audit import collect
from .catalog import tasks
from .report import TABLES, grouped, total, avg
from .freeze import verify


def transfer_conditions(data):
    from .vision_data import permutation

    inputs = {t["task"]: t for split in SPLITS for t in tasks(split)}
    rows = []
    for item in data:
        if item["family"] not in ("H1", "H2"):
            continue
        t = inputs[item["task"]]
        same = bool((permutation(t) == permutation(t, True)).all())
        rows.append(dict(**item, matching_fault=same))
    output = []
    for info, rs in grouped(rows, "split", "family", "matching_fault", "method"):
        output.append(
            dict(
                **info,
                tasks=len(rs) // 3,
                instances=len(rs),
                program=mean(x["target"] for x in rs),
                unchanged_coordinates=mean(x["raw_correct"] / x["total"] for x in rs),
                inverse_reindex=avg(
                    x["aligned_correct"] / x["total"] for x in rs if "aligned_correct" in x
                )
            )
        )
    table(TABLES / "transfer_conditions.csv", output)


def horizon(data):
    # Never treat the number of requests in a stream as the number of tasks.
    outputs = []
    subset = [r for r in data if r["family"] == "F1"]
    for info, rs in grouped(subset, "split", "method", "requests"):
        outputs.append(
            dict(
                **info,
                streams=len(rs) // 3,
                instances=len(rs),
                new=total(rs, "correct"),
                final=total(rs, "active_correct"),
                probes=total(rs, "active_n"),
                history_kept=total(rs, "history_kept"),
                eligible=total(rs, "history_eligible"),
                rephrased=total(rs, "paraphrase"),
                rephrased_n=total(rs, "paraphrase_n"),
                neighbor_unchanged=total(rs, "kept"),
                neighbor_n=total(rs, "eligible")
            )
        )
    table(TABLES / "fact_horizon.csv", outputs)


def selections(data):
    out = []
    for single, stream in [("C1", "F1"), ("D1", "F3")]:

        def scores(split, f, method):
            cases = [
                x for x in data if x["method"] == method and x["split"] == split and x["family"] == f
            ]
            return cases

        for metric in ("single", "protect", "immediate", "final"):
            dev = {}
            outcomes = {}
            for m in METHODS[1:]:
                singles = scores("dev", single, m)
                long = scores("dev", stream, m)
                dev[m] = dict(
                    single=mean(x["target"] for x in singles),
                    protect=mean(x["retention"] for x in singles),
                    immediate=mean(x["target"] for x in long),
                    final=mean(x["active_correct"] / x["active_n"] for x in long),
                )[metric]
                test = scores("holdout", stream, m)
                outcomes[m] = {
                    i["task"]: mean(x["active_correct"] / x["active_n"] for x in rs)
                    for i, rs in grouped(test, "task")
                }
            gap = dev["protected"] - dev["local"]
            best = "tie" if abs(gap) < 1e-12 else ("protected" if gap > 0 else "local")
            before = outcomes["local"]
            after = outcomes["protected"]
            check(len(before) == 5 and before.keys() == after.keys(), "incomplete comparison")
            diffs = [after[k] - before[k] for k in before]
            out.append(
                dict(
                    single=single,
                    continuous=stream,
                    dev_criterion=metric,
                    dev_local=dev["local"],
                    dev_protected=dev["protected"],
                    dev_choice=best,
                    holdout_tasks=len(diffs),
                    local_final=mean(before.values()),
                    protected_final=mean(after.values()),
                    chosen_final=None if best == "tie" else mean(outcomes[best].values()),
                    protected_wins=sum(d > 0 for d in diffs),
                    ties=sum(d == 0 for d in diffs),
                    protected_losses=sum(d < 0 for d in diffs),
                )
            )
    table(TABLES / "selection.csv", out)


def run():
    verify()
    data = [r for s in SPLITS for r in collect(s) if r["mode"] == "main"]
    transfer_conditions(data)
    horizon(data)
    selections(data)
    print("Wrote transfer_conditions, fact_horizon and selection summaries.")


if __name__ == "__main__":
    run()
