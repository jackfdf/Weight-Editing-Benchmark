"""Preflight checks on task content, data partitions and independently initialized weights."""

from __future__ import annotations
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from .common import HOME, ROOT, SPLITS, check, code, dumps, load, save, TRACKS, digest, lines
from .catalog import audit, tasks, folder
from .run import validate


def collect(split, output=None):
    root = (folder(split) if output is None else output / split) / "runs"
    all_rows = []
    for track in TRACKS:
        p = root / (track + ".jsonl")
        meta = load(p.with_suffix(".json"))
        check(meta["sha256"] == digest(p), "results file changed")
        results = lines(p)
        check(all(r["split"] == split and r["track"] == track for r in results), "mixed results")
        check(Counter(r["mode"] for r in results) == meta["runs"], "incorrect run count")
        all_rows.extend(results)
    validate(tasks(split), all_rows)
    return all_rows


def partition(sets):
    return all(not (v & w) for v, w in combinations(sets, 2))


def signature(net):
    digestor = hashlib.sha256()
    for key, a in net.state_dict().items():
        digestor.update(key.encode())
        digestor.update(str(a.shape).encode())
        digestor.update(a.contiguous().cpu().numpy().tobytes())
    return digestor.hexdigest()


def inspect_vision(rows):
    from .vision_models import specifications, training, path, missing_labels
    from .vision_data import indices, domain, base, setup

    configs = specifications(rows)
    seen = set()
    for cfg in configs:
        check(path(*cfg).is_file(), "prepare vision models first")
        seen.add(signature(base(cfg)))
    check(len(seen) == len(configs), "duplicate training weights across vision files")
    check(set(missing_labels("holdout").values()) == set(range(10)), "missing-class coverage")
    show, hidden = defaultdict(set), defaultdict(set)
    distinct = {}
    for t in rows:
        if t["track"] != "vision":
            continue
        name = domain(t)
        a, b = indices(t)
        show[t["split"]].update((name, i) for i in a.tolist())
        hidden[t["split"]].update((name, i) for i in b.tolist())
        check(len(set(b.tolist())) == len(b) == 1200, "vision resampling error")
        if t["family"].startswith("H"):
            src, _ = indices(t, True)
            show[t["split"]].update((name, i) for i in src.tolist())
        weights = {signature(setup(t, j)[2]) for j in range(3)}
        check(len(weights) == 3, "duplicate target " + t["task"])
        distinct[t["task"]] = weights
    for name in ("MNIST", "FashionMNIST"):
        _, _, sup, keep = training(name)
        check(not set(sup.flatten().tolist()) & set(keep.tolist()), "training leakage")
    check(partition(show.values()) and partition(hidden.values()), "vision partition overlap")
    return dict(
        vision_files=len(configs),
        vision_unique_weights=len(seen),
        vision_target_states=len(set.union(*distinct.values())),
        image_training_support_overlap=0,
        image_cross_split_overlap=0,
    )


def inspect_language():
    from .language_data import selections, background, candidates

    prior = {candidates()[i]["id"] for i in load(ROOT / "experiments/system_v1/common.json")}
    ids, prompts, lengths = [], [], []
    for split in SPLITS:
        groups = selections(split)
        cases = [x for group in groups.values() for x in group]
        stems = [q for row in cases for q in row["prompts"]]
        check(len(set(stems)) == len(stems), "duplicate prompt")
        check(not set(stems) & set(background()), "background collision")
        check(not prior & {x["id"] for x in cases}, "subject reused from prior common pool")
        ids.append({x["id"] for x in cases})
        check(len(ids[-1]) == len(cases), "reused case")
        prompts.append(set(stems))
        lengths.extend(len(v) for k, v in groups.items() if k.startswith("F1"))
    check(partition(ids) and partition(prompts), "language partitions overlap")
    return dict(
        language_records=sum(map(len, ids)),
        language_questions=sum(map(len, prompts)),
        pretrained_models=3,
        longest_fact_stream=max(lengths),
        prompt_cross_split_overlap=0,
        common_pilot_cases_reused=0,
    )


def inspect_sequence():
    from .sequence import assignments, inputs, SEEDS, PRIOR
    from pilot.extended_rules import Net
    import torch

    networks = set()
    for seed in SEEDS:
        model = Net()
        model.load_state_dict(
            torch.load(PRIOR / str(seed) / "start.pt", weights_only=True, map_location="cpu")["weights"]
        )
        networks.add(signature(model))
    check(len(networks) == 3, "Transformer checkpoints not unique")
    new = [p for s in SPLITS for ps in assignments(s).values() for p in ps]
    check(len(new) == len(set(new)) == 80, "duplicate new rule")
    sets = [set(tuple(sorted(x)) for x in arr.tolist()) for s in SPLITS for arr in inputs(s)]
    check(partition(sets), "shared character sets in training or evaluation partitions")
    return dict(character_backbones=3, new_permutations=len(new), shared_symbol_sets=0)


def inspect_tiny(rows):
    from .structured import canonical, check_reference
    from .structured_net import SlotNet
    from .structured_cases import clocks, shops, standalone
    from .math_net import prepare

    trained, fixed = set(), set()
    checks = 0
    for t in rows:
        if t["track"] == "math":
            for j in range(3):
                trained.add(signature(prepare(t, j)[0]))
        if t["track"] != "structured" or t["stage"] > 1:
            continue
        if t["episode"]:
            initial, stages = clocks(t) if t["episode"].startswith("clock") else shops(t)
        else:
            initial, step = standalone(t)
            stages = [step]
        for j in range(3):
            net = SlotNet(code(t["seed"], j, "start")).fit(initial)
            fixed.add(signature(net))
            state = initial
            for stage in stages:
                for u in stage.updates:
                    if t["family"] != "E3":
                        check(not set(u.show) & set(u.test), "structured support overlap")
                state = canonical(state, stage)
                check_reference(net.fit(state), state, stage)
                checks += 1
    check(len(trained) == 30 and len(fixed) == 270, "unexpected initial network counts")
    return dict(
        arithmetic_networks=len(trained),
        structured_initial_weights=len(fixed),
        structured_reference_verified=checks,
    )


def preflight():
    import torch

    torch.set_num_threads(3)
    rows = [t for split in SPLITS for t in tasks(split)]
    data = audit(rows)
    data.update(inspect_vision(rows) | inspect_language() | inspect_sequence() | inspect_tiny(rows))
    for split in ("public", "dev"):
        values = collect(split)
        data[split + "_runs"] = dict(Counter(r["mode"] for r in values))
    save(HOME / "audit.json", data)
    print(dumps(data), flush=True)
    return data


if __name__ == "__main__":
    preflight()
