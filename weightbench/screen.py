"""Find fresh one-token CounterFact stems without reusing prior common subjects."""

import gc
from collections import Counter
from .common import HOME, ROOT, load, save, check

OUT = HOME / "assets" / "eligible.json"
PREFIX = (
    "For reference, ",
    "According to the records, ",
    "It is known that ",
    "Here is one example. ",
    "For instance, ",
    "In fact, ",
)


def eligible_pool():
    import torch
    from pilot.extended_readout import Model, MODELS, PRIOR

    pool = load(PRIOR / "candidates.json")
    prior = set(load(PRIOR / "common.json"))
    # Also exclude the 100 initial, unfiltered cases. The pilot used one row per subject.
    blacklist = {x["id"] for x in pool[:100]}
    initial = ROOT / "experiments/model_probe/questions.json"
    if initial.exists():
        check(blacklist == {r["id"] for r in load(initial)}, "pilot sample differs from first 100")
    known = Counter(i for m in MODELS for i in load(PRIOR / (m + "_screen.json"))["known"])
    ids = [
        i for i in sorted(known) if known[i] == 2 and i not in prior and pool[i]["id"] not in blacklist
    ]
    print("Fresh candidates with two prior hits", len(ids), flush=True)
    queries = [(i, p) for i in ids for p in PREFIX]
    for name in MODELS:
        m = Model(name)
        words = [pool[i]["old"] for i, _ in queries]
        gold = m.ids(words)
        hit = []
        with torch.inference_mode():
            for k in range(0, len(queries), 256):
                items = queries[k : k + 256]
                prompts = [p + pool[i]["prompts"][0] for i, p in items]
                _, _, pred = m.capture(prompts)
                hit.extend((pred == gold[k : k + len(items)]).tolist())
        queries = [q for q, ok in zip(queries, hit) if ok]
        print(name, "hits", len(queries), "subjects", len(set(i for i, _ in queries)), flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    chosen = {}
    for i, p in queries:
        chosen.setdefault(i, p)
    from .language_data import LENGTHS

    check(len(chosen) >= sum(LENGTHS) + 20, "too few fresh cases to fill the fact track")
    return [dict(id=pool[i]["id"], prefix=p, i=i) for i, p in chosen.items()]


if __name__ == "__main__":
    save(OUT, eligible_pool())
