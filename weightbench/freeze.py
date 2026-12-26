"""Record the actual evaluation inputs and code before evaluating local reserved tasks."""

from __future__ import annotations
from hashlib import sha256
from .common import HOME, ROOT, TRACKS, SPLITS, METHODS, check, digest, dumps, load, save
from .catalog import tasks, folder

LOCK = HOME / "private" / "protocol.json"
IMPLEMENTATION = (
    "__init__ common catalog editors metrics run math_net vision vision_models vision_data "
    "structured structured_cases structured_net sequence language language_data screen "
    "audit freeze feasibility"
).split()


def commitment(values):
    return sha256(dumps(values).encode()).hexdigest()


def sources():
    paths = [ROOT / "weightbench" / (k + ".py") for k in IMPLEMENTATION]
    paths += [
        ROOT / "pilot" / (k + ".py")
        for k in (
            "extended_vision",
            "extended_cases",
            "extended_rules",
            "extended_readout",
            "screen",
            "model_probe",
        )
    ]
    return {
        p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in paths
    }


def inputs():
    from .vision_models import path, specifications
    from .sequence import SEEDS, PRIOR

    configs = specifications([t for s in SPLITS for t in tasks(s)])
    sections = {
        "task_lists": [folder(s) / "tasks.jsonl" for s in SPLITS],
        "language": [
            HOME / "assets/eligible.json",
            ROOT / "experiments/system_v1/candidates.json",
            ROOT / "experiments/system_v1/common.json",
            ROOT / "datasets/CounterFact/counterfact.json",
            *[folder(s) / "new_values.json" for s in SPLITS],
        ],
        "character": [
            ROOT / "datasets/character_pilot/rules.json",
            *[PRIOR / str(seed) / "start.pt" for seed in SEEDS],
        ],
        "vision": [path(*cfg) for cfg in configs],
        "images": [
            p
            for domain in ("MNIST", "FashionMNIST")
            for p in sorted((ROOT / "datasets" / domain / "raw").glob("*ubyte"))
        ],
        "pretrained": [
            p
            for model in ("bert-tiny", "gpt2", "Qwen3-0.6B")
            for p in sorted((ROOT / "pretrained_models" / model).glob("*"))
            if p.is_file() and p.suffix in (".json", ".bin", ".txt", ".safetensors")
        ],
    }
    check(len(sections["images"]) == 8, "expected MNIST and FashionMNIST files")
    check(
        len([p for p in sections["pretrained"] if p.suffix in (".bin", ".safetensors")]) == 3,
        "expected three pretrained checkpoints",
    )
    # File lists stay on the evaluation machine. Only their aggregate digests are released.
    return {key: commitment([digest(p) for p in paths]) for key, paths in sections.items()}


def protocol():
    return dict(
        code=commitment(sources()),
        inputs=inputs(),
        methods=METHODS,
        tracks=TRACKS,
        score="Macro-average over three weights, then tasks in a family, then families within a group.",
        missing="No score for empty conditional denominators. No imputation.",
        rollback="Restored field, all live controls and the downstream answer must agree.",
        held_out="Local model-only evaluation. No external blind or sandbox claim.",
    )


def freeze():
    from .audit import preflight
    from .language import screen_additions

    if LOCK.exists():
        verify()
        return
    check(not (folder("holdout") / "runs").exists(), "holdout already started without a lock")
    preflight()
    screen_additions("holdout")
    current = protocol()
    save(LOCK, current)
    print("frozen", commitment(current), flush=True)


def verify():
    check(LOCK.exists(), "Run 'python -m weightbench freeze' before evaluating the reserve")
    check(dumps(load(LOCK)) == dumps(protocol()), "Frozen code or evaluation materials changed")
    print("verified", commitment(load(LOCK)), flush=True)
