"""Command-line entry point for the local benchmark."""

import argparse
from .catalog import build, tasks
from .common import HOME, SPLITS, TRACKS, check, dumps, save


def prepare(splits, device):
    import torch
    from .screen import OUT, eligible_pool
    from .vision_models import prepare as train
    from .language import screen_additions

    build()
    if not OUT.exists():
        save(OUT, eligible_pool())
    train(splits, device or ("cuda" if torch.cuda.is_available() else "cpu"))
    for split in splits:
        screen_additions(split)


def cli():
    parser = argparse.ArgumentParser(description="Weight editing benchmark, model-only edition")
    cmd = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "audit", "freeze", "verify", "summary", "compare"):
        cmd.add_parser(name)
    for key in ("prepare", "run", "submit", "control", "cards"):
        p = cmd.add_parser(key)
        choices = SPLITS[:2] if key in ("submit", "cards") else SPLITS
        p.add_argument(
            "--split",
            nargs="+",
            choices=choices,
            default=list(SPLITS) if key == "prepare" else ["public"],
        )
        if key in ("run", "submit"):
            p.add_argument("--track", nargs="+", choices=TRACKS, default=list(TRACKS))
            p.add_argument(
                "--resume",
                action="store_true",
                help="only reuse complete output from the same local setup",
            )
        if key == "submit":
            p.add_argument("--editor", required=True, help="trusted Python module defining respond()")
        if key == "run":
            p.add_argument("--replay", action="store_true", help="save an independent open-split rerun")
        if key == "prepare":
            p.add_argument("--device", choices=["cpu", "cuda"])
        if key == "cards":
            p.add_argument("--task", help="print a single task card, e.g. C4-01")
    args = parser.parse_args()
    name = args.command
    if name == "build":
        build()
    elif name == "prepare":
        prepare(args.split, args.device)
    elif name == "run":
        from .run import execute

        for split in args.split:
            check(not args.replay or split != "holdout", "replay is for public and dev only")
            execute(split, args.track, args.resume, output=HOME / "replay" if args.replay else None)
    elif name == "submit":
        from .editors import submission
        from .run import execute

        with submission(args.editor) as out:
            for split in args.split:
                execute(split, args.track, args.resume, output=out)
            print("submission", out)
    elif name == "control":
        from .feasibility import run

        for split in args.split:
            if split == "holdout":
                from .freeze import verify

                verify()
            run(split)
    elif name == "cards":
        from .cards import export, card

        for split in args.split:
            if args.task:
                rows = [t for t in tasks(split) if t["task"] == args.task]
                check(len(rows) == 1, "select a task from the specified split")
                print(dumps(card(rows[0])))
            else:
                export(split)
    elif name == "audit":
        from .audit import preflight

        preflight()
    elif name in ("freeze", "verify"):
        from .freeze import freeze, verify

        (freeze if name == "freeze" else verify)()
    elif name == "summary":
        from .report import write_report

        write_report()
    elif name == "compare":
        from .report import compare

        compare()


if __name__ == "__main__":
    cli()
