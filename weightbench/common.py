"""Small shared utilities. All non-release artifacts stay in experiments/."""

from __future__ import annotations
import csv
import hashlib
import json
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv("WEIGHTBENCH_HOME", ROOT / "experiments" / "bench_v1"))
SPLITS = ("public", "dev", "holdout")
METHODS = ("unchanged", "local", "protected")
TRACKS = ("vision", "language", "structured", "sequence", "math")


def code(*parts) -> int:
    return int(hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:12], 16)


def salt(split: str, create=False) -> str:
    if split not in SPLITS:
        raise ValueError(split)
    if split != "holdout":
        return "open-v1-" + split
    p = HOME / "private" / "salt.txt"
    if create and not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("x", encoding="ascii") as f:
            f.write(secrets.token_hex(24))
    if not p.exists():
        raise ValueError("Initialize the local holdout with 'python -m weightbench build' first.")
    return p.read_text(encoding="ascii").strip()


def read(p):
    return p.read_text(encoding="utf-8-sig")


def load(p):
    return json.loads(read(p))


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(data.encode())
    tmp.replace(p)


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def save(p, obj):
    write(p, dumps(obj) + "\n")


def lines(path):
    return [json.loads(x) for x in read(path).splitlines() if x.strip()]


def table(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".csv.tmp")
    fields = dict.fromkeys(k for row in rows for k in row)
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, list(fields), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(p)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)
