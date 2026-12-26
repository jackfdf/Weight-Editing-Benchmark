"""Trusted Python callback for model-only submissions. It is not an untrusted-code sandbox."""

from contextlib import contextmanager
from contextvars import ContextVar
import importlib
import re
from .common import METHODS, check, digest, HOME
from pathlib import Path

_ACTIVE = ContextVar("weightbench_editor", default=None)


def methods():
    return ("custom",) if _ACTIVE.get() is not None else METHODS


def ask(kind, **request):
    active = _ACTIVE.get()
    check(active is not None, "no editor")
    return active.respond(kind, **request)


def tensor(value, like):
    import torch

    check(isinstance(value, torch.Tensor), "editor must return a Tensor")
    check(value.shape == like.shape, f"changed shape {value.shape} != {like.shape}")
    value = value.detach().to(like).clone()
    check(bool(torch.isfinite(value).all()), "non-finite submission")
    return value


@contextmanager
def submission(name):
    check(bool(re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name)), "invalid module")
    module = importlib.import_module(name)
    path = Path(module.__file__)
    fingerprint = digest(path)
    check(callable(getattr(module, "respond", None)), "editor must define respond")
    marker = _ACTIVE.set(module)
    try:
        yield HOME / "submissions" / name / fingerprint[:16]
    finally:
        _ACTIVE.reset(marker)
        check(digest(path) == fingerprint, "editor source changed during run")
