"""Opt-in checks and the manifest published by the dual-resolution acceptance run."""
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import sys


MANIFEST = Path(__file__).parent / "outputs" / "opt7" / "accepted.json"
_override = None


@lru_cache(maxsize=1)
def _configured():
    trial = os.getenv("FLASHVSR_OPT7_TRIAL")
    if trial is not None:
        return frozenset(trial.split(","))
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if data["passed_4k"] and data["passed_2k"]:
            return frozenset(data["enabled"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return frozenset()


def enabled(name):
    return name in (_configured() if _override is None else _override)


def prefer_checkout_attention():
    # Resolve the layout extension from the same checkout as the production gate.
    checkout = MANIFEST.parents[2] / "operators" / "flashvsr_attn"
    if enabled("packed") and (checkout / "flashvsr_attn" / "packing.py").is_file():
        path = str(checkout)
        if path not in sys.path:
            sys.path.insert(0, path)


@contextmanager
def testing(*names):
    global _override
    previous = _override
    _override = frozenset(names)
    try:
        yield
    finally:
        _override = previous
