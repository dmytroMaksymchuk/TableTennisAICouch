"""Restricted loader for TT4D clip pickles (untrusted files).

The TT4D pickles reference exactly one non-numpy class, ``ttg.types.tt4d.TT4D``. We never import it:
it is replaced by an inert stub that only stores the pickled state dict. Everything else must be on a
short numpy allow-list; any other global raises. Inspect new files first with ``scan_globals``.

Run scripts that use this with ``python -I``.
"""

from __future__ import annotations

import importlib
import pickle
import pickletools
from pathlib import Path

import numpy as np

_NUMPY_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
}


class TT4DStub:
    """Inert stand-in for ttg.types.tt4d.TT4D: keeps the state dict, runs no code."""

    def __setstate__(self, state):
        self.__dict__["state"] = state


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) == ("ttg.types.tt4d", "TT4D"):
            return TT4DStub
        if (module, name) in _NUMPY_ALLOWED:
            mod = module
            if mod.startswith("numpy.core") and hasattr(np, "_core"):
                mod = mod.replace("numpy.core", "numpy._core", 1)
            return getattr(importlib.import_module(mod), name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def scan_globals(path: Path) -> set[str]:
    """Globals a pickle references, without unpickling it (memo-aware STACK_GLOBAL tracking)."""
    data = Path(path).read_bytes()
    found, memo, stack = set(), {}, []
    for op, arg, _ in pickletools.genops(data):
        n = op.name
        if n in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            stack.append(arg)
        elif n == "MEMOIZE":
            memo[len(memo)] = stack[-1] if stack else None
        elif n in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = stack[-1] if stack else None
        elif n in ("BINGET", "LONG_BINGET", "GET"):
            stack.append(memo.get(arg))
        elif n == "STACK_GLOBAL":
            found.add(f"{stack[-2]}.{stack[-1]}")
            stack.append(None)
        elif n == "GLOBAL":
            found.add(str(arg).replace(" ", "."))
            stack.append(None)
        else:
            stack.append(None)
    return found


ALLOWED_NAMES = {f"{m}.{n}" for m, n in _NUMPY_ALLOWED} | {"ttg.types.tt4d.TT4D"}


def load_tt4d(path: Path) -> dict:
    """State dict of one TT4D clip. Refuses files that reference anything off the allow-list."""
    extra = scan_globals(path) - ALLOWED_NAMES
    if extra:
        raise pickle.UnpicklingError(f"{Path(path).name}: unexpected globals {sorted(extra)}")
    with open(path, "rb") as f:
        obj = SafeUnpickler(f).load()
    if not isinstance(obj, TT4DStub):
        raise pickle.UnpicklingError("top-level object is not a TT4D record")
    return obj.state
