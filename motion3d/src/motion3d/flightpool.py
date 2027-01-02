"""Run ball3d.analyse_flights with its per-flight physics fits spread over worker processes.

The fits (ball3d.fit_flight, ball3d.fit_piece) are pure Python (RK4 inside least_squares) and independent of one
another, so they parallelise across processes, not threads. analyse_flights itself is left as it is:

1. a dry run of analyse_flights on copies of its inputs, with the fit functions replaced by a recorder that notes
   the call and raises (the loop skips a flight whose fit raises), collects every fit the real run will make;
2. those calls run in a process pool;
3. the real analyse_flights runs with the fit functions looking up the precomputed result by their exact
   arguments; a fit no worker has started yet (or one not precomputed) is computed in place, so this process
   works through the queue too. The output is the same as a plain call.
"""
from __future__ import annotations

import contextlib
import copy
import logging
import os
import pickle
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.context import SpawnContext, SpawnProcess

log = logging.getLogger(__name__)
FITS = ("fit_flight", "fit_piece")   # ball3d functions that are memoised (those that exist)

_pool: ProcessPoolExecutor | None = None
_lock = threading.Lock()


class _Recorded(Exception):
    pass


def _workers() -> int:
    """Worker processes: MOTION3D_POOL_WORKERS, default 3 (each is ~150 MB: numpy, scipy, OpenCV; RAM is shared
    with the pose models and the browser)."""
    try:
        n = int(os.environ.get("MOTION3D_POOL_WORKERS", "3"))
    except ValueError:
        n = 3
    return max(1, min(n, os.cpu_count() or 1))


@contextlib.contextmanager
def _without_main():
    """Spawned workers normally re-import the parent's __main__ module (the CLI / server, which imports torch via
    the pipeline: ~1 GB per worker). The workers only need motion3d.ball / ball3d, so hide __main__ while the
    process is created."""
    main = sys.modules.get("__main__")
    saved = {k: main.__dict__[k] for k in ("__spec__", "__file__") if main is not None and k in main.__dict__}
    try:
        if main is not None:
            main.__dict__.pop("__file__", None)
            main.__dict__["__spec__"] = None
        yield
    finally:
        if main is not None:
            main.__dict__.update(saved)
            if "__spec__" not in saved:
                main.__dict__.pop("__spec__", None)


class _LightProcess(SpawnProcess):
    @staticmethod
    def _Popen(process_obj):
        with _without_main():
            return SpawnProcess._Popen(process_obj)


class _LightContext(SpawnContext):
    Process = _LightProcess


def pool() -> ProcessPoolExecutor:
    """The shared worker pool (spawned once; call early so the start-up overlaps other work)."""
    global _pool
    with _lock:
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=_workers(), mp_context=_LightContext())
            for _ in range(_workers()):
                _pool.submit(_warm)
        return _pool


def _probe():
    """(torch imported?, cv2 imported?) in this process; tests check the workers stay light."""
    return "torch" in sys.modules, "cv2" in sys.modules


def _warm() -> None:
    from . import ball3d  # noqa: F401 - import numpy/scipy in the worker


def _call(name: str, blob: bytes):
    from . import ball3d as B3
    a, k = pickle.loads(blob)
    try:
        return True, getattr(B3, name)(*a, **k)
    except Exception as e:  # noqa: BLE001 - re-raised in the caller, as a plain call would
        return False, e


def call(module: str, name: str, *args, **kwargs):
    """motion3d.<module>.<name>(*args, **kwargs) in a pool worker (returns a Future)."""
    return pool().submit(_call_any, module, name, args, kwargs)


def _call_any(module: str, name: str, args, kwargs):
    import importlib
    return getattr(importlib.import_module(f"{__package__}.{module}"), name)(*args, **kwargs)


def analyse_flights(*args, **kwargs):
    from . import ball3d as B3
    names = [n for n in FITS if callable(getattr(B3, n, None))]
    orig = {n: getattr(B3, n) for n in names}
    calls: dict[bytes, str] = {}

    def recorder(name):
        def f(*a, **k):
            calls.setdefault(pickle.dumps((a, k)), name)
            raise _Recorded()
        return f
    # 1. dry run (on copies: analyse_flights annotates the strokes)
    try:
        for n in names:
            setattr(B3, n, recorder(n))
        B3.analyse_flights(*copy.deepcopy(args), **copy.deepcopy(kwargs))
    except Exception:  # noqa: BLE001 - a fit outside a try: whatever was recorded so far is still used
        pass
    finally:
        for n, f in orig.items():
            setattr(B3, n, f)
    # 2. the fits in parallel
    futs = {}
    if len(calls) > 1:
        try:
            ex = pool()
            futs = {key: ex.submit(_call, name, key) for key, name in calls.items()}
        except Exception as e:  # noqa: BLE001
            log.warning("flight pool unavailable (%s); fitting in process", e)
            futs = {}

    # 3. the real run, fits looked up by their arguments
    def memo(name):
        fn = orig[name]

        def f(*a, **k):
            fut = futs.get(pickle.dumps((a, k)))
            if fut is not None and fut.cancel():  # not started by a worker yet: this process takes it
                fut = None
            if fut is not None:
                try:
                    ok, r = fut.result()
                except Exception:  # noqa: BLE001 - worker died: compute here
                    return fn(*a, **k)
                if ok:
                    return r
                raise r
            return fn(*a, **k)
        return f
    try:
        for n in names:
            setattr(B3, n, memo(n))
        return B3.analyse_flights(*args, **kwargs)
    finally:
        for n, f in orig.items():
            setattr(B3, n, f)
