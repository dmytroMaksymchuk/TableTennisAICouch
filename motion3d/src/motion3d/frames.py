"""In-order frame reading with OpenCV in background threads.

Decoding + YUV->BGR conversion of a 1080p frame costs ~20-30 ms with OpenCV's FFmpeg backend. ParallelReader
decodes ahead in background threads so that cost overlaps with the consumer's work (GPU inference, colour
maps). With K > 1 each thread grabs every frame and retrieves only its share; measured on an RTX 3070 laptop
(16 threads) this scales poorly past 2 (the capture objects compete for the same decoder threads), so the
default is 2. The frames are exactly the ones a plain `cv2.VideoCapture.read()` loop returns.
"""
from __future__ import annotations

import queue
import threading
from typing import Iterable, Iterator

import cv2
import numpy as np

_END = object()


def _put(out: "queue.Queue", item, stop: threading.Event) -> bool:
    while not stop.is_set():
        try:
            out.put(item, timeout=0.2)
            return True
        except queue.Full:
            continue
    return False


def _worker(path: str, frames: list[int] | None, j: int, k: int, out: "queue.Queue", stop: threading.Event) -> None:
    """Decode in order; retrieve frames[j::k] (frames=None: every index i with i % k == j, until the end of file)."""
    cap = None
    try:
        cap = cv2.VideoCapture(path)
        pos = -1  # index of the last grabbed frame
        targets = frames[j::k] if frames is not None else None
        n = 0
        while True:
            if targets is not None:
                if n >= len(targets):
                    break
                t = targets[n]
            else:
                t = j + n * k
            n += 1
            while pos < t:
                if stop.is_set() or not cap.grab():
                    _put(out, _END, stop)
                    return
                pos += 1
            ok, img = cap.retrieve()
            if not ok:
                _put(out, _END, stop)
                return
            if not _put(out, (t, img), stop):
                return
        _put(out, _END, stop)
    except BaseException as e:  # surfaced in the consumer instead of leaving it waiting
        _put(out, e, stop)
    finally:
        if cap is not None:
            cap.release()


class ParallelReader:
    """Iterate (index, BGR frame) in increasing index order over `frames` (default: every frame to the end of
    the file, whatever the container's frame count says).

    Frames are decoded from the start of the file (no seeking), so indices match a plain read loop.
    """

    def __init__(self, path, frames: Iterable[int] | None = None, workers: int = 2, prefetch: int = 8):
        self.path = str(path)
        self.frames = None if frames is None else sorted(set(int(t) for t in frames if t >= 0))
        self.k = max(1, int(workers))
        self.prefetch = prefetch

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        fr = self.frames
        if fr is not None and not fr:
            return
        stop = threading.Event()
        qs = [queue.Queue(maxsize=self.prefetch) for _ in range(self.k)]
        th = [threading.Thread(target=_worker, args=(self.path, fr, j, self.k, qs[j], stop), daemon=True)
              for j in range(self.k)]
        for x in th:
            x.start()
        try:
            r = 0
            while fr is None or r < len(fr):
                item = qs[r % self.k].get()
                if item is _END:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
                r += 1
        finally:
            stop.set()
            for q in qs:  # unblock producers
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
            for x in th:
                x.join(timeout=5)
