"""Shared helpers for eval/audio: clip paths, frame->time, labels, stroke peaks."""
from __future__ import annotations
import json, subprocess, sys
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # motion3d/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from motion3d import audio as A  # noqa: E402

CLIPS = {
    "6730": {"src": REPO / "videos" / "IMG_6730.MOV", "result": ROOT / "data/jobs/demo6730/result.json"},
    "6731": {"src": REPO / "videos" / "IMG_6731.MOV", "result": ROOT / "eval/work/6731/result.json"},
}
OUT = Path(__file__).resolve().parent / "out"


@lru_cache(None)
def frame_pts(clip: str) -> np.ndarray:
    """Presentation time of every video frame of the original file (packet pts, sorted)."""
    OUT.mkdir(exist_ok=True)
    cache = OUT / f"{clip}_pts.npy"
    if cache.exists():
        return np.load(cache)
    ffprobe = str(Path(A._ffmpeg()).with_name("ffprobe" + Path(A._ffmpeg()).suffix))
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "packet=pts_time", "-of", "csv=p=0", str(CLIPS[clip]["src"])],
                       capture_output=True, text=True, check=True)
    t = np.sort(np.array([float(s.strip().strip(",")) for s in r.stdout.split() if s.strip()]))
    np.save(cache, t)
    return t


def f2t(clip: str, f) -> np.ndarray:
    """Fractional frame index -> seconds on the original file's clock."""
    t = frame_pts(clip)
    return np.interp(np.asarray(f, float), np.arange(len(t)), t)


@lru_cache(None)
def audio(clip: str):
    return A.load_audio(CLIPS[clip]["src"])


def labels() -> dict[str, list[float]]:
    lab = json.loads((ROOT / "eval/ball/labels.json").read_text())
    out: dict[str, list[float]] = {}
    for k, v in lab.items():
        c, _ = k.split(":")
        out.setdefault(c, []).append(float(v))
    return {c: sorted(v) for c, v in out.items()}


def strokes(clip: str) -> list[dict]:
    r = json.loads(Path(CLIPS[clip]["result"]).read_text())
    return r["strokes"]


def stroke_peaks(clip: str) -> np.ndarray:
    """Peak-hand-speed frame of each stroke (frames.contact)."""
    return np.array([s["frames"]["contact"] for s in strokes(clip)], float)
