"""Stroke thumbnails: a video frame cropped around the player, 240 px tall JPEG, cached in <job>/thumbs/<frame>.jpg.

Made ahead by the pipeline for every stroke's contact frames (from frames the racket stage decodes anyway), and
on demand by the server (GET /api/jobs/{id}/thumbs/{frame}.jpg) for any other frame.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

THUMB_H = 240
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_pose_cache: dict[str, tuple[float, dict]] = {}


def thumb_path(jd: Path, frame: int) -> Path:
    return jd / "thumbs" / f"{int(frame)}.jpg"


def crop_box(kp: np.ndarray | None, sc: np.ndarray | None, valid: bool, bbox: np.ndarray | None, W: int, H: int):
    """Player box: body+feet keypoints (score > 0.3) padded 15 %, widened to at least 3:4; else the tracker box."""
    box = None
    if kp is not None and valid:
        m = sc[:23] > 0.3
        if m.sum() >= 4:
            (x1, y1), (x2, y2) = kp[:23][m].min(0), kp[:23][m].max(0)
            box = [x1, y1, x2, y2]
    if box is None and bbox is not None and np.any(bbox):
        box = list(bbox)
    if box is None:
        return 0, 0, W, H
    x1, y1, x2, y2 = box
    pw, ph = 0.15 * (x2 - x1) + 8, 0.15 * (y2 - y1) + 8
    x1, y1, x2, y2 = x1 - pw, y1 - ph, x2 + pw, y2 + ph
    cx, w_min = 0.5 * (x1 + x2), 0.75 * (y2 - y1)
    if x2 - x1 < w_min:
        x1, x2 = cx - 0.5 * w_min, cx + 0.5 * w_min
    return int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))


def encode(img: np.ndarray, box, height: int = THUMB_H) -> bytes:
    x1, y1, x2, y2 = box
    crop = img[y1:y2, x1:x2] if (x2 - x1 > 4 and y2 - y1 > 4) else img
    s = height / crop.shape[0]
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def write(jd: Path, frame: int, data: bytes) -> Path:
    out = thumb_path(jd, frame)
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name(f"{out.stem}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


def save_from_frame(jd: Path, frame: int, img: np.ndarray, kp2d, score, valid, bbox) -> Path:
    H, W = img.shape[:2]
    f = int(frame)
    box = crop_box(kp2d[f] if kp2d is not None else None, score[f] if score is not None else None,
                   bool(valid[f]) if valid is not None else False, bbox[f] if bbox is not None else None, W, H)
    return write(jd, f, encode(img, box))


def _pose(jd: Path) -> dict | None:
    p = jd / "pose.npz"
    if not p.exists():
        return None
    key, mt = str(p), p.stat().st_mtime
    with _locks_guard:
        hit = _pose_cache.get(key)
    if hit and hit[0] == mt:
        return hit[1]
    d = np.load(p)
    val = {k: d[k] for k in ("kp2d", "score", "valid", "bbox")}
    with _locks_guard:
        _pose_cache[key] = (mt, val)
        while len(_pose_cache) > 4:
            _pose_cache.pop(next(iter(_pose_cache)))
    return val


def get(jd: Path, frame: int) -> Path | None:
    """Cached thumbnail path, making it if needed; None if the frame is out of range or unreadable. One at a time per job
    (parallel seeks in the same 1080p file only slow each other down)."""
    out = thumb_path(jd, frame)
    if out.exists():
        return out
    with _locks_guard:
        lock = _locks.setdefault(str(jd), threading.Lock())
    with lock:
        if out.exists():
            return out
        f = int(frame)
        cap = cv2.VideoCapture(str(jd / "video.mp4"))
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not 0 <= f < n:
                return None
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
        finally:
            cap.release()
        if not ok:
            return None
        d = _pose(jd)
        if d is not None and f >= len(d["valid"]):
            d = None
        data = encode(img, crop_box(d["kp2d"][f] if d else None, d["score"][f] if d else None,
                                    bool(d["valid"][f]) if d else False, d["bbox"][f] if d else None, *img.shape[1::-1]))
        return write(jd, f, data)
