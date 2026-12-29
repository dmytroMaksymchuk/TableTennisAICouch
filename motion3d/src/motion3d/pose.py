"""Per-frame whole-body 2D keypoints + relative depth with RTMW3D (rtmlib, ONNX Runtime).

One subject is tracked through the video: the most visible, fully-in-frame person at the start,
followed by bounding-box overlap afterwards.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

BODY = list(range(17))


@dataclass
class PoseTrack:
    kp2d: np.ndarray    # F x 133 x 2 image px
    score: np.ndarray   # F x 133
    kp3d: np.ndarray    # F x 133 x 3 model space: x,y crop px (288x384 input), z metres (root relative)
    bbox: np.ndarray    # F x 4 xyxy
    valid: np.ndarray   # F bool
    fps: float
    width: int
    height: int

    def save(self, path: Path) -> None:
        np.savez_compressed(path, kp2d=self.kp2d, score=self.score, kp3d=self.kp3d, bbox=self.bbox,
                            valid=self.valid, meta=np.array([self.fps, self.width, self.height]))

    @classmethod
    def load(cls, path: Path) -> "PoseTrack":
        d = np.load(path)
        fps, w, h = d["meta"]
        return cls(d["kp2d"], d["score"], d["kp3d"], d["bbox"], d["valid"].astype(bool), float(fps), int(w), int(h))


def _load_model(device: str):
    import onnxruntime as ort
    try:  # torch ships the CUDA/cuDNN DLLs that onnxruntime-gpu needs
        import torch  # noqa: F401
    except ImportError:
        pass
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # pragma: no cover
            pass
    from rtmlib import Wholebody3d
    if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
        device = "cpu"
    return Wholebody3d(backend="onnxruntime", device=device)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _kp_bbox(kp: np.ndarray, sc: np.ndarray, w: int, h: int, thr: float = 0.3) -> np.ndarray | None:
    m = sc[:23] > thr
    if m.sum() < 6:
        return None
    pts = kp[:23][m]
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = 0.12 * bw + 10, 0.10 * bh + 10
    return np.array([max(0, x1 - pad_x), max(0, y1 - pad_y - 0.08 * bh), min(w - 1, x2 + pad_x), min(h - 1, y2 + pad_y)])


def _candidate_score(box: np.ndarray, sc: np.ndarray, w: int) -> float:
    hgt = box[3] - box[1]
    vis = float(np.mean(sc[BODY]))
    edge = box[0] < 0.01 * w or box[2] > 0.99 * w
    return hgt * vis * (0.4 if edge else 1.0)


def extract(video: Path, device: str = "cuda", det_every: int = 4,
            progress: Callable[[int, int], None] | None = None) -> PoseTrack:
    import cv2

    model = _load_model(device)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    kp2d, score, kp3d, bbox, valid = [], [], [], [], []
    prev_box: np.ndarray | None = None
    lost = 0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes: list[np.ndarray] = []
        if prev_box is None or i % det_every == 0 or lost > 0:
            dets = model.det_model(frame)
            boxes = [np.asarray(b, dtype=float) for b in dets] if len(dets) else []

        chosen: np.ndarray | None = None
        if prev_box is None:
            if boxes:
                k3, s, _, k2 = model.pose_model(frame, bboxes=boxes)
                cand = [_candidate_score(b, s[j], w) for j, b in enumerate(boxes)]
                j = int(np.argmax(cand))
                chosen = boxes[j]
                res = (k3[j], s[j], k2[j])
            else:
                res = None
        else:
            if boxes:
                ious = [_iou(prev_box, b) for b in boxes]
                j = int(np.argmax(ious))
                chosen = boxes[j] if ious[j] > 0.25 else prev_box
            else:
                chosen = prev_box
            k3, s, _, k2 = model.pose_model(frame, bboxes=[chosen])
            res = (k3[0], s[0], k2[0])

        if res is not None and float(np.mean(res[1][BODY])) > 0.3:
            k3, s, k2 = res
            kp2d.append(k2); score.append(s); kp3d.append(k3); bbox.append(chosen); valid.append(True)
            nb = _kp_bbox(k2, s, w, h)
            # blend detector box and keypoint box: keypoint box follows fast motion between detections
            prev_box = nb if nb is not None else chosen
            lost = 0
        else:
            kp2d.append(np.zeros((133, 2))); score.append(np.zeros(133)); kp3d.append(np.zeros((133, 3)))
            bbox.append(np.zeros(4) if chosen is None else chosen); valid.append(False)
            lost += 1
            if lost > 15:
                prev_box = None  # re-acquire
        i += 1
        if progress and i % 10 == 0:
            progress(i, max(n_est, i))
    cap.release()
    if progress:
        progress(i, i)
    return PoseTrack(np.array(kp2d, dtype=np.float32), np.array(score, dtype=np.float32),
                     np.array(kp3d, dtype=np.float32), np.array(bbox, dtype=np.float32),
                     np.array(valid, dtype=bool), float(fps), w, h)
