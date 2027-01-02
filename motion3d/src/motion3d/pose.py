"""Per-frame whole-body 2D keypoints + relative depth with RTMW3D (rtmlib, ONNX Runtime).

One subject is tracked through the video: the most visible, fully-in-frame person at the start,
followed by bounding-box overlap afterwards.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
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


def _fast_session(onnx_path: str, device: str):
    """Opt-in (MOTION3D_POSE_FP16=1): ONNX Runtime CUDA session for an rtmlib model in fp16 (converted once with
    the optional `onnx` package, cached next to the fp32 file) with NHWC convolutions. The model itself runs
    ~1.5x faster (RTMW3D-x 21 -> 14 ms on an RTX 3070 laptop), the whole pose stage only ~5-10 %. Keypoints
    move by one SimCC bin (0.5 crop px) on ~3.5 % of coordinates, median 0.6 px per frame, but the skeleton
    fit amplifies that (3D median 2 cm, single strokes up to 10-25 deg on knee / pelvis angles), so it is off
    by default. Returns None to keep rtmlib's own fp32 session."""
    import onnxruntime as ort
    if device != "cuda":
        return None
    src = Path(onnx_path)
    fp16 = src.with_name(src.stem + "_fp16.onnx")
    path = src
    if not fp16.exists():
        try:
            import onnx
            from onnxruntime.transformers.float16 import convert_float_to_float16
            m16 = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
            tmp = fp16.with_suffix(".tmp")
            onnx.save(m16, str(tmp))
            tmp.replace(fp16)
        except Exception as e:  # pragma: no cover - optional speed-up
            log.warning("fp16 conversion of %s failed (%s); using fp32", src.name, e)
    if fp16.exists():
        path = fp16
    opts = {"prefer_nhwc": "1"}
    try:
        return ort.InferenceSession(str(path), providers=[("CUDAExecutionProvider", opts), "CPUExecutionProvider"])
    except Exception as e:  # pragma: no cover
        log.warning("fast session for %s failed (%s)", src.name, e)
        return None


def fp16_enabled() -> bool:
    return os.environ.get("MOTION3D_POSE_FP16") == "1"


def _load_model(device: str, fast: bool = False):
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
    model = Wholebody3d(backend="onnxruntime", device=device)
    if fast:
        for tool in (model.det_model, model.pose_model):
            sess = _fast_session(tool.onnx_model, device)
            if sess is not None:
                tool.session = sess
    return model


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


def _det_ahead(reader, det_model, det_every: int, stats: dict, depth: int = 6):
    """Run the person detector on every det_every-th frame in a background thread, ahead of the pose loop
    (same frames, same detector, so the same boxes as detecting inline). Yields (i, frame, dets or None)."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()
    end = object()

    def run():
        try:
            for i, frame in reader:
                if stop.is_set():
                    return
                dets = None
                if i % det_every == 0:
                    t0 = time.perf_counter()
                    dets = det_model(frame)
                    stats["det_ahead_s"] = stats.get("det_ahead_s", 0.0) + time.perf_counter() - t0
                while not stop.is_set():
                    try:
                        q.put((i, frame, dets), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # pragma: no cover - surfaced in the consumer
            q.put(e)
            return
        q.put(end)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is end:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        th.join(timeout=5)


def pick_subject(video: Path, model, w: int, h: int, n_samples: int = 12, gap: int = 4,
                 point: tuple[float, float] | None = None) -> np.ndarray | None:
    """Box (xyxy) where the player usually is. Samples frame pairs across the clip; every person scores
    height x keypoint visibility x how much their body moves between the two frames of a pair (the player
    swings; a coach, partner or bystander moves less), summed over the samples per place in the image.
    point (x, y in pixels, optional): the user tapped the player; the place containing it wins."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    clusters: list[dict] = []
    for t in np.linspace(0, max(N - gap - 1, 0), n_samples).astype(int):
        frames = []
        for tt in (t, t + gap):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(tt))
            ok, fr = cap.read()
            frames.append(fr if ok else None)
        if frames[0] is None or frames[1] is None:
            continue
        b0 = [np.asarray(b, float) for b in model.det_model(frames[0])]
        b1 = [np.asarray(b, float) for b in model.det_model(frames[1])]
        if not b0:
            continue
        _, s0, _, k0 = model.pose_model(frames[0], bboxes=b0)
        k1 = s1 = None
        if b1:
            _, s1, _, k1 = model.pose_model(frames[1], bboxes=b1)
        for j, b in enumerate(b0):
            hgt = b[3] - b[1]
            vis = float(np.mean(s0[j][BODY]))
            motion = 0.0
            if b1:
                ious = [_iou(b, c) for c in b1]
                m = int(np.argmax(ious))
                if ious[m] > 0.3:
                    ok_ = (s0[j][:23] > 0.4) & (s1[m][:23] > 0.4)
                    if ok_.sum() >= 6:
                        motion = float(np.median(np.linalg.norm(k1[m][:23][ok_] - k0[j][:23][ok_], axis=1)) / max(hgt, 1))
                        motion = max(motion, float(np.percentile(np.linalg.norm(k1[m][:23][ok_] - k0[j][:23][ok_], axis=1), 90)) / max(hgt, 1))
            edge = b[0] < 0.01 * w or b[2] > 0.99 * w
            sc = hgt * vis * (0.3 + min(motion / 0.03, 3.0)) * (0.5 if edge else 1.0)
            if point is not None and b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]:
                sc += 1e6
            for c in clusters:
                if _iou(c["box"], b) > 0.2:
                    c["score"] += sc; c["n"] += 1
                    c["box"] = 0.8 * c["box"] + 0.2 * b
                    break
            else:
                clusters.append({"box": b.copy(), "score": sc, "n": 1})
    cap.release()
    if not clusters:
        return None
    best = max(clusters, key=lambda c: c["score"])
    log.info("subject: %d places, best score %.0f (n=%d) box %s", len(clusters), best["score"], best["n"],
             np.round(best["box"]).astype(int).tolist())
    return best["box"]


def extract(video: Path, device: str = "cuda", det_every: int = 4,
            progress: Callable[[int, int], None] | None = None, fast: bool | None = None,
            read_workers: int = 2, det_ahead: bool = True, subject_point: tuple[float, float] | None = None) -> PoseTrack:
    """Same keypoints as a plain frame-by-frame loop, faster: frames come from a ParallelReader (bit-identical
    frames, decoded ahead in background threads), and the person detector runs one frame-batch ahead in
    its own thread (det_ahead). fast (default: MOTION3D_POSE_FP16=1): fp16 NHWC sessions, see _fast_session."""
    if fast is None:
        fast = fp16_enabled()
    import cv2

    from .frames import ParallelReader

    model = _load_model(device, fast=fast)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    stats = {"wait_s": 0.0, "det_s": 0.0, "pose_s": 0.0}
    try:
        seed = pick_subject(video, model, w, h, point=subject_point)
    except Exception as e:  # noqa: BLE001
        log.warning("subject pre-pass failed: %s", e)
        seed = None
    src = ParallelReader(video, workers=read_workers)
    frames = (_det_ahead(src, model.det_model, det_every, stats) if det_ahead
              else ((i, f, None) for i, f in src))

    kp2d, score, kp3d, bbox, valid = [], [], [], [], []
    prev_box: np.ndarray | None = None
    lost = 0
    i = 0
    while True:
        t0 = time.perf_counter()
        nxt = next(frames, None)
        stats["wait_s"] += time.perf_counter() - t0
        if nxt is None:
            break
        _, frame, dets = nxt
        boxes: list[np.ndarray] = []
        if prev_box is None or i % det_every == 0 or lost > 0:
            if dets is None:  # not precomputed (re-acquiring between the regular detection frames)
                t0 = time.perf_counter()
                dets = model.det_model(frame)
                stats["det_s"] += time.perf_counter() - t0
            boxes = [np.asarray(b, dtype=float) for b in dets] if len(dets) else []
        t0 = time.perf_counter()

        chosen: np.ndarray | None = None
        if prev_box is None:
            if boxes:
                k3, s, _, k2 = model.pose_model(frame, bboxes=boxes)
                cand = [_candidate_score(b, s[j], w) for j, b in enumerate(boxes)]
                if seed is not None:  # the place the pre-pass picked wins when someone is there
                    cand = [c * (1 + 20 * _iou(seed, b)) for c, b in zip(cand, boxes)]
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

        stats["pose_s"] += time.perf_counter() - t0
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
    if i == 0:
        raise RuntimeError(f"could not decode any video frame from {Path(video).name}")
    if progress:
        progress(i, i)
    log.info("pose: %d frames, waiting for frames %.1f s, detection %.1f s (in the main loop), pose %.1f s",
             i, stats["wait_s"], stats["det_s"], stats["pose_s"])
    extract.last_stats = stats | {"frames": i}
    return PoseTrack(np.array(kp2d, dtype=np.float32), np.array(score, dtype=np.float32),
                     np.array(kp3d, dtype=np.float32), np.array(bbox, dtype=np.float32),
                     np.array(valid, dtype=bool), float(fps), w, h)
