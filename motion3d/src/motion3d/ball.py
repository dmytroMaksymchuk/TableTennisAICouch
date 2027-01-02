"""Classical table-tennis ball tracker (no learned weights, no downloads).

    from motion3d.ball import track_ball
    res = track_ball("data/jobs/<id>/video.mp4", PoseTrack.load(".../pose.npz"), fps=60)
    res["frames"]    # {"x", "y", "conf", "segment", "detected"}: per frame lists (NaN / -1 where no ball)
    res["segments"]  # flight segments: frames, parabola coefficients, image velocity, rms, conf, primary
    res["events"]    # {"type": "hit" | "bounce" | "lost", "frame" (float, sub-frame), "x", "y", ...}

Pipeline (see eval/balltrack/README.md for measurements):

1. Decoding: one ffmpeg process pipes raw yuv420p frames (cv2.VideoCapture decodes 1080p at only ~30 fps on
   this machine, ffmpeg at ~350 fps). Luma is averaged down by ``k`` (~540 rows) for detection; chroma is
   already at half resolution. A reader thread overlaps decoding with detection.
2. Detection per frame at low resolution: running-median background (luma, median of sampled frames),
   foreground = differs from the background AND from at least one neighbouring frame (so a ghost left in the
   background by someone who moved is rejected), brighter than the background (white ball) or orange, minus
   the player's body drawn from pose keypoints (the racket arm and hand are left free). Connected components
   are filtered by size relative to the expected ball diameter (person height in px x 40 mm / 1.75 m) and by
   shape (a ball or a thin blur streak).
3. Refinement at full resolution in a crop: contrast-weighted centroid and second moments of the luma
   difference; the streak's minor axis is the ball diameter, the major axis minus the minor axis is the
   distance travelled during the exposure, the orientation is the motion direction.
4. Tracking: seeds are candidate triplets in nearby frames with a small second difference; each seed grows
   forwards and backwards with a local quadratic prediction and a speed-dependent gate, bridging up to
   0.1 s of missing detections. Each track is split recursively where one image-space parabola per axis
   no longer fits (hits, bounces), the pieces are robustly refitted (RANSAC + least squares) and become
   flight segments. Consecutive segments that meet in space and time are linked; the junction is a
   ``hit`` when it lies near the racket hand or the horizontal direction reverses, a ``bounce`` when the
   image-vertical velocity flips from down to up with the horizontal direction kept. A segment with no
   successor ends in a ``lost`` event (``reason``: exit / occluded / gone).
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

BALL_M = 0.040
PERSON_M = 1.75

# COCO-WholeBody indices (rtmlib / RTMW order)
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
L_HAND = slice(91, 112)
R_HAND = slice(112, 133)
BODY17 = slice(0, 17)


@dataclass
class Params:
    det_rows: int = 540              # detection resolution (rows); k = round(H / det_rows)
    bg_every_s: float = 0.3          # sample spacing for the median (9 samples)
    t_bg: int = 18                   # |Y - bg| threshold (luma levels, low res)
    t_motion: int = 14               # |Y - neighbour| threshold
    max_cands: int = 12              # per frame, best by score
    body_score: float = 0.3          # keypoint confidence to draw it into the body mask
    gap_s: float = 0.1               # bridge missing detections up to this long
    min_det: int = 5                 # detections per accepted track
    seg_tol_px: float = 3.5          # parabola residual (full-res px) beyond which a track is split ...
    seg_tol_rel: float = 0.18        # ... or this fraction of the expected ball diameter, whichever is larger
    pose_track: Any = None           # unused, for symmetry
    workers: int = 3                 # detection threads (OpenCV releases the GIL)
    chroma_gate: bool = True         # reject blobs more colourful than the background (clothes, skin)
    tophat: bool = True              # require a compact bright blob (white top-hat)
    debug: bool = False
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- decoding
def _probe(path: str) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, n = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if w <= 0 or h <= 0:
        raise ValueError(f"cannot open video {path}")
    return w, h, fps, n


def _ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for cand in (r"C:\ffmpeg\bin\ffmpeg.exe",):
        if Path(cand).exists():
            return cand
    return None


class _Reader:
    """Yields (Y full-res uint8 [H,W], U, V [H/2, W/2]) frames. ffmpeg pipe in a thread; cv2 fallback."""

    def __init__(self, path: str, w: int, h: int, max_frames: int | None = None):
        self.w, self.h, self.max_frames = w, h, max_frames
        self.path = path
        self.exe = _ffmpeg()
        self.q: queue.Queue = queue.Queue(maxsize=8)
        self.n_buf = 12                      # buffers in flight: queue (8) + consumer window (3) + 1
        hw2, ww2 = (h + 1) // 2, (w + 1) // 2
        self.sizes = (w * h, hw2 * ww2)
        self.frame_bytes = w * h + 2 * hw2 * ww2
        self.proc = None

    def __iter__(self):
        if self.exe is None:
            yield from self._cv2()
            return
        args = [self.exe, "-v", "error", "-nostdin", "-i", self.path]
        if self.max_frames:
            args += ["-frames:v", str(self.max_frames)]
        args += ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        bufs = [bytearray(self.frame_bytes) for _ in range(self.n_buf)]
        free: queue.Queue = queue.Queue()
        for b in bufs:
            free.put(b)
        self._free = free

        def run():
            out = self.proc.stdout
            try:
                while True:
                    b = free.get()
                    mv = memoryview(b)
                    got = 0
                    while got < self.frame_bytes:
                        r = out.readinto(mv[got:])
                        if not r:
                            break
                        got += r
                    if got < self.frame_bytes:
                        break
                    self.q.put(b)
            finally:
                self.q.put(None)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        w, h = self.w, self.h
        hw2, ww2 = (h + 1) // 2, (w + 1) // 2
        a, c = self.sizes
        held: list[bytearray] = []
        try:
            while True:
                b = self.q.get()
                if b is None:
                    break
                arr = np.frombuffer(b, np.uint8)
                Y = arr[:a].reshape(h, w)
                U = arr[a:a + c].reshape(hw2, ww2)
                V = arr[a + c:a + 2 * c].reshape(hw2, ww2)
                held.append(b)
                if len(held) > 3:            # consumer keeps a window of 3 frames alive
                    free.put(held.pop(0))
                yield Y, U, V
        finally:
            try:
                self.proc.kill()
            except Exception:  # pragma: no cover
                pass
            while True:                      # unblock the reader thread
                try:
                    free.put_nowait(bytearray(self.frame_bytes))
                    if not th.is_alive():
                        break
                    th.join(0.01)
                except Exception:  # pragma: no cover
                    break

    def _cv2(self):  # pragma: no cover - only without ffmpeg
        cap = cv2.VideoCapture(self.path)
        n = 0
        while True:
            ok, fr = cap.read()
            if not ok or (self.max_frames and n >= self.max_frames):
                break
            yuv = cv2.cvtColor(fr, cv2.COLOR_BGR2YUV_I420)
            h, w = self.h, self.w
            Y = yuv[:h]
            uv = yuv[h:].reshape(-1)
            c = (h // 2) * (w // 2)
            yield Y, uv[:c].reshape(h // 2, w // 2), uv[c:2 * c].reshape(h // 2, w // 2)
            n += 1
        cap.release()


# ------------------------------------------------------------------------------------------ pose helpers
def _pose_arrays(pose, n: int, sx: float, sy: float):
    """kp2d [n,133,2] (video px) and score [n,133], padded with NaN / 0 to n frames."""
    if pose is None:
        return None, None
    kp = np.asarray(pose.kp2d if hasattr(pose, "kp2d") else pose["kp2d"], np.float32)
    sc = np.asarray(pose.score if hasattr(pose, "score") else pose["score"], np.float32)
    K = np.full((n, kp.shape[1], 2), np.nan, np.float32)
    S = np.zeros((n, kp.shape[1]), np.float32)
    m = min(n, len(kp))
    K[:m] = kp[:m] * np.array([sx, sy], np.float32)
    S[:m] = sc[:m]
    return K, S


def racket_side(kp: np.ndarray, sc: np.ndarray, thr: float = 0.3) -> str:
    """'right' or 'left': the wrist that moves more in 2D (95th percentile of frame-to-frame speed)."""
    sp = {}
    for side, j in (("right", R_WR), ("left", L_WR)):
        p = kp[:, j].copy()
        p[sc[:, j] < thr] = np.nan
        v = np.linalg.norm(np.diff(p, axis=0), axis=1)
        v = v[np.isfinite(v)]
        sp[side] = float(np.percentile(v, 95)) if len(v) > 10 else 0.0
    return "right" if sp["right"] >= sp["left"] else "left"


def person_height_px(kp: np.ndarray, sc: np.ndarray, thr: float = 0.3) -> float:
    """Median standing height in px: nose-to-ankle span x 1.12 (the nose sits ~11 % below the crown)."""
    head = np.where(sc[:, NOSE] > thr, kp[:, NOSE, 1], np.nan)
    an = kp[:, [L_AN, R_AN], 1].copy()
    an[sc[:, [L_AN, R_AN]] < thr] = np.nan
    with np.errstate(all="ignore"):
        foot = np.nanmax(an, axis=1)
        h = (foot - head) * 1.12
    h = h[np.isfinite(h) & (h > 20)]
    return float(np.median(h)) if len(h) else float("nan")


FEET = slice(17, 23)


def body_mask(kp: np.ndarray, sc: np.ndarray, shape: tuple[int, int], scale: float, hand: str, thick: float,
              thr: float = 0.3, hand_r: float = 0.0) -> np.ndarray:
    """uint8 mask (1 = player's body) at detection resolution.

    thick ~ 0.075 x person height (detection px). Torso + legs + feet: convex hull dilated by thick/2; head: a
    disc; free arm: thick lines; racket arm and hand: tight (the ball passes close to them near contact, in
    front of the chest when the player faces the camera)."""
    m = np.zeros(shape, np.uint8)
    if kp is None or not np.isfinite(kp[BODY17]).any():
        return m
    P = kp * scale
    ok = (sc > thr) & np.isfinite(P[:, 0])
    t = max(2, int(round(thick)))
    if hand == "right":
        rk_sh, rk_el, rk_wr, rk_hand = R_SH, R_EL, R_WR, R_HAND
        fr_sh, fr_el, fr_wr, fr_hand = L_SH, L_EL, L_WR, L_HAND
    else:
        rk_sh, rk_el, rk_wr, rk_hand = L_SH, L_EL, L_WR, L_HAND
        fr_sh, fr_el, fr_wr, fr_hand = R_SH, R_EL, R_WR, R_HAND

    def pt(j):
        return int(P[j][0]), int(P[j][1])

    idx = [j for j in (L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN, *range(17, 23)) if ok[j]]
    if len(idx) >= 3:
        hull = cv2.convexHull(P[idx].astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(m, hull, 1)
        cv2.polylines(m, [hull], True, 1, t)             # = dilating the hull by t/2
    head = [j for j in range(0, 5) if ok[j]]
    if head:
        c = P[head].mean(0)
        cv2.circle(m, (int(c[0]), int(c[1])), int(1.2 * t), 1, -1)
    for a_, b_ in ((fr_sh, fr_el), (fr_el, fr_wr)):
        if ok[a_] and ok[b_]:
            cv2.line(m, pt(a_), pt(b_), 1, t)
    fh = P[fr_hand][ok[fr_hand]]
    if ok[fr_wr]:
        cv2.circle(m, pt(fr_wr), int(0.8 * t), 1, -1)
    for q in fh:
        cv2.circle(m, (int(q[0]), int(q[1])), max(2, t // 3), 1, -1)
    r_h = max(2, int(round(hand_r)))
    for a_, b_ in ((rk_sh, rk_el), (rk_el, rk_wr)):     # racket arm: a tight line (skin / sleeve moves fast)
        if ok[a_] and ok[b_]:
            cv2.line(m, pt(a_), pt(b_), 1, int(2.5 * r_h))
    hp = P[rk_hand][ok[rk_hand]]
    for q in list(hp) + ([P[rk_wr]] if ok[rk_wr] else []):  # the hand itself moves with the racket
        cv2.circle(m, (int(q[0]), int(q[1])), r_h, 1, -1)
    return m


# ---------------------------------------------------------------------------------------------- detector
def _components(mask: np.ndarray, d0: float):
    """Connected components that look like a ball or its blur streak (low-res px)."""
    k, lab, st, cen = cv2.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv2.CV_32S, cv2.CCL_BBDT)
    out = []
    amin = max(3.0, 0.25 * d0 * d0)
    amax = 0.785 * (2.2 * d0) ** 2 * 6
    for i in range(1, k):
        a = st[i, cv2.CC_STAT_AREA]
        if a < amin or a > amax:
            continue
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if min(w, h) > 2.6 * d0 + 2 or max(w, h) > 10 * d0 + 4:
            continue
        out.append((i, st[i, 0], st[i, 1], w, h, a))
    return out, lab


def _moments(wt: np.ndarray):
    M = cv2.moments(wt)
    s = M["m00"]
    if s <= 0:
        return None
    cx, cy = M["m10"] / s, M["m01"] / s
    cxx, cyy, cxy = M["mu20"] / s, M["mu02"] / s, M["mu11"] / s
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    disc = np.sqrt(max(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 0.0)
    ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    # a uniform disc of diameter D has variance D^2/16 along each axis; a streak of length L adds L^2/12
    return cx, cy, l1, l2, ang, s


_C128_CACHE: dict = {}


def _C128(a: np.ndarray) -> np.ndarray:
    k = a.shape
    if k not in _C128_CACHE:
        _C128_CACHE[k] = np.full(k, 128, np.uint8)
    return _C128_CACHE[k]


def _med3(a, b, c):
    return cv2.max(cv2.min(a, b), cv2.min(cv2.max(a, b), c))


class Detector:
    def __init__(self, w: int, h: int, fps: float, d0_full: float, p: Params):
        self.W, self.H, self.fps, self.p = w, h, fps, p
        self.k = max(1, int(round(h / p.det_rows)))
        self.w, self.h = w // self.k, h // self.k
        self.d0_full = d0_full
        self.d0 = d0_full / self.k
        self.bg_every = max(1, int(round(p.bg_every_s * fps)))
        kw = int(2 * np.ceil(1.1 * self.d0) + 1)
        self.th_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kw))
        self.bg_ring: list[np.ndarray] = []
        self.cbg_ring: list[np.ndarray] = []
        self.cbg: np.ndarray | None = None
        self.bg: np.ndarray | None = None
        self.n_in = 0

    def small(self, Y: np.ndarray) -> np.ndarray:
        k = self.k
        if k == 1:
            return Y
        return cv2.resize(Y[: self.h * k, : self.w * k], (self.w, self.h), interpolation=cv2.INTER_AREA)

    def chroma(self, U: np.ndarray) -> np.ndarray:
        if U.shape == (self.h, self.w):
            return U
        return cv2.resize(U, (self.w, self.h), interpolation=cv2.INTER_AREA)

    def push_bg(self, ys: np.ndarray, cimg: np.ndarray | None = None) -> None:
        """Background = median of 9 frames sampled every bg_every frames, approximated by the median of three
        medians of three (cv2 min/max, ~1 ms at 540p instead of ~90 ms for np.median). Same for the chroma
        magnitude image (used to reject blobs more colourful than the background)."""
        i = self.n_in
        self.n_in += 1
        if i % self.bg_every:
            return
        for ring, img, attr in ((self.bg_ring, ys, "bg"), (self.cbg_ring, cimg, "cbg")):
            if img is None:
                continue
            ring.append(img.copy())
            if len(ring) > 9:
                ring.pop(0)
            if len(ring) < 3:
                setattr(self, attr, ring[-1].copy())
                continue
            m = len(ring) // 3 * 3
            meds = [_med3(ring[j], ring[j + 1], ring[j + 2]) for j in range(len(ring) - m, len(ring), 3)]
            setattr(self, attr, meds[0] if len(meds) == 1 else (_med3(*meds) if len(meds) == 3 else cv2.min(meds[0], meds[1])))

    def detect(self, ys_p, ys, ys_n, u, v, Yfull, body: np.ndarray | None, bg: np.ndarray | None = None,
               cimg: np.ndarray | None = None, cbg: np.ndarray | None = None):
        """Candidates in one frame: array [m, 8] = x, y (full-res px), score, streak length L, width Wd,
        angle (rad), contrast, area (low-res px)."""
        p = self.p
        bg = self.bg if bg is None else bg
        T = cv2.THRESH_BINARY
        bright = cv2.threshold(cv2.subtract(ys, bg), p.t_bg, 1, T)[1]
        mot = cv2.threshold(cv2.max(cv2.absdiff(ys, ys_p), cv2.absdiff(ys, ys_n)), p.t_motion, 1, T)[1]
        orange = cv2.bitwise_and(cv2.threshold(v, 150, 1, T)[1], cv2.threshold(u, 117, 1, cv2.THRESH_BINARY_INV)[1])
        if orange.any():
            orange = cv2.bitwise_and(orange, cv2.threshold(cv2.absdiff(ys, bg), p.t_bg // 2, 1, T)[1])
            m = cv2.bitwise_and(cv2.bitwise_or(bright, orange), mot)
        else:
            m = cv2.bitwise_and(bright, mot)
        if body is not None:
            m = cv2.subtract(m, body)
        if p.tophat and m.any():
            # compact bright blob: white top-hat with a square a bit wider than the ball removes large bright
            # regions (shirts, walls, lamps) and edges; a ball or a streak no wider than the ball survives
            ker = self.th_kernel
            th = cv2.morphologyEx(ys, cv2.MORPH_TOPHAT, ker)
            keep = cv2.threshold(th, int(p.t_bg * 0.7), 1, T)[1]
            if orange.any():
                keep = cv2.bitwise_or(keep, orange)
            m = cv2.bitwise_and(m, keep)
        comps, lab = _components(m, self.d0)
        if not comps:
            return np.zeros((0, 8), np.float32)
        out = []
        k = self.k
        bgf = bg
        for (i, x0, y0, w, h, a) in comps:
            pad = int(max(2, 0.6 * self.d0))
            xa, ya = max(0, x0 - pad), max(0, y0 - pad)
            xb, yb = min(self.w, x0 + w + pad), min(self.h, y0 + h + pad)
            # full-res crop: contrast of luma against the (upsampled) background, only inside the component
            Xa, Ya, Xb, Yb = xa * k, ya * k, xb * k, yb * k
            crop = Yfull[Ya:Yb, Xa:Xb].astype(np.float32)
            bgc = bgf[ya:yb, xa:xb].astype(np.float32)
            comp = (lab[ya:yb, xa:xb] == i).astype(np.uint8)
            if cimg is not None and cbg is not None and p.chroma_gate:
                # a white ball makes the image less colourful than the background, never more (orange excepted)
                sel = comp > 0
                c_cur, c_bg = float(cimg[ya:yb, xa:xb][sel].mean()), float(cbg[ya:yb, xa:xb][sel].mean())
                if c_cur > c_bg + 10 and c_cur > 28 and not orange[ya:yb, xa:xb][sel].any():
                    continue
            if k > 1:
                bgc = cv2.resize(bgc, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
                comp = cv2.resize(comp, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
                comp = cv2.dilate(comp, np.ones((3, 3), np.uint8))
            diff = crop - bgc
            if not bright[y0:y0 + h, x0:x0 + w].any():  # orange ball: use absolute contrast
                diff = np.abs(diff)
            wt = np.clip(diff - p.t_bg * 0.5, 0, None) * comp
            mo = _moments(wt)
            if mo is None:
                continue
            cx, cy, l1, l2, ang, s = mo
            Wd = 4.0 * np.sqrt(l2)                           # disc diameter from the minor axis
            L = np.sqrt(max(12.0 * (l1 - l2), 0.0))          # streak length (exposure travel)
            dF = self.d0_full
            if Wd < 0.3 * dF or Wd > 2.4 * dF + 2:
                continue
            if L > 9 * dF + 4:
                continue
            npx = float((wt > 0).sum())
            contrast = float(s / max(npx, 1.0))
            fill = npx / max(1.0, (Wd * (Wd + L)))
            size_fit = np.exp(-0.5 * (np.log(max(Wd, 0.5) / dF) / 0.45) ** 2)
            score = min(contrast / 40.0, 1.5) * size_fit * min(1.0, fill * 1.3)
            if score < 0.12:
                continue
            out.append((Xa + cx, Ya + cy, score, L, Wd, ang, contrast, a))
        if not out:
            return np.zeros((0, 8), np.float32)
        arr = np.array(out, np.float32)
        arr = arr[np.argsort(-arr[:, 2])][: p.max_cands]
        return arr


# ----------------------------------------------------------------------------------------------- tracker
def _fit_quad(t: np.ndarray, xy: np.ndarray, deg: int = 2):
    deg = min(deg, len(t) - 1)
    tc = float(t.mean())
    V = np.vander(t - tc, deg + 1)
    coef = np.linalg.lstsq(V, xy, rcond=None)[0]
    return tc, coef[:, 0], coef[:, 1]


def _interval_sse(t: np.ndarray, xy: np.ndarray):
    """SSE of the least-squares parabola (x and y) on [0, k) and [k, n) for every k, via prefix sums."""
    tt = t - t.mean()
    P = np.stack([tt ** j for j in range(5)], 1)                      # n x 5
    Q = np.concatenate([xy[:, :, None] * P[:, None, :3]], 0)           # n x 2 x 3
    R = (xy ** 2).sum(1)
    cP = np.vstack([np.zeros((1, 5)), np.cumsum(P, 0)])
    cQ = np.concatenate([np.zeros((1, 2, 3)), np.cumsum(Q, 0)], 0)
    cR = np.concatenate([[0.0], np.cumsum(R)])

    def sse(Sp, Sq, Sr):
        A = np.stack([Sp[:, 0:3], Sp[:, 1:4], Sp[:, 2:5]], 1) + np.eye(3) * 1e-9   # m x 3 x 3
        sol = np.linalg.solve(A[:, None], Sq[..., None])[..., 0]                  # m x 2 x 3
        return Sr - (sol * Sq).sum((1, 2))

    left = sse(cP, cQ, cR)                        # index k -> [0, k)
    right = sse(cP[-1] - cP, cQ[-1] - cQ, cR[-1] - cR)
    return np.maximum(left, 0), np.maximum(right, 0)


def _eval(model, t):
    tc, cx, cy = model
    return np.stack([np.polyval(cx, t - tc), np.polyval(cy, t - tc)], -1)


def _deriv(model, t):
    tc, cx, cy = model
    return np.array([np.polyval(np.polyder(cx), t - tc), np.polyval(np.polyder(cy), t - tc)])


def _robust_parabola(t, xy, tol, iters=64, rng=None):
    """RANSAC on 3-point parabolas (x(t), y(t) jointly, vectorised Lagrange fits), then least squares on the
    inliers. Returns (model, inlier mask)."""
    n = len(t)
    if n < 4:
        return _fit_quad(t, xy), np.ones(n, bool)
    rng = rng or np.random.default_rng(0)
    idx = np.sort(np.stack([rng.choice(n, 3, replace=False) for _ in range(iters)]), axis=1)
    if n <= 12:  # all triplets
        from itertools import combinations
        idx = np.array(list(combinations(range(n), 3)))
    t0, t1, t2 = t[idx[:, 0]], t[idx[:, 1]], t[idx[:, 2]]
    ok = (t0 != t1) & (t1 != t2)
    idx, t0, t1, t2 = idx[ok], t0[ok], t1[ok], t2[ok]
    T = t[None, :]
    L0 = (T - t1[:, None]) * (T - t2[:, None]) / ((t0 - t1) * (t0 - t2))[:, None]
    L1 = (T - t0[:, None]) * (T - t2[:, None]) / ((t1 - t0) * (t1 - t2))[:, None]
    L2 = (T - t0[:, None]) * (T - t1[:, None]) / ((t2 - t0) * (t2 - t1))[:, None]
    pred = (L0[..., None] * xy[idx[:, 0]][:, None] + L1[..., None] * xy[idx[:, 1]][:, None]
            + L2[..., None] * xy[idx[:, 2]][:, None])                       # m x n x 2
    r = np.linalg.norm(pred - xy[None], axis=2)
    cost = np.minimum(r, tol).sum(1)                                        # MSAC
    best_in = r[int(np.argmin(cost))] < tol
    if best_in.sum() < 3:
        best_in = np.ones(n, bool)
    m = _fit_quad(t[best_in], xy[best_in])
    for _ in range(2):
        inl = np.linalg.norm(_eval(m, t) - xy, axis=1) < tol
        if inl.sum() < 3:
            break
        m = _fit_quad(t[inl], xy[inl])
    return m, np.linalg.norm(_eval(m, t) - xy, axis=1) < tol


class Tracker:
    def __init__(self, cands: list[np.ndarray], fps: float, d0: float, W: int, H: int, p: Params):
        self.c, self.fps, self.d0, self.W, self.H, self.p = cands, fps, d0, W, H, p
        self.n = len(cands)
        self.G = max(2, int(round(p.gap_s * fps)))
        s60 = 60.0 / fps                                  # per-frame quantities scale with 1/fps
        self.vmax = max(60.0, 0.9 * W * s60 * 0.35)       # px/frame
        self.g_px = 9.81 * (d0 / BALL_M) / fps ** 2           # gravity in px/frame^2 at the player's depth
        self.acc = 3.0 * self.g_px                      # gravity + spin, px/frame^2
        self.noise = 0.35 * d0 + 1.0                    # centroid noise of blurred blobs, px
        self.amax = self.acc + self.noise
        self.used = [np.zeros(len(c), bool) for c in cands]

    def seeds(self):
        out = []
        c = self.c
        for t in range(self.n - 2):
            A = c[t]
            if len(A) == 0:
                continue
            for g1 in (1, 2):
                B = c[t + g1] if t + g1 < self.n else None
                if B is None or len(B) == 0:
                    continue
                dAB = B[None, :, :2] - A[:, None, :2]
                sp = np.linalg.norm(dAB, axis=2) / g1
                ia, ib = np.nonzero((sp < self.vmax) & (sp > 0.6))
                if not len(ia):
                    continue
                for g2 in (1, 2):
                    if t + g1 + g2 >= self.n:
                        continue
                    C = c[t + g1 + g2]
                    if len(C) == 0:
                        continue
                    v = dAB[ia, ib] / g1
                    pred = B[ib, :2] + v * g2
                    d = np.linalg.norm(C[None, :, :2] - pred[:, None], axis=2)
                    tol = self.noise + self.acc * (g1 + g2) ** 2 / 2 + 0.25 * np.linalg.norm(v, axis=1)[:, None] * (g1 + g2 > 2)
                    ok = d < tol
                    for q, r in zip(*np.nonzero(ok)):
                        sc = A[ia[q], 2] + B[ib[q], 2] + C[r, 2] - 0.02 * d[q, r]
                        out.append((sc, (t, ia[q]), (t + g1, ib[q]), (t + g1 + g2, r)))
        out.sort(key=lambda s: -s[0])
        return out

    def grow(self, pts: list[tuple[int, int]], direction: int):
        c, G = self.c, self.G
        while True:
            P = sorted(pts, key=lambda q: q[0])
            seq = P[-6:] if direction > 0 else P[:6]
            t = np.array([q[0] for q in seq], float)
            xy = np.array([c[q[0]][q[1], :2] for q in seq])
            model = _fit_quad(t, xy, 2 if len(seq) >= 4 else 1)
            t_end = int(t[-1] if direction > 0 else t[0])
            v = _deriv(model, t_end)
            speed = float(np.linalg.norm(v))
            found = None
            for g in range(1, G + 1):
                tn = t_end + direction * g
                if tn < 0 or tn >= self.n:
                    break
                pr = _eval(model, np.array([tn], float))[0]
                if not (-0.1 * self.W < pr[0] < 1.1 * self.W and -0.3 * self.H < pr[1] < 1.1 * self.H):
                    break
                C = c[tn]
                if len(C) == 0:
                    continue
                d = np.linalg.norm(C[:, :2] - pr, axis=1)
                d[self.used[tn]] = np.inf
                tol = 0.5 * self.d0 + 3.0 + 0.12 * speed * g + self.acc * g * g
                j = int(np.argmin(d))
                if d[j] < tol:
                    found = (tn, j)
                    break
            if found is None:
                return
            pts.append(found)
            self.used[found[0]][found[1]] = True

    def tracks(self):
        out = []
        for sc, *seed in self.seeds():
            if any(self.used[t][i] for t, i in seed):
                continue
            for t, i in seed:
                self.used[t][i] = True
            pts = list(seed)
            self.grow(pts, +1)
            self.grow(pts, -1)
            pts.sort()
            if len(pts) < 3:
                continue
            t = np.array([q[0] for q in pts], float)
            xy = np.array([self.c[q[0]][q[1], :2] for q in pts])
            travel = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
            if len(pts) < self.p.min_det or travel < 2.5 * self.d0:
                for q in pts[3:]:  # free all but the seed so other tracks can use them
                    self.used[q[0]][q[1]] = False
                continue
            out.append(pts)
        return out

    # ---- splitting into ballistic segments
    def split(self, pts):
        tol = max(self.p.seg_tol_px, self.p.seg_tol_rel * self.d0)
        t = np.array([q[0] for q in pts], float)
        xy = np.array([self.c[q[0]][q[1], :2] for q in pts])
        return self._split(t, xy, pts, tol, 0)

    def _split(self, t, xy, pts, tol, depth):
        n = len(t)
        model, inl = _robust_parabola(t, xy, tol * 1.5)
        r = np.linalg.norm(_eval(model, t) - xy, axis=1)
        bad = ~inl
        if (not bad.any() or (bad.sum() <= max(1, 0.1 * n) and not _run(bad, 2))) or n < 8 or depth > 8:
            return [(t, xy, pts, model, inl)]
        left, right = _interval_sse(t, xy)
        ks = np.arange(3, n - 2)
        cost = np.sqrt(left[ks] + right[ks])
        bk = int(ks[np.argmin(cost)]) if len(ks) else None
        best = float(cost.min()) if len(ks) else np.inf
        if bk is None:
            return [(t, xy, pts, model, inl)]
        base = float(np.sqrt((r ** 2).sum()))
        if best > 0.6 * base:
            return [(t, xy, pts, model, inl)]
        return (self._split(t[:bk], xy[:bk], pts[:bk], tol, depth + 1)
                + self._split(t[bk:], xy[bk:], pts[bk:], tol, depth + 1))


def _extend_segments(segs, cands, tr: "Tracker", d0: float, p: Params):
    """Grow each accepted segment along its own parabola over candidates no other segment owns (weak blobs
    next to a bounce, points lost in a split), then refit. Returns the segments in the same tuple layout."""
    n = len(cands)
    owner: dict[tuple[int, int], int] = {}
    for k, (t, xy, spts, model, inl) in enumerate(segs):
        for q, ok in zip(spts, inl):
            if ok:
                owner[(int(q[0]), int(q[1]))] = k
    tol_fit = max(p.seg_tol_px, p.seg_tol_rel * d0) * 1.5
    out = []
    for k, (t, xy, spts, model, inl) in enumerate(segs):
        pts = [q for q, ok in zip(spts, inl) if ok]
        for direction in (1, -1):
            misses = 0
            while misses <= tr.G:
                tt = np.array([q[0] for q in pts], float)
                xx = np.array([cands[q[0]][q[1], :2] for q in pts])
                m = _fit_quad(tt, xx) if len(pts) >= 4 else model
                f0 = int(tt.max() if direction > 0 else tt.min())
                f = f0 + direction * (misses + 1)
                if f < 0 or f >= n:
                    break
                C = cands[f]
                if len(C):
                    pr = _eval(m, np.array([float(f)]))[0]
                    sp = float(np.linalg.norm(_deriv(m, f0)))
                    d = np.linalg.norm(C[:, :2] - pr, axis=1)
                    for j in range(len(C)):
                        if owner.get((f, j), k) != k:
                            d[j] = np.inf
                    j = int(np.argmin(d))
                    if d[j] < 0.4 * d0 + 2.0 + 0.04 * sp * (misses + 1):
                        pts.append((f, j))
                        owner[(f, j)] = k
                        misses = 0
                        continue
                misses += 1
        pts.sort()
        t2 = np.array([q[0] for q in pts], float)
        xy2 = np.array([cands[q[0]][q[1], :2] for q in pts])
        m2, inl2 = _robust_parabola(t2, xy2, tol_fit)
        out.append((t2, xy2, pts, m2, inl2))
    return out


def _run(mask: np.ndarray, k: int) -> bool:
    """True when mask has k or more consecutive True values."""
    c = 0
    for v in mask:
        c = c + 1 if v else 0
        if c >= k:
            return True
    return False


# ------------------------------------------------------------------------------------------------- main
def track_ball(video_path, pose_track=None, fps: float | None = None, hand: str = "auto",
               params: Params | None = None, max_frames: int | None = None, keep_candidates: bool = False,
               progress=None) -> dict:
    """Full-clip 2D ball track.

    video_path: video file. pose_track: motion3d.pose.PoseTrack (or dict with kp2d [F,133,2], score [F,133]) of
    the player, used to mask their body and to find the racket hand; None works too (no mask, no hit
    classification by hand distance). fps: video frame rate (read from the file when None).
    hand: 'right' | 'left' | 'auto' (racket hand = the wrist that moves more).

    Returns dict(
      frames = {"x": [n], "y": [n] (full-res px, NaN = no ball), "conf": [n] 0..1, "segment": [n] (-1 = none),
                "detected": [n] bool (False = interpolated inside a segment)},
      segments = [{"id", "start", "end" (frames), "n_det", "rms_px", "conf", "primary",
                   "coef_x", "coef_y" (polynomial in t - t_ref, highest power first), "t_ref",
                   "v_start", "v_end" (px/frame), "streak_px" (median exposure travel), "diam_px"}],
      events = [{"type": "hit"|"bounce"|"lost", "frame" (float), "x", "y", "segment_in", "segment_out",
                 "hand_dist_px", "reason" (lost only), "conf"}],
      meta = {"fps", "width", "height", "k", "d0_px", "hand", "n_frames", "seconds", "fps_proc"},
      [candidates = per-frame arrays when keep_candidates])
    """
    p = params or Params()
    t0 = time.time()
    n_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)   # small images: OpenCV's thread pool only adds overhead (and stalls under load)
    try:
        return _track_ball(video_path, pose_track, fps, hand, p, max_frames, keep_candidates, progress, t0)
    finally:
        cv2.setNumThreads(n_threads)


def _track_ball(video_path, pose_track, fps, hand, p, max_frames, keep_candidates, progress, t0):
    path = str(video_path)
    W, H, fps_file, n_est = _probe(path)
    fps = float(fps or fps_file or 30.0)
    n_alloc = max_frames or (n_est + 16)

    kp = sc = None
    if pose_track is not None:
        pw = getattr(pose_track, "width", None) or W
        ph = getattr(pose_track, "height", None) or H
        kp, sc = _pose_arrays(pose_track, n_alloc, W / pw, H / ph)
    if kp is not None:
        hand = hand if hand in ("left", "right") else racket_side(kp, sc)
        hpx = person_height_px(kp, sc)
    else:
        hand = hand if hand in ("left", "right") else "right"
        hpx = float("nan")
    if not np.isfinite(hpx):
        hpx = 0.6 * H
    d0 = max(4.0, hpx * BALL_M / PERSON_M)   # expected ball diameter, full-res px
    det = Detector(W, H, fps, d0, p)
    thick = 0.075 * hpx / det.k
    bbox = None
    if pose_track is not None and getattr(pose_track, "bbox", None) is not None:
        bb = np.asarray(pose_track.bbox, np.float32)
        bbox = bb * np.array([W / pw, H / ph, W / pw, H / ph], np.float32)
    # per-frame scale of the player (someone walking up to the camera is much bigger than while playing)
    fscale = np.ones(n_alloc)
    if kp is not None:
        body_ok = sc[:, BODY17] > p.body_score
        ys_ = np.where(body_ok, kp[:, BODY17, 1], np.nan)
        with np.errstate(all="ignore"):
            span = np.nanmax(ys_, axis=1) - np.nanmin(ys_, axis=1)
        med = np.nanmedian(span) if np.isfinite(span).any() else np.nan
        if np.isfinite(med) and med > 0:
            fscale = np.clip(np.nan_to_num(span / med, nan=1.0), 0.6, 4.0)

    from concurrent.futures import ThreadPoolExecutor
    win: list[tuple] = []  # sliding window of (ys, u, v, Yfull)
    reader = _Reader(path, W, H, max_frames)
    futs: dict[int, Any] = {}
    done: dict[int, np.ndarray] = {}
    pool = ThreadPoolExecutor(max_workers=max(1, p.workers))

    def work(i_mid, ys_p, ys, ys_n, u, v, Yf, bg, cimg, cbg):
        body = None
        if kp is not None and i_mid < len(kp):
            fs = float(fscale[i_mid])
            body = body_mask(kp[i_mid], sc[i_mid], (det.h, det.w), 1.0 / det.k, hand, thick * fs, p.body_score,
                             det.d0 * 0.9 * fs)
            if bbox is not None and i_mid < len(bbox) and bbox[i_mid, 3] - bbox[i_mid, 1] > 0.92 * H:
                # a person filling the frame height is walking past the camera, not playing: mask the box
                x0, y0, x1, y1 = bbox[i_mid] / det.k
                mw = 0.15 * (x1 - x0)
                body[:, max(0, int(x0 - mw)):max(0, int(x1 + mw))] = 1
        return det.detect(ys_p, ys, ys_n, u, v, Yf, body, bg, cimg, cbg)

    def process(i_mid):
        futs[i_mid] = pool.submit(work, i_mid, win[0][0], win[1][0], win[2][0], win[1][1], win[1][2], win[1][3], det.bg,
                                  win[1][4], det.cbg)
        if len(futs) > 3 * p.workers:            # bound the frames in flight
            j = min(futs)
            done[j] = futs.pop(j).result()

    i = 0
    try:
        for Y, U, V in reader:
            # the reader recycles its buffers: keep private copies of what the workers read
            ys = det.small(Y)
            if ys is Y:
                ys = Y.copy()
            u, v = det.chroma(U), det.chroma(V)
            cimg = cv2.add(cv2.absdiff(u, _C128(u)), cv2.absdiff(v, _C128(v)))
            det.push_bg(ys, cimg)
            win.append((ys, u.copy() if u is U else u, v.copy() if v is V else v, Y.copy(), cimg))
            if len(win) == 2 and i == 1:   # first frame: use the next frame as both neighbours
                win.insert(0, win[1])
                process(0)
                win.pop(0)
            if len(win) == 3:
                process(i - 1)
                win.pop(0)
            i += 1
            if progress and i % 200 == 0:
                progress(i / max(n_est, 1))
        n = i
        if n >= 2:
            win.append(win[0])
            process(n - 1)
        for j, f in futs.items():
            done[j] = f.result()
    finally:
        pool.shutdown(wait=True)
    cands = [done.get(j, np.zeros((0, 8), np.float32)) for j in range(n)]
    cands = cands[:n]
    t_det = time.time() - t0

    res = _assemble(cands, n, fps, d0, W, H, p, kp, sc, hand)
    res["meta"] = {"fps": fps, "width": W, "height": H, "k": det.k, "d0_px": round(d0, 2), "hand": hand,
                   "n_frames": n, "seconds": round(time.time() - t0, 2), "seconds_detect": round(t_det, 2),
                   "fps_proc": round(n / max(time.time() - t0, 1e-6), 1), "version": "classical-1"}
    if keep_candidates:
        res["candidates"] = cands
    return res


def _inside_body_frac(xy, t, kp, sc, grow, hand: str = "right", thr: float = 0.3) -> float:
    """Fraction of the points inside the player's silhouette: hull of the body and free-hand keypoints plus
    a crown point above the eyes (hair), grown by ``grow`` px. The racket arm is left out (the ball flies
    between it and the body)."""
    inside = 0
    cnt = 0
    for (x, y), f in zip(xy, t):
        f = int(f)
        if f >= len(kp):
            continue
        ok = (sc[f] > thr) & np.isfinite(kp[f, :, 0])
        ok[23:91] = False                  # face keypoints add nothing to the hull
        if hand == "right":
            ok[[R_EL, R_WR]] = False
            ok[R_HAND] = False
        else:
            ok[[L_EL, L_WR]] = False
            ok[L_HAND] = False
        if ok.sum() < 5:
            continue
        pts = kp[f][ok]
        face = [j for j in range(5) if ok[j]]
        if face and ok[L_SH] and ok[R_SH]:
            c = kp[f, face].mean(0)
            neck = 0.5 * (kp[f, L_SH] + kp[f, R_SH])
            crown = c + 0.9 * (c - neck)       # top of the head: eyes-to-neck distance again above the eyes
            pts = np.vstack([pts, crown[None]])
        hull = cv2.convexHull(pts.astype(np.float32))
        cnt += 1
        if cv2.pointPolygonTest(hull, (float(x), float(y)), True) > -grow:
            inside += 1
    return inside / cnt if cnt else 0.0


def _hand_xy(kp, sc, hand, n):
    if kp is None:
        return None
    hs = R_HAND if hand == "right" else L_HAND
    wr = R_WR if hand == "right" else L_WR
    P = kp[:n, hs].copy()
    P[sc[:n, hs] < 0.3] = np.nan
    with np.errstate(all="ignore"):
        hxy = np.nanmean(P, axis=1)
    w = kp[:n, wr].copy()
    w[sc[:n, wr] < 0.3] = np.nan
    bad = ~np.isfinite(hxy[:, 0])
    hxy[bad] = w[bad]
    return hxy


def _arm_dist(xy, t, kp, sc, hand, thr=0.3):
    """Distance of each point to the racket arm polyline (shoulder-elbow-wrist) at its frame; NaN if unknown."""
    sh, el, wr = (6, 8, 10) if hand == "right" else (5, 7, 9)
    f = np.clip(t.astype(int), 0, len(kp) - 1)
    out = np.full(len(t), np.nan)
    for a_, b_ in ((sh, el), (el, wr)):
        A, Bp = kp[f, a_], kp[f, b_]
        ok = (sc[f, a_] > thr) & (sc[f, b_] > thr)
        ab = Bp - A
        L2 = np.maximum((ab ** 2).sum(1), 1e-6)
        u = np.clip(((xy - A) * ab).sum(1) / L2, 0, 1)
        d = np.linalg.norm(xy - (A + u[:, None] * ab), axis=1)
        d[~ok] = np.nan
        out = np.fmin(out, d)
    return out


def _assemble(cands, n, fps, d0, W, H, p: Params, kp, sc, hand):
    tr = Tracker(cands, fps, d0, W, H, p)
    raw = tr.tracks()
    segs = []
    for pts in raw:
        for (t, xy, spts, model, inl) in tr.split(pts):
            if len(t) < 4:
                continue
            if inl.sum() < max(p.min_det - 1, 0.6 * len(t)):
                continue
            if inl.sum() / (t[inl][-1] - t[inl][0] + 1) < 0.5:        # mostly gaps: chained noise
                continue
            sp = np.linalg.norm(np.diff(xy[inl], axis=0), axis=1) / np.diff(t[inl])
            if np.median(sp) < 0.7 * (d0 / BALL_M) / fps:               # slower than 0.7 m/s: not in flight
                continue
            ax, ay = 2 * model[1][0], 2 * model[2][0]                  # image acceleration, px/frame^2
            if abs(ax) > 4 * tr.g_px + 0.5 or ay > 5 * tr.g_px + 0.5 or ay < -2.5 * tr.g_px - 0.5:
                continue                                              # not ballistic (hand, body, noise)
            segs.append((t, xy, spts, model, inl))
    hxy = _hand_xy(kp, sc, hand, n)
    if hxy is not None:  # drop "segments" that ride along with the racket hand (hand, racket edge, sleeve)
        keep = []
        for sg in segs:
            t, xy = sg[0].astype(int), sg[1]
            dh = np.linalg.norm(xy - hxy[np.clip(t, 0, n - 1)], axis=1)
            fin = np.isfinite(dh)
            if fin.sum() >= 0.5 * len(t) and np.median(dh[fin]) < 4 * d0 and (dh[fin] < 5 * d0).mean() > 0.7:
                continue
            if fin.sum() >= 0.6 * len(t) and np.median(dh[fin]) < 9 * d0:
                rel = (xy - hxy[np.clip(t, 0, n - 1)])[fin]
                rng_rel = np.linalg.norm(rel.max(0) - rel.min(0))
                rng_abs = np.linalg.norm(xy[fin].max(0) - xy[fin].min(0))
                if rng_rel < 0.5 * rng_abs:     # keeps its place relative to the hand: a spot on the racket
                    continue
                vb = np.diff(xy, axis=0) / np.diff(t)[:, None]
                vh = np.diff(hxy[np.clip(t, 0, n - 1)], axis=0) / np.diff(t)[:, None]
                dv = np.linalg.norm(vb - vh, axis=1)
                okv = np.isfinite(dv)
                if okv.sum() >= 3 and np.median(dv[okv]) < 0.45 * np.median(np.linalg.norm(vb[okv], axis=1)):
                    continue                    # moves with the hand
            if kp is not None and _inside_body_frac(xy, t, kp, sc, 2.5 * d0, hand) > 0.8:
                continue                        # stays on the player (hair, face, shirt)
            if kp is not None:                  # rides along the racket forearm / upper arm (skin, sleeve edge)
                da = _arm_dist(xy, t, kp, sc, hand)
                fa = np.isfinite(da)
                if fa.sum() >= 0.6 * len(t) and (da[fa] < 2.0 * d0).mean() > 0.6:
                    continue
            keep.append(sg)
        segs = keep
    segs = _extend_segments(segs, cands, tr, d0, p)
    segs.sort(key=lambda s: s[0][0])
    G = tr.G

    seg_out = []
    for sid, (t, xy, spts, model, inl) in enumerate(segs):
        ti = t[inl]
        r = np.linalg.norm(_eval(model, t) - xy, axis=1)
        rms = float(np.sqrt(np.mean(r[inl] ** 2)))
        det_sc = np.array([cands[q[0]][q[1], 2] for q in spts])
        streak = np.array([cands[q[0]][q[1], 3] for q in spts])
        diam = np.array([cands[q[0]][q[1], 4] for q in spts])
        span = ti[-1] - ti[0] + 1
        density = inl.sum() / span
        conf = float(np.clip((1 - np.exp(-inl.sum() / 6)) * min(1.0, density * 1.2)
                             * np.exp(-rms / max(3.0, 0.3 * d0)) * min(1.0, 0.5 + np.median(det_sc)), 0, 1))
        tc, cx, cy = model
        seg_out.append({
            "id": sid, "start": int(ti[0]), "end": int(ti[-1]), "n_det": int(inl.sum()), "rms_px": round(rms, 2),
            "conf": round(conf, 3), "t_ref": float(tc), "coef_x": [float(v) for v in cx], "coef_y": [float(v) for v in cy],
            "v_start": [round(float(v), 2) for v in _deriv(model, ti[0])],
            "v_end": [round(float(v), 2) for v in _deriv(model, ti[-1])],
            "streak_px": round(float(np.median(streak)), 2), "diam_px": round(float(np.median(diam)), 2),
            "det": [(int(q[0]), round(float(cands[q[0]][q[1], 0]), 2), round(float(cands[q[0]][q[1], 1]), 2),
                     round(float(cands[q[0]][q[1], 4]), 2))
                    for q, ok in zip(spts, inl) if ok],
            "_model": model,
        })
    # far-away balls (other tables, background) are smaller than expected
    for s in seg_out:
        s["primary"] = bool(s["diam_px"] >= 0.5 * d0)

    # ---- link segments and make events
    events = []
    succ, pred_of = {}, {}
    order = sorted(range(len(seg_out)), key=lambda i: seg_out[i]["start"])
    G_link = G + int(round(0.05 * fps))
    R_hit = 7.0 * d0                      # contact point to the racket-hand keypoints (racket ~ 6 ball diameters)

    def hand_near(model, t_lo, t_hi):
        """(min distance to the racket hand, time, position) of the segment's curve over [t_lo, t_hi]."""
        if hxy is None:
            return np.inf, None, None
        ts = np.arange(np.floor(t_lo), np.ceil(t_hi) + 0.01, 0.25)
        ts = ts[(ts >= 0) & (ts <= n - 1)]
        if not len(ts):
            return np.inf, None, None
        pp = _eval(model, ts)
        hh = hxy[np.round(ts).astype(int)]
        d = np.linalg.norm(pp - hh, axis=1)
        if not np.isfinite(d).any():
            return np.inf, None, None
        j = int(np.nanargmin(d))
        return float(d[j]), float(ts[j]), pp[j]

    if hxy is not None:   # racket-hand speed (px/frame, smoothed): a player's hit needs a swinging hand
        hv = np.linalg.norm(np.gradient(hxy, axis=0), axis=1)
        hv = np.where(np.isfinite(hv), hv, 0.0)
        hv = np.convolve(hv, np.ones(3) / 3, mode="same")
    v_swing = 1.5 * (d0 / BALL_M) / fps

    def swinging(t):
        if hxy is None or t is None:
            return False
        f = int(np.clip(round(t), 0, n - 1))
        return float(hv[max(0, f - 4):f + 5].max()) >= v_swing

    def ev(typ, t, pxy, a, b, hd, conf, **kw):
        e = {"type": typ, "frame": round(float(t), 2), "x": round(float(pxy[0]), 1), "y": round(float(pxy[1]), 1),
             "segment_in": a, "segment_out": b, "hand_dist_px": None if not np.isfinite(hd) else round(hd, 1),
             "conf": round(float(conf), 3)}
        e.update(kw)
        events.append(e)

    for ia in order:
        A = seg_out[ia]
        best = None
        for ib in order:
            B = seg_out[ib]
            if ib == ia or ib in pred_of:
                continue
            dt = B["start"] - A["end"]
            if dt < -2 or dt > G_link or B["end"] <= A["end"]:
                continue
            ts = np.linspace(min(A["end"], B["start"]) - 1.0, max(A["end"], B["start"]) + 1.0, 41)
            pa, pb = _eval(A["_model"], ts), _eval(B["_model"], ts)
            d = np.linalg.norm(pa - pb, axis=1)
            j = int(np.argmin(d))
            va, vb = np.linalg.norm(A["v_end"]), np.linalg.norm(B["v_start"])
            tol = 1.2 * d0 + 6 + 0.35 * max(va, vb)
            if d[j] < tol and (best is None or d[j] < best[0]):
                best = (d[j], ib, ts[j], 0.5 * (pa[j] + pb[j]))
        if best is None:
            continue
        _, ib, tj, pj = best
        succ[ia], pred_of[ib] = ib, ia
        B = seg_out[ib]
        va, vb = np.array(A["v_end"]), np.array(B["v_start"])
        hd, _, _ = hand_near(A["_model"], tj - 2, tj + 2)
        hd = min(hd, hand_near(B["_model"], tj - 2, tj + 2)[0])
        x_rev = va[0] * vb[0] < 0 and min(abs(va[0]), abs(vb[0])) > 0.5
        y_flip = va[1] > 0.5 and vb[1] < -0.5
        if hd < R_hit and swinging(tj):
            typ = "hit"
        elif y_flip and not x_rev:
            typ = "bounce"
        elif x_rev:
            typ = "hit"          # reversal away from the player's hand: the opponent / feeder, or a net / edge ball
        else:
            typ = "deflect"
        ev(typ, tj, pj, A["id"], B["id"], hd, min(A["conf"], B["conf"]), by="player" if typ == "hit" and hd < R_hit else "other")

    # hits with only one side tracked: a segment that starts (or ends) at the racket hand
    for ib in order:
        B = seg_out[ib]
        if ib in pred_of:
            continue
        hd, th, ph = hand_near(B["_model"], B["start"] - G_link, B["start"] + 1)
        if hd < R_hit and th is not None and th <= B["start"] + 1 and swinging(th):
            away = np.dot(np.array(B["v_start"]), ph - hxy[int(np.clip(round(th), 0, n - 1))]) >= 0
            if away:
                ev("hit", th, ph, None, B["id"], hd, 0.7 * B["conf"], by="player")
                pred_of[ib] = -1
    for ia in order:
        A = seg_out[ia]
        if ia in succ:
            continue
        hd, th, ph = hand_near(A["_model"], A["end"] - 1, A["end"] + G_link)
        if hd < R_hit and th is not None and th >= A["end"] - 1 and swinging(th):
            ev("hit", th, ph, A["id"], None, hd, 0.5 * A["conf"], by="player")
            continue
        pe = _eval(A["_model"], np.array([A["end"] + G], float))[0]
        last = _eval(A["_model"], np.array([A["end"]], float))[0]
        if not (0 <= pe[0] < W and 0 <= pe[1] < H):
            reason = "exit"
        elif kp is not None and A["end"] + 1 < n:
            f = min(n - 1, A["end"] + 1)
            bb = kp[f, BODY17][sc[f, BODY17] > 0.3]
            inside = len(bb) and (bb[:, 0].min() - 2 * d0 <= last[0] <= bb[:, 0].max() + 2 * d0) and \
                (bb[:, 1].min() - 3 * d0 <= last[1] <= bb[:, 1].max() + 2 * d0)
            reason = "occluded" if inside else "gone"
        else:
            reason = "gone"
        ev("lost", A["end"], last, A["id"], None, np.inf, A["conf"], reason=reason)
    # one contact can be found from both sides (in-only and out-only): keep the better one
    hits = sorted([e for e in events if e["type"] == "hit" and e.get("by") == "player"], key=lambda e: e["frame"])
    drop = set()
    for e1, e2 in zip(hits, hits[1:]):
        if e2["frame"] - e1["frame"] < max(G_link, 0.2 * fps):
            drop.add(id(e1) if e1["conf"] < e2["conf"] else id(e2))
    events = [e for e in events if id(e) not in drop]
    events.sort(key=lambda e: e["frame"])

    # ---- per-frame output: best segment per frame (primary first), interpolated inside a segment
    fx = np.full(n, np.nan)
    fy = np.full(n, np.nan)
    fc = np.zeros(n)
    fs = np.full(n, -1, int)
    fd = np.zeros(n, bool)
    rank = np.full(n, -np.inf)
    for s in seg_out:
        ts = np.arange(s["start"], s["end"] + 1)
        detd = {d[0]: (d[1], d[2]) for d in s["det"]}
        pr = _eval(s["_model"], ts.astype(float))
        for t, q in zip(ts, pr):
            isdet = t in detd
            c = s["conf"] * (1.0 if isdet else 0.6)
            rk = c + (1.0 if s["primary"] else 0.0)
            if rk > rank[t]:
                rank[t] = rk
                x, y = detd[t] if isdet else (q[0], q[1])
                fx[t], fy[t], fc[t], fs[t], fd[t] = x, y, c, s["id"], isdet
    flights = _flights(seg_out, events, hxy, n)
    for s in seg_out:
        s.pop("_model")
        s.pop("det")
    return {"frames": {"x": fx, "y": fy, "conf": fc, "segment": fs, "detected": fd},
            "segments": seg_out, "events": events, "flights": flights}


def _flights(seg_out, events, hxy, n):
    """One entry per flight segment, ready for a 3D flight fit (motion3d.ball3d.fit_flight):
    detected frames + pixel positions (full-res), and how the flight starts and ends.
      start: {"type": "hit", "by": "player"|"other", "frame", "uv" (contact point on the curve),
              "hand_uv" (racket-hand keypoint at that frame, if known)} | {"type": "bounce", ...} | None
      end:   same layout, or {"type": "lost", "reason": ...}
    ends_at_bounce / starts_at_hit are shortcuts; bounce_uv is the pixel of the end bounce."""
    by_in, by_out = {}, {}
    for e in events:
        if e.get("segment_in") is not None:
            by_in.setdefault(e["segment_in"], e)
        if e.get("segment_out") is not None:
            by_out.setdefault(e["segment_out"], e)

    def pack(e):
        if e is None:
            return None
        d = {"type": e["type"], "frame": e["frame"], "uv": [e["x"], e["y"]], "conf": e["conf"]}
        for k in ("by", "reason"):
            if k in e:
                d[k] = e[k]
        if e["type"] == "hit" and hxy is not None:
            f = int(np.clip(round(e["frame"]), 0, n - 1))
            if np.isfinite(hxy[f]).all():
                d["hand_uv"] = [round(float(hxy[f, 0]), 1), round(float(hxy[f, 1]), 1)]
        return d

    out = []
    for s in seg_out:
        st, en = pack(by_out.get(s["id"])), pack(by_in.get(s["id"]))
        out.append({
            "segment": s["id"], "start_frame": s["start"], "end_frame": s["end"], "conf": s["conf"],
            "primary": s["primary"], "rms_px": s["rms_px"],
            "frames": [d[0] for d in s["det"]], "uv": [[d[1], d[2]] for d in s["det"]],
            "diam_px": [d[3] for d in s["det"]],   # ball diameter (streak minor axis) per detection
            "start": st, "end": en,
            "starts_at_hit": bool(st and st["type"] == "hit"),
            "ends_at_bounce": bool(en and en["type"] == "bounce"),
            "bounce_uv": en["uv"] if en and en["type"] == "bounce" else None,
            "bounce_frame": en["frame"] if en and en["type"] == "bounce" else None,
        })
    return out


def to_json(res: dict) -> dict:
    """JSON-safe copy (NaN -> None, arrays -> lists, rounded)."""
    fr = res["frames"]
    out = dict(res)
    out["frames"] = {
        "x": [None if not np.isfinite(v) else round(float(v), 1) for v in fr["x"]],
        "y": [None if not np.isfinite(v) else round(float(v), 1) for v in fr["y"]],
        "conf": [round(float(v), 3) for v in fr["conf"]],
        "segment": [int(v) for v in fr["segment"]],
        "detected": [bool(v) for v in fr["detected"]],
    }
    out.pop("candidates", None)
    return out
