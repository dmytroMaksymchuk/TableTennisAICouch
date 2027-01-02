"""2D racket-head localisation per frame from colour (red rubber) + motion, around the playing hand.

detect(video, kp2d, score, frames, hand="right") -> dict of arrays per requested frame:
  xy (N,2) racket-head centre px (NaN if none), conf (N,), area (N,), mask boxes for debugging.

Idea
- Search window: disc around the wrist, radius ~0.45 m in pixels (px/m from the 2D torso length).
- Red rubber: Lab a* high and HSV saturation high (the pink shirt has a* ~135, the rubber 150-180).
- Motion: difference to a per-pixel median of frames +-10/15 away (the racket is somewhere else then),
  which removes the static red things and most of the slowly moving shirt.
- Blob choice: connected components of red & moving, scored by area and closeness to the hand.
"""
from __future__ import annotations

import cv2
import numpy as np

R_HAND = {"wrist": 10, "elbow": 8, "shoulder": 6, "hip": 12, "hand": list(range(112, 133)), "mid_mcp": 121}
L_HAND = {"wrist": 9, "elbow": 7, "shoulder": 5, "hip": 11, "hand": list(range(91, 112)), "mid_mcp": 100}


class FrameCache:
    """Frames by index, cached. With `plan` (the frame indices that will be asked for, in increasing order),
    they are decoded ahead in background threads by a ParallelReader (identical frames);
    anything outside the plan or already passed falls back to seeking."""

    def __init__(self, path: str, size: int = 80, plan=None, workers: int = 2, hook=None, hook_frames=()):
        """hook(t, img) is called once for each index in hook_frames as soon as that frame is decoded
        (add them to `plan` so the reader decodes them)."""
        self.path = str(path)
        self._cap = None
        cap = cv2.VideoCapture(self.path)
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        self.pos = -1
        self.cache: dict[int, np.ndarray] = {}
        self.size = size
        self._it = None
        self._last = -1  # last index delivered by the reader
        self._hook, self._hook_frames, self._hooked = hook, set(hook_frames), set()
        if plan is not None:
            from .frames import ParallelReader
            self._it = iter(ParallelReader(self.path, [t for t in plan if 0 <= t < self.n], workers=workers))

    @property
    def cap(self):
        if self._cap is None:
            self._cap = cv2.VideoCapture(self.path)
        return self._cap

    def _call_hook(self, t: int, img: np.ndarray) -> None:
        if self._hook is not None and t in self._hook_frames and t not in self._hooked:
            self._hooked.add(t)
            self._hook(t, img)

    def _store(self, t: int, img: np.ndarray) -> None:
        self.cache[t] = img
        if len(self.cache) > self.size:
            for k in sorted(self.cache, key=lambda k: abs(k - t))[self.size:]:
                del self.cache[k]

    def get(self, t: int) -> np.ndarray | None:
        t = int(np.clip(t, 0, self.n - 1))
        if t in self.cache:
            return self.cache[t]
        if self._it is not None and t > self._last:
            for i, img in self._it:
                self._last = i
                self._call_hook(i, img)
                if i == t:
                    self._store(t, img)
                    return img
                if i > t:
                    self._store(i, img)
                    break
            else:
                self._it = None
        if t != self.pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, img = self.cap.read()
        self.pos = t
        if not ok:
            return None
        self._call_hook(t, img)
        self._store(t, img)
        return img

    def finish_hooks(self) -> None:
        """Decode the remaining hook frames (those after the last frame asked for)."""
        rest = sorted(self._hook_frames - self._hooked)
        for t in rest:
            if t in self._hooked:  # met on the way to an earlier one
                continue
            if t in self.cache:
                self._call_hook(t, self.cache[t])
            elif 0 <= t < self.n:
                self.get(t)


def _median4(a0, a1, a2, a3) -> np.ndarray:
    """Exactly np.median(stack, axis=0) truncated to uint8, for four uint8 images, without sorting: the two middle
    values are max(min(a0, a1), min(a2, a3)) and min(max(a0, a1), max(a2, a3)); their mean, truncated, is
    (m1 >> 1) + (m2 >> 1) + (m1 & m2 & 1), all in uint8."""
    m1 = cv2.max(cv2.min(a0, a1), cv2.min(a2, a3))
    m2 = cv2.min(cv2.max(a0, a1), cv2.max(a2, a3))
    out = m1 & m2
    out &= 1
    out += m1 >> 1
    out += m2 >> 1
    return out


def _max3(x: np.ndarray) -> np.ndarray:
    """x.max(-1) for a H x W x 3 image (numpy's reduction over a short last axis is slow)."""
    return np.maximum(np.maximum(x[..., 0], x[..., 1]), x[..., 2])


def px_per_m(kp2d: np.ndarray, score: np.ndarray, side: dict) -> float:
    """Pixels per metre at the subject from the median 2D shoulder-hip length (~0.50 m for 1.8 m)."""
    L = np.linalg.norm(kp2d[:, side["shoulder"]] - kp2d[:, side["hip"]], axis=1)
    ok = (score[:, side["shoulder"]] > 0.5) & (score[:, side["hip"]] > 0.5)
    return float(np.median(L[ok]) / 0.50) if ok.any() else 400.0


def red_map(img: np.ndarray, hsv: np.ndarray | None = None) -> np.ndarray:
    """Red rubber: pure red hue (shirt flowers are magenta, skin/lips orange and bright).
    hsv: cv2.cvtColor(img, COLOR_BGR2HSV) if already made. (Comparisons on the uint8 channels; hue in 0..179,
    so -6 <= h <= 6 after wrapping h > 90 to h - 180 is h <= 6 or h >= 174.)"""
    _, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv)
    m = cv2.inRange(a, 146, 255) & cv2.inRange(s, 91, 255) & cv2.inRange(v, 0, 214) & cv2.inRange(b, 136, 155) & \
        (cv2.inRange(h, 0, 6) | cv2.inRange(h, 174, 255))
    return m & 1


def dark_map(img: np.ndarray, bg: np.ndarray, hsv: np.ndarray | None = None) -> np.ndarray:
    """Black rubber (often blurred to grey): unsaturated and clearly darker than the background median (uint8).
    hsv: cv2.cvtColor(img, COLOR_BGR2HSV) if already made."""
    _, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if hsv is None else hsv)
    vb = _max3(bg)
    if vb.dtype != np.uint8:
        vb = np.clip(vb, 0, 255).astype(np.uint8)
    m = cv2.inRange(v, 0, 144) & cv2.inRange(cv2.subtract(vb, v), 46, 255) & cv2.inRange(s, 0, 89)
    return m & 1


FACE = list(range(23, 91))


def face_mask(shape, kp: np.ndarray, sc: np.ndarray, x0: int, y0: int, ppm: float) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    pts = kp[FACE][sc[FACE] > 0.4]
    if len(pts) >= 10:
        hull = cv2.convexHull((pts - [x0, y0]).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1)
        m = cv2.dilate(m, np.ones((int(0.04 * ppm) | 1,) * 2, np.uint8))
    return m


def detect_frame(fc: FrameCache, t: int, kp: np.ndarray, sc: np.ndarray, side: dict, ppm: float,
                 hand_ref: np.ndarray | None = None, prev_xy: np.ndarray | None = None, debug: bool = False,
                 contours: bool = False):
    """Candidates for the racket head in frame t. hand_ref: hand position px (e.g. the 3D fit reprojected);
    falls back to the median of the 2D hand keypoints.
    contours=True adds to each candidate "contour" (K,2 full-image px, outline of the colour & moving blob) and
    "contour_color" (outline of the colour-only blob that contains it, None when that blob is implausibly large,
    e.g. a red floor); used by blade.py for the ellipse fit. Outputs are otherwise unchanged."""
    img = fc.get(t)
    H, W = img.shape[:2]
    hand = kp[side["hand"]]
    hc = hand_ref if hand_ref is not None else (np.median(hand, axis=0) if sc[side["hand"]].mean() > 0.3 else kp[side["wrist"]])
    wr = hc
    R = int(0.55 * ppm)
    cx, cy = int(np.clip(wr[0], 0, W - 1)), int(np.clip(wr[1], 0, H - 1))
    x0, x1, y0, y1 = max(cx - R, 0), min(cx + R, W), max(cy - R, 0), min(cy + R, H)
    crop = img[y0:y1, x0:x1]
    bgs = [fc.get(t + d) for d in (-15, -10, 10, 15)]
    bcrops = [b[y0:y1, x0:x1] for b in bgs if b is not None]
    bg = _median4(*bcrops) if len(bcrops) == 4 else np.median(np.stack(bcrops), axis=0).astype(np.uint8)
    diff = _max3(cv2.absdiff(crop, bg))
    moving = (diff > 22).astype(np.uint8)
    moving = cv2.dilate(moving, np.ones((5, 5), np.uint8))
    notface = 1 - face_mask(crop.shape, kp, sc, x0, y0, ppm)
    ref = hc - [x0, y0]
    pref = None if prev_xy is None or not np.isfinite(prev_xy).all() else prev_xy - [x0, y0]
    min_area = (0.03 * ppm) ** 2  # ~3x3 cm
    full = (0.15 * ppm) ** 2 * 0.8  # blade face ~15x15 cm
    cands = []
    masks = {}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    for kind, cmap, wkind in (("red", red_map(crop, hsv), 1.0), ("dark", dark_map(crop, bg, hsv), 0.6)):
        m = cmap & moving & notface
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        masks[kind] = m
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        if contours:
            mc = cv2.morphologyEx(cmap & notface, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            nc, labc, statc, _ = cv2.connectedComponentsWithStats(mc)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            d = np.linalg.norm(cents[i] - ref) / ppm  # metres from the hand
            if d > (0.45 if kind == "red" else 0.38):
                continue
            s = wkind * min(area, full) * np.exp(-max(d - 0.22, 0) / 0.08)
            if pref is not None:
                s *= np.exp(-max(np.linalg.norm(cents[i] - pref) / ppm - 0.3, 0) / 0.15)
            cands.append({"kind": kind, "s": s, "area": float(area), "d": d,  # centroid = mean of the pixels
                          "xy": np.array([cents[i][0] + x0, cents[i][1] + y0])})
            if contours:
                cands[-1]["contour"] = _outline(lab == i, x0, y0)
                cands[-1]["contour_color"] = None
                ids, cnt = np.unique(labc[lab == i], return_counts=True)
                cnt, ids = cnt[ids > 0], ids[ids > 0]
                if len(ids):
                    j = int(ids[cnt.argmax()])
                    if statc[j, cv2.CC_STAT_AREA] <= min(2.0 * full, 2.5 * area):
                        cands[-1]["contour_color"] = _outline(labc == j, x0, y0)
    cands.sort(key=lambda c: -c["s"])
    out = {"xy": np.array([np.nan, np.nan]), "conf": 0.0, "area": 0.0, "kind": "", "box": (x0, y0, x1, y1), "cands": cands}
    if cands:
        c = cands[0]
        out.update(xy=c["xy"], area=c["area"], kind=c["kind"],
                   conf=float(min(1.0, c["area"] / (0.35 * full)) * (1.0 if c["kind"] == "red" else 0.7)))
    if debug:
        out["crop"], out["mask"], out["moving"] = crop, masks["red"] | masks["dark"], moving
    return out


def _outline(m: np.ndarray, x0: int, y0: int) -> np.ndarray:
    """Largest outer contour of a boolean mask, as (K,2) float full-image px."""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2))
    c = max(cs, key=cv2.contourArea)
    return c[:, 0, :].astype(float) + [x0, y0]


def detect(video: str, kp2d: np.ndarray, score: np.ndarray, frames, hand: str = "right", debug: bool = False,
           hand_ref: np.ndarray | None = None, fc: FrameCache | None = None, contours: bool = False):
    side = R_HAND if hand == "right" else L_HAND
    ppm = px_per_m(kp2d, score, side)
    fc = fc or FrameCache(video)
    frames = list(frames)
    lo, hi = max(min(frames) - 15, 0), min(max(frames) + 15, fc.n - 1)
    fc.size = max(fc.size, hi - lo + 10)
    for t in range(lo, hi + 1):  # decode the window once, sequentially (seeking 1080p H.264 is slow)
        fc.get(t)

    def one(t):  # frames are independent (no previous-position prior) and all cached above: run in threads
        r = detect_frame(fc, t, kp2d[t], score[t], side, ppm, None if hand_ref is None else hand_ref[t], None, debug,
                         contours=contours)
        r["t"] = t
        return r
    return list(_pool().map(one, frames)), ppm


_POOL = None


def _pool():
    """Threads for detect_frame (OpenCV and the big numpy operations release the GIL)."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="racket2d")
    return _POOL


def track(res: list[dict], ppm: float, hand_ref: np.ndarray, miss_cost: float = 3.0, sigma_off_m: float = 0.10):
    """Viterbi over per-frame candidates (+ a 'missing' state). The hand-to-racket offset in the image changes
    smoothly (the racket is rigid in the hand; it only turns with the hand), so the pairwise cost is the change
    of that offset between frames. Returns chosen xy (N,2, NaN when missing), conf, kind per frame."""
    N = len(res)
    states = []
    for r in res:
        cs = r["cands"][:6]
        smax = max([c["s"] for c in cs], default=1.0)
        st = [(c["xy"], -np.log(max(c["s"] / smax, 1e-3)) + (0.0 if c["kind"] == "red" else 0.7), c) for c in cs]
        st.append((None, miss_cost, None))
        states.append(st)
    cost = [np.array([u for _, u, _ in states[0]])]
    back = []
    for i in range(1, N):
        t, tp = res[i]["t"], res[i - 1]["t"]
        prev, cur = states[i - 1], states[i]
        C = np.full((len(cur), len(prev)), np.inf)
        for a, (xa, ua, _) in enumerate(cur):
            for b, (xb, _, _) in enumerate(prev):
                if xa is None or xb is None:
                    pw = 0.0
                else:
                    off_a, off_b = xa - hand_ref[t], xb - hand_ref[tp]
                    pw = 0.5 * (np.linalg.norm(off_a - off_b) / (sigma_off_m * ppm)) ** 2
                C[a, b] = cost[-1][b] + ua + pw
        back.append(C.argmin(1))
        cost.append(C.min(1))
    k = int(cost[-1].argmin())
    path = [k]
    for i in range(N - 2, -1, -1):
        k = int(back[i][k])
        path.append(k)
    path = path[::-1]
    xy = np.full((N, 2), np.nan)
    conf = np.zeros(N)
    kind = [""] * N
    full = (0.15 * ppm) ** 2 * 0.8
    for i, k in enumerate(path):
        x, _, c = states[i][k]
        if x is not None:
            xy[i] = x
            kind[i] = c["kind"]
            conf[i] = min(1.0, c["area"] / (0.35 * full)) * (1.0 if c["kind"] == "red" else 0.7)
    return xy, conf, kind
