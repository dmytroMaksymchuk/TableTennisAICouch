"""Classical fallback ball detector (no learned weights, licence-free): small bright low-saturation blob
that moves (differs from both neighbouring frames), near the playing hand, linked into a track.

    .venv\\Scripts\\python.exe eval/ball/classical.py 6730      -> eval/ball/out/6730_classical.npz

Same npz layout as run_uplifting.py (frames, primary [m, 3] = x, y, ok).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyse import CLIPS, OUT, load_clip  # noqa: E402


def candidates(prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray, roi: tuple[int, int, int, int]):
    x0, y0, x1, y1 = roi
    p, c, n = (im[y0:y1, x0:x1] for im in (prev, cur, nxt))
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    bright = (hsv[..., 2] > 170) & (hsv[..., 1] < 70)
    g = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.int16) for im in (p, c, n)]
    moving = (np.abs(g[1] - g[0]) > 25) & (np.abs(g[1] - g[2]) > 25)
    m = (bright & moving).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, k):
        a = st[i, cv2.CC_STAT_AREA]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if not 100 <= a <= 2500:  # ball ~18 px across at 1080p: ~250 px, streaks larger
            continue
        fill = a / (w * h)
        if fill < 0.35 or min(w, h) > 40:  # ball or its motion streak: compact, thin
            continue
        out.append((cen[i, 0] + x0, cen[i, 1] + y0, a))
    return out


def link(cands: dict[int, list], hand_xy: np.ndarray, frames: list[int]) -> dict[int, tuple[float, float]]:
    """Greedy track: prefer candidates consistent with constant velocity from the last two picks,
    else nearest to the hand."""
    pick: dict[int, tuple[float, float]] = {}
    hist: list[tuple[int, np.ndarray]] = []
    for f in frames:
        cs = cands.get(f, [])
        if not cs:
            continue
        P = np.array([[x, y] for x, y, _ in cs])
        if len(hist) >= 2 and f - hist[-1][0] <= 3:
            (fa, a), (fb, b) = hist[-2], hist[-1]
            v = (b - a) / (fb - fa)
            pred = b + v * (f - fb)
            d = np.linalg.norm(P - pred, axis=1)
            tol = 60 + 1.5 * np.linalg.norm(v) * (f - fb)  # loose: contact changes velocity
        elif hist and f - hist[-1][0] <= 3:
            d = np.linalg.norm(P - hist[-1][1], axis=1)
            tol = 250
        else:
            d = np.linalg.norm(P - hand_xy[f], axis=1)
            tol = 450
        j = int(np.argmin(d))
        if d[j] <= tol:
            pick[f] = (float(P[j, 0]), float(P[j, 1]))
            hist.append((f, P[j]))
        elif hist and f - hist[-1][0] > 3:
            hist = []
    return pick


def main(name: str, half: int = 15) -> None:
    res, fps, _, _, hand_xy = load_clip(name, "ball") if (OUT / f"{name}_ball.npz").exists() else (None,) * 5
    if res is None:
        import json
        res = json.loads((CLIPS[name] / "result.json").read_text(encoding="utf-8"))
        names = res["skeleton"]["joints"]
        hand_xy = np.array(res["pose2d"], float)[:, names.index("r_hand_mid"), :2]
    t0 = time.time()
    cap = cv2.VideoCapture(str(CLIPS[name] / "video.mp4"))
    n = res["video"]["n_frames"]
    want = set()
    for s in res["strokes"]:
        c = s["frames"]["contact"]
        want.update(range(max(1, c - half), min(n - 1, c + half + 1)))
    cands: dict[int, list] = {}
    buf: list[np.ndarray] = []
    for i in range(max(want) + 2):
        ok, fr = cap.read()
        if not ok:
            break
        buf = (buf + [fr])[-3:]
        f = i - 1
        if len(buf) == 3 and f in want and np.isfinite(hand_xy[f]).all():
            hx, hy = hand_xy[f]
            roi = (int(max(0, hx - 700)), int(max(0, hy - 500)), int(min(1920, hx + 700)), int(min(1080, hy + 500)))
            cands[f] = candidates(*buf, roi)
    cap.release()
    frames = sorted(want)
    pick = {}
    for s in res["strokes"]:
        c = s["frames"]["contact"]
        fr = [f for f in frames if abs(f - c) <= half]
        pick.update(link(cands, hand_xy, fr))
    prim = np.array([[*pick[f], 1.0] if f in pick else [np.nan, np.nan, 0.0] for f in frames])
    np.savez(OUT / f"{name}_classical.npz", frames=np.array(frames), primary=prim, seconds=time.time() - t0)
    print(name, f"{len(pick)}/{len(frames)} frames with ball, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    for nm in sys.argv[1:] or list(CLIPS):
        main(nm)
