"""Compare ball-based contact with peak-hand-speed contact for the processed clips.

    .venv\\Scripts\\python.exe eval/ball/analyse.py            (motion3d env)

Reads eval/ball/out/<clip>_ball.npz (from run_uplifting.py) and the job's result.json; writes
eval/ball/out/contacts.json, offset_hist.png and per-stroke strips in eval/ball/out/strips/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from contact import clean_track, contact_from_ball  # noqa: E402

CLIPS = {"6730": ROOT / "data/jobs/demo6730", "6731": ROOT / "eval/work/6731"}
OUT = HERE / "out"


def subframe_peak(y: np.ndarray, i: int) -> float:
    if 0 < i < len(y) - 1:
        a, b, c = y[i - 1], y[i], y[i + 1]
        d = a - 2 * b + c
        if d < 0:
            return i + 0.5 * (a - c) / d
    return float(i)


def load_clip(name: str, src: str = "ball"):
    job = CLIPS[name]
    res = json.loads((job / "result.json").read_text(encoding="utf-8"))
    n = res["video"]["n_frames"]
    fps = res["video"]["fps"]
    z = np.load(OUT / f"{name}_{src}.npz")
    xy = np.full((n, 2), np.nan)
    ok = np.zeros(n, bool)
    fr = z["frames"]
    xy[fr] = z["primary"][:, :2]
    ok[fr] = z["primary"][:, 2] >= 0.5
    ok = clean_track(xy, ok)
    names = res["skeleton"]["joints"]
    hand = "r" if res["subject"].get("handedness", "right") == "right" else "l"
    P = np.array(res["pose2d"], dtype=float)  # [n, 25, 3]
    hand_xy = P[:, names.index(f"{hand}_hand_mid"), :2]
    return res, fps, xy, ok, hand_xy


def strip(name: str, res, xy, ok, hand_xy, c_est: int, t_ball: float | None, path: Path,
          before: int = 5, after: int = 3, half: int = 240):
    """3x3 grid of 1:1 crops (2*half px) around the hand, frames c_est-before..c_est+after;
    thin yellow circle = detector's ball, magenta cross = hand keypoint."""
    cap = cv2.VideoCapture(str(CLIPS[name] / "video.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, c_est - before)
    cx, cy = hand_xy[c_est - 2] + np.array([80.0, 0.0])
    H, W = 1080, 1920
    x0 = int(np.clip(cx - half, 0, W - 2 * half))
    y0 = int(np.clip(cy - half, 0, H - 2 * half))
    tiles = []
    for f in range(c_est - before, c_est + after + 1):
        okr, img = cap.read()
        if not okr:
            break
        crop = img[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
        if ok[f]:
            cv2.circle(crop, (int(xy[f, 0] - x0), int(xy[f, 1] - y0)), 20, (0, 255, 255), 1)
        hx, hy = hand_xy[f]
        cv2.drawMarker(crop, (int(hx - x0), int(hy - y0)), (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
        lab = f"{f}" + (" PEAK" if f == c_est else "") + (" BALL" if t_ball is not None and f == round(t_ball) else "")
        cv2.putText(crop, lab, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        tiles.append(crop)
    cap.release()
    while len(tiles) < 9:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, 9, 3)]))


def main(src: str = "ball", make_strips: bool = True) -> None:
    rows = []
    for name in CLIPS:
        if not (OUT / f"{name}_{src}.npz").exists():
            print("missing", name)
            continue
        res, fps, xy, ok, hand_xy = load_clip(name, src)
        hs = np.array(res["series"]["hand_speed"], dtype=float)
        (OUT / "strips").mkdir(exist_ok=True)
        for s in res["strokes"]:
            c = s["frames"]["contact"]
            r = contact_from_ball(xy, ok, hand_xy, c, fps)
            c_sub = subframe_peak(np.nan_to_num(hs), c)
            win = slice(c - 9, c + 10)
            row = dict(clip=name, stroke=s["id"], type=s["type"], c_est=c, c_est_sub=round(c_sub, 2),
                       n_det_window=int(ok[win].sum()))
            if r:
                row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
                row["offset"] = round(r["t"] - c, 2)
                row["offset_sub"] = round(r["t"] - c_sub, 2)
            rows.append(row)
            if make_strips:
                strip(name, res, xy, ok, hand_xy, c, r["t"] if r else None,
                      OUT / "strips" / f"{name}_s{s['id']:02d}.jpg")
    (OUT / f"contacts_{src}.json").write_text(json.dumps(rows, indent=1))
    good = [r for r in rows if r.get("conf", 0) >= 0.5]
    print(f"{len(rows)} strokes, {sum('t' in r for r in rows)} with a fit, {len(good)} conf>=0.5")
    if good:
        o = np.array([r["offset"] for r in good])
        osub = np.array([r["offset_sub"] for r in good])
        print(f"offset (ball - peak frame): mean {o.mean():+.2f} sd {o.std(ddof=1):.2f} median {np.median(o):+.2f} "
              f"frames; vs sub-frame peak: mean {osub.mean():+.2f} sd {osub.std(ddof=1):.2f}")
        for nm in CLIPS:
            oo = np.array([r["offset"] for r in good if r["clip"] == nm])
            if len(oo) > 1:
                print(f"  {nm}: n={len(oo)} mean {oo.mean():+.2f} sd {oo.std(ddof=1):.2f}")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.2))
        bins = np.arange(np.floor(o.min()) - 0.25, np.ceil(o.max()) + 0.5, 0.5)
        ax.hist(o, bins=bins, color="#4a78c2", edgecolor="white")
        ax.axvline(0, color="#888", lw=1)
        ax.set_xlabel("ball contact − peak-hand-speed frame (frames @ 60 fps)")
        ax.set_ylabel("strokes")
        ax.set_title(f"n={len(o)}  mean {o.mean():+.2f}  SD {o.std(ddof=1):.2f} frames")
        fig.tight_layout()
        fig.savefig(OUT / f"offset_hist_{src}.png", dpi=110)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ball", "--no-strips" not in sys.argv)
