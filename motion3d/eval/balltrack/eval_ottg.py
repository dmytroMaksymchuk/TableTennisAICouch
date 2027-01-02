"""Precision / recall of the tracker on the OpenTTGames test_2 ball markup.

The job video (data/jobs/20270101T225243-04d3e7) is test_2.mp4 cropped to x in [1000, 1920) (found by template
matching, SQDIFF 0.0008), same frame numbering. The markup covers only short windows around events
(779 frames in 35 windows); x < 0 means the ball is not visible. Ball positions left of the crop are negatives.

    .venv\\Scripts\\python.exe eval/balltrack/eval_ottg.py [result.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GT = ROOT / "data/pros/openttgames/markup/ball_markup.json"
EV = ROOT / "data/pros/openttgames/markup/events_markup.json"
X0, CROP_W = 1000, 920


def load_gt():
    d = json.loads(GT.read_text())
    out = {}
    for k, v in d.items():
        x, y = v["x"], v["y"]
        vis = x >= 0 and X0 <= x < X0 + CROP_W
        out[int(k)] = (x - X0, y) if vis else None
    return out


def evaluate(res: dict, radius: float = 10.0, min_conf: float = 0.0, verbose: bool = True):
    gt = load_gt()
    fx, fy = np.array(res["frames"]["x"], float), np.array(res["frames"]["y"], float)
    conf = np.array(res["frames"]["conf"], float)
    tp = fp = fn = tn = 0
    errs = []
    fails = []
    for f, g in sorted(gt.items()):
        has = f < len(fx) and np.isfinite(fx[f]) and conf[f] >= min_conf
        if g is None:
            if has:
                fp += 1
                fails.append((f, "fp_no_ball"))
            else:
                tn += 1
            continue
        if not has:
            fn += 1
            fails.append((f, "miss"))
            continue
        e = float(np.hypot(fx[f] - g[0], fy[f] - g[1]))
        if e <= radius:
            tp += 1
            errs.append(e)
        else:
            fp += 1
            fn += 1
            fails.append((f, f"far {e:.0f}px"))
    vis = tp + fn
    rec = tp / max(vis, 1)
    prec = tp / max(tp + fp, 1)
    r = {"frames": len(gt), "visible_in_crop": vis, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
         "recall": round(rec, 3), "precision": round(prec, 3), "f1": round(2 * rec * prec / max(rec + prec, 1e-9), 3),
         "median_err_px": round(float(np.median(errs)), 2) if errs else None,
         "p90_err_px": round(float(np.percentile(errs, 90)), 2) if errs else None}
    if verbose:
        print(json.dumps(r))
    return r, fails


def events_check(res: dict, tol: int = 4):
    """Bounces in the markup (inside the crop) vs tracker bounce events."""
    ev = {int(k): v for k, v in json.loads(EV.read_text()).items()}
    gt = load_gt()
    b_gt = [f for f, v in ev.items() if v == "bounce" and gt.get(f) is not None]
    b_pr = [e["frame"] for e in res["events"] if e["type"] == "bounce"]
    hit = sum(any(abs(p - f) <= tol for p in b_pr) for f in b_gt)
    return {"bounces_gt_in_crop": len(b_gt), "found": hit, "predicted_bounces": len(b_pr)}


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out/ottg.json"
    res = json.loads(p.read_text())
    for c in (0.0, 0.3, 0.5):
        print("min_conf", c, end=" ")
        evaluate(res, min_conf=c)
    print(events_check(res))
    r, fails = evaluate(res, verbose=False)
    print("failures:", fails[:80])
