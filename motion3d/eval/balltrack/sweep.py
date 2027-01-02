"""Small sweep of tracker parameters on cached candidates: OpenTTGames P/R and stroke-hit recall on dima.

    .venv\\Scripts\\python.exe eval/balltrack/sweep.py
"""
import itertools
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from motion3d import ball as B  # noqa
from motion3d.pose import PoseTrack  # noqa
from run import CLIPS  # noqa
from eval_ottg import evaluate  # noqa

data = {}
for name in ("ottg", "dima"):
    m = json.loads((HERE / f"out/{name}.json").read_text())["meta"]
    c = pickle.load(open(HERE / f"out/{name}_cands.pkl", "rb"))
    pose = PoseTrack.load(CLIPS[name] / "pose.npz")
    kp, sc = B._pose_arrays(pose, len(c), m["width"] / pose.width, m["height"] / pose.height)
    data[name] = (m, c, kp, sc)
strokes = [s["frames"]["contact"] for s in json.loads((CLIPS["dima"] / "result.json").read_text(encoding="utf-8"))["strokes"]]

grid = {"min_det": [5, 6, 7, 8], "seg_tol_px": [3.0, 3.5, 4.5], "gap_s": [0.07, 0.1]}
for vals in itertools.product(*grid.values()):
    kw = dict(zip(grid, vals))
    p = B.Params(**kw)
    out = {}
    for name, (m, c, kp, sc) in data.items():
        res = B._assemble(c, len(c), m["fps"], m["d0_px"], m["width"], m["height"], p, kp, sc, m["hand"])
        out[name] = B.to_json(res)
    r, _ = evaluate(out["ottg"], verbose=False)
    r3, _ = evaluate(out["ottg"], min_conf=0.3, verbose=False)
    hits = [e["frame"] for e in out["dima"]["events"] if e["type"] == "hit" and e.get("by") == "player"]
    sh = sum(any(abs(h - c) <= 6 for h in hits) for c in strokes)
    print(kw, "ottg R/P", r["recall"], r["precision"], "F1", r["f1"], "| conf>=.3 F1", r3["f1"],
          "| dima strokes hit", sh, "/", len(strokes), "hits", len(hits), flush=True)
