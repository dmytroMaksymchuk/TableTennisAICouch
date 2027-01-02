"""Re-run only the tracker / event stage on cached candidates (out/<clip>_cands.pkl), for fast iteration.

    .venv\\Scripts\\python.exe eval/balltrack/reassemble.py dima fzd ottg
"""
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

for name in sys.argv[1:] or list(CLIPS):
    old = json.loads((HERE / f"out/{name}.json").read_text())
    m = old["meta"]
    cands = pickle.load(open(HERE / f"out/{name}_cands.pkl", "rb"))
    pose = PoseTrack.load(CLIPS[name] / "pose.npz")
    n = len(cands)
    kp, sc = B._pose_arrays(pose, n, m["width"] / pose.width, m["height"] / pose.height)
    res = B._assemble(cands, n, m["fps"], m["d0_px"], m["width"], m["height"], B.Params(), kp, sc, m["hand"])
    res["meta"] = m
    (HERE / f"out/{name}.json").write_text(json.dumps(B.to_json(res)))
    ev = {}
    for e in res["events"]:
        ev[e["type"]] = ev.get(e["type"], 0) + 1
    print(name, len(res["segments"]), "segments", ev)
