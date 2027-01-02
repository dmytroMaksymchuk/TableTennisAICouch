"""Run the classical ball tracker on the validation clips and save results.

    .venv\\Scripts\\python.exe eval/balltrack/run.py [clip ...]     -> eval/balltrack/out/<clip>.json / _cands.npz
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from motion3d.ball import to_json, track_ball  # noqa: E402
from motion3d.pose import PoseTrack  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
CLIPS = {
    "dima": ROOT / "data/jobs/demo6730",
    "fzd": ROOT / "data/jobs/20270101T232722-82f30c",
    "ottg": ROOT / "data/jobs/20270101T225243-04d3e7",
}


def run(name: str, max_frames: int | None = None) -> dict:
    jd = CLIPS[name]
    pose = PoseTrack.load(jd / "pose.npz")
    hand = os.environ.get("HAND") or json.loads((jd / "result.json").read_text(encoding="utf-8"))["subject"]["handedness"]
    t = time.time()
    res = track_ball(jd / "video.mp4", pose, fps=None, hand=hand, keep_candidates=True, max_frames=max_frames)
    dt = time.time() - t
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}_cands.pkl", "wb") as f:
        pickle.dump(res["candidates"], f)
    js = to_json(res)
    (OUT / f"{name}.json").write_text(json.dumps(js), encoding="utf-8")
    m = res["meta"]
    fr = res["frames"]
    n_ball = int((fr["segment"] >= 0).sum())
    ev = {}
    for e in res["events"]:
        ev[e["type"]] = ev.get(e["type"], 0) + 1
    print(f"{name}: {m['n_frames']} frames {m['width']}x{m['height']} @ {m['fps']:.1f} fps, k={m['k']}, d0={m['d0_px']} px, "
          f"hand={m['hand']} | {dt:.1f} s ({m['n_frames'] / dt:.0f} fps, detect {m['seconds_detect']} s) | "
          f"ball in {n_ball} frames ({n_ball / m['n_frames']:.0%}), {len(res['segments'])} segments, events {ev}")
    return res


if __name__ == "__main__":
    import os
    mf = int(os.environ["MAXF"]) if os.environ.get("MAXF") else None
    for nm in sys.argv[1:] or list(CLIPS):
        run(nm, mf)
