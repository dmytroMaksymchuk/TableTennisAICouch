"""Track the ball on the FULL OpenTTGames test_2 frame (both players; no pose) -> out/ottg/track_full.json.

    .venv\\Scripts\\python.exe -W ignore eval/ball3d/ottg_track.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from motion3d.ball import to_json, track_ball  # noqa: E402

VIDEO = ROOT / "data/pros/openttgames/test_2.mp4"
OUT = Path(__file__).resolve().parent / "out/ottg"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    res = track_ball(VIDEO, None, fps=120.0, hand="right", keep_candidates=True)
    print(f"tracked {res['meta']['n_frames']} frames in {time.time() - t:.1f} s, d0={res['meta']['d0_px']}, "
          f"{len(res['segments'])} segments, {len(res['events'])} events")
    with open(OUT / "track_full_cands.pkl", "wb") as f:
        pickle.dump(res["candidates"], f)
    (OUT / "track_full.json").write_text(json.dumps(to_json(res)), encoding="utf-8")
