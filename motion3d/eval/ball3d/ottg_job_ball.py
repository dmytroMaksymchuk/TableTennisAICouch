"""A5: put the whole-rally ball speeds / spin / bounce spots from the full-frame test_2 analysis into the stroke
records of the OpenTTGames app job (right player; its video is test_2 cropped to x >= 1000, same frame numbers).

The job itself has no table calibration (the crop does not show the left half of the table), so its pipeline
could not fit the ball; this uses the full-frame calibration and rally_flights (eval/ball3d/ottg_rally.py).
Backs up result.json to result.pre_r6a.json once.

    .venv\\Scripts\\python.exe -W ignore eval/ball3d/ottg_job_ball.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from motion3d import ball3d as B3  # noqa: E402
from motion3d import strokes as ST  # noqa: E402
from motion3d.pipeline import write_result  # noqa: E402
from motion3d.uncertainty import metric_uncertainty  # noqa: E402

JOB = ROOT / "data/jobs/20270101T225243-04d3e7"
OUT = Path(__file__).resolve().parent / "out/ottg"
FPS = 120.0


def main():
    rf = json.loads((OUT / "rally_flights.json").read_text())
    bak = JOB / "result.pre_r6a.json"
    if not bak.exists():
        shutil.copy2(JOB / "result.json", bak)
    res = json.loads(bak.read_text(encoding="utf-8"))
    strokes = res["strokes"]
    for s in strokes:
        s.pop("ball", None)
    n = B3.attach_rally_to_strokes(rf, strokes, "right", FPS)
    for s in strokes:
        bi = s.get("ball") or {}
        bf = (bi.get("in") or {}).get("bounce_frame")
        val = (bf - s["frames"]["backswing_end"]) / FPS * 1000 if bf is not None else None
        k = "ready_before_bounce"
        s["metrics"][k] = {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                           "value": round(val) if val is not None else None, "uncertainty": metric_uncertainty(k, val)}
        for k, d in (("ball_speed_in", bi.get("in")), ("ball_speed_out", bi.get("out"))):
            val = d["speed"] if d else None
            s["metrics"][k] = {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                               "value": val, "uncertainty": metric_uncertainty(k, val)}
    land = []
    for b in rf["bounces"]:
        if b["on_table"]:
            land.append({"x": b["x"], "y": b["y"], "frame": b["frame"], "kind": "in" if b["half"] == "right" else "out",
                         "source": "rally_fullframe"})
    res["ball"] = {"flights": [], "landings": land, "rally": {"side": "right", "source": "eval/ball3d/ottg_rally.py (full frame)",
                                                             "n_pieces": sum(p["fitted"] for p in rf["pieces"]),
                                                             "n_attached": n, "calibration": rf["calibration"]}}
    write_result(JOB, res)
    n_in = sum(1 for s in strokes if (s.get("ball") or {}).get("in"))
    n_out = sum(1 for s in strokes if (s.get("ball") or {}).get("out"))
    print(f"{len(strokes)} strokes: ball in on {n_in}, out on {n_out}, bounce_frame on "
          f"{sum(1 for s in strokes if ((s.get('ball') or {}).get('in') or {}).get('bounce_frame') is not None)}")
    for s in strokes:
        b = s.get("ball") or {}
        print(round(s["frames"]["contact"]), {k: (v["speed"], v["spin"]) for k, v in b.items()})
    return strokes


def pipeline_path(ref_strokes):
    """The same through analyse_flights (what the pipeline calls) on the full-frame track: the racket head is a
    stand-in at the right end of the table (the job's skeleton is in crop coordinates without a table), so
    only the rally fill-in can attach. Reports coverage, agreement with the eval path and the time it adds."""
    import copy
    import time

    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ottg_rally import cal_full
    cal = cal_full()
    res = json.loads((OUT / "track_full.json").read_text())
    strokes = copy.deepcopy(json.loads((JOB / "result.pre_r6a.json").read_text(encoding="utf-8"))["strokes"])
    T = res["meta"]["n_frames"]
    head = np.full((T, 3), np.nan)
    for s in strokes:     # far from the ball (no racket-anchored fit), only gives the side
        c = int(s["frames"]["contact"])
        head[max(c - 3, 0):c + 4] = cal.R @ np.array([3.6, 0.2, 0.9]) + cal.t
    t = time.time()
    out = B3.analyse_flights(res, cal, head, FPS, strokes, np.eye(3), np.zeros(3))
    dt = time.time() - t
    ref = {round(s["frames"]["contact"]): s.get("ball") or {} for s in ref_strokes}
    agree = tot = 0
    for s in strokes:
        b = s.get("ball") or {}
        for k in ("in", "out"):
            if k in b and k in ref.get(round(s["frames"]["contact"]), {}):
                tot += 1
                agree += abs(b[k]["speed"] - ref[round(s["frames"]["contact"])][k]["speed"]) < 0.05
    print(f"analyse_flights: {dt:.1f} s, rally={out.get('rally')}, in on "
          f"{sum(1 for s in strokes if (s.get('ball') or {}).get('in'))}, out on "
          f"{sum(1 for s in strokes if (s.get('ball') or {}).get('out'))}; same speed as the eval path {agree}/{tot}; "
          f"landings {len(out['landings'])}")


if __name__ == "__main__":
    pipeline_path(main())
