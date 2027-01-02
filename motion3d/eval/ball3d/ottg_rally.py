"""Whole-rally 3D flights on OpenTTGames test_2 (full frame) and the round-6 A1-A4 measurements.

    .venv\\Scripts\\python.exe -W ignore eval/ball3d/ottg_rally.py      (needs out/ottg/track_full.json: ottg_track.py)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from motion3d import ball3d as B3  # noqa: E402
from motion3d.table import calib_from_corners  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out/ottg"
MK = ROOT / "data/pros/openttgames/markup"
FPS = 120.0
# table-top corners tapped on frame 120 of test_2.mp4 (1920x1080): near-left, near-right, far-right, far-left
CORNERS = np.array([[355, 632], [1484, 657], [1337.5, 536], [551, 519]], float)


def cal_full():
    return calib_from_corners(CORNERS, 1920, 1080)


def markup():
    ev = {int(k): v for k, v in json.loads((MK / "events_markup.json").read_text()).items()}
    ball = {int(k): v for k, v in json.loads((MK / "ball_markup.json").read_text()).items()}
    return ev, ball


def main():
    cal = cal_full()
    res = json.loads((OUT / "track_full.json").read_text())
    t = time.time()
    pieces = B3.rally_pieces(res, FPS)
    rf = B3.rally_flights(res, cal, FPS, pieces=pieces)
    dt = time.time() - t
    (OUT / "rally_flights.json").write_text(json.dumps({"calibration": cal.summary(), **rf,
                                                        "pieces_2d": pieces}), encoding="utf-8")
    ev, ball = markup()
    P = rf["pieces"]
    fitted = [p for p in P if p["fitted"]]
    print(f"{len(pieces)} pieces in {len(set(p['rally'] for p in P))} rallies, {len(fitted)} fitted ({dt:.1f} s), "
          f"size k={rf['size_k']}")
    rep = {}
    # 2D: the rally pieces (ball-like, one at a time) against the ball markup, full frame, hit within 10 px
    pos = {}
    for pc in pieces:
        for f, q in zip(pc["frames"], pc["uv"]):
            pos[int(f)] = q
    tp = fp = fn = 0
    for f, g in ball.items():
        vis = g["x"] >= 0
        q = pos.get(f)
        if q is None:
            fn += vis
            continue
        if vis and np.hypot(q[0] - g["x"], q[1] - g["y"]) <= 10:
            tp += 1
        else:
            fp += 1
    rep["2d_rally_recall"] = round(tp / max(tp + fn, 1), 3)
    rep["2d_rally_precision"] = round(tp / max(tp + fp, 1), 3)
    # A1: shots = marked net crossings (every shot crosses the net once); fitted = the piece over that frame
    nets = [f for f, e in ev.items() if e == "net"]
    a1 = []
    for f in nets:
        hit = [p for p in P if p["start_frame"] - 2 <= f <= p["end_frame"] + 2]
        a1.append(bool(hit) and any(p["fitted"] and p["rms_px"] <= 3.0 for p in hit))
    rep["A1_marked_shots"] = len(nets)
    rep["A1_fitted_frac"] = round(float(np.mean(a1)), 3)
    shots = rf["shots"]
    rep["A1_builder_shots"] = len(shots)
    rep["A1_builder_fitted_frac"] = round(float(np.mean([s["fitted"] for s in shots])), 3) if shots else None
    # A2: fitted bounces vs marked bounces. Only bounces inside the markup windows count (the markup has windows
    # around events only: outside them an unmarked bounce is not evidence of a false one)
    mb = np.array(sorted(f for f, e in ev.items() if e == "bounce"), float)
    covered = np.array(sorted(ball), float)
    B = rf["bounces"]
    inwin = [b for b in B if np.min(np.abs(covered - b["frame"])) <= 2]
    good = [b for b in inwin if len(mb) and np.min(np.abs(mb - b["frame"])) <= 3]
    rep["A2_fitted_bounces"] = len(B)
    rep["A2_in_markup_windows"] = len(inwin)
    rep["A2_within_3f"] = round(len(good) / max(len(inwin), 1), 3)
    rep["A2_within_3f_and_on_table"] = round(sum(b["on_table"] for b in good) / max(len(inwin), 1), 3)
    found = [f for f in mb if any(abs(b["frame"] - f) <= 3 for b in B)]
    rep["A2_marked_bounces"] = len(mb)
    rep["A2_marked_found"] = len(found)
    errs = [min(abs(b["frame"] - f) for f in mb) for b in good]
    rep["A2_frame_err_median"] = round(float(np.median(errs)), 2) if errs else None
    rep["A2_seen_vs_predicted"] = {"seen": sum(b["seen"] for b in inwin), "predicted": sum(not b["seen"] for b in inwin),
                                   "seen_good": sum(b["seen"] for b in good), "pred_good": sum(not b["seen"] for b in good)}
    # image check of the bounce spots: the markup pixel of a marked bounce vs our bounce spot projected
    pe = []
    for b in good:
        f = int(mb[np.argmin(np.abs(mb - b["frame"]))])
        g = ball.get(f)
        if g and g["x"] >= 0:
            q = B3.project(np.array([[b["x"], b["y"], B3.R_BALL]]), cal)[0]
            pe.append(float(np.hypot(q[0] - g["x"], q[1] - g["y"])))
    rep["A2_spot_vs_markup_px_median"] = round(float(np.median(pe)), 1) if pe else None
    # A3
    sp = np.array([p["speed_start"] for p in fitted])
    rep["A3_speed_3_30_frac"] = round(float(np.mean((sp >= 3) & (sp <= 30))), 3) if len(sp) else None
    rep["A3_speeding_up_gt10pct"] = int(sum(p["speed_end"] > 1.1 * p["speed_start"] for p in fitted))
    rep["A3_speed_median"] = round(float(np.median(sp)), 2) if len(sp) else None
    # A4
    dec = [p for p in fitted if p["spin_class"] != "unclear"]
    rep["A4_decided_frac"] = round(len(dec) / max(len(fitted), 1), 3)
    drive = [p for p in fitted if p["start"] == "hit" and p["rising_start"] and p["speed_start"] >= 8]
    dd = [p for p in drive if p["spin_class"] != "unclear"]
    rep["A4_drive_flights"] = len(drive)
    rep["A4_drive_topspin_of_decided"] = round(sum(p["spin_class"] == "topspin" for p in dd) / max(len(dd), 1), 3)
    rep["spin_counts"] = {c: sum(p["spin_class"] == c for p in fitted) for c in ("topspin", "backspin", "unclear")}
    print(json.dumps(rep, indent=1))
    (OUT / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rf, rep


if __name__ == "__main__":
    main()
