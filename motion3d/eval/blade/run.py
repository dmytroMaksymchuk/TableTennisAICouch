"""Run blade.blade_orientation on a finished job and draw contact crops for hand-checking.

Usage: python eval/blade/run.py <job_dir> <fit_npz> <tag>
  fit_npz: from eval/racket/refit.py (camera-frame joints + world transform, not stored in result.json).
Writes eval/blade/out/<tag>_blade.json (API output), <tag>_frames.json (per-frame rows for labelling) and
<tag>_sheet_<k>.jpg contact sheets: each tile = crop around the blade at one frame, fitted ellipse (green = good,
orange = low quality), the hitting-face normal projected from the blade centre (cyan, 12 cm long), the handle axis
(magenta), and "frame / angle +- unc / visible face".
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from motion3d import blade as BL  # noqa: E402
from motion3d import racket as RK  # noqa: E402
from motion3d.pose import PoseTrack  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def main(job: Path, fitp: Path, tag: str, offsets=(-6, -5, -4, -3, -2, -1, 0, 1)):
    OUT.mkdir(exist_ok=True)
    r = json.loads((job / "result.json").read_text())
    fz = dict(np.load(fitp))
    tr = PoseTrack.load(job / "pose.npz")
    snap = OUT / f"{tag}_strokes.json"  # the job may be re-analysed by others: freeze the strokes used here
    if not snap.exists():
        snap.write_text(json.dumps([{k: s[k] for k in ("id", "type", "frames", "ball_contact_frame")} for s in r["strokes"]]))
    strokes = json.loads(snap.read_text())
    fps, W, H = r["video"]["fps"], r["video"]["width"], r["video"]["height"]
    hand = r["subject"]["handedness"]
    cache = OUT / f"{tag}_racket.pkl"
    if cache.exists():
        rk = pickle.loads(cache.read_bytes())
    else:
        rk = RK.track_racket(job / "video.mp4", tr.kp2d, tr.score, fz["joints_cam"], fz["R_world"], fz["origin_cam"],
                             float(fz["focal"]), fps, W, H, strokes, hand=hand)
        cache.write_bytes(pickle.dumps(rk))
    mcache = OUT / f"{tag}_meas.pkl"
    meas = pickle.loads(mcache.read_bytes()) if mcache.exists() and "--fresh" not in sys.argv else None
    res = BL.blade_orientation(job / "video.mp4", rk, fz, strokes, fps, hand, pose=tr, keep_frames=True, measurements=meas)
    mcache.write_bytes(pickle.dumps(res.pop("measurements")))
    dbg = {sid: rec.pop("debug") for sid, rec in res["per_stroke"].items()}
    (OUT / f"{tag}_blade.json").write_text(json.dumps(res, indent=1, default=str))
    f = float(fz["focal"])
    Rw, org = fz["R_world"], fz["origin_cam"]

    cap = cv2.VideoCapture(str(job / "video.mp4"))
    tiles, frames_rows = [], []
    for s in strokes:
        sid = s["id"]
        rec, d = res["per_stroke"][sid], dbg[sid]
        rows = d["rows"]
        ts = [q["t"] for q in rows]
        bc = int(round(s["ball_contact_frame"]))
        for o in offsets:
            t = bc + o
            if t not in ts:
                continue
            i = ts.index(t)
            q = rows[i]
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, img = cap.read()
            if not ok:
                continue
            ctr = q["xy"] if np.isfinite(q["xy"]).all() else fz["joints_cam"][t, 0, :2] * 0 + [W / 2, H / 2]
            el = q["el"]
            if el is not None:
                ctr = el["center"]
            R = 110 if W > 1500 else 80
            x, y = int(np.clip(ctr[0], 0, W - 1)), int(np.clip(ctr[1], 0, H - 1))
            pad = cv2.copyMakeBorder(img, R, R, R, R, cv2.BORDER_CONSTANT)
            crop = np.ascontiguousarray(pad[y:y + 2 * R, x:x + 2 * R])
            raw = crop.copy()
            ang = rec["series"]["face_angle_deg"][i]
            unc = rec["series"]["face_angle_unc_deg"][i]
            good = rec["series"]["good"][i]
            if el is not None:
                c0 = el["center"] - [x - R, y - R]
                A = float(np.degrees(np.arctan2(el["major"][1], el["major"][0])))
                cv2.ellipse(crop, (c0, (2 * el["a"], 2 * el["b"]), A), (0, 255, 0) if good else (0, 140, 255), 1)
                n = rec["series"]["normal_cam"][i]
                if n is not None and n[0] is not None:
                    n = np.array(n)
                    Z = q["Z"]
                    P0 = np.array([(el["center"][0] - W / 2) * Z / f, (el["center"][1] - H / 2) * Z / f, Z])
                    P1 = P0 + 0.12 * n
                    p1 = f * P1[:2] / P1[2] + [W / 2, H / 2] - [x - R, y - R]
                    cv2.arrowedLine(crop, tuple(int(v) for v in c0), tuple(int(v) for v in p1), (255, 255, 0), 2, tipLength=0.2)
                    sgn = -1.0 if rec["hitting_face"] == "black" else 1.0
                    alt = sgn * d["cands"][i][1 - d["sel"][i]]
                    P3 = P0 + 0.12 * alt
                    p3 = f * P3[:2] / P3[2] + [W / 2, H / 2] - [x - R, y - R]
                    cv2.arrowedLine(crop, tuple(int(v) for v in c0), tuple(int(v) for v in p3), (0, 255, 255), 1, tipLength=0.2)
                    hx = d["hax"][i]
                    P2 = P0 - 0.12 * hx
                    p2 = f * P2[:2] / P2[2] + [W / 2, H / 2] - [x - R, y - R]
                    cv2.line(crop, tuple(int(v) for v in c0), tuple(int(v) for v in p2), (255, 0, 255), 1)
            lab = f"s{sid} {t} ({o:+d})"
            cv2.putText(crop, lab, (3, 14), 0, 0.45, (255, 255, 255), 1)
            if ang is not None:
                cv2.putText(crop, f"{ang:+.0f}+-{unc:.0f} {q['kind']}", (3, 2 * R - 6), 0, 0.45, (255, 255, 255), 1)
            tiles.append(np.hstack([raw, crop]))
            frames_rows.append({"stroke": sid, "t": t, "offset": o, "angle": ang, "unc": unc, "good": good,
                                "kind": q["kind"], "cls": None if ang is None else BL.classify(ang, unc or 10)[0],
                                "a": None if el is None else round(el["a"], 1), "b": None if el is None else round(el["b"], 1),
                                "r_px": q.get("r_px"), "streak": q.get("streak"), "margin": float(d["margin"][i]),
                                "b_corr": q.get("b_corr"), "rim": q.get("rim"),
                                "cx": None if el is None else float(el["center"][0]), "cy": None if el is None else float(el["center"][1]), "smear": q.get("smear_px"), "mu": np.round(d["mus"][i], 2).tolist()})
    (OUT / f"{tag}_frames.json").write_text(json.dumps(frames_rows, indent=0, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    per = 12
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        while len(chunk) % 3:
            chunk.append(np.zeros_like(chunk[0]))
        rows = [np.hstack(chunk[i:i + 3]) for i in range(0, len(chunk), 3)]
        cv2.imwrite(str(OUT / f"{tag}_sheet_{k // per:02d}.jpg"), np.vstack(rows))
    for sid, rec in res["per_stroke"].items():
        print(sid, rec["quality"], rec["hitting_face"], rec["face_angle_deg"], rec["face_angle_unc_deg"], rec["face_class"],
              rec["class_prob"], rec["n_good_frames"], rec["n_good_near_contact"])
    print({k: v for k, v in res.items() if k != "per_stroke"})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
