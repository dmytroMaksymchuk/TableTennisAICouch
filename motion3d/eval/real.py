"""Studies 2 + 3 on real clips: stroke-to-stroke repeatability and sensitivity to focal length,
subject height and filter cutoff. Fits are cached in eval/out/real/<clip>_<variant>.npz.

usage: python eval/real.py <job_dir> [height_m]
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

from motion3d import fit as FT
from motion3d.pose import PoseTrack

import common as C

OUTD = C.OUT / "real"
OUTD.mkdir(parents=True, exist_ok=True)


def get_fit(job: Path, name: str, height: float, focal_mult: float = 1.0, depth_source: str = "motionbert") -> dict:
    p = OUTD / f"{job.name}_{name}.npz"
    if p.exists():
        d = np.load(p)
        return {k: d[k] for k in d}
    tr = PoseTrack.load(job / "pose.npz")
    f0 = FT.default_focal(tr.width, tr.height)
    fr = FT.fit(tr, height_m=height, focal_px=f0 * focal_mult, depth_source=depth_source)
    d = dict(P=fr.joints_world, cam=fr.joints_cam, valid=fr.valid, R=fr.R_world, fps=np.array(tr.fps),
             reproj=np.array(fr.reproj_px), dscale=np.array(fr.depth_scale))
    np.savez_compressed(p, **d)
    return d


def stats(strokes: list[dict], typ: str = "forehand") -> dict:
    ss = [s for s in strokes if s["type"] == typ]
    out = {}
    for k in C.METRICS:
        v = np.array([s["metrics"][k] for s in ss], float)
        v = v[np.isfinite(v)]
        if len(v) < 3:
            continue
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        out[k] = dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)), median=float(med), robust_sd=float(mad),
                      cv=float(v.std(ddof=1) / abs(v.mean())) if abs(v.mean()) > 1e-6 else None)
    return out


def compare(base: list[dict], var: list[dict]) -> dict:
    pairs = C.match_strokes(base, var)
    out = {}
    for k in C.METRICS:
        d = np.array([var[j]["metrics"][k] - base[i]["metrics"][k] for i, j in pairs], float)
        b = np.array([base[i]["metrics"][k] for i, _ in pairs], float)
        ok = np.isfinite(d)
        if ok.sum() < 2:
            continue
        out[k] = dict(mean_shift=float(d[ok].mean()), sd_diff=float(d[ok].std(ddof=1)),
                      rel_shift=float(d[ok].mean() / abs(b[ok].mean())) if abs(b[ok].mean()) > 1e-6 else None)
    return dict(n_base=len(base), n_var=len(var), n_match=len(pairs), metrics=out)


def main(job: Path, height: float) -> None:
    res = {}
    base = get_fit(job, "base", height)
    fps = float(base["fps"])
    A = C.analyse_P(base["P"], fps, base["valid"])
    hand = A["hand"]
    res["hand"] = hand
    res["n_strokes"] = len(A["strokes"])
    res["types"] = {t: sum(s["type"] == t for s in A["strokes"]) for t in ("forehand", "backhand", "unknown")}
    res["repeatability"] = stats(A["strokes"])
    res["contacts"] = [(s["frames"]["contact"], s["type"], round(s["conf"], 2)) for s in A["strokes"]]
    res["dscale"] = float(base["dscale"])

    # physical check: forward-swing hand direction in the camera frame (x right, y down, z away)
    from motion3d import kinematics as K
    from motion3d import skeleton as S
    Pc = K.lowpass(base["cam"], fps, 12)
    hm = S.IDX[("r" if hand == "right" else "l") + "_hand_mid"]
    V = K.derivative(Pc[:, hm], fps)
    dirs = []
    for s in A["strokes"]:
        if s["type"] != "forehand":
            continue
        c = s["frames"]["contact"]
        v = V[c].copy()
        v[1] = 0
        dirs.append(np.degrees(np.arctan2(v[2], v[0])))  # 0 = moving to image right, 90 = away from camera
    res["fh_swing_dir_cam_deg"] = dict(median=float(np.median(dirs)), sd=float(np.std(dirs))) if dirs else None
    Rw = base["R"]
    f = Rw[2].copy()
    f[1] = 0
    res["facing_dir_cam_deg"] = float(np.degrees(np.arctan2(f[2], f[0])))

    variants = {
        "focal_-15": dict(height=height, focal_mult=0.85),
        "focal_+15": dict(height=height, focal_mult=1.15),
        "height_-5cm": dict(height=height - 0.05),
        "height_+5cm": dict(height=height + 0.05),
        "depth_rtmw3d": dict(height=height, depth_source="rtmw3d"),
    }
    res["sensitivity"] = {}
    for name, kw in variants.items():
        d = get_fit(job, name, kw["height"], kw.get("focal_mult", 1.0), kw.get("depth_source", "motionbert"))
        Av = C.analyse_P(d["P"], fps, d["valid"], hand)
        res["sensitivity"][name] = compare(A["strokes"], Av["strokes"])
        res["sensitivity"][name]["mpjpe_rootrel_vs_base"] = float(np.linalg.norm(
            (d["P"] - 0.5 * (d["P"][:, 9:10] + d["P"][:, 10:11])) - (base["P"] - 0.5 * (base["P"][:, 9:10] + base["P"][:, 10:11])),
            axis=-1)[base["valid"]].mean())
    for cut in (8.0, 16.0):
        Av = C.analyse_P(base["P"], fps, base["valid"], hand, cutoff_hz=cut)
        res["sensitivity"][f"cutoff_{cut:g}Hz"] = compare(A["strokes"], Av["strokes"])
    (OUTD / f"{job.name}_summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("hand", "n_strokes", "types", "fh_swing_dir_cam_deg", "facing_dir_cam_deg", "dscale")}))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1.80)
