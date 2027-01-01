"""Scale-bias experiment: why does the fit place the player ~20 % further than the table-calibrated floor?

usage: python eval/scale/run.py   (needs eval/table calibration code; writes eval/scale/out/results.json)
Subject height known: 1.75 m. Reference depth = planted feet on the calibrated floor (camera height from
the table, up vector from room verticals), which measures the standing height as 1.73 / 1.67 m.
"""
from __future__ import annotations
import json, sys, logging, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "table")); sys.path.insert(0, str(HERE.parent))
import run as TR  # eval/table/run.py
from motion3d import fit as FT, skeleton as S
from motion3d.pose import PoseTrack
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
H = 1.75
ORIG_FR = dict(S.HEIGHT_FRACTION); ORIG_CHAIN = S.STATURE_CHAIN_FRACTION

def residuals(fr, tr):
    cw, ch = tr.width / 2, tr.height / 2
    I = S.IDX; C = fr.joints_cam; kp = fr.kp2d; v = fr.valid.astype(bool); f = fr.focal_px
    proj = C[..., :2] / C[..., 2:3] * f + np.array([cw, ch])
    out = {}
    for n in ("l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_ankle", "r_ankle", "l_heel", "r_heel", "nose"):
        out[n] = round(float(np.median((proj[:, I[n], 1] - kp[:, I[n], 1])[v])), 1)
    return out

def run_variant(tr, cal, name, fracs=None, chain=None, **kw):
    S.HEIGHT_FRACTION.clear(); S.HEIGHT_FRACTION.update(ORIG_FR | (fracs or {}))
    S.STATURE_CHAIN_FRACTION = chain if chain is not None else ORIG_CHAIN
    try:
        fr = FT.fit(tr, height_m=H, focal_px=cal.focal_px, **kw)
    finally:
        S.HEIGHT_FRACTION.clear(); S.HEIGHT_FRACTION.update(ORIG_FR); S.STATURE_CHAIN_FRACTION = ORIG_CHAIN
    d = dict(cam=fr.joints_cam, kp2d=fr.kp2d, score=fr.score, valid=fr.valid, fps=np.array(tr.fps),
             origin=fr.origin_cam, R=fr.R_world)
    sc = TR.scale_check(d, cal, 0.03, H)
    b = fr.bone_lengths
    return dict(name=name, reproj_px=round(fr.reproj_px, 2), depth_ratio=round(sc["depth_ratio_median"], 3),
                fit_feet_depth=round(sc["fitted_feet_depth_median_m"], 2), floor_feet_depth=round(sc["floor_feet_depth_median_m"], 2),
                bones={k: round(b[k], 3) for k in ("l_thigh", "l_shank", "l_torso", "hip_width", "shoulder_width", "l_upper_arm", "l_forearm")},
                dy_fit_minus_kp=residuals(fr, tr))

def main():
    res = {}
    for clip in ("6730", "6731"):
        tr = PoseTrack.load(TR.CLIPS[clip] / "pose.npz")
        cb = TR.calibrate(clip, tr, 20)
        cal = cb["cal_0"]  # default focal, calibrated up + camera height
        # keypoint-convention fractions measured from upright frames of 6730 (pixel ratios x floor-measured stature)
        kpfr = dict(thigh=0.233, shank=0.219, torso=0.298)
        V = [
            ("base_smoothed", {}),
            ("kp_fractions", dict(fracs=kpfr, chain=0.750)),
            ("kp_fractions_wdepth1", dict(fracs=kpfr, chain=0.750, w_depth=1.0)),
        ]
        res[clip] = [run_variant(tr, cal, n, **kw) for n, kw in V]
        for r in res[clip]:
            print(clip, json.dumps(r), flush=True)
    (OUT / "results_v2.json").write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
