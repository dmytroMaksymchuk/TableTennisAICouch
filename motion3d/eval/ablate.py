"""Ablations of fit.fit options on the synthetic camera test.

usage: python eval/ablate.py VARIANT [VARIANT ...]   (variants defined below); results in out/ablate/<variant>.json
"""
from __future__ import annotations

import functools
import json
import logging
import sys

import numpy as np

import common as C
import synth
from motion3d import fit as FT

VARIANTS = {
    "base": {},
    "fixed_dscale": {"learn_depth_scale": False},
    "depth3": {"w_depth": 3.0},
    "smooth_low": {"w_smooth": 0.1, "w_pz": 0.1},
    "fixed_depth3": {"learn_depth_scale": False, "w_depth": 3.0},
    "floor_level": {"floor": "level"},
    "fd3_level": {"learn_depth_scale": False, "w_depth": 3.0, "floor": "level"},
    "fd3_blend": {"learn_depth_scale": False, "w_depth": 3.0, "floor": "blend"},
}
CAMS = [(0, 4.5), (45, 4.5), (90, 4.5), (45, 3.0)]
KEYS = ["peak_hand_speed", "elbow_angle_contact", "trunk_rotation", "pelvis_rotation", "contact_height",
        "knee_flexion_backswing", "t_pelvis_peak", "t_trunk_peak", "peak_trunk_angvel", "peak_hand_accel"]
OUT = C.OUT / "ablate"
OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    orig = FT.fit
    for name in sys.argv[1:]:
        kw = VARIANTS[name]
        FT.fit = functools.partial(orig, **kw)
        synth.OUTD = OUT / name
        synth.OUTD.mkdir(parents=True, exist_ok=True)
        res = [synth.run(dict(name=f"az{az}_d{d:g}", src="motionbert", az=az, dist=d), 1500) for az, d in CAMS]
        summ = {"variant": name, "kw": kw,
                "rootrel": float(np.mean([r["err"]["mpjpe_rootrel"] for r in res])),
                "depth": float(np.mean([r["err"]["rmse_rootrel_cam_depth"] for r in res])),
                "world": float(np.mean([r["err"]["mpjpe_world"] for r in res])),
                "up_err": float(np.mean([r["up_err_deg"] for r in res])),
                "dscale": float(np.mean([r["depth_scale"] for r in res])),
                "match": f"{sum(r['n_match'] for r in res)}/{sum(r['n_gt'] for r in res)}",
                "speed_ratio": float(np.mean([r["hand_speed_ratio"] for r in res]))}
        for k in KEYS:
            e = np.array([row["est"][k] - row["gt"][k] for r in res for row in r["rows"]], float)
            e = e[np.isfinite(e)]
            summ[k] = [round(float(np.median(e)), 2), round(float(1.4826 * np.median(np.abs(e - np.median(e)))), 2)]
        (OUT / f"{name}.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ), flush=True)
