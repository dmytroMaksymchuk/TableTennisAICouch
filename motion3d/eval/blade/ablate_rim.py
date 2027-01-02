"""Ablation: contact face class with and without the rim cue (and rim-only), from cached measurements.
Usage: python eval/blade/ablate_rim.py <job_dir> <fit_npz> <tag>"""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from motion3d import blade as BL
from motion3d.pose import PoseTrack
OUT = Path(__file__).resolve().parent / "out"
job, fz, tag = Path(sys.argv[1]), dict(np.load(sys.argv[2])), sys.argv[3]
r = json.loads((job / "result.json").read_text())
strokes = json.loads((OUT / f"{tag}_strokes.json").read_text())
rk = pickle.loads((OUT / f"{tag}_racket.pkl").read_bytes())
tr = PoseTrack.load(job / "pose.npz")
for name, wf, wr in (("forearm+rim", 1.0, 1.5), ("forearm only", 1.0, 0.0), ("rim only", 0.0, 1.5)):
    BL.W_FOREARM, BL.W_RIM = wf, wr
    meas = pickle.loads((OUT / f"{tag}_meas.pkl").read_bytes())
    res = BL.blade_orientation(job / "video.mp4", rk, fz, strokes, r["video"]["fps"], r["subject"]["handedness"],
                               pose=tr, measurements=meas)
    cls = [v["face_class"] for v in res["per_stroke"].values() if v["face_class"]]
    angs = [v["face_angle_deg"] for v in res["per_stroke"].values() if v["face_angle_deg"] is not None]
    print(f"{name:13s}: " + ", ".join(f"{c}={cls.count(c)}" for c in BL.CLASSES),
          f"median {np.median(angs):+.0f} deg, IQR {np.percentile(angs,25):+.0f}..{np.percentile(angs,75):+.0f}")
