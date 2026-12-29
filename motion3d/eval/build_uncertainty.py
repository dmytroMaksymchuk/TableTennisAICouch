"""Combine the synthetic error (study 1), real-clip repeatability (study 2) and the scale
sensitivity (study 3) into src/motion3d/uncertainty.json: {metric: {"abs": a, "rel": r}} (± 1 SD).

Rules (conservative, see ACCURACY.md):
- random part = synthetic robust SD (pooled, MotionBERT, all camera placements), but never more than
  the largest real stroke-to-stroke robust SD seen in either real clip (that already contains the real
  measurement noise plus real variation);
- plus the synthetic bias (it differs between camera placements, so it is treated as an error, not corrected);
- scale-dependent metrics (m, m/s, m/s²) get a relative term: height entered ±3 % and focal ±10 %
  (both measured as ~±2-3 % on the speeds), and for accelerations ±10 % from the filter-cutoff choice.
- speeds / accelerations / path / angular speeds are given purely relative (their error scales with the value).
"""

from __future__ import annotations

import json

import numpy as np

import common as C

syn = json.loads((C.OUT / "synth_summary.json").read_text())["groups"]["motionbert_nominal"]
real = [json.loads((C.OUT / "real" / f"{c}_summary.json").read_text())["repeatability"] for c in ("6730", "6731")]

RELATIVE = {"peak_hand_speed", "peak_hand_accel", "forward_path_length", "peak_pelvis_angvel", "peak_trunk_angvel"}
SCALE = {"contact_height", "contact_in_front", "contact_side", "com_shift_forward_swing", "com_drop"}
SCALE_REL = float(np.hypot(0.03, 0.02))

out = {}
for k in C.METRICS:
    s = syn[k]
    real_sd = max(r[k]["robust_sd"] for r in real if k in r)
    if k in RELATIVE:
        real_rel = max(r[k]["robust_sd"] / abs(r[k]["median"]) for r in real if k in r)
        rnd = min(s["rel_sd"], real_rel)
        extra = 0.10 if k == "peak_hand_accel" else 0.0
        rel = float(np.sqrt(rnd ** 2 + s["rel_bias"] ** 2 + SCALE_REL ** 2 + extra ** 2))
        out[k] = {"abs": 0.0, "rel": round(rel, 3)}
    else:
        rnd = min(s["robust_sd"], real_sd)
        a = float(np.hypot(rnd, s["bias"]))
        unit = C.ST.METRIC_INFO[k][1]
        nd = 3 if unit in ("m", "s") else 1
        out[k] = {"abs": round(a, nd), "rel": round(SCALE_REL, 3) if k in SCALE else 0.0}
    out[k]["note"] = f"synthetic robust SD {s['robust_sd']:.3g}, bias {s['bias']:.3g}; real stroke-to-stroke robust SD {real_sd:.3g}"

path = C.ROOT / "src" / "motion3d" / "uncertainty.json"
# keep entries this study does not measure (e.g. racket speed from eval/racket)
if path.exists():
    for k, v in json.loads(path.read_text()).items():
        out.setdefault(k, v)
path.write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k:28s} abs {v['abs']:<8} rel {v['rel']:<6} {v['note']}")
