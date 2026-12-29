"""Sanity check: image-plane (lower-bound) racket and hand speeds from raw detections, no filtering.
speed_2d = |uv(t+1) - uv(t-1)| / 2 * fps * Z_wrist / f  (metres/s parallel to the image plane only)."""
import json, sys
import numpy as np
sys.path.insert(0, "src")
from motion3d import skeleton as S
for tag, job in (("6731", "eval/work/6731"), ("6730", "data/jobs/demo6730")):
    tr = np.load(f"eval/racket/out/r{tag}_tracks.npz")
    rows = json.load(open(f"eval/racket/out/r{tag}_strokes.json"))["rows"]
    fz = np.load(f"eval/racket/out/fit_{tag}.npz"); P = fz["joints_cam"]; f = float(fz["focal"])
    r = json.load(open(f"{job}/result.json")); fps = r["video"]["fps"]
    uvh = f * P[..., :2] / P[..., 2:] + [960, 540]
    ih, iw = S.IDX["r_hand_mid"], S.IDX["r_wrist"]
    out = {o: [] for o in (-4, -3, -2, -1)}
    outh = {o: [] for o in out}
    for q in rows:
        if q["type"] != "forehand" or q["hand_peak"] < 7:
            continue
        sid = q["id"]; fr = tr[f"s{sid}_frames"]; xy = tr[f"s{sid}_xy"]; src = tr[f"s{sid}_src"]
        ci = int(np.flatnonzero(fr == q["contact"])[0])
        for o in out:
            i = ci + o
            if src[i - 1] == 0 and src[i + 1] == 0:
                t = fr[i]
                out[o].append(np.linalg.norm(xy[i + 1] - xy[i - 1]) / 2 * fps * P[t, iw, 2] / f)
                outh[o].append(np.linalg.norm(uvh[t + 1, ih] - uvh[t - 1, ih]) / 2 * fps * P[t, iw, 2] / f)
    for o in out:
        a, b = np.array(out[o]), np.array(outh[o])
        print(f"{tag} c{o:+d}: racket in-plane {np.median(a):5.1f} m/s (n={len(a)}, p10-p90 {np.percentile(a,10):.1f}-{np.percentile(a,90):.1f}),"
              f" hand in-plane {np.median(b):5.1f}")
