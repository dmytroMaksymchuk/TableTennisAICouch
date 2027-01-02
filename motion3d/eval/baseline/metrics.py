"""Quality metrics for a finished job: jitter (overall, occluded vs visible), foot slide, bone stability.

Usage: python eval/baseline/metrics.py data/jobs/<id> [more jobs...]  -> prints a table, writes JSON next to this file.
Jitter = RMS of (position - zero-phase 6 Hz low-pass) in mm; occluded = 2D keypoint score < 0.5.
Foot slide = median horizontal speed (m/s) of heel/toe points while the foot is planted
(within 3 cm of that foot's low height for the clip and the point's vertical speed < 0.15 m/s).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

GROUPS = {
    "feet": ["l_ankle", "r_ankle", "l_bigtoe", "r_bigtoe", "l_heel", "r_heel"],
    "knees": ["l_knee", "r_knee"],
    "hips": ["l_hip", "r_hip"],
    "shoulders": ["l_shoulder", "r_shoulder"],
    "arms": ["l_elbow", "r_elbow", "l_wrist", "r_wrist"],
    "head": ["nose", "l_ear", "r_ear"],
}


def evaluate(job: Path) -> dict:
    r = json.loads((job / "result.json").read_text())
    names = r["skeleton"]["joints"]; idx = {n: i for i, n in enumerate(names)}
    fps = float(r["video"]["fps"])
    P = np.array(r["pose3d"], float)  # T,J,3 world (y up), metres
    S = np.array([[k[2] if k else 0 for k in f] for f in r["pose2d"]], float)  # T,J score
    valid = np.array(r["frames"]["valid"], bool)
    b, a = butter(2, 6.0 / (fps / 2))
    low = filtfilt(b, a, P, axis=0)
    hf = np.linalg.norm(P - low, axis=-1) * 1000  # T,J mm
    out = {"job": job.name, "fps": round(fps, 1), "frames": int(len(P))}
    vis = S >= 0.5
    for g, js in GROUPS.items():
        ii = [idx[j] for j in js]
        h, v = hf[valid][:, ii], vis[valid][:, ii]
        out[f"jit_{g}"] = round(float(np.sqrt(np.mean(h ** 2))), 1)
        out[f"jit_{g}_occ"] = round(float(np.sqrt(np.mean(h[~v] ** 2))), 1) if (~v).sum() > 20 else None
        out[f"occ_frac_{g}"] = round(float((~v).mean()), 3)
    allj = [idx[j] for js in GROUPS.values() for j in js]
    h, v = hf[valid][:, allj], vis[valid][:, allj]
    out["jit_all"] = round(float(np.sqrt(np.mean(h ** 2))), 1)
    out["jit_all_vis"] = round(float(np.sqrt(np.mean(h[v] ** 2))), 1)
    out["jit_all_occ"] = round(float(np.sqrt(np.mean(h[~v] ** 2))), 1) if (~v).sum() > 20 else None
    # foot slide
    slides = []
    for side in "lr":
        pts = [idx[f"{side}_heel"], idx[f"{side}_bigtoe"]]
        F = low[:, pts]  # smoothed positions for the planted test
        y = F[..., 1]; ylow = np.percentile(y[valid], 10, axis=0)
        vel = np.gradient(P[:, pts], axis=0) * fps
        vy = np.gradient(F[..., 1], axis=0) * fps
        planted = (y < ylow + 0.03) & (np.abs(vy) < 0.15) & valid[:, None]
        hs = np.linalg.norm(vel[..., [0, 2]], axis=-1)
        slides.append(hs[planted])
    s = np.concatenate(slides)
    out["foot_slide_ms"] = round(float(np.median(s)), 3) if len(s) else None
    out["planted_frac"] = round(float(len(s) / (4 * valid.sum())), 3)
    bl = []
    for a_, b_ in r["skeleton"]["bones"]:
        L = np.linalg.norm(P[valid, idx[a_] if isinstance(a_, str) else a_] - P[valid, idx[b_] if isinstance(b_, str) else b_], axis=-1)
        bl.append(L.std() / max(L.mean(), 1e-6))
    out["bone_cv"] = round(float(np.mean(bl)), 4)
    out["reproj_px"] = r["quality"].get("reprojection_px")
    return out


if __name__ == "__main__":
    rows = [evaluate(Path(p)) for p in sys.argv[1:]]
    keys = ["job", "jit_all", "jit_all_vis", "jit_all_occ", "jit_feet", "jit_feet_occ", "jit_arms", "jit_arms_occ",
            "occ_frac_feet", "occ_frac_arms", "foot_slide_ms", "planted_frac", "bone_cv", "reproj_px"]
    print(" | ".join(keys))
    for r_ in rows:
        print(" | ".join(str(r_.get(k)) for k in keys))
    tag = Path(sys.argv[0]).with_name("last.json")
    tag.write_text(json.dumps(rows, indent=1))
