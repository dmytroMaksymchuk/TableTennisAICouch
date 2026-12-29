"""Summary numbers: per-stroke racket vs hand speed, mean speed profiles around contact (text; no matplotlib in the venv)."""
import json
import numpy as np
for tag in ("6731", "6730"):
    tr = np.load(f"eval/racket/out/r{tag}_tracks.npz")
    rows = [q for q in json.load(open(f"eval/racket/out/r{tag}_strokes.json"))["rows"] if q["type"] == "forehand" and q["hand_peak"] > 7]
    hp = np.array([q["hand_peak"] for q in rows]); rp = np.array([q["racket_peak"] for q in rows])
    det = np.array([q["det_pm5"] for q in rows]); pre = np.array([q["det_pre"] for q in rows])
    print(f"{tag}: n={len(rows)} corr(racket,hand)={np.corrcoef(rp, hp)[0,1]:.2f} racket peak p10/p50/p90 = "
          f"{np.percentile(rp,10):.1f}/{np.median(rp):.1f}/{np.percentile(rp,90):.1f}  det+-5 {det.mean():.2f} det[-5,0] {pre.mean():.2f} "
          f"strokes with all of c-5..c detected {np.mean(pre == 1):.2f}")
    prof = {k: [] for k in ("sp", "hs", "spm")}
    for q in rows:
        fr = tr[f"s{q['id']}_frames"]; ci = int(np.flatnonzero(fr == q["contact"])[0])
        if ci >= 20 and ci + 10 < len(fr):
            for k in prof:
                prof[k].append(tr[f"s{q['id']}_{k}"][ci - 20:ci + 11])
    print("  frame offset      " + " ".join(f"{o:5d}" for o in range(-8, 6)))
    for k, lab in (("sp", "racket head"), ("hs", "hand (pipeline)"), ("spm", "forearm model")):
        m = np.mean(prof[k], 0)[12:26]
        print(f"  {lab:17s} " + " ".join(f"{v:5.1f}" for v in m))
