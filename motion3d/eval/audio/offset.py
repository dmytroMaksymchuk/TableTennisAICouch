"""A/V offset without labels, then contact error vs hand labels after applying it.

Visual events (video clock) tried as the reference for av_offset:
  ball : ball-trajectory contact fits from eval/ball (conf >= 0.5), independent of audio;
  peak : peak hand speed - 25 ms (the current heuristic).
Truth for comparison: the offset implied by the hand labels (median audio - label).
"""
import json, sys
import numpy as np
from common import A, ROOT, audio, labels, f2t, stroke_peaks

ball = json.loads((ROOT / "eval/ball/out/contacts_ball.json").read_text())

def run(clip):
    x, sr = audio(clip)
    ev = A.onsets(x, sr)
    peaks = f2t(clip, stroke_peaks(clip))
    hits = [e["t"] for e in ev if e["kind"] == "hit"]
    vis_ball = f2t(clip, [b["t"] for b in ball if b["clip"] == clip and b.get("conf", 0) >= 0.5])
    lab_f = labels().get(clip, [])
    lab = f2t(clip, lab_f)
    ct0 = A.contact_times(ev, [(p, 0.15) for p in peaks])
    # label-implied offset
    d_lab = []
    for lf, lt in zip(lab_f, lab):
        j = int(np.argmin(np.abs(f2t(clip, stroke_peaks(clip)) - lt)))
        if ct0[j] is not None:
            d_lab.append(ct0[j]["t_audio"] - lt)
    true_off = float(np.median(d_lab))
    print(f"[{clip}] label-implied offset {true_off*1000:+.1f} ms  (n={len(d_lab)})")
    for name, vis in (("ball", vis_ball), ("peak-25ms", peaks - 0.025)):
        r = A.av_offset(hits, vis)
        ct = A.contact_times(ev, [(p, 0.15) for p in peaks], offset=r["offset"])
        err = []
        for lf, lt in zip(lab_f, lab):
            j = int(np.argmin(np.abs(peaks - lt)))
            if ct[j] is not None:
                err.append((ct[j]["t"] - lt) * 1000)
        err = np.array(err)
        print(f"  ref={name:9s} n_vis={len(vis):2d} offset {r['offset']*1000:+6.1f} ms conf {r['confidence']:.2f} "
              f"matched {r['n_matched']}/{r['n_visual']} resid {r['residual_ms']:.1f} ms | contact - label: "
              f"MAE {np.abs(err).mean():.1f} ms, mean {err.mean():+.1f}, SD {err.std():.1f}, max {np.abs(err).max():.1f} (n={len(err)})")
    base = np.array([(peaks[int(np.argmin(np.abs(peaks - lt)))] - 0.025 - lt) * 1000 for lt in lab])
    print(f"  baseline peak-25ms - label: MAE {np.abs(base).mean():.1f} ms, mean {base.mean():+.1f}, SD {base.std():.1f}, max {np.abs(base).max():.1f}")

if __name__ == "__main__":
    for c in sys.argv[1:] or ["6730", "6731"]:
        run(c)
