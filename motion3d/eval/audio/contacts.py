"""Audio contact timing vs hand-labelled visual contacts and vs peak hand speed.

usage: python eval/audio/contacts.py [6730 6731]
Writes out/contacts_<clip>.json.
"""
import json, sys
import numpy as np
from common import A, OUT, audio, labels, f2t, stroke_peaks

def run(clip):
    x, sr = audio(clip)
    ev = A.onsets(x, sr)
    peaks_f = stroke_peaks(clip)
    peaks = f2t(clip, peaks_f)
    fps = 1 / np.median(np.diff(f2t(clip, np.arange(100))))
    ct = A.contact_times(ev, [(p, 0.15) for p in peaks])
    lab_f = np.array(labels().get(clip, []))
    lab = f2t(clip, lab_f)
    rows = []
    for pf, p, c in zip(peaks_f, peaks, ct):
        rows.append({"peak_frame": float(pf), "peak_t": float(p),
                     "audio_t": None if c is None else c["t"],
                     "conf": None if c is None else c["confidence"],
                     "strength_db": None if c is None else c["strength"]})
    got = np.array([r["audio_t"] is not None for r in rows])
    dpk = np.array([(r["audio_t"] - r["peak_t"]) * 1000 for r in rows if r["audio_t"] is not None])
    print(f"[{clip}] onsets={len(ev)}  strokes={len(rows)}  with audio contact={got.sum()}")
    print(f"  audio - peak: mean {dpk.mean():+.1f} ms  median {np.median(dpk):+.1f}  SD {dpk.std():.1f}  "
          f"(= {dpk.mean() / 1000 * fps:+.2f} frames)")
    # label comparison: match each label to nearest stroke
    res = []
    for lf, lt in zip(lab_f, lab):
        j = int(np.argmin(np.abs(peaks_f - lf)))
        if abs(peaks_f[j] - lf) > 6 or rows[j]["audio_t"] is None:
            res.append((lf, None, peaks[j] - lt)); continue
        res.append((lf, rows[j]["audio_t"] - lt, peaks[j] - lt))
    d = np.array([r[1] for r in res if r[1] is not None]) * 1000
    dp = np.array([r[2] for r in res]) * 1000
    if len(d):
        print(f"  labels={len(lab)} matched={len(d)}  audio - label: mean {d.mean():+.1f} ms  SD {d.std():.1f}  "
              f"MAE(after removing mean) {np.abs(d - d.mean()).mean():.1f}  range {d.min():+.1f}..{d.max():+.1f}")
        print(f"  (peak - label: mean {dp.mean():+.1f} SD {dp.std():.1f};  peak-25ms - label MAE "
              f"{np.abs(dp - 25).mean():.1f} ms)")
        for lf, a, p in res:
            print(f"    label f{lf:7.1f}: audio-label {'   n/a' if a is None else f'{a*1000:+6.1f}'} ms   peak-label {p*1000:+6.1f} ms")
    OUT.mkdir(exist_ok=True)
    (OUT / f"contacts_{clip}.json").write_text(json.dumps({"strokes": rows, "onsets": ev}, indent=1))
    return d, dpk

if __name__ == "__main__":
    for c in sys.argv[1:] or ["6730", "6731"]:
        run(c)
