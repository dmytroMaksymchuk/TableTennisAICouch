"""Hit vs bounce separability: 'hit' = loudest onset in [peak-60, peak+10] ms; 'bounce' = onsets
40-200 ms after a hit or 80-500 ms before it (the ball lands on each half once per stroke in a
drill). Reports AUC of spectral features and the accuracy of audio.classify_kinds on that split,
also with loudness removed (spectrum only), to see what is separable."""
import sys
import numpy as np
from common import A, audio, f2t, stroke_peaks
from features import table

def auc(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()

allh, allb = [], []
for clip in sys.argv[1:] or ["6730", "6731"]:
    ev, hit = table(clip)
    t = np.array([e["t"] for e in ev]); th = t[hit]
    bnc = np.zeros(len(ev), bool)
    for h in th:
        d = t - h
        bnc |= ((d > 0.04) & (d < 0.2)) | ((d > -0.5) & (d < -0.08))
    bnc &= ~hit
    F = lambda k: np.array([e[k] for e in ev], float)
    print(f"  hit={hit.sum()} bounce-candidates={bnc.sum()}")
    for k in ("centroid", "lf_ratio", "decay_ms", "strength"):
        print(f"  AUC hit>bounce {k:9s} {auc(F(k)[hit], F(k)[bnc]):.2f}")
    A.classify_kinds(ev)
    kinds = np.array([e["kind"] for e in ev])
    print("  classify_kinds on hits:", dict(zip(*np.unique(kinds[hit], return_counts=True))),
          " on bounce-cands:", dict(zip(*np.unique(kinds[bnc], return_counts=True))))
