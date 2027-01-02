"""Print band-envelope events near labelled contacts (exploration)."""
import sys
import numpy as np
from scipy import signal
from common import A, audio, labels, f2t, stroke_peaks

clip = sys.argv[1] if len(sys.argv) > 1 else "6730"
x, sr = audio(clip)
y = A._bandpass(x.astype(float), sr)
hop = 24
e = np.sqrt(np.convolve(y * y, np.ones(48) / 48, mode="same")[::hop])
fr = sr / hop
bg = np.array([np.median(e[max(0, i - 1000):i + 1000]) for i in range(0, len(e), 100)])
bg = np.interp(np.arange(len(e)), np.arange(0, len(e), 100), bg)
db = 20 * np.log10(e / bg)
print("dB pct 50/90/99/99.9", np.percentile(db, [50, 90, 99, 99.9]))
pk, pr = signal.find_peaks(db, height=10, distance=int(0.05 * fr))
print("peaks >10dB", len(pk), " >15", (db[pk] > 15).sum(), " >20", (db[pk] > 20).sum(), " >25", (db[pk] > 25).sum())
lab = f2t(clip, labels().get(clip, []))
peaks = f2t(clip, stroke_peaks(clip))
for name, ts in (("label", lab), ("peak", peaks)):
    print("==", name)
    for t in ts:
        m = np.abs(pk / fr - t) < 0.15
        s = " ".join(f"{(p / fr - t) * 1000:+5.0f}ms/{db[p]:4.1f}dB" for p in pk[m])
        print(f"{t:7.3f}: {s}")
