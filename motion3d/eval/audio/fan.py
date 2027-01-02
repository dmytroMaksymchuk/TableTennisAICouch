"""Fan Zhendong multiball (YouTube, 60 fps): audio contacts vs peak hand speed; no hand labels.
Audio from data/pros/yt/WsbezFVXePs.mp4 (first 59.5 s = the job's video.mp4, which has no audio)."""
import json
import numpy as np
from common import A, ROOT

src = ROOT / "data/pros/yt/WsbezFVXePs.mp4"
job = ROOT / "data/jobs/20270101T232722-82f30c/result.json"
r = json.loads(job.read_text())
fps = r["video"]["fps"]
x, sr = A.load_audio(src, duration=59.5)
ev = A.onsets(x, sr)
kinds = {k: sum(e["kind"] == k for e in ev) for k in ("hit", "bounce", "other", "click")}
peaks = np.array([s["frames"]["contact"] for s in r["strokes"]]) / fps
print(f"fps {fps:.3f}  audio {len(x)/sr:.1f}s  onsets {len(ev)} {kinds}  strokes {len(peaks)}")
ct = A.contact_times(ev, [(p, 0.15) for p in peaks])
d = np.array([c["dt_to_peak_ms"] for c in ct if c])
print(f"with audio contact {len(d)}/{len(peaks)}; audio - peak: median {np.median(d):+.1f} ms, IQR "
      f"{np.percentile(d,25):+.1f}..{np.percentile(d,75):+.1f}, SD {d.std():.1f}")
hits = [e["t"] for e in ev if e["kind"] == "hit"]
print("av_offset(hits, peak-25ms):", A.av_offset(hits, peaks - 0.025))
ra = A.rallies([e["t"] for e in ev], len(x) / sr)
print("rallies (all clicks):", [(round(q["start"], 1), round(q["end"], 1), q["n_hits"]) for q in ra])
gaps = np.diff(np.sort(peaks))
print("stroke gaps: median %.2f s, max %.2f s" % (np.median(gaps), gaps.max()))
