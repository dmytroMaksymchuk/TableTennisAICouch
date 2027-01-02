"""Are racket hits separable from other clicks by spectrum/decay? Uses peak-hand-speed alignment
as the (weak) label: onset in [peak-60, peak+10] ms = hit; all other onsets = non-hit."""
import sys
import numpy as np
from common import A, audio, f2t, stroke_peaks

def table(clip):
    x, sr = audio(clip)
    ev = A.onsets(x, sr, classify=False)
    peaks = f2t(clip, stroke_peaks(clip))
    t = np.array([e["t"] for e in ev])
    hit = np.zeros(len(ev), bool); post = np.zeros(len(ev), bool); pre = np.zeros(len(ev), bool)
    for p in peaks:
        d = t - p
        m = (d > -0.06) & (d < 0.01)
        if m.any():
            hit[np.nonzero(m)[0][np.argmax([ev[i]["strength"] for i in np.nonzero(m)[0]])]] = True
        post |= (d > 0.04) & (d < 0.2)
        pre |= (d > -0.5) & (d < -0.08)
    post &= ~hit; pre &= ~hit
    other = ~(hit | post | pre)
    print(f"[{clip}] n={len(ev)} hit={hit.sum()} post(+40..200ms)={post.sum()} pre(-500..-80ms)={pre.sum()} other={other.sum()}")
    for k in ("strength", "centroid", "decay_ms", "lf_ratio", "peak"):
        v = np.array([e[k] for e in ev], float)
        f = lambda m: f"{np.nanmedian(v[m]):8.3g} [{np.nanpercentile(v[m],25):.3g},{np.nanpercentile(v[m],75):.3g}]" if m.any() else "-"
        print(f"  {k:9s} hit {f(hit)}  post {f(post)}  pre {f(pre)}  other {f(other)}")
    # 1-D separability (AUC) hit vs rest for each feature
    for k in ("strength", "centroid", "decay_ms", "lf_ratio", "peak"):
        v = np.array([e[k] for e in ev], float)
        a, b = v[hit], v[~hit]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        auc = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
        print(f"  AUC hit-vs-rest {k:9s} {auc:.2f}")
    return ev, hit

if __name__ == "__main__":
    for c in sys.argv[1:] or ["6730", "6731"]:
        table(c)
