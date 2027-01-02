"""Rally splitting vs a reference on 6730 / 6731.

Reference ("truth") = in-play intervals from the pose strokes, minus swings visually checked to
have no ball (eval/ball README: 6730 s7 at frame ~757), grouped with gaps < 2.5 s, padded
0.5 s each side. Visually checked dead time (contact sheets): 6731 72-77 s = ball bouncing on
the racket / walking off; 6730 0-5 s and 39-45 s = people walking, no play.
Metrics: rally count, time IoU, start/end error of matched rallies.
"""
import json
import numpy as np
from common import A, audio, f2t, strokes, CLIPS

NO_BALL = {"6730": [757]}


def intervals_iou(a, b, dur, step=0.01):
    g = np.arange(0, dur, step)
    ma = np.zeros(len(g), bool); mb = np.zeros(len(g), bool)
    for s, e in a: ma |= (g >= s) & (g <= e)
    for s, e in b: mb |= (g >= s) & (g <= e)
    return (ma & mb).sum() / max(1, (ma | mb).sum())

for clip in ("6730", "6731"):
    x, sr = audio(clip)
    dur = len(x) / sr
    ev = A.onsets(x, sr)
    hits = [e["t"] for e in ev if e["kind"] == "hit"]
    st = strokes(clip)
    peaks = f2t(clip, [s["frames"]["contact"] for s in st])
    ct = A.contact_times(ev, [(p, 0.15) for p in peaks])
    frames = np.array([s["frames"]["contact"] for s in st])
    keep = ~np.isin(np.round(frames), [f + d for f in NO_BALL.get(clip, []) for d in range(-3, 4)])
    ball = np.sort(peaks[keep])  # 6730 s0 = lone warm-up swing, dropped by len>=2
    groups = np.split(ball, np.nonzero(np.diff(ball) > 2.5)[0] + 1)
    ref = [(g[0] - 0.5, g[-1] + 0.5) for g in groups if len(g) >= 2]
    r = json.loads(open(CLIPS[clip]["result"]).read())
    hs = np.array(r["series"]["hand_speed"], float)
    fps = r["video"]["fps"]
    # series are indexed by frame; put them on the original clock via frame pts
    t_frames = f2t(clip, np.arange(len(hs)))
    act_fps = (len(hs) - 1) / (t_frames[-1] - t_frames[0])
    print(f"[{clip}] reference rallies: " + "  ".join(f"[{s:.1f}-{e:.1f}]" for s, e in ref))
    for name, kw in (("audio only", {}), ("audio + hand speed", {"pose_activity": hs, "activity_fps": act_fps})):
        ra = A.rallies(hits, dur, **kw)
        iv = [(q["start"], q["end"]) for q in ra]
        iou = intervals_iou(iv, ref, dur)
        errs = []
        for s, e in ref:
            ov = [(qs, qe) for qs, qe in iv if qe > s and qs < e]
            if ov:
                errs += [abs(ov[0][0] - s), abs(ov[-1][1] - e)]
        print(f"  {name:20s} n={len(ra)} IoU={iou:.2f} boundary err median {np.median(errs):.2f}s max {max(errs):.2f}s : "
              + "  ".join(f"[{q['start']:.1f}-{q['end']:.1f} n={q['n_hits']}]" for q in ra))
