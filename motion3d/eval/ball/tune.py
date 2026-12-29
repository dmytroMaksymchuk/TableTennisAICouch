"""Small parameter sweep of contact_from_ball against hand-labelled contact times (visual checks)."""
import itertools, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyse import load_clip
from contact import contact_from_ball

LAB = json.loads((HERE / "labels.json").read_text())
cache = {}
def run(**kw):
    errs, conf, offs = [], [], []
    for clip in sorted({k.split(":")[0] for k in LAB}):
        if clip not in cache:
            cache[clip] = load_clip(clip)
        res, fps, xy, ok, h = cache[clip]
        for s in res["strokes"]:
            r = contact_from_ball(xy, ok, h, s["frames"]["contact"], fps, **kw)
            key = f"{clip}:{s['id']}"
            if r and r["conf"] >= 0.5:
                offs.append(r["t"] - s["frames"]["contact"])
                if key in LAB:
                    errs.append(r["t"] - LAB[key])
    e = np.array(errs)
    return len(offs), len(e), np.round(e, 1).tolist() if len(e) < 20 else None, (np.abs(e).mean() if len(e) else np.nan), (np.abs(e).max() if len(e) else np.nan)

if __name__ == "__main__":
    W = tuple(np.round(np.linspace(-0.12, 0.06, 10), 3))
    for gap, trunc, warps in itertools.product([0, 0.6, 1.1], [35, 50], [(0.0,), W]):
        print(gap, trunc, len(warps), run(gap=gap, trunc=trunc, warps=warps))
