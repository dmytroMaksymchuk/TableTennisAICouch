"""Tracker hit events vs the pipeline's stroke contacts (result.json strokes[].frames.contact = peak hand speed;
ball contact is ~1.5 frames earlier at 60 fps, see eval/ball/README.md).

    .venv\\Scripts\\python.exe eval/balltrack/eval_hits.py dima fzd ottg
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CLIPS  # noqa


def check(name, tol_s=0.1):
    res = json.loads((HERE / f"out/{name}.json").read_text())
    rj = json.loads((CLIPS[name] / "result.json").read_text(encoding="utf-8"))
    fps = res["meta"]["fps"]
    tol = tol_s * fps
    strokes = [s["frames"]["contact"] for s in rj["strokes"]]
    hits = [e for e in res["events"] if e["type"] == "hit" and e.get("by") == "player"]
    matched = [min((abs(h["frame"] - c), h["frame"] - c) for h in hits) if hits else (1e9, 0) for c in strokes]
    found = [m for m in matched if m[0] <= tol]
    hit_ok = sum(any(abs(h["frame"] - c) <= tol for c in strokes) for h in hits)
    off = sorted(m[1] for m in found)
    out = {"clip": name, "strokes": len(strokes), "strokes_with_hit": len(found), "hits": len(hits),
           "hits_at_a_stroke": hit_ok,
           "median_offset_frames": off[len(off) // 2] if off else None,
           "two_sided": sum(1 for h in hits if h["segment_in"] is not None and h["segment_out"] is not None)}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    for nm in sys.argv[1:] or list(CLIPS):
        check(nm)
