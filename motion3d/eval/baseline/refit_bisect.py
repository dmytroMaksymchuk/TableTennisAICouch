"""Re-run the pipeline from a job's cached pose.npz with extra fit options and print quality metrics.

usage: python eval/baseline/refit.py <variant_name> '<json fit kwargs>' job_dir [job_dir ...]
Writes work/exp/<variant>/<job>/result.json (racket stage off for speed).
"""
import functools, json, shutil, sys, logging
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import os; sys.path.insert(0, str(HERE)); sys.path.insert(0, os.environ["BISECT_SRC"])
from motion3d import fit as FT, pipeline as PL
from metrics import evaluate
logging.basicConfig(level=logging.WARNING)

name, kw = sys.argv[1], json.loads(sys.argv[2])
orig = FT.fit
PL.FT.fit = functools.partial(orig, **kw)
rows = []
for j in sys.argv[3:]:
    src = Path(j); dst = ROOT / "work" / "exp" / name / src.name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("pose.npz", "video.mp4"):
        if not (dst / f).exists():
            shutil.copy2(src / f, dst / f)
    meta = json.loads((src / "job.json").read_text())
    PL.analyse(dst, None, height_m=meta.get("height_m", 1.75), handedness=meta.get("handedness", "auto"), racket=False)
    r = evaluate(dst); r["variant"] = name
    res = json.loads((dst / "result.json").read_text())
    hs = [s["metrics"]["peak_hand_speed"]["value"] for s in res["strokes"] if s["metrics"].get("peak_hand_speed", {}).get("value")]
    r["hand_speed_med"] = round(float(np.median(hs)), 2) if hs else None; r["n_strokes"] = len(res["strokes"]); rows.append(r)
    print(json.dumps({k: r[k] for k in ("variant", "job", "jit_all", "jit_all_vis", "jit_all_occ", "jit_feet", "jit_feet_occ",
                                         "jit_arms_occ", "foot_slide_ms", "bone_cv", "reproj_px", "hand_speed_med", "n_strokes")}), flush=True)
(ROOT / "work" / "exp" / f"{name}.json").write_text(json.dumps(rows, indent=1))
