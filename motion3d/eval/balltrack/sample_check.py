"""Random sample of tracked frames (detected, conf >= min_conf) as 160 px crops around the output position,
for hand-checking precision on clips without ground truth.

    .venv\\Scripts\\python.exe eval/balltrack/sample_check.py dima 30 0.3   -> out/vis/sample_<clip>.jpg
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CLIPS  # noqa

name, k, mc = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
res = json.loads((HERE / f"out/{name}.json").read_text())
fr = res["frames"]
ok = [i for i, (x, c, d) in enumerate(zip(fr["x"], fr["conf"], fr["detected"])) if x is not None and c >= mc and d]
rng = np.random.default_rng(0)
pick = sorted(rng.choice(ok, min(k, len(ok)), replace=False))
cap = cv2.VideoCapture(str(CLIPS[name] / "video.mp4"))
tiles = []
S = 160
for f in pick:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
    _, im = cap.read()
    x, y = int(fr["x"][f]), int(fr["y"][f])
    im = cv2.copyMakeBorder(im, S, S, S, S, cv2.BORDER_CONSTANT)
    cr = im[y + S - S // 2:y + S + S // 2, x + S - S // 2:x + S + S // 2].copy()
    cr = cv2.resize(cr, (2 * S, 2 * S), interpolation=cv2.INTER_NEAREST)
    cv2.circle(cr, (S, S), 26, (0, 255, 255), 1)
    cv2.putText(cr, f"{f} c{fr['conf'][f]:.2f}", (4, 18), 0, 0.55, (0, 0, 255), 2)
    tiles.append(cr)
cols = 6
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
out = HERE / f"out/vis/sample_{name}.jpg"
cv2.imwrite(str(out), grid)
print(out, len(ok), "candidate frames")
