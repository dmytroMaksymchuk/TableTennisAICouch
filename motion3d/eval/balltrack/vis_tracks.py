"""Draw candidates, segments and events of a frame range onto one frame.

    .venv\\Scripts\\python.exe eval/balltrack/vis_tracks.py dima 0 300   -> out/vis/tracks_dima_0_300.jpg
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CLIPS  # noqa

name, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
res = json.loads((HERE / f"out/{name}.json").read_text())
cands = pickle.load(open(HERE / f"out/{name}_cands.pkl", "rb"))
cap = cv2.VideoCapture(str(CLIPS[name] / "video.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, (a + b) // 2)
_, im = cap.read()
im = (im * 0.6).astype(np.uint8)
for f in range(a, min(b, len(cands))):
    for c in cands[f]:
        cv2.circle(im, (int(c[0]), int(c[1])), 2, (150, 150, 150), -1)
rng = np.random.default_rng(1)
fx, fy, seg = np.array(res["frames"]["x"], float), np.array(res["frames"]["y"], float), np.array(res["frames"]["segment"])
for s in res["segments"]:
    if s["end"] < a or s["start"] > b:
        continue
    col = tuple(int(v) for v in rng.integers(80, 256, 3))
    ts = np.arange(max(a, s["start"]), min(b, s["end"]) + 1)
    x = np.polyval(s["coef_x"], ts - s["t_ref"]); y = np.polyval(s["coef_y"], ts - s["t_ref"])
    pts = np.stack([x, y], 1).astype(np.int32)
    cv2.polylines(im, [pts], False, col, 2 if s["primary"] else 1)
    cv2.putText(im, f"{s['id']}{'' if s['primary'] else '*'}", tuple(pts[0]), 0, 0.5, col, 1)
for f in range(a, min(b, len(fx))):
    if np.isfinite(fx[f]):
        cv2.circle(im, (int(fx[f]), int(fy[f])), 4, (0, 255, 255), 1)
for e in res["events"]:
    if a <= e["frame"] <= b:
        col = {"hit": (0, 0, 255), "bounce": (0, 255, 0), "lost": (255, 0, 255)}.get(e["type"], (255, 255, 255))
        cv2.drawMarker(im, (int(e["x"]), int(e["y"])), col, cv2.MARKER_TILTED_CROSS, 18, 2)
        cv2.putText(im, f"{e['type'][0]}{e['frame']:.0f}", (int(e["x"]) + 8, int(e["y"]) - 8), 0, 0.45, col, 1)
out = HERE / f"out/vis/tracks_{name}_{a}_{b}.jpg"
cv2.imwrite(str(out), im)
print(out)
