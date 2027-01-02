"""Grid of frames with the tracker output (yellow circle, segment id), candidates (grey dots) and, for the
OpenTTGames clip, the ground truth (green cross).

    .venv\\Scripts\\python.exe eval/balltrack/grid.py ottg 174 180 182 ... [--crop 400]   -> out/vis/grid_<clip>_<first>.jpg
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

args = sys.argv[1:]
crop = 0
if "--crop" in args:
    i = args.index("--crop"); crop = int(args[i + 1]); del args[i:i + 2]
name, frames = args[0], [int(a) for a in args[1:]]
res = json.loads((HERE / f"out/{name}.json").read_text())
cands = pickle.load(open(HERE / f"out/{name}_cands.pkl", "rb"))
gt = {}
if name == "ottg":
    from eval_ottg import load_gt
    gt = load_gt()
fx, fy = np.array(res["frames"]["x"], float), np.array(res["frames"]["y"], float)
seg, conf = res["frames"]["segment"], res["frames"]["conf"]
cap = cv2.VideoCapture(str(CLIPS[name] / "video.mp4"))
tiles = []
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    if not ok:
        continue
    for c in cands[f]:
        cv2.circle(im, (int(c[0]), int(c[1])), 3, (160, 160, 160), -1)
    if f in gt and gt[f] is not None:
        cv2.drawMarker(im, (int(gt[f][0]), int(gt[f][1])), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
    cxy = None
    if np.isfinite(fx[f]):
        cxy = (int(fx[f]), int(fy[f]))
        cv2.circle(im, cxy, 14, (0, 255, 255), 2)
    for e in res["events"]:
        if abs(e["frame"] - f) < 1:
            cv2.putText(im, e["type"], (int(e["x"]) + 15, int(e["y"])), 0, 0.9, (0, 0, 255), 2)
    if crop:
        c0 = cxy or (gt.get(f) and (int(gt[f][0]), int(gt[f][1]))) or (im.shape[1] // 2, im.shape[0] // 2)
        x0 = int(np.clip(c0[0] - crop // 2, 0, im.shape[1] - crop)); y0 = int(np.clip(c0[1] - crop // 2, 0, im.shape[0] - crop))
        im = im[y0:y0 + crop, x0:x0 + crop]
    else:
        im = cv2.resize(im, None, fx=0.5, fy=0.5)
    cv2.putText(im, f"{f} s{seg[f]} c{conf[f]:.2f}", (8, 28), 0, 0.8, (255, 255, 255), 2)
    tiles.append(im)
h = max(t.shape[0] for t in tiles); w = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
cols = 4 if not crop else 5
rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
out = HERE / f"out/vis/grid_{name}_{frames[0]}.jpg"
cv2.imwrite(str(out), np.vstack(rows))
print(out)
