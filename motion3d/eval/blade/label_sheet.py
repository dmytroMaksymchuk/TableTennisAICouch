"""Blind labelling sheets: raw zoomed crops (no overlays, no estimates) around the blade for a random sample of
near-contact frames, numbered. Label them by eye into eval/blade/labels_<tag>.json as
{"<id>": "open" | "neutral" | "closed" | "?"} and score with compare.py.

Usage: python eval/blade/label_sheet.py <job_dir> <tag> [n=16] [seed=0]
Needs eval/blade/out/<tag>_frames.json (from run.py) for the blade centre per frame.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent / "out"
job, tag = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rows = json.loads((OUT / f"{tag}_frames.json").read_text())
rows = [r for r in rows if r.get("cx") is not None and r["offset"] in (-5, -4, -3, -2, -1, 0)]
rng = np.random.default_rng(seed)
pick = sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False).tolist(),
              key=lambda i: (rows[i]["stroke"], rows[i]["t"]))
cap = cv2.VideoCapture(str(job / "video.mp4"))
tiles, key = [], {}
for k, i in enumerate(pick):
    r = rows[i]
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["t"])
    ok, img = cap.read()
    R = 48
    x, y = int(r["cx"]), int(r["cy"])
    pad = cv2.copyMakeBorder(img, 2 * R, 2 * R, 2 * R, 2 * R, cv2.BORDER_REPLICATE)
    crop = pad[y + 2 * R - R:y + 2 * R + R, x + 2 * R - 2 * R:x + 2 * R + R]  # more room towards the hand side
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cv2.putText(crop, f"#{k}", (4, 22), 0, 0.7, (255, 255, 255), 2)
    tiles.append(crop)
    key[str(k)] = {"stroke": r["stroke"], "t": r["t"], "offset": r["offset"]}
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles), 4)])
cv2.imwrite(str(OUT / f"{tag}_label_sheet.jpg"), sheet)
(OUT / f"{tag}_label_key.json").write_text(json.dumps(key, indent=0))
print("wrote", OUT / f"{tag}_label_sheet.jpg", len(key), "crops")
