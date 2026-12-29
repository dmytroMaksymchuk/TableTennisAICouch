"""Contact-sheet of the final racket-head estimate for visual checking.

python eval/racket/viz_contacts.py <job_dir> <out_prefix> <offsets e.g. -3,-2,0> [max_strokes]
Marker: green cross = detected (red rubber), cyan = detected (dark rubber), yellow = interpolated, red = forearm model.
Magenta dot = fitted wrist (reprojected).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import racket2d as R2  # noqa: E402

job, pref = Path(sys.argv[1]), sys.argv[2]
offs = [int(x) for x in sys.argv[3].split(",")]
sel = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
tr = np.load(f"{pref}_tracks.npz")
rows = [q for q in json.loads(Path(f"{pref}_strokes.json").read_text())["rows"] if sel is None or q["id"] in sel]
fc = R2.FrameCache(job / "video.mp4")
pose = np.load(job / "pose.npz")
tiles = []
S, R = 175, 150
for q in rows:
    sid = q["id"]
    fr, uv, src, kind = tr[f"s{sid}_frames"], tr[f"s{sid}_uv3"], tr[f"s{sid}_src"], tr[f"s{sid}_kind"]
    sp = tr[f"s{sid}_sp"]
    for o in offs:
        i = int(np.flatnonzero(fr == q["contact"])[0]) + o
        if i < 0 or i >= len(fr):
            continue
        img = fc.get(int(fr[i]))
        c = pose["kp2d"][fr[i], 10]
        x0, y0 = int(c[0]) - R, int(c[1]) - R
        pad = cv2.copyMakeBorder(img, R, R, R, R, cv2.BORDER_CONSTANT)
        crop = np.ascontiguousarray(pad[y0 + R:y0 + 3 * R, x0 + R:x0 + 3 * R])
        col = {0: (0, 255, 0) if kind[i] == "red" else (255, 255, 0), 1: (0, 255, 255), 2: (0, 0, 255)}[int(src[i])]
        p = uv[i] - [x0, y0]
        cv2.drawMarker(crop, (int(p[0]), int(p[1])), col, cv2.MARKER_CROSS, 22, 2)
        crop = cv2.resize(crop, (S, S))
        cv2.putText(crop, f"s{sid} {o:+d}", (3, 14), 0, 0.45, (255, 255, 255), 2)
        tiles.append(crop)
cols = len(offs)
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
out = f"{pref}_sheet_{sys.argv[4].split(',')[0] if sel else 'all'}.jpg"
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
print(out)
