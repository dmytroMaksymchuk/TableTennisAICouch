"""Stick figures: a job's mean forehand (blue) vs the TT4D pro ghost (grey), front and side views.

    .venv/Scripts/python eval/pros/plot_ghost.py [data/jobs/<job>]   -> eval/pros/out/ghost_forehand.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from motion3d import skeleton as S  # noqa: E402

job = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "jobs" / "demo6730"
h = json.loads((job / "result.json").read_text())["subject"]["height_m"] / 1.75
pro = np.array(json.loads((ROOT / "references/profiles/pro_tt4d.json").read_text())["motion"]["forehand"]) * h
you = np.load(job / "canonical.npz")["forehand"].mean(0) * h
ts = [-0.6, -0.26, -0.1, 0.0, 0.12, 0.3]
W, Hh, sc = 240, 300, 140  # panel size, px per metre
img = np.full((2 * Hh + 30, len(ts) * W, 3), 255, np.uint8)
hand = S.IDX["r_hand_mid"]
for row, (name, a, b, flip) in enumerate((("front", 0, 1, -1), ("side", 2, 1, 1))):
    for i, t in enumerate(ts):
        k = int(round((t + 0.7) * 60))
        ox, oy = i * W + W // 2, 30 + row * Hh + Hh - 20

        def px(p):
            return int(ox + flip * p[a] * sc), int(oy - p[b] * sc)
        for Q, col in ((pro, (150, 150, 150)), (you, (200, 110, 30))):
            for j in range(len(Q) - 1):
                cv2.line(img, px(Q[j, hand]), px(Q[j + 1, hand]), col, 1)
            for p, q in S.DRAW_BONES:
                cv2.line(img, px(Q[k, p]), px(Q[k, q]), col, 2, cv2.LINE_AA)
        cv2.putText(img, f"{name} t={t:+.2f}s", (i * W + 8, 30 + row * Hh + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.putText(img, f"mean forehand: {job.name} (blue) vs TT4D pros (grey), aligned at contact", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
out = ROOT / "eval/pros/out/ghost_forehand.png"
cv2.imwrite(str(out), img)
print(out)
