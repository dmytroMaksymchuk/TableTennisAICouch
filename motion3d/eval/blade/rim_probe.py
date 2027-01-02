"""Probe blade.rim_score on chosen frames of a job (prints score and saves zoomed crops with the minor axis drawn).
Usage: python eval/blade/rim_probe.py <job_dir> <frames comma-separated> <out.jpg>"""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from motion3d import blade as BL, racket2d as R2
job = Path(sys.argv[1]); frames = [int(x) for x in sys.argv[2].split(",")]
d = np.load(job / "pose.npz"); kp, sc = d["kp2d"], d["score"]
fc = R2.FrameCache(str(job / "video.mp4"))
tiles = []
for t in frames:
    res, ppm = R2.detect(str(job / "video.mp4"), kp, sc, [t], "right", fc=fc, contours=True)
    q = res[0]
    if not q["cands"]:
        print(t, "no blob"); continue
    cand = q["cands"][0]
    el = BL.fit_ellipse(cand["contour_color"] if cand.get("contour_color") is not None else cand["contour"])
    img = fc.get(t)
    s, conf = BL.rim_score(img, el)
    print(t, cand["kind"], "a=%.1f b=%.1f" % (el["a"], el["b"]), "minor", np.round(el["minor"], 2), "rim score %+.2f conf %.2f" % (s, conf),
          "-> rim at", "+minor" if s > 0 else "-minor")
    c = el["center"]; R = 45
    x, y = int(c[0]), int(c[1])
    crop = img[y - R:y + R, x - R:x + R].copy()
    crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    p0 = np.array([R, R]) * 4; p1 = p0 + el["minor"] * el["b"] * 4 * 1.3
    cv2.arrowedLine(crop, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (0, 255, 0), 1)
    cv2.putText(crop, f"{t} {s:+.1f} {conf:.2f}", (4, 20), 0, 0.6, (255, 255, 255), 2)
    tiles.append(crop)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[3], np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
