"""Dump crops around the right hand at given frames for visual inspection."""
import sys, json, numpy as np, cv2
from pathlib import Path
job = Path(sys.argv[1]); frames = [int(x) for x in sys.argv[2].split(',')]; out = Path(sys.argv[3])
d = np.load(job / 'pose.npz'); kp = d['kp2d']; sc = d['score']
cap = cv2.VideoCapture(str(job / 'video.mp4'))
tiles = []
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
    w = kp[f, 10]; c = kp[f, 112:133].mean(0)
    R = 200; x, y = int(np.clip(c[0], 0, img.shape[1])), int(np.clip(c[1], 0, img.shape[0]))
    pad = cv2.copyMakeBorder(img, R, R, R, R, cv2.BORDER_CONSTANT)
    crop = np.ascontiguousarray(pad[y:y + 2 * R, x:x + 2 * R])
    for j in list(range(112, 133)) + [8, 10]:
        p = (kp[f, j] - [x - R, y - R]).astype(int)
        cv2.circle(crop, (int(p[0]), int(p[1])), 2, (0, 255, 0) if j >= 112 else (255, 0, 255), -1)
    cv2.putText(crop, str(f), (5, 20), 0, 0.6, (255, 255, 255), 2)
    print(f, x, y, crop.shape); tiles.append(crop)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(str(out), np.vstack(rows))
