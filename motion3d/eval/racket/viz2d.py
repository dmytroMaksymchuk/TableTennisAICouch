"""Draw 2D racket detections around strokes: crop tiles with mask outline, centre, hand keypoints."""
import sys, json, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import racket2d as R2
job = Path(sys.argv[1]); out = Path(sys.argv[2]); frames = [int(x) for x in sys.argv[3].split(',')]
d = np.load(job / 'pose.npz')
res, ppm = R2.detect(str(job / 'video.mp4'), d['kp2d'], d['score'], frames, debug=True)
tiles = []
S = 320
for r in res:
    crop = r['crop'].copy(); x0, y0 = r['box'][:2]
    cnts, _ = cv2.findContours(r['mask'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, cnts, -1, (0, 255, 255), 1)
    kp = d['kp2d'][r['t']]
    for j in [10, 121]:
        p = kp[j] - [x0, y0]; cv2.circle(crop, (int(p[0]), int(p[1])), 4, (255, 0, 255), -1)
    if r['conf'] > 0:
        p = r['xy'] - [x0, y0]; cv2.drawMarker(crop, (int(p[0]), int(p[1])), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    crop = cv2.resize(crop, (S, S))
    cv2.putText(crop, f"{r['t']} {r['kind']} {r['conf']:.2f}", (4, 18), 0, 0.55, (255, 255, 255), 2)
    tiles.append(crop)
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
print('ppm', ppm)
