"""Dump the detection mask and candidates of one frame: eval/balltrack/out/vis/dbg_<clip>_<f>.jpg"""
import sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).parent))
from motion3d import ball as B  # noqa
from motion3d.pose import PoseTrack  # noqa
from run import CLIPS  # noqa

name, f0 = sys.argv[1], int(sys.argv[2])
jd = CLIPS[name]
pose = PoseTrack.load(jd / "pose.npz")
W, H, fps, n = B._probe(str(jd / "video.mp4"))
kp, sc = B._pose_arrays(pose, n + 10, W / pose.width, H / pose.height)
hand = B.racket_side(kp, sc); hpx = B.person_height_px(kp, sc); d0 = hpx * B.BALL_M / B.PERSON_M
p = B.Params(); det = B.Detector(W, H, fps, d0, p)
frames = []
for i, (Y, U, V) in enumerate(B._Reader(str(jd / "video.mp4"), W, H, f0 + 2)):
    ys = det.small(Y); det.push_bg(ys)
    if i >= f0 - 1:
        frames.append((ys, det.chroma(U), det.chroma(V), Y.copy()))
(yp, _, _, _), (ys, u, v, Yf), (yn, _, _, _) = frames[-3:]
body = B.body_mask(kp[f0], sc[f0], (det.h, det.w), 1 / det.k, hand, 0.075 * hpx / det.k)
c = det.detect(yp, ys, yn, u, v, Yf, body)
dbg = ys.astype(np.int16) - det.bg
dmot = np.maximum(cv2.absdiff(ys, yp), cv2.absdiff(ys, yn))
m = ((dbg > p.t_bg) & (dmot > p.t_motion)).astype(np.uint8) * 255
vis = cv2.cvtColor(ys, cv2.COLOR_GRAY2BGR)
vis[m > 0] = (0, 0, 255)
vis[body > 0] = (vis[body > 0] * 0.5 + np.array([80, 0, 0])).astype(np.uint8)
for x, y, s, L, Wd, a, con, ar in c:
    cv2.circle(vis, (int(x / det.k), int(y / det.k)), int(Wd / det.k) + 3, (0, 255, 0), 1)
    cv2.putText(vis, f"{s:.2f}", (int(x / det.k) + 6, int(y / det.k)), 0, 0.35, (0, 255, 255), 1)
out = Path(__file__).parent / "out/vis" / f"dbg_{name}_{f0}.jpg"
cv2.imwrite(str(out), vis)
print(out, "d0", d0, "hand", hand, "cands", len(c), "mask px", int((m > 0).sum()))
print(np.round(c[:, :7], 1))
