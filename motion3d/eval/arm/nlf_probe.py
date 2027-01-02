"""Run NLF on a job's video (cached to work/exp/arm/<job>/nlf.npz) and compare its 2D projection with RTMW 2D."""
import sys, time, logging, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from motion3d import nlf, skeleton as S
from motion3d.pose import PoseTrack
from motion3d.fit import default_focal
logging.basicConfig(level=logging.INFO)
job = Path(sys.argv[1]); step = int(sys.argv[2]) if len(sys.argv) > 2 else 3
tr = PoseTrack.load(job / "pose.npz"); f = default_focal(tr.width, tr.height)
t0 = time.perf_counter()
d = nlf.run(job / "video.mp4", tr.bbox, tr.valid, tr.width, tr.height, f, step=step)
print("seconds", round(time.perf_counter() - t0, 1), "frames", len(d["frames"]))
out = Path(__file__).resolve().parents[2] / "work" / "exp" / "arm" / job.name; out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "nlf.npz", **{k: v for k, v in d.items() if k != "seconds"})
J = d["joints"]; fr = d["frames"]
uv = f * J[..., :2] / J[..., 2:] + np.array([tr.width / 2, tr.height / 2])
for n in ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_knee", "l_ankle"]:
    wb = S.WB_INDEX[S.IDX[n]]
    e = np.linalg.norm(uv[:, nlf.SMPL[n]] - tr.kp2d[fr, wb], axis=-1); s = tr.score[fr, wb]
    print(n, "px err median (score>.7)", round(float(np.median(e[s > .7])), 1), "unc med", round(float(np.median(d["unc"][:, nlf.SMPL[n]])), 3))
print("depth med", np.median(J[:, 0, 2]))
