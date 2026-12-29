"""Re-run fit.fit on pose.npz to recover camera-frame joints and the world transform (not saved in result.json)."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from motion3d import fit as FT
from motion3d.pose import PoseTrack
job = Path(sys.argv[1]); out = Path(sys.argv[2])
r = json.loads((job / "result.json").read_text())
tr = PoseTrack.load(job / "pose.npz")
f = FT.fit(tr, height_m=r["subject"]["height_m"], device="cuda")
np.savez_compressed(out, joints_cam=f.joints_cam, joints_world=f.joints_world, R_world=f.R_world, origin_cam=f.origin_cam,
                    focal=f.focal_px, valid=f.valid, kp2d=f.kp2d)
P = np.array(r["pose3d"], dtype=float)
print("reproj", f.reproj_px, "focal", f.focal_px)
