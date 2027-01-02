"""E1 masked-joint test: hide the visible arm's elbow/wrist/hand 2D in 20 % of frames and refit.

usage: python eval/arm/mask_test.py <job_dir> <nlf.npz> '<json fit kwargs for the NLF variant>' [tag]

Masking: blocks of 10-30 frames (seeded) until 20 % of the valid frames are covered; inside a block the 2D
score of the visible arm's elbow, wrist and all its hand keypoints is set to 0 (as if the detector lost them;
the positions stay). "Visible arm" = the side whose elbow+wrist have the higher mean 2D score.
Error = mean 3D distance (mm, pelvis-relative, camera frame) of those joints (elbow, wrist, hand index/mid/pinky)
in the masked frames, against the UNMASKED fit of today's method (the reference). Fits for today's method are
cached in work/exp/arm/<job>/ (ref.npz, masked.npz) so NLF variants can be compared quickly.
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from motion3d import fit as FT, skeleton as S
from motion3d.pose import PoseTrack

HAND_WB = {"l": list(range(91, 112)), "r": list(range(112, 133))}
OURS = ["elbow", "wrist", "hand_index", "hand_mid", "hand_pinky"]


def mask_blocks(valid: np.ndarray, frac=0.2, lo=10, hi=30, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    F = len(valid); m = np.zeros(F, bool); target = frac * valid.sum()
    while (m & valid).sum() < target:
        L = int(rng.integers(lo, hi + 1)); s = int(rng.integers(0, F - L))
        if m[max(0, s - 5): s + L + 5].any() or valid[s:s + L].mean() < 0.9:
            continue  # keep blocks apart and inside the tracked part
        m[s:s + L] = True
    return m


def masked_track(tr: PoseTrack, side: str, m: np.ndarray) -> PoseTrack:
    t2 = copy.copy(tr); t2.score = tr.score.copy()
    wb = [7 if side == "l" else 8, 9 if side == "l" else 10] + HAND_WB[side]
    t2.score[np.ix_(m, wb)] = 0.0
    return t2


def rel(P):  # pelvis-relative
    return P - 0.5 * (P[:, S.IDX["l_hip"]] + P[:, S.IDX["r_hip"]])[:, None]


def run_fit(tr, **kw):
    t = time.perf_counter(); r = FT.fit(tr, **kw); return r, time.perf_counter() - t


def main():
    job = Path(sys.argv[1]); nlf_path = Path(sys.argv[2]); kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    tag = sys.argv[4] if len(sys.argv) > 4 else "nlf"
    out = ROOT / "work" / "exp" / "arm" / job.name; out.mkdir(parents=True, exist_ok=True)
    tr = PoseTrack.load(job / "pose.npz")
    meta = json.loads((job / "job.json").read_text()); h = meta.get("height_m", 1.75)
    side = "l" if tr.score[:, [7, 9]].mean() > tr.score[:, [8, 10]].mean() else "r"
    m = mask_blocks(tr.valid)
    tm = masked_track(tr, side, m)
    ji = [S.IDX[f"{side}_{n}"] for n in OURS]
    nlf_d = dict(np.load(nlf_path))
    res = {"job": job.name, "side": side, "masked_frames": int(m.sum()), "frac": round(float(m.sum() / tr.valid.sum()), 3)}
    fits = {}
    for name, track, extra in [("ref", tr, {}), ("masked", tm, {})]:
        p = out / f"{name}.npz"
        if p.exists():
            fits[name] = np.load(p)["P"]
        else:
            r, dt = run_fit(track, height_m=h)
            fits[name] = r.joints_cam; np.savez_compressed(p, P=r.joints_cam, reproj=r.reproj_px); res[f"t_{name}"] = round(dt, 1)
    for name, track in [(f"{tag}_ref", tr), (f"{tag}_masked", tm)]:
        r, dt = run_fit(track, height_m=h, nlf_data=nlf_d, **kw)
        fits[name] = r.joints_cam; res[f"t_{name}"] = round(dt, 1)
        if name.endswith("_ref"):
            res["reproj_nlf_unmasked"] = round(r.reproj_px, 2)
    R = rel(fits["ref"])
    def err(P, ref=R):
        return float(np.linalg.norm(rel(P)[m][:, ji] - ref[m][:, ji], axis=-1).mean() * 1000)
    res["err_today_mm"] = round(err(fits["masked"]), 1)
    res["err_nlf_mm"] = round(err(fits[f"{tag}_masked"]), 1)
    res["err_nlf_vs_nlf_ref_mm"] = round(err(fits[f"{tag}_masked"], rel(fits[f"{tag}_ref"])), 1)
    res["unmasked_shift_mm"] = round(float(np.linalg.norm(rel(fits[f"{tag}_ref"])[:, ji] - R[:, ji], axis=-1).mean() * 1000), 1)
    res["drop_pct"] = round(100 * (1 - res["err_nlf_mm"] / res["err_today_mm"]), 1)
    per = {}
    for n, j in zip(OURS, ji):
        a = np.linalg.norm(rel(fits["masked"])[m][:, j] - R[m][:, j], axis=-1).mean() * 1000
        b = np.linalg.norm(rel(fits[f"{tag}_masked"])[m][:, j] - R[m][:, j], axis=-1).mean() * 1000
        per[n] = [round(float(a), 1), round(float(b), 1)]
    res["per_joint_today_nlf_mm"] = per
    res["kwargs"] = kw; res["tag"] = tag
    print(json.dumps(res), flush=True)
    with open(ROOT / "eval" / "arm" / "results.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
