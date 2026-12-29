"""Shared helpers for the accuracy study (see ../ACCURACY.md).

Analysis code mirrors motion3d.pipeline.analyse (handedness -> series -> find_strokes -> classify ->
stroke_metrics) without writing any files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from motion3d import kinematics as K
from motion3d import skeleton as S
from motion3d import strokes as ST
from motion3d.pose import PoseTrack

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
OUT = ROOT / "eval" / "out"
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [k for k in ST.METRIC_INFO if "racket" not in k]  # racket metrics need video pixels, not in the synthetic test


def load_gt(clip: str = "6730") -> tuple[np.ndarray, np.ndarray, float, str]:
    r = json.loads((WORK / clip / "result.json").read_text())
    P = np.array(r["pose3d"], dtype=float)
    valid = np.array(r["frames"]["valid"], dtype=bool)
    return P, valid, float(r["video"]["fps"]), r["subject"]["handedness"]


def analyse_P(P_raw: np.ndarray, fps: float, valid: np.ndarray, hand: str | None = None,
              cutoff_hz: float | None = None) -> dict:
    """Same steps as pipeline.analyse after the fit."""
    if hand is None:
        hand = ST.detect_handedness(K.lowpass(P_raw, fps, 10), fps)
    ser, _, P = K.series(P_raw, fps, hand, cutoff_hz=cutoff_hz)
    hidx = S.IDX[("r" if hand == "right" else "l") + "_hand_mid"]
    found = ST.find_strokes(ser["hand_speed"], fps, valid, hand_vel=K.derivative(P[:, hidx], fps), hand_pos=P[:, hidx])
    strokes = []
    for fr in found:
        typ, conf = ST.classify(P, fr, fps, hand)
        mets = ST.stroke_metrics(P, ser, fr, fps, hand)
        strokes.append({"type": typ, "conf": conf, "frames": fr, "metrics": mets})
    return {"hand": hand, "series": ser, "P": P, "strokes": strokes}


def match_strokes(gt: list[dict], est: list[dict], tol: int = 6) -> list[tuple[int, int]]:
    """Pairs (i_gt, i_est) with contact frames within tol frames (greedy, nearest first)."""
    pairs, used = [], set()
    for i, g in enumerate(gt):
        c = g["frames"]["contact"]
        best, bd = None, tol + 1
        for j, e in enumerate(est):
            if j in used:
                continue
            d = abs(e["frames"]["contact"] - c)
            if d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    return pairs


def angle_wrap(d: np.ndarray) -> np.ndarray:
    return (d + 180) % 360 - 180


# ------------------------------------------------------------------ synthetic camera

def look_at(C: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation world->camera (rows: cam x right, y down, z forward) for world y-up."""
    f = target - C
    f /= np.linalg.norm(f)
    r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


def camera_for(P: np.ndarray, valid: np.ndarray, azimuth_deg: float, dist: float, cam_h: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
    """Camera at `dist` m (horizontal) from the subject's median pelvis, azimuth measured from the
    subject's facing direction (+z) towards the subject's right (-x): 0 = front, 90 = right side."""
    pel = 0.5 * (P[valid][:, S.IDX["l_hip"]] + P[valid][:, S.IDX["r_hip"]])
    c = np.median(pel, 0)
    a = np.radians(azimuth_deg)
    C = np.array([c[0] - dist * np.sin(a), cam_h, c[2] + dist * np.cos(a)])
    target = np.array([c[0], 1.0, c[2]])
    return look_at(C, target), C


def project(Pw: np.ndarray, R: np.ndarray, C: np.ndarray, f: float, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    Pc = (Pw - C) @ R.T
    uv = f * Pc[..., :2] / Pc[..., 2:3] + np.array([w / 2, h / 2])
    return uv, Pc


def make_track(Pw: np.ndarray, valid: np.ndarray, fps: float, R: np.ndarray, C: np.ndarray, f_true: float,
               w: int = 1920, h: int = 1080, seed: int = 0, px_sigma: float = 3.0, depth_sigma: float = 0.07,
               outlier_rate: float = 0.01, swap_rate: float = 0.004, drop_rate: float = 0.02,
               frame_drop_rate: float = 0.01, depth_bias: float = 0.03) -> tuple[PoseTrack, dict]:
    """Fake RTMW3D output from a known 3D motion.

    2D noise: white Gaussian px_sigma + slow correlated (AR(1), 2 px) + motion blur on hand/wrist
    (0.15 x per-frame image displacement), occasional gross outliers (20-60 px), dropped (low score)
    joints, joints on the far side of the body get lower scores and 1.5x noise, short left/right
    label swaps of a whole limb, short runs of invalid frames.
    Depth: kp3d z = true camera depth relative to the pelvis (metres, larger = farther) + white
    Gaussian depth_sigma + a slow per-joint bias (3 cm).
    """
    rng = np.random.default_rng(seed)
    F, J = Pw.shape[:2]
    uv, Pc = project(Pw, R, C, f_true, w, h)
    info = {}

    # noise
    white = rng.normal(0, px_sigma, uv.shape)
    ar = np.zeros_like(uv)
    e = rng.normal(0, 2.0 * np.sqrt(1 - 0.9 ** 2), uv.shape)
    for t in range(1, F):
        ar[t] = 0.9 * ar[t - 1] + e[t]
    disp = np.linalg.norm(np.gradient(uv, axis=0), axis=-1)  # px / frame
    hand_like = [S.IDX[n] for n in S.JOINTS if "hand" in n or "wrist" in n]
    blur = np.zeros(uv.shape[:2])
    blur[:, hand_like] = 0.15 * disp[:, hand_like]
    pel_z = 0.5 * (Pc[:, S.IDX["l_hip"], 2] + Pc[:, S.IDX["r_hip"], 2])
    rel_z = Pc[..., 2] - pel_z[:, None]
    far = rel_z > 0.08  # occluded-ish side
    noise_scale = np.where(far, 1.5, 1.0)
    noise_scale[:, hand_like] *= 1.4
    kp = uv + (white + ar) * noise_scale[..., None] + rng.normal(0, 1, uv.shape) * blur[..., None]

    score = np.full((F, J), 0.85)
    score[:, hand_like] = 0.65
    score = np.where(far, score - 0.3, score) + rng.normal(0, 0.05, (F, J))

    # outliers
    om = rng.random((F, J)) < outlier_rate
    ang = rng.uniform(0, 2 * np.pi, (F, J))
    mag = rng.uniform(20, 60, (F, J))
    kp[om] += np.stack([np.cos(ang), np.sin(ang)], -1)[om] * mag[om, None]
    score[om] -= 0.2
    info["outliers"] = int(om.sum())
    # dropped joints
    dm = rng.random((F, J)) < drop_rate
    score[dm] = rng.uniform(0.05, 0.25, dm.sum())
    kp[dm] += rng.normal(0, 15, (dm.sum(), 2))
    # left/right swaps of a limb chain for 1-4 frames
    chains = [["shoulder", "elbow", "wrist", "hand_index", "hand_mid", "hand_pinky"], ["hip", "knee", "ankle", "bigtoe", "heel"],
              ["knee", "ankle", "bigtoe", "heel"]]
    n_sw = 0
    t = 0
    while t < F:
        if rng.random() < swap_rate:
            L = rng.integers(1, 5)
            ch = chains[rng.integers(len(chains))]
            li = [S.IDX["l_" + p] for p in ch]
            ri = [S.IDX["r_" + p] for p in ch]
            s = slice(t, min(F, t + L))
            kp[s, li], kp[s, ri] = kp[s, ri].copy(), kp[s, li].copy()
            n_sw += 1
            t += L
        t += 1
    info["swaps"] = n_sw
    score = np.clip(score, 0.01, 0.99)

    # depth
    bias = np.zeros((F, J))
    eb = rng.normal(0, depth_bias * np.sqrt(1 - 0.98 ** 2), (F, J))
    bias[0] = rng.normal(0, depth_bias, J)
    for t in range(1, F):
        bias[t] = 0.98 * bias[t - 1] + eb[t]
    z = rel_z - 0.5 + rng.normal(0, depth_sigma, (F, J)) + bias  # RTMW3D reports root-ish relative z

    # invalid frames: the original invalid ones plus short random runs
    v = valid.copy()
    t = 0
    while t < F:
        if rng.random() < frame_drop_rate / 3:
            L = rng.integers(1, 6)
            v[t:t + L] = False
            t += L
        t += 1
    info["valid_frac"] = float(v.mean())
    # out of frame -> low score
    oob = (kp[..., 0] < 0) | (kp[..., 0] >= w) | (kp[..., 1] < 0) | (kp[..., 1] >= h)
    score[oob] = 0.05
    info["oob_frac"] = float(oob.mean())

    kp2d = np.zeros((F, 133, 2), np.float32)
    sc = np.zeros((F, 133), np.float32)
    k3 = np.zeros((F, 133, 3), np.float32)
    kp2d[:, S.WB_INDEX] = kp
    sc[:, S.WB_INDEX] = score
    k3[:, S.WB_INDEX, 2] = z
    kp2d[~v] = 0
    sc[~v] = 0
    k3[~v] = 0
    tr = PoseTrack(kp2d, sc, k3, np.zeros((F, 4), np.float32), v, fps, w, h)
    return tr, info


def errors_3d(P_est: np.ndarray, P_gt: np.ndarray, valid: np.ndarray, R_cam: np.ndarray) -> dict:
    """Position errors (m), world frame without alignment, and pelvis-centred; depth axis = camera z."""
    m = valid
    d = P_est[m] - P_gt[m]
    out = {"mpjpe_world": float(np.linalg.norm(d, axis=-1).mean())}
    pe = 0.5 * (P_est[:, S.IDX["l_hip"]] + P_est[:, S.IDX["r_hip"]])
    pg = 0.5 * (P_gt[:, S.IDX["l_hip"]] + P_gt[:, S.IDX["r_hip"]])
    dr = (P_est - pe[:, None]) - (P_gt - pg[:, None])
    dr = dr[m]
    out["mpjpe_rootrel"] = float(np.linalg.norm(dr, axis=-1).mean())
    for k, n in enumerate("xyz"):
        out[f"rmse_world_{n}"] = float(np.sqrt((d[..., k] ** 2).mean()))
    # camera axes in world coordinates: rows of R_cam
    for k, n in enumerate(["cam_x", "cam_y", "cam_depth"]):
        out[f"rmse_rootrel_{n}"] = float(np.sqrt(((dr @ R_cam[k]) ** 2).mean()))
    hm = S.IDX["r_hand_mid"]
    out["hand_rootrel_err"] = float(np.linalg.norm(dr[:, hm], axis=-1).mean())
    return out
