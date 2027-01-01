"""Filtering, derivatives, joint angles, segment rotations and centre of mass from 3D joints."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from . import skeleton as S

ADAPTIVE_DEFAULT = True  # speed-adaptive joint smoothing in series() (ACCURACY.md, 'Jitter')


def lowpass(x: np.ndarray, fps: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-lag Butterworth low-pass along axis 0."""
    nyq = 0.5 * fps
    c = min(cutoff_hz / nyq, 0.95)
    b, a = butter(order // 2, c)  # filtfilt doubles the order
    pad = min(3 * max(len(a), len(b)), len(x) - 1)
    return filtfilt(b, a, x, axis=0, padlen=pad)


def adaptive_lowpass(x: np.ndarray, fps: float, hi_hz: float = 12.0, lo_hz: float = 3.0,
                     v_lo: float = 0.4, v_hi: float = 1.2, hold_s: float = 0.12) -> np.ndarray:
    """Speed-adaptive zero-lag low-pass of joint positions (F x J x 3), per joint.

    A joint moving faster than v_hi m/s gets the hi_hz filter (fast swings keep their peaks); a slow
    joint (below v_lo) gets lo_hz, which removes the remaining 4-12 Hz flicker of still body parts
    (planted feet, head, the free hand). The blend weight is widened by hold_s on both sides of fast
    movement and eased, so a swing is never cut at its start or end. A zero-lag version of the
    One-Euro idea (its cutoff also rises with speed)."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    hi = lowpass(x, fps, hi_hz)
    if len(x) < 16:
        return hi
    lo = lowpass(x, fps, lo_hz)
    speed = np.linalg.norm(np.gradient(hi, 1.0 / fps, axis=0), axis=-1)  # F x J
    w = np.clip((speed - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)
    k = max(1, int(round(hold_s * fps)))
    w = maximum_filter1d(w, size=2 * k + 1, axis=0, mode="nearest")
    w = uniform_filter1d(w, size=k + 1, axis=0, mode="nearest")
    return lo + w[..., None] * (hi - lo)


def derivative(x: np.ndarray, fps: float) -> np.ndarray:
    """Central difference along axis 0 (edges one-sided)."""
    return np.gradient(x, 1.0 / fps, axis=0)


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in degrees (180 = straight)."""
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def heading(left_pt: np.ndarray, right_pt: np.ndarray) -> np.ndarray:
    """Heading angle (deg, about +y) of a left-right line, unwrapped. 0 = line along +x (facing +z)."""
    d = left_pt - right_pt
    ang = np.arctan2(-d[:, 2], d[:, 0])
    return np.degrees(np.unwrap(ang))


def centre_of_mass(P: np.ndarray) -> np.ndarray:
    I = S.IDX
    pts = {n: P[:, i] for n, i in I.items()}
    pts["mid_shoulder"] = 0.5 * (pts["l_shoulder"] + pts["r_shoulder"])
    pts["mid_hip"] = 0.5 * (pts["l_hip"] + pts["r_hip"])
    pts["head"] = (pts["nose"] + pts["l_ear"] + pts["r_ear"]) / 3
    com = np.zeros((len(P), 3))
    tot = 0.0
    for _, prox, dist, m, c in S.SEGMENTS_COM:
        com += m * (pts[prox] + c * (pts[dist] - pts[prox]))
        tot += m
    return com / tot


def series(P_raw: np.ndarray, fps: float, hand: str, cutoff_hz: float | None = None,
           adaptive: bool = ADAPTIVE_DEFAULT) -> tuple[dict[str, np.ndarray], dict[str, dict], np.ndarray]:
    """Compute the time series in SCHEMA.md. Returns (series, meta, filtered joints).

    adaptive: speed-adaptive smoothing (see adaptive_lowpass): cutoff_hz for moving joints, 3 Hz for still ones."""
    if cutoff_hz is None:
        # fast swings: hand speed peaks last ~60-100 ms; keep up to ~12 Hz (capped by frame rate)
        cutoff_hz = min(12.0, 0.2 * fps)
    P = adaptive_lowpass(P_raw, fps, hi_hz=cutoff_hz, lo_hz=min(3.0, cutoff_hz)) if adaptive else lowpass(P_raw, fps, cutoff_hz)
    V = derivative(P, fps)
    A = derivative(V, fps)
    I = S.IDX
    h = "r" if hand == "right" else "l"
    o = "l" if h == "r" else "r"

    out: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}

    def add(key, val, label, unit, group):
        out[key] = val
        meta[key] = {"label": label, "unit": unit, "group": group}

    hm = I[f"{h}_hand_mid"]
    add("hand_speed", np.linalg.norm(V[:, hm], axis=-1), "Playing hand speed", "m/s", "speed")
    add("wrist_speed", np.linalg.norm(V[:, I[f"{h}_wrist"]], axis=-1), "Wrist speed", "m/s", "speed")
    add("elbow_speed", np.linalg.norm(V[:, I[f"{h}_elbow"]], axis=-1), "Elbow speed", "m/s", "speed")
    add("hand_accel", np.linalg.norm(A[:, hm], axis=-1), "Playing hand acceleration", "m/s²", "accel")

    pel = heading(P[:, I["l_hip"]], P[:, I["r_hip"]])
    tru = heading(P[:, I["l_shoulder"]], P[:, I["r_shoulder"]])
    add("pelvis_angvel", derivative(pel, fps), "Pelvis rotation speed", "deg/s", "angvel")
    add("trunk_angvel", derivative(tru, fps), "Shoulder-line rotation speed", "deg/s", "angvel")
    add("x_factor", tru - pel, "Shoulder-hip separation", "deg", "angle")
    add("pelvis_heading", pel - np.median(pel), "Pelvis rotation", "deg", "angle")
    add("trunk_heading", tru - np.median(tru), "Shoulder-line rotation", "deg", "angle")

    elbow = angle_at(P[:, I[f"{h}_shoulder"]], P[:, I[f"{h}_elbow"]], P[:, I[f"{h}_wrist"]])
    add("elbow_angle", elbow, "Elbow angle (playing arm)", "deg", "angle")
    add("elbow_angvel", derivative(elbow, fps), "Elbow extension speed", "deg/s", "angvel")
    # shoulder abduction: angle between upper arm and the trunk's downward axis
    mid_hip = 0.5 * (P[:, I["l_hip"]] + P[:, I["r_hip"]])
    mid_sh = 0.5 * (P[:, I["l_shoulder"]] + P[:, I["r_shoulder"]])
    trunk_down = mid_hip - mid_sh
    up_arm = P[:, I[f"{h}_elbow"]] - P[:, I[f"{h}_shoulder"]]
    cos = np.sum(trunk_down * up_arm, -1) / (np.linalg.norm(trunk_down, axis=-1) * np.linalg.norm(up_arm, axis=-1) + 1e-9)
    add("shoulder_elevation", np.degrees(np.arccos(np.clip(cos, -1, 1))), "Upper-arm elevation", "deg", "angle")
    for s, nm in (("l", "left"), ("r", "right")):
        add(f"knee_angle_{s}", angle_at(P[:, I[f"{s}_hip"]], P[:, I[f"{s}_knee"]], P[:, I[f"{s}_ankle"]]),
            f"Knee angle ({nm})", "deg", "angle")
    # trunk forward lean: angle of trunk from vertical
    tr = mid_sh - mid_hip
    add("trunk_lean", np.degrees(np.arccos(np.clip(tr[:, 1] / (np.linalg.norm(tr, axis=-1) + 1e-9), -1, 1))),
        "Trunk lean from vertical", "deg", "angle")

    com = centre_of_mass(P)
    vcom = derivative(com, fps)
    add("com_x", com[:, 0], "Centre of mass, sideways", "m", "position")
    add("com_y", com[:, 1], "Centre of mass, height", "m", "position")
    add("com_z", com[:, 2], "Centre of mass, forward", "m", "position")
    add("com_speed", np.linalg.norm(vcom, axis=-1), "Centre of mass speed", "m/s", "speed")
    _ = o
    return out, meta, P
