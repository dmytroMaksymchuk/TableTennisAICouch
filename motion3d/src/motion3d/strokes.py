"""Find swings in the playing hand's speed, split them into phases, label forehand/backhand, and
compute per-stroke metrics.

Phase definitions (from the playing hand's middle knuckle, filtered):
- contact: the peak of hand speed. For drives and topspins the ball is struck within a few
  milliseconds of peak racket speed, so this is an estimate, not an observed ball contact.
- backswing_end: the slowest moment of the hand in the 0.6 s before contact (the hand reverses).
- start: the slowest moment before backswing_end (the hand starts moving back), at most 0.8 s earlier.
- end: the slowest moment after contact within 0.7 s (follow-through finished).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from . import skeleton as S
from .kinematics import centre_of_mass, heading

METRIC_INFO: dict[str, tuple[str, str, str]] = {
    # key: (label, unit, help)
    "peak_hand_speed": ("Peak hand speed", "m/s", "Fastest speed of the playing hand (knuckles) in the swing; racket speed is higher."),
    "peak_racket_speed": ("Peak racket speed", "m/s", "Fastest speed of the racket head near contact, from tracking the blade in the video (experimental; shown only when the blade was seen in most frames before contact)."),
    "racket_detected_fraction": ("Racket seen before contact", "", "Share of the 6 frames up to contact where the blade was found in the video (1 = all)."),
    "peak_hand_accel": ("Peak hand acceleration", "m/s²", "Largest acceleration of the playing hand during the forward swing."),
    "backswing_time": ("Backswing time", "s", "From the hand starting back to the hand turning forward."),
    "forward_swing_time": ("Forward swing time", "s", "From the end of the backswing to contact (peak hand speed)."),
    "follow_through_time": ("Follow-through time", "s", "From contact until the hand slows to a stop."),
    "forward_path_length": ("Forward swing path", "m", "Distance the hand travels from the end of the backswing to contact."),
    "contact_height": ("Contact height", "m", "Height of the hand above the floor at contact."),
    "contact_in_front": ("Contact in front of hips", "m", "How far in front of the hips (towards where you face) the hand is at contact."),
    "contact_side": ("Contact distance to the side", "m", "Sideways distance of the hand from the hips at contact."),
    "elbow_angle_contact": ("Elbow angle at contact", "deg", "180 is a straight arm."),
    "elbow_angle_backswing": ("Elbow angle at end of backswing", "deg", "180 is a straight arm."),
    "trunk_rotation": ("Shoulder rotation in forward swing", "deg", "How much the shoulder line turns from end of backswing to contact."),
    "pelvis_rotation": ("Hip rotation in forward swing", "deg", "How much the hip line turns from end of backswing to contact."),
    "x_factor_max": ("Max shoulder-hip separation", "deg", "Largest twist between shoulder line and hip line during the stroke."),
    "peak_pelvis_angvel": ("Peak hip rotation speed", "deg/s", "Fastest turning speed of the hips in the stroke direction."),
    "peak_trunk_angvel": ("Peak shoulder rotation speed", "deg/s", "Fastest turning speed of the shoulder line in the stroke direction."),
    "t_pelvis_peak": ("Hip speed peak timing", "ms", "When hip rotation is fastest, relative to contact (negative = before)."),
    "t_trunk_peak": ("Shoulder speed peak timing", "ms", "When shoulder rotation is fastest, relative to contact."),
    "t_elbow_peak": ("Elbow speed peak timing", "ms", "When the elbow moves fastest, relative to contact."),
    "knee_flexion_backswing": ("Knee bend at end of backswing", "deg", "Playing-side knee bend (0 = straight) when the forward swing starts."),
    "knee_flexion_min_backswing": ("Deepest knee bend in stroke", "deg", "Most bend of either knee before contact (0 = straight)."),
    "com_shift_forward_swing": ("Weight shift in forward swing", "m", "Horizontal travel of the estimated centre of mass from end of backswing to contact."),
    "com_drop": ("Centre of mass lowering", "m", "How much lower the centre of mass is at end of backswing than at the start."),
    "trunk_lean_contact": ("Trunk lean at contact", "deg", "Trunk tilt from vertical at contact."),
}


def detect_handedness(P: np.ndarray, fps: float) -> str:
    v = np.gradient(P, 1 / fps, axis=0)
    sp_r = np.linalg.norm(v[:, S.IDX["r_hand_mid"]], axis=-1)
    sp_l = np.linalg.norm(v[:, S.IDX["l_hand_mid"]], axis=-1)
    return "right" if np.percentile(sp_r, 97) >= np.percentile(sp_l, 97) else "left"


def _argmin_in(x: np.ndarray, a: int, b: int) -> int:
    a, b = max(0, a), min(len(x), b)
    if b <= a:
        return a
    return a + int(np.argmin(x[a:b]))


def find_strokes(hand_speed: np.ndarray, fps: float, valid: np.ndarray, min_peak: float | None = None,
                 hand_vel: np.ndarray | None = None, min_forward: float = 0.2,
                 hand_pos: np.ndarray | None = None) -> list[dict]:
    """hand_vel (F x 3, world frame): if given, a peak only counts as a stroke when the hand moves along
    the clip's dominant swing direction at the peak. That direction is the speed-weighted mean of the hand's
    direction at all candidate peaks: strokes are faster than the recovery movements that go the other way,
    so they dominate it. (The chest direction is not used: in a sideways forehand stance it is ~70° off the
    swing direction, which dropped real strokes.) For mixed forehand/backhand play the sideways parts
    cancel and the shared "towards the table" part remains."""
    sp = np.where(valid, hand_speed, 0)
    if min_peak is None:
        hi = np.percentile(sp[valid], 98) if valid.any() else 0
        min_peak = max(1.5, 0.35 * hi)
    peaks, _ = find_peaks(sp, height=min_peak, distance=int(0.35 * fps), prominence=0.5 * min_peak)
    if hand_vel is not None and len(peaks):
        u = hand_vel[peaks] / (np.linalg.norm(hand_vel[peaks], axis=1, keepdims=True) + 1e-9)
        d = (u * (sp[peaks] ** 2)[:, None]).sum(0)
        d /= np.linalg.norm(d) + 1e-9
        peaks = peaks[u @ d >= min_forward]
    else:
        d = None
    if hand_pos is not None and d is not None:
        return _events_from_position(sp, hand_pos @ d, peaks, fps, valid)
    out = []
    prev_end = 0
    for p in peaks:
        bs_end = _argmin_in(sp, p - int(0.6 * fps), p - int(0.04 * fps))
        start = _argmin_in(sp, max(prev_end, bs_end - int(0.8 * fps)), bs_end - int(0.05 * fps))
        end = _argmin_in(sp, p + int(0.04 * fps), p + int(0.7 * fps))
        if not valid[max(start, 0):end + 1].mean() > 0.8:
            continue
        if bs_end <= start:
            start = max(prev_end, bs_end - int(0.3 * fps))
        out.append({"start": int(start), "backswing_end": int(bs_end), "contact": int(p), "end": int(end)})
        prev_end = int(p)
    return out


def _events_from_position(sp: np.ndarray, x: np.ndarray, peaks: np.ndarray, fps: float, valid: np.ndarray) -> list[dict]:
    """Phase events from the hand's position along the swing direction (x), which is steadier than
    speed minima and matches how lab studies define them:
    backswing_end = hand furthest back before contact; end = hand furthest forward after contact
    (follow-through done). start stays the slowest moment before backswing_end: in continuous rallies the
    "furthest forward" point before the backswing is the previous follow-through, which made backswing
    times long and noisy (tested on IMG_6730/6731)."""
    from scipy.ndimage import uniform_filter1d
    xs = uniform_filter1d(x, size=max(1, int(0.05 * fps)))
    out = []
    prev_c = 0
    for k, p in enumerate(peaks):
        nxt = peaks[k + 1] if k + 1 < len(peaks) else len(xs)
        a = max(prev_c + int(0.1 * fps), p - int(0.7 * fps))
        bs_end = a + int(np.argmin(xs[a:p])) if p > a else p - 1
        start = _argmin_in(sp, max(prev_c, bs_end - int(0.8 * fps)), bs_end - int(0.05 * fps))
        if start >= bs_end:
            start = max(prev_c, bs_end - int(0.3 * fps))
        b = min(nxt - int(0.1 * fps), p + int(0.7 * fps))
        end = p + int(np.argmax(xs[p:b])) if b > p else p + 1
        if not valid[max(start, 0):end + 1].mean() > 0.8:
            continue
        out.append({"start": int(start), "backswing_end": int(bs_end), "contact": int(p), "end": int(max(end, p + 1))})
        prev_c = int(p)
    return out


def classify(P: np.ndarray, fr: dict, fps: float, hand: str) -> tuple[str, float]:
    """Forehand if the hand meets the ball on the playing-hand side of the body moving across;
    backhand if in front of/across the body moving out. Body frame from the shoulder line."""
    I = S.IDX
    h = "r" if hand == "right" else "l"
    c = fr["contact"]
    w = slice(max(0, c - 2), min(len(P), c + 3))
    mid_sh = 0.5 * (P[w, I["l_shoulder"]] + P[w, I["r_shoulder"]]).mean(0)
    mid_hip = 0.5 * (P[w, I["l_hip"]] + P[w, I["r_hip"]]).mean(0)
    left = (P[w, I["l_hip"]] - P[w, I["r_hip"]]).mean(0)  # hips: less twisted than shoulders at contact
    left[1] = 0
    left /= np.linalg.norm(left) + 1e-9
    hand_p = P[w, I[f"{h}_hand_mid"]].mean(0)
    ref = 0.5 * (mid_sh + mid_hip)
    lat = (hand_p - ref) @ left  # + = towards the subject's left
    v = np.gradient(P[:, I[f"{h}_hand_mid"]], 1 / fps, axis=0)[w].mean(0)
    vlat = v @ left
    sgn = 1.0 if hand == "right" else -1.0  # mirror for left-handers
    score = sgn * (-lat / 0.15 + vlat / 2.0)  # > 0: forehand
    conf = float(np.tanh(abs(score) / 1.5))
    if conf < 0.25:
        return "unknown", conf
    return ("forehand" if score > 0 else "backhand"), conf


# Ball meets racket this long before the peak hand speed (eval/ball: 16 hand-checked strokes -1.6 ± 0.4 frames,
# 46 detector-fitted strokes -1.2 ± 0.7 frames at 60 fps). "At contact" metrics are read at peak - this.
BALL_CONTACT_BEFORE_PEAK_S = 0.025


def ball_contact_frame(fr: dict, fps: float) -> float:
    """Estimated ball-contact time in (fractional) frames."""
    return max(float(fr["contact"]) - BALL_CONTACT_BEFORE_PEAK_S * fps, float(fr["backswing_end"]))


def _at(x: np.ndarray, t: float):
    """Linear interpolation of x (T, ...) at fractional frame t."""
    i = int(np.floor(t))
    w = t - i
    j = min(i + 1, len(x) - 1)
    return (1 - w) * x[i] + w * x[j]


def stroke_metrics(P: np.ndarray, ser: dict[str, np.ndarray], fr: dict, fps: float, hand: str) -> dict[str, float]:
    I = S.IDX
    h = "r" if hand == "right" else "l"
    s, b, c, e = fr["start"], fr["backswing_end"], fr["contact"], fr["end"]
    ms = 1000.0 / fps
    m: dict[str, float] = {}
    hs, ha = ser["hand_speed"], ser["hand_accel"]
    m["peak_hand_speed"] = float(hs[c])
    m["peak_hand_accel"] = float(ha[b:c + 1].max()) if c > b else float(ha[c])
    m["backswing_time"] = (b - s) / fps
    m["forward_swing_time"] = (c - b) / fps
    m["follow_through_time"] = (e - c) / fps
    hp = P[:, I[f"{h}_hand_mid"]]
    m["forward_path_length"] = float(np.linalg.norm(np.diff(hp[b:c + 1], axis=0), axis=-1).sum())
    tb = ball_contact_frame(fr, fps)
    hpb = _at(hp, tb)
    mid_hip = 0.5 * (P[:, I["l_hip"]] + P[:, I["r_hip"]])
    mhb = _at(mid_hip, tb)
    m["contact_height"] = float(hpb[1])
    m["contact_in_front"] = float(hpb[2] - mhb[2])
    m["contact_side"] = float(abs(hpb[0] - mhb[0]))
    m["elbow_angle_contact"] = float(_at(ser["elbow_angle"], tb))
    m["elbow_angle_backswing"] = float(ser["elbow_angle"][b])

    tru = heading(P[:, I["l_shoulder"]], P[:, I["r_shoulder"]])
    pel = heading(P[:, I["l_hip"]], P[:, I["r_hip"]])
    m["trunk_rotation"] = float(abs(tru[c] - tru[b]))
    m["pelvis_rotation"] = float(abs(pel[c] - pel[b]))
    xf = ser["x_factor"][s:c + 1]
    m["x_factor_max"] = float(np.max(np.abs(xf - np.median(ser["x_factor"])))) if len(xf) else 0.0

    # rotation speeds in the direction the trunk turns during the forward swing
    direction = np.sign(tru[c] - tru[b]) or 1.0
    win = slice(max(s, b - int(0.1 * fps)), min(len(P), c + int(0.08 * fps)))
    pav = direction * ser["pelvis_angvel"][win]
    tav = direction * ser["trunk_angvel"][win]
    eav = ser["elbow_speed"][win]
    m["peak_pelvis_angvel"] = float(pav.max())
    m["peak_trunk_angvel"] = float(tav.max())
    m["t_pelvis_peak"] = float((win.start + int(np.argmax(pav)) - c) * ms)
    m["t_trunk_peak"] = float((win.start + int(np.argmax(tav)) - c) * ms)
    m["t_elbow_peak"] = float((win.start + int(np.argmax(eav)) - c) * ms)

    knee = ser[f"knee_angle_{h}"]
    # deepest bend within ±0.1 s of the end of the backswing: steadier than the single frame
    kw = knee[max(0, b - int(0.1 * fps)):b + int(0.1 * fps) + 1]
    m["knee_flexion_backswing"] = float(180 - np.min(kw)) if len(kw) else float(180 - knee[b])
    both = np.minimum(ser["knee_angle_l"][s:c + 1], ser["knee_angle_r"][s:c + 1])
    m["knee_flexion_min_backswing"] = float(180 - both.min()) if len(both) else float("nan")

    com = np.stack([ser["com_x"], ser["com_y"], ser["com_z"]], -1)
    m["com_shift_forward_swing"] = float(np.linalg.norm((com[c] - com[b])[[0, 2]]))
    m["com_drop"] = float(com[s, 1] - com[b, 1])
    m["trunk_lean_contact"] = float(_at(ser["trunk_lean"], tb))
    return m


def mirror_pose(P: np.ndarray) -> np.ndarray:
    """Mirror a world-frame pose sequence left<->right (x -> -x, swap l_/r_ joints)."""
    Q = P.copy()
    Q[..., 0] *= -1
    perm = []
    for n in S.JOINTS:
        if n.startswith("l_"):
            perm.append(S.IDX["r_" + n[2:]])
        elif n.startswith("r_"):
            perm.append(S.IDX["l_" + n[2:]])
        else:
            perm.append(S.IDX[n])
    return Q[..., perm, :]


def canonical_stroke(P: np.ndarray, contact: int, fps: float, hand: str, height_m: float,
                     t_before: float = 0.7, t_after: float = 0.5, out_hz: float = 60.0) -> np.ndarray | None:
    """Resample a stroke around contact onto a fixed time grid, pelvis at origin at contact,
    mirrored to right-handed and scaled to a 1.75 m person. Returns T x J x 3 or None."""
    t_rel = np.arange(-t_before, t_after + 1e-9, 1 / out_hz)
    src_t = (np.arange(len(P)) - contact) / fps
    if src_t[0] > -t_before or src_t[-1] < t_after:
        return None
    Q = np.empty((len(t_rel), P.shape[1], 3))
    for j in range(P.shape[1]):
        for k in range(3):
            Q[:, j, k] = np.interp(t_rel, src_t, P[:, j, k])
    I = S.IDX
    pel = 0.5 * (P[contact, I["l_hip"]] + P[contact, I["r_hip"]])
    Q[..., 0] -= pel[0]
    Q[..., 2] -= pel[2]
    if hand == "left":
        Q = mirror_pose(Q)
    return Q * (1.75 / height_m)


def stroke_t_rel(t_before: float = 0.7, t_after: float = 0.5, out_hz: float = 60.0) -> np.ndarray:
    return np.arange(-t_before, t_after + 1e-9, 1 / out_hz)


__all__ = ["METRIC_INFO", "detect_handedness", "find_strokes", "classify", "stroke_metrics", "canonical_stroke",
           "stroke_t_rel", "mirror_pose", "centre_of_mass"]
