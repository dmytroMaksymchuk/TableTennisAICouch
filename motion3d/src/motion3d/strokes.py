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
    "racket_face_angle": ("Racket face angle at contact", "Â°", "Tilt of the hitting face at ball contact from the blade's outline in the video (experimental): below 0 closed (face turned down), above 0 open, within Â±15Â° about vertical. Shown only when the blade was seen sharply just before contact."),
    "ready_before_bounce": ("Ready before the bounce", "ms", "How long before the incoming ball bounced on your side your backswing was complete (+ = early, - = late). Experimental: bounce from the 3D ball fit."),
    "ball_speed_in": ("Incoming ball speed", "m/s", "Speed of the ball just before your racket meets it (experimental: 3D fit of the tracked ball)."),
    "ball_speed_out": ("Outgoing ball speed", "m/s", "Speed of the ball just after it leaves your racket (experimental: 3D fit of the tracked ball)."),
    "distance_behind_table": ("Distance behind the table", "m", "How far behind the nearer end line your hips are at contact (table found in the video)."),
    "position_across_table": ("Position across the table", "m", "Where your hips are across the table width at contact, from the side nearest the camera."),
    "peak_hand_accel": ("Peak hand acceleration", "m/sÂ²", "Largest acceleration of the playing hand during the forward swing."),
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
    # --- coaching metrics (added for the coaching engine; see coaching.py for targets and sources)
    "chain_lag_pelvis_trunk": ("Hip-to-shoulder delay", "ms", "Time from the hips' fastest turn to the shoulders' fastest turn (positive = hips first, as in the kinetic chain)."),
    "trunk_pelvis_speed_ratio": ("Shoulder/hip turn speed ratio", "", "Peak shoulder-line turning speed divided by peak hip turning speed (above 1 = the trunk speeds the turn up)."),
    "t_wrist_peak": ("Wrist speed peak timing", "ms", "When the wrist moves fastest, relative to peak hand speed (negative = before)."),
    "accel_time_25": ("Acceleration time", "ms", "How long the hand takes to go from a quarter of its contact speed to contact: short = a sharp, late acceleration."),
    "swing_up_angle": ("Swing path angle at contact", "deg", "Direction of the hand at ball contact above horizontal: ~10-30 = drive, ~30-45 = topspin, above ~45 = loop against backspin."),
    "contact_above_waist": ("Contact height above hips", "m", "Height of the hand above the hip joints at ball contact."),
    "contact_height_ratio": ("Contact height / body height", "", "Hand height at contact as a share of your height (elite cross-court topspin: racket at ~0.6)."),
    "finish_above_shoulder": ("Finish height vs shoulder", "m", "Highest point of the hand in the follow-through, above (+) or below (-) the playing shoulder."),
    "finish_height_ratio": ("Finish height / body height", "", "Highest hand position in the follow-through as a share of your height (elite: racket at ~0.9)."),
    "elbow_angle_finish": ("Elbow angle at finish", "deg", "Playing elbow angle at the end of the follow-through (180 = straight; elite topspin closes to ~90)."),
    "finish_across": ("Finish across the body", "m", "How far past the body's centre line (towards the free-arm side) the hand ends the follow-through."),
    "weight_rear_backswing": ("Weight position at end of backswing", "", "Centre of mass between the feet at end of backswing: 0 = over the playing-side (rear) foot, 1 = over the other foot."),
    "weight_finish": ("Weight position at finish", "", "Centre of mass between the feet at the end of the follow-through (0 = rear foot, 1 = front foot)."),
    "weight_transfer": ("Weight transfer", "", "How far the centre of mass moves from the rear towards the front foot from end of backswing to finish, as a share of stance width."),
    "stance_width": ("Stance width", "m", "Distance between the ankles at the end of the backswing."),
    "stance_width_ratio": ("Stance width / shoulder width", "", "Ankle distance divided by shoulder width at the end of the backswing."),
    "ready_knee_flexion": ("Knee bend in ready position", "deg", "Average bend of both knees (0 = straight) when the stroke starts."),
    "free_arm_elevation": ("Free arm lift", "deg", "Angle of the non-playing upper arm away from the trunk at the end of the backswing (0 = hanging down)."),
    "free_hand_speed": ("Free arm activity", "m/s", "Fastest speed of the non-playing hand during the forward swing (a still, hanging arm is ~0.5 m/s)."),
    "recovery_time": ("Recovery time", "s", "From the end of the follow-through until the hand is back in front of the body, ready for the next ball."),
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
    so they dominate it. (The chest direction is not used: in a sideways forehand stance it is ~70Â° off the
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
        thr = min_forward
        # Strong players recover as fast as they swing, so the peaks form two direction groups (stroke and
        # recovery) and the weighted mean can land between them or on the recovery. Split the peaks into two
        # groups; strokes are the group that rises (topspin, drives and backhands go up, the recovery comes down).
        if len(peaks) >= 6:
            wgt = sp[peaks] ** 2
            c = np.stack([u[np.argmax(wgt)], -u[np.argmax(wgt)]])
            for _ in range(10):
                lab = np.argmax(u @ c.T, axis=1)
                for k in range(2):
                    if (lab == k).any():
                        m = (u[lab == k] * wgt[lab == k, None]).sum(0)
                        c[k] = m / (np.linalg.norm(m) + 1e-9)
            n_k = np.bincount(lab, minlength=2)
            if n_k.min() >= 0.25 * len(peaks) and c[0] @ c[1] < 0.5:   # two real groups
                k_st = int(np.argmax(c[:, 1])) if abs(c[0, 1] - c[1, 1]) > 0.15 else \
                    int(np.argmax([wgt[lab == k].sum() for k in range(2)]))
                d = c[k_st]
                keep = (u @ c[k_st] >= u @ c[1 - k_st]) & (u @ d >= min_forward)
                # a recovery follows a stroke within ~0.7 s; a "recovery-like" peak with no stroke just before it
                # is a stroke in an unusual direction, keep it
                st_t = peaks[keep]
                for i_, pk in enumerate(peaks):
                    if not keep[i_] and u[i_] @ d > -0.2 and not ((st_t < pk) & (st_t > pk - 0.7 * fps)).any():
                        keep[i_] = True
                thr = None
        peaks = peaks[keep] if thr is None else peaks[u @ d >= thr]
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
    # hips are less twisted than shoulders at contact, but their direction flips when they line up with the
    # camera (end-on views): use hips + shoulders, and the clip's typical direction to settle the sign
    left = ((P[w, I["l_hip"]] - P[w, I["r_hip"]]) + 0.5 * (P[w, I["l_shoulder"]] - P[w, I["r_shoulder"]])).mean(0)
    clip_left = np.nanmedian((P[:, I["l_hip"]] - P[:, I["r_hip"]]) + (P[:, I["l_shoulder"]] - P[:, I["r_shoulder"]]), axis=0)
    clip_left[1] = 0
    if left @ clip_left < 0:
        left = -left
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


# Ball meets racket this long before the peak hand speed (eval/ball: 16 hand-checked strokes -1.6 Â± 0.4 frames,
# 46 detector-fitted strokes -1.2 Â± 0.7 frames at 60 fps). "At contact" metrics are read at peak - this.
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


def stroke_metrics(P: np.ndarray, ser: dict[str, np.ndarray], fr: dict, fps: float, hand: str,
                   height_m: float | None = None, next_start: int | None = None) -> dict[str, float]:
    """Per-stroke metrics (keys in METRIC_INFO). height_m enables the *_ratio metrics; next_start (frame of
    the next stroke's start) bounds the recovery search."""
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
    # deepest bend within Â±0.1 s of the end of the backswing: steadier than the single frame
    kw = knee[max(0, b - int(0.1 * fps)):b + int(0.1 * fps) + 1]
    m["knee_flexion_backswing"] = float(180 - np.min(kw)) if len(kw) else float(180 - knee[b])
    both = np.minimum(ser["knee_angle_l"][s:c + 1], ser["knee_angle_r"][s:c + 1])
    m["knee_flexion_min_backswing"] = float(180 - both.min()) if len(both) else float("nan")

    com = np.stack([ser["com_x"], ser["com_y"], ser["com_z"]], -1)
    m["com_shift_forward_swing"] = float(np.linalg.norm((com[c] - com[b])[[0, 2]]))
    m["com_drop"] = float(com[s, 1] - com[b, 1])
    m["trunk_lean_contact"] = float(_at(ser["trunk_lean"], tb))
    m.update(_coaching_metrics(P, ser, fr, fps, hand, tb, m, height_m, next_start))
    return m


def _coaching_metrics(P, ser, fr, fps, hand, tb, m, height_m, next_start) -> dict[str, float]:
    """Metrics used by the coaching engine: kinetic-chain timing, swing path, finish, weight transfer,
    stance, free arm, recovery. World frame: +y up."""
    I = S.IDX
    h, o = ("r", "l") if hand == "right" else ("l", "r")
    s, b, c, e = fr["start"], fr["backswing_end"], fr["contact"], fr["end"]
    T = len(P)
    ms = 1000.0 / fps
    out: dict[str, float] = {}
    hp = P[:, I[f"{h}_hand_mid"]]
    hs = ser["hand_speed"]

    # kinetic chain: hip -> shoulder delay and speed-up
    out["chain_lag_pelvis_trunk"] = m["t_trunk_peak"] - m["t_pelvis_peak"]
    out["trunk_pelvis_speed_ratio"] = m["peak_trunk_angvel"] / m["peak_pelvis_angvel"] if m["peak_pelvis_angvel"] > 20 else float("nan")
    win = slice(max(s, b - int(0.1 * fps)), min(T, c + int(0.08 * fps)))
    ws = ser["wrist_speed"][win]
    out["t_wrist_peak"] = float((win.start + int(np.argmax(ws)) - c) * ms)

    # acceleration time: from 25 % of the contact speed to ball contact (Iino & Kojima use the racket)
    v_c = float(_at(hs, tb))
    thr = 0.25 * v_c
    k = int(np.floor(tb))
    while k > b and hs[k] > thr:
        k -= 1
    if hs[k] <= thr < hs[k + 1]:
        k_f = k + (thr - hs[k]) / (hs[k + 1] - hs[k])
    else:
        k_f = float(k)
    out["accel_time_25"] = float((tb - k_f) * ms)

    # swing path direction at ball contact (hand velocity, central difference on the filtered path)
    v = np.gradient(hp, 1 / fps, axis=0)
    vb = _at(v, tb)
    out["swing_up_angle"] = float(np.degrees(np.arctan2(vb[1], np.linalg.norm(vb[[0, 2]]) + 1e-9)))

    hpb = _at(hp, tb)
    mid_hip = 0.5 * (P[:, I["l_hip"]] + P[:, I["r_hip"]])
    out["contact_above_waist"] = float(hpb[1] - _at(mid_hip, tb)[1])
    out["contact_height_ratio"] = float(hpb[1] / height_m) if height_m else float("nan")

    # follow-through finish: highest hand point between contact and shortly after the end of the stroke
    fe = min(T, e + int(0.15 * fps) + 1, next_start if next_start is not None else T)
    fe = max(fe, c + 2)
    kf = c + int(np.argmax(hp[c:fe, 1]))
    out["finish_above_shoulder"] = float(hp[kf, 1] - P[kf, I[f"{h}_shoulder"], 1])
    out["finish_height_ratio"] = float(hp[kf, 1] / height_m) if height_m else float("nan")
    out["elbow_angle_finish"] = float(np.min(ser["elbow_angle"][c:fe]))  # most closed after contact
    # across the body: past the mid-shoulder point, towards the free-arm side (sign-safe for both hands)
    side = P[e, I[f"{o}_shoulder"]] - P[e, I[f"{h}_shoulder"]]
    side[1] = 0
    side /= np.linalg.norm(side) + 1e-9
    mid_sh_e = 0.5 * (P[e, I["l_shoulder"]] + P[e, I["r_shoulder"]])
    out["finish_across"] = float((hp[e] - mid_sh_e) @ side)

    # weight transfer: centre of mass between the feet (0 = playing-side/rear ankle, 1 = other ankle)
    com = np.stack([ser["com_x"], ser["com_y"], ser["com_z"]], -1)
    ra, fa = P[:, I[f"{h}_ankle"]], P[:, I[f"{o}_ankle"]]

    def wpos(t: int) -> float:
        a = (fa[t] - ra[t])[[0, 2]]
        n2 = float(a @ a)
        if n2 < 0.01 ** 2:
            return float("nan")
        return float(((com[t] - ra[t])[[0, 2]] @ a) / n2)

    wb = wpos(b)
    # finish: the most-forward weight position between contact and end of the stroke (+0.15 s)
    wf = max((wpos(t) for t in range(c, fe)), default=float("nan"))
    out["weight_rear_backswing"] = wb
    out["weight_finish"] = wf
    out["weight_transfer"] = wf - wb
    sw = float(np.linalg.norm((fa[b] - ra[b])[[0, 2]]))
    shw = float(np.linalg.norm(P[b, I["l_shoulder"]] - P[b, I["r_shoulder"]]))
    out["stance_width"] = sw
    out["stance_width_ratio"] = sw / shw if shw > 0.05 else float("nan")
    out["ready_knee_flexion"] = float(180 - 0.5 * (ser["knee_angle_l"][s] + ser["knee_angle_r"][s]))

    # free (non-playing) arm
    mid_sh = 0.5 * (P[:, I["l_shoulder"]] + P[:, I["r_shoulder"]])
    down = mid_hip[b] - mid_sh[b]
    ua = P[b, I[f"{o}_elbow"]] - P[b, I[f"{o}_shoulder"]]
    cosv = float(down @ ua / (np.linalg.norm(down) * np.linalg.norm(ua) + 1e-9))
    out["free_arm_elevation"] = float(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
    fv = np.linalg.norm(np.gradient(P[:, I[f"{o}_hand_mid"]], 1 / fps, axis=0), axis=-1)
    out["free_hand_speed"] = float(fv[b:c + 1].max()) if c > b else float(fv[c])

    # recovery: after the follow-through, time until the hand is back to the middle of its forward swing
    d = (hp[c] - hp[b])[[0, 2]]
    dn = np.linalg.norm(d)
    rec = float("nan")
    if dn > 0.05:
        d = d / dn
        x = hp[:, [0, 2]] @ d
        target = x[b] + 0.5 * (x[c] - x[b])
        lim = min(T, e + int(1.2 * fps))
        back = np.nonzero(x[e:lim] <= target)[0]
        if len(back):
            rec = float(back[0] / fps)
    out["recovery_time"] = rec
    return out


def stroke_quality(strokes: list[dict], arm_score: np.ndarray, valid: np.ndarray, fps: float) -> None:
    """Add `quality` (0..1) and `quality_notes` to each stroke dict (in place): how much to trust its numbers.

    Factors (multiplied): 2D keypoint confidence of the playing arm in the stroke window (RTMW scores;
    0.35 or lower is poor, 0.75+ good), share of tracked frames, racket seen before contact (if tracked),
    stroke cut by the clip start/end or a very short backswing (partial swing), forehand/backhand label
    confidence, and how unusual the swing is against the player's other strokes of the same type (robust
    z of speed, forward-swing time, swing path, contact point). An unusual swing is not wrong, but it is
    often a mis-hit, a different ball or a detection error, so its numbers weigh less."""
    T = len(valid)
    keys = ["peak_hand_speed", "forward_swing_time", "swing_up_angle", "contact_in_front", "contact_height"]
    med: dict[tuple, tuple[float, float]] = {}
    for typ in {s_["type"] for s_ in strokes}:
        ss = [s_ for s_ in strokes if s_["type"] == typ]
        for k in keys:
            v = np.array([s_["metrics"].get(k, {}).get("value") for s_ in ss if s_["metrics"].get(k, {}).get("value") is not None], float)
            if len(v) >= 5:
                m = float(np.median(v))
                mad = float(1.4826 * np.median(np.abs(v - m))) or 1e-6
                med[(typ, k)] = (m, mad)
    for s_ in strokes:
        fr = s_["frames"]
        a, b = max(0, fr["start"]), min(T, fr["end"] + 1)
        notes = []
        sc = float(np.nanmean(arm_score[a:b])) if b > a else 0.0
        q_kp = float(np.clip((sc - 0.35) / 0.4, 0.0, 1.0))
        if q_kp < 0.6:
            notes.append(f"playing arm hard to see (keypoint confidence {sc:.2f})")
        vf = float(valid[a:b].mean()) if b > a else 0.0
        q_valid = float(np.clip((vf - 0.8) / 0.2, 0.0, 1.0))
        if vf < 0.95:
            notes.append(f"body tracked in {vf:.0%} of the stroke's frames")
        q = (0.3 + 0.7 * q_kp) * (0.3 + 0.7 * q_valid)
        rk = s_["metrics"].get("racket_detected_fraction", {}).get("value")
        if rk is not None:
            q *= 0.85 + 0.15 * float(rk)
            if rk < 0.6:
                notes.append("racket blade not found in most frames before contact")
        bt = s_["metrics"].get("backswing_time", {}).get("value")
        if fr["start"] <= 1 or fr["end"] >= T - 2:
            q *= 0.5
            notes.append("cut by the start or end of the clip")
        elif bt is not None and bt < 0.1:
            q *= 0.7
            notes.append("very short backswing (partial swing or detection error)")
        tc = float(s_.get("type_confidence", 1.0))
        if tc < 0.5:
            q *= 0.7 + 0.6 * tc
            notes.append(f"forehand/backhand label uncertain ({tc:.2f})")
        zs = []
        for k in keys:
            mm = med.get((s_["type"], k))
            v = s_["metrics"].get(k, {}).get("value")
            if mm and v is not None:
                zs.append((abs(v - mm[0]) / mm[1], k))
        if zs:
            zmax, kmax = max(zs)
            if zmax > 3.0:
                q *= float(np.clip(1.0 - 0.12 * (zmax - 3.0), 0.5, 1.0))
                notes.append(f"unusual swing compared with your other {s_['type']}s ({METRIC_INFO[kmax][0].lower()})")
        s_["quality"] = round(float(np.clip(q, 0.0, 1.0)), 2)
        s_["quality_notes"] = notes


def consistency(strokes: list[dict], typ: str) -> dict[str, float]:
    """Stroke-to-stroke spread for one stroke type (from result["strokes"]): contact-point scatter
    (3D, metres, about the mean contact point relative to the hips) and per-stroke offsets."""
    ss = [s for s in strokes if s["type"] == typ]
    pts = []
    ids = []
    for s_ in ss:
        mm = s_["metrics"]
        vals = [mm.get(k, {}).get("value") for k in ("contact_in_front", "contact_side", "contact_height")]
        if all(v is not None for v in vals):
            pts.append(vals)
            ids.append(s_["id"])
    if len(pts) < 3:
        return {}
    X = np.asarray(pts, float)
    mu = np.median(X, 0)
    off = np.linalg.norm(X - mu, axis=1)
    return {"contact_spread": float(np.sqrt(np.mean(off ** 2))), "offsets": dict(zip(ids, off.round(3).tolist())),
            "n": len(pts)}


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
           "stroke_t_rel", "mirror_pose", "centre_of_mass", "consistency", "stroke_quality"]
