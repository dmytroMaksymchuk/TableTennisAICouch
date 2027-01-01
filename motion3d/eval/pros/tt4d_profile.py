"""Build a top-player reference profile from TT4D broadcast reconstructions.

    .venv/Scripts/python -I eval/pros/tt4d_profile.py [--pkl-dir data/pros/tt4d/extracted/tt4d_pickles]
                                                      [--out references/profiles/pro_tt4d.json]

What it does (details and limits in eval/pros/RESULTS.md):
1. Loads each clip with the restricted unpickler (tt4d_load.py; never plain pickle).
2. Maps the 21-joint MOTIVE skeleton (SMPL-derived, world frame X along the table, Z up) onto our
   25-joint layout, in our world convention: +y up, +z the player's average chest direction over the
   clip, x = left. Joints we do not get (nose, ears, finger knuckles, heel, big toe) are synthesised
   from the head, forearm and foot so the rest of the code runs; they are NOT measured.
3. Resamples to 60 Hz, runs our own kinematics.series() and strokes.stroke_metrics() with ball contact
   at the TT4D hit frame, labels forehand/backhand with strokes.classify().
4. Writes per-type mean/sd/n for the metrics that are meaningful at 25-50 fps, plus the mean
   time-normalised stroke (canonical_stroke, the format the 3D ghost uses).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from motion3d import kinematics as K  # noqa: E402
from motion3d import skeleton as S  # noqa: E402
from motion3d import strokes as ST  # noqa: E402
from tt4d_load import load_tt4d  # noqa: E402

OUT_HZ = 60.0
# MOTIVE21 order used by TT4D (wrist indices 8 = left, 12 = right per ttg/types/tt4d.py)
M = {"hips": 0, "spine": 1, "spine1": 2, "neck": 3, "head": 4,
     "l_clav": 5, "l_shoulder": 6, "l_elbow": 7, "l_wrist": 8,
     "r_clav": 9, "r_shoulder": 10, "r_elbow": 11, "r_wrist": 12,
     "l_hip": 13, "l_knee": 14, "l_ankle": 15, "l_toe": 16,
     "r_hip": 17, "r_knee": 18, "r_ankle": 19, "r_toe": 20}

# Metrics we publish from TT4D: angles, positions and phase timing that survive 25-50 fps per-frame SMPL.
PROFILE_METRICS = [
    "trunk_rotation", "pelvis_rotation", "x_factor_max",
    "contact_height", "contact_height_ratio", "contact_above_waist", "contact_in_front", "contact_side",
    "stance_width", "stance_width_ratio", "trunk_lean_contact", "free_arm_elevation",
    "finish_height_ratio", "finish_above_shoulder",
]
# computed and kept in the detail file, but not put in the app profile: TT4D's per-frame SMPL disagrees with
# lab motion capture by far more than the spread between players (see RESULTS.md), so a coach tip built on
# them would be driven by the 3D model, not by the players
NOT_PUBLISHED = {
    "elbow_angle_contact": "SMPL elbow ~30 deg more bent than lab mocap of national-level players (92 vs 121-129 deg)",
    "elbow_angle_backswing": "same SMPL elbow bias",
    "elbow_angle_finish": "same SMPL elbow bias",
    "knee_flexion_backswing": "SMPL knees ~30 deg more bent than lab mocap (77 vs 45 deg)",
    "knee_flexion_min_backswing": "same SMPL knee bias",
    "ready_knee_flexion": "same SMPL knee bias",
    "backswing_time": "phase events from a damped per-frame SMPL hand at 25-30 fps",
    "forward_swing_time": "phase events from a damped per-frame SMPL hand: 0.26 s vs 0.11 s in lab studies",
}
# computed but not published: speeds/accelerations need >= 60 fps and a clean hand; peak timing is at the
# frame resolution (20-40 ms) of the source
UNAVAILABLE = {
    "peak_hand_speed": "25-50 fps per-frame SMPL: hand speed is not measurable",
    "peak_racket_speed": "no racket in TT4D",
    "racket_detected_fraction": "no racket in TT4D",
    "peak_hand_accel": "needs >= 60 fps",
    "peak_pelvis_angvel": "needs >= 60 fps",
    "peak_trunk_angvel": "needs >= 60 fps",
    "trunk_pelvis_speed_ratio": "needs >= 60 fps",
    "accel_time_25": "needs >= 60 fps",
    "free_hand_speed": "needs >= 60 fps",
    "t_pelvis_peak": "frame resolution 20-40 ms at the source; see RESULTS.md",
    "t_trunk_peak": "frame resolution 20-40 ms at the source; see RESULTS.md",
    "t_elbow_peak": "frame resolution 20-40 ms at the source",
    "t_wrist_peak": "frame resolution 20-40 ms at the source",
    "chain_lag_pelvis_trunk": "frame resolution 20-40 ms at the source; see RESULTS.md",
    "swing_up_angle": "hand direction from per-frame SMPL wrists is too noisy at 25-50 fps",
    "forward_path_length": "hand path from per-frame SMPL wrists is too noisy",
    "follow_through_time": "end of follow-through often cut by the next shot in rallies",
    "recovery_time": "rally play: the next shot interrupts recovery",
    "com_shift_forward_swing": "head/hand joints are synthesised; centre of mass is approximate",
    "com_drop": "head/hand joints are synthesised; centre of mass is approximate",
    "weight_rear_backswing": "centre of mass is approximate",
    "weight_finish": "centre of mass is approximate",
    "weight_transfer": "centre of mass is approximate",
    "finish_across": "hand path too noisy",
}


def _unit(v, axis=-1):
    return v / (np.linalg.norm(v, axis=axis, keepdims=True) + 1e-9)


def to_our_frame(Q: np.ndarray) -> tuple[np.ndarray, dict]:
    """TT4D world (X along table, Y across, Z up) -> ours (+y up, +z average chest direction, x left),
    floor at y = 0. Q: T x 21 x 3."""
    s = np.sign(np.nanmean(Q[:, M["hips"], 0])) or -1.0
    # facing the table: z = -s X, y = Z, x = y cross z  (right-handed)
    A = np.array([[0, -s, 0], [0, 0, 1], [-s, 0, 0]], float) if s > 0 else np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    P = Q @ A.T
    up = np.array([0.0, 1.0, 0.0])
    left = _unit(P[:, M["l_hip"]] - P[:, M["r_hip"]]) + _unit(P[:, M["l_shoulder"]] - P[:, M["r_shoulder"]])
    left[:, 1] = 0
    Lm = _unit(_unit(left).mean(0))
    fwd = np.cross(Lm, up)
    R = np.stack([Lm, up, fwd])
    P = P @ R.T
    toe_y = np.minimum(P[:, M["l_toe"], 1], P[:, M["r_toe"], 1])
    floor = float(np.median(toe_y) - 0.03)
    P[..., 1] -= floor
    chest_vs_table = float(np.degrees(np.arctan2(fwd[0], fwd[2])))
    return P, {"side_sign": float(s), "chest_vs_table_deg": round(chest_vs_table, 1), "floor_shift_m": round(-floor, 3)}


def to_our_joints(P21: np.ndarray) -> np.ndarray:
    """21 MOTIVE joints (our frame) -> our 25 joints. Synthesised: nose, ears, knuckles, heel, big toe."""
    T = len(P21)
    out = np.zeros((T, S.J, 3))
    I = S.IDX
    g = lambda k: P21[:, M[k]]  # noqa: E731
    for n in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
              "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"):
        out[:, I[n]] = g(n)
    up = np.array([0.0, 1.0, 0.0])
    left = g("l_shoulder") - g("r_shoulder")
    left[:, 1] = 0
    left = _unit(left)
    fwd = np.cross(left, up)
    head = g("head")
    out[:, I["nose"]] = head + 0.09 * fwd + 0.01 * up
    out[:, I["l_ear"]] = head + 0.075 * left - 0.01 * fwd
    out[:, I["r_ear"]] = head - 0.075 * left - 0.01 * fwd
    for s in ("l", "r"):
        fa = _unit(g(f"{s}_wrist") - g(f"{s}_elbow"))
        lat = _unit(np.cross(fa, up))
        mid = g(f"{s}_wrist") + 0.085 * fa
        out[:, I[f"{s}_hand_mid"]] = mid
        out[:, I[f"{s}_hand_index"]] = mid - 0.005 * fa + 0.02 * lat
        out[:, I[f"{s}_hand_pinky"]] = mid - 0.015 * fa - 0.02 * lat
        foot = g(f"{s}_toe") - g(f"{s}_ankle")
        foot[:, 1] = 0
        foot = _unit(foot)
        out[:, I[f"{s}_heel"]] = g(f"{s}_ankle") - 0.05 * foot - 0.05 * up
        out[:, I[f"{s}_bigtoe"]] = g(f"{s}_toe") + 0.04 * foot - 0.02 * up
    return out


def resample(P: np.ndarray, fps: float, hz: float = OUT_HZ) -> np.ndarray:
    t = np.arange(len(P)) / fps
    t2 = np.arange(0, t[-1] + 1e-9, 1 / hz)
    return CubicSpline(t, P, axis=0)(t2)


def height_from_bones(P21: np.ndarray) -> float:
    d = lambda a, b: float(np.median(np.linalg.norm(P21[:, M[a]] - P21[:, M[b]], axis=-1)))  # noqa: E731
    shank = 0.5 * (d("l_knee", "l_ankle") + d("r_knee", "r_ankle"))
    thigh = 0.5 * (d("l_hip", "l_knee") + d("r_hip", "r_knee"))
    torso = 0.5 * (d("l_shoulder", "l_hip") + d("r_shoulder", "r_hip"))
    return (shank + thigh + torso) / S.STATURE_CHAIN_FRACTION


def check_sides(P21: np.ndarray) -> float:
    """Share of frames where joints 13 (and 6) are on the player's left, judged from the toes' direction."""
    up = np.array([0.0, 0.0, 1.0])
    toe = 0.5 * (P21[:, 16] + P21[:, 20]) - 0.5 * (P21[:, 15] + P21[:, 19])
    toe[:, 2] = 0
    leftdir = np.cross(up, toe)
    legs = np.sum(leftdir * (P21[:, 13] - P21[:, 17]), -1) > 0
    arms = np.sum(leftdir * (P21[:, 6] - P21[:, 10]), -1) > 0
    return float(np.mean(legs & arms))


def ball_lateral(Q: np.ndarray, b: np.ndarray) -> float:
    """Ball position at the hit along the player's left axis (m, + = player's left), from the hip line.
    The ball is measured independently of the (unreliable) SMPL arm, so this is the best forehand/backhand cue."""
    L = Q[M["l_hip"]] - Q[M["r_hip"]]
    L[2] = 0
    L = _unit(L)
    return float((b - 0.5 * (Q[M["l_hip"]] + Q[M["r_hip"]])) @ L)


def hit_evidence(Q: np.ndarray, h: int, b: np.ndarray, cam: np.ndarray, fps: float) -> dict:
    """Depth-invariant evidence for one player at one hit frame (TT4D frame)."""
    q = Q[h]
    mh = 0.5 * (q[M["l_hip"]] + q[M["r_hip"]])
    r = _unit(mh - cam)
    out = {}
    w = max(1, int(round(0.1 * fps)))
    for s_, k in (("l", M["l_wrist"]), ("r", M["r_wrist"])):
        v = b - q[k]
        out[f"dperp_{s_}"] = float(np.linalg.norm(v - (v @ r) * r))
        bc = b - (v @ r) * r  # ball moved along the ray to this wrist's depth
        out[f"lat_{s_}"] = ball_lateral(q, bc)
        seg = Q[max(0, h - w):h + 2, k]
        out[f"speed_{s_}"] = float(np.max(np.linalg.norm(np.diff(seg, axis=0), axis=-1)) * fps) if len(seg) > 1 else 0.0
    out["lat_raw"] = ball_lateral(q, b)
    return out


def decide_hand(evs: list[dict]) -> tuple[str, dict]:
    """Racket hand from three weak votes over a player's hits; ties go to right (most players are right-handed)."""
    med = lambda k: float(np.median([e[k] for e in evs]))  # noqa: E731
    v_img = np.sign(med("dperp_l") - med("dperp_r"))          # + = right wrist nearer the ball in the image
    v_spd = np.sign(med("speed_r") - med("speed_l"))          # + = right wrist faster at the hit
    v_lat = np.sign(-np.median([0.5 * (e["lat_l"] + e["lat_r"]) for e in evs]))  # + = ball mostly on the right
    score = v_img + v_spd + 0.5 * v_lat
    return ("right" if score >= 0 else "left"), {"vote_image": int(v_img), "vote_speed": int(v_spd), "vote_side": int(v_lat), "score": float(score)}


FH_LAT = 0.20   # ball at least this far to the racket side of the hips -> forehand
BH_LAT = 0.0    # ball on the free-hand side of the hip centre -> backhand


def process_clip(path: Path, log: list) -> tuple[list[dict], dict]:
    st = load_tt4d(path)
    fps = float(st["fps"])
    players = [np.asarray(q, float) for q in st["_skeletons"]]  # _processed_skeletons only smooths joint 0
    ball = np.asarray(st["ball_3d"], float)
    hits = [int(h) for h in st["hit_indices"]]
    T = len(ball)
    R_cw = None
    try:
        import cv2
        R_cw, _ = cv2.Rodrigues(np.asarray(st["rvecs"][0], float))
        cam = -R_cw.T @ np.asarray(st["tvecs"][0], float).reshape(3)
    except Exception:  # pragma: no cover
        cam = np.array([-7.0, 0, 2.5])
    side = [float(np.sign(np.nanmean(q[:, 0, 0]))) for q in players]
    near = [s == np.sign(cam[0]) for s in side]

    # Skeleton and ball disagree by 0.3-1.5 m, mostly along the camera ray (monocular depth). So every
    # ball-to-body comparison drops the component along the ray (image-plane distance, depth-invariant),
    # and the ball is moved along the ray to the racket wrist's depth before measuring its side.
    per_player_hits: dict[int, list] = {}
    for h in hits:
        bs = np.sign(ball[h, 0])
        cands = [j for j in range(len(players)) if side[j] == bs]
        if not cands:
            continue
        ev = {j: hit_evidence(players[j], h, ball[h], cam, fps) for j in cands}
        j = min(cands, key=lambda k: min(ev[k]["dperp_l"], ev[k]["dperp_r"]))
        per_player_hits.setdefault(j, []).append((h, ev[j]))

    info = {"clip": st["clip_name"], "fps": round(fps, 2), "frames": T, "label": st.get("label"), "n_players": len(players),
            "hits": hits, "players": []}
    rows = []
    for j, ph in sorted(per_player_hits.items()):
        Q = players[j]
        sides_ok = check_sides(Q)
        P21, finfo = to_our_frame(Q)
        H = height_from_bones(Q)
        P = resample(to_our_joints(P21), fps)
        hand, votes = decide_hand([e for _, e in ph])
        hand_speed_clip = ST.detect_handedness(K.lowpass(P, OUT_HZ, 10), OUT_HZ)
        ser, _, Pf = K.series(P, OUT_HZ, hand)
        hidx = S.IDX[("r" if hand == "right" else "l") + "_hand_mid"]
        T60 = len(Pf)
        valid = np.ones(T60, bool)
        shift = int(round(ST.BALL_CONTACT_BEFORE_PEAK_S * OUT_HZ))
        t_end = (T - 1) / fps
        keep = [(h, e) for (h, e) in ph if h / fps >= 0.5 and h / fps <= t_end - 0.35]
        pinfo = {"player": j, "near_camera": bool(near[j]), "hand": hand, "hand_votes": votes, "hand_by_clip_speed": hand_speed_clip,
                 "sides_ok": round(sides_ok, 3), "height_est_m": round(H, 3), **finfo,
                 "hits": [int(h) for h, *_ in ph], "usable_hits": [int(h) for h, *_ in keep]}
        info["players"].append(pinfo)
        if not keep:
            continue
        peaks = np.array([min(T60 - 2, int(round(h / fps * OUT_HZ)) + shift) for h, *_ in keep])
        hv = K.derivative(Pf[:, hidx], OUT_HZ)
        sp = ser["hand_speed"]
        u = _unit(hv[peaks])
        d = (u * (sp[peaks] ** 2)[:, None]).sum(0)
        d = _unit(d)
        evs = ST._events_from_position(sp, Pf[:, hidx] @ d, peaks, OUT_HZ, valid)
        ev_by_c = {e["contact"]: e for e in evs}
        for k, (h, e) in enumerate(keep):
            c = int(peaks[k])
            fr = ev_by_c.get(c)
            if fr is None:
                log.append(f"{st['clip_name']} p{j} hit {h}: no events")
                continue
            nxt = int(peaks[k + 1]) - int(0.3 * OUT_HZ) if k + 1 < len(peaks) else None
            mets = ST.stroke_metrics(Pf, ser, fr, OUT_HZ, hand, height_m=H, next_start=nxt)
            typ_arm, conf = ST.classify(Pf, fr, OUT_HZ, hand)
            hs_ = "r" if hand == "right" else "l"
            rs = -e[f"lat_{hs_}"] if hand == "right" else e[f"lat_{hs_}"]  # + = ball on the racket side
            typ = "forehand" if rs >= FH_LAT else ("backhand" if rs <= BH_LAT else typ_arm)
            can = ST.canonical_stroke(Pf, c, OUT_HZ, hand, H)
            src = {"P": Pf, "fr": fr}
            hb = e[f"dperp_{hs_}"]
            rows.append({"clip": st["clip_name"], "player": j, "near": bool(near[j]), "hand": hand, "fps": fps,
                         "hit_frame": h, "contact60": c, "frames": fr, "type": typ, "type_by_arm": typ_arm, "type_conf": round(conf, 2),
                         "ball_racket_side_m": round(rs, 3),
                         "hand_ball_dist": round(float(hb), 3), "height_m": H,  # hand_ball_dist: image-plane (depth-free) wrist-ball distance
                         "metrics": {kk: (float(v) if np.isfinite(v) else None) for kk, v in mets.items()},
                         "canonical": can, "_src": src})
    return rows, info


def face_forward_at_contact(Q: np.ndarray, ci: int) -> np.ndarray:
    """Rotate a canonical stroke about +y so the hip line faces +z at contact (heading 0). Strokes from
    different players and rallies are averaged, so each is put in the same facing first."""
    a = np.radians(K.heading(Q[:, S.IDX["l_hip"]], Q[:, S.IDX["r_hip"]])[ci])
    th = -a
    c, s_ = np.cos(th), np.sin(th)
    R = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    return Q @ R.T


def canonical_warped(P: np.ndarray, fr: dict, hand: str, height_m: float, tgt: np.ndarray,
                     t_before: float = 0.7, t_after: float = 0.5, hz: float = OUT_HZ) -> np.ndarray | None:
    """canonical_stroke() with piecewise-linear time warping: this stroke's (start, backswing end, contact,
    end) are mapped onto the target knots tgt (s, relative to contact), so averaging many strokes does not
    smear the backswing. Outside the knots time runs at normal speed."""
    c = fr["contact"]
    src = np.array([fr["start"], fr["backswing_end"], c, fr["end"]], float)
    src = (src - c) / hz
    t_rel = ST.stroke_t_rel(t_before, t_after, hz)
    # monotone knots; extend with slope 1 beyond both ends
    kt = np.concatenate([[tgt[0] - 5], tgt, [tgt[-1] + 5]])
    ks = np.concatenate([[src[0] - 5], src, [src[-1] + 5]])
    if np.any(np.diff(ks) <= 0):
        return None
    t_src = np.interp(t_rel, kt, ks)
    src_t = (np.arange(len(P)) - c) / hz
    if t_src[0] < src_t[0] or t_src[-1] > src_t[-1]:
        return None
    Q = np.empty((len(t_rel), P.shape[1], 3))
    for j in range(P.shape[1]):
        for k in range(3):
            Q[:, j, k] = np.interp(t_src, src_t, P[:, j, k])
    pel = 0.5 * (P[c, S.IDX["l_hip"]] + P[c, S.IDX["r_hip"]])
    Q[..., 0] -= pel[0]
    Q[..., 2] -= pel[2]
    if hand == "left":
        Q = ST.mirror_pose(Q)
    return Q * (1.75 / height_m)


MIN_PUBLISH = 8  # strokes of one type needed before it goes into the app profile


def summarise(rows: list[dict], metrics: list[str]) -> dict:
    out = {}
    for typ in ("forehand", "backhand"):
        rs = [r for r in rows if r["type"] == typ]
        ms = {}
        for k in metrics:
            v = np.array([r["metrics"].get(k) for r in rs if r["metrics"].get(k) is not None], float)
            if len(v) < 2:
                continue
            ms[k] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4), "n": int(len(v)),
                     "median": round(float(np.median(v)), 4),
                     "range": [round(float(np.percentile(v, 10)), 4), round(float(np.percentile(v, 90)), 4)]}
        if ms:
            out[typ] = ms
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl-dir", type=Path, default=ROOT / "data" / "pros" / "tt4d" / "extracted" / "tt4d_pickles")
    ap.add_argument("--out", type=Path, default=ROOT / "references" / "profiles" / "pro_tt4d.json")
    ap.add_argument("--detail", type=Path, default=ROOT / "eval" / "pros" / "out" / "tt4d_strokes.json")
    ap.add_argument("--max-hand-ball", type=float, default=0.9, help="drop hits where the playing wrist is further than this from the ball in the image plane (m)")
    ap.add_argument("--views", choices=["all", "near"], default="all")
    a = ap.parse_args()

    rows, infos, log = [], [], []
    for p in sorted(a.pkl_dir.glob("*.pkl")):
        r, info = process_clip(p, log)
        rows += r
        infos.append(info)
    n_all = len(rows)
    good = [r for r in rows if r["hand_ball_dist"] <= a.max_hand_ball]
    if a.views == "near":
        good = [r for r in good if r["near"]]
    stats = {t: v for t, v in summarise(good, PROFILE_METRICS).items() if sum(1 for r in good if r["type"] == t) >= MIN_PUBLISH}
    stats_near = summarise([r for r in good if r["near"]], PROFILE_METRICS)
    stats_far = summarise([r for r in good if not r["near"]], PROFILE_METRICS)
    all_stats = summarise(good, list(ST.METRIC_INFO))
    stats_nb = summarise(good, list(NOT_PUBLISHED))

    motion = {}
    ci = int(round(0.7 * OUT_HZ))  # contact index in the canonical grid
    knots = {}
    for typ in stats:
        rs = [r for r in good if r["type"] == typ]
        kn = np.median([[(r["frames"][k] - r["frames"]["contact"]) / OUT_HZ for k in ("start", "backswing_end", "contact", "end")] for r in rs], 0)
        knots[typ] = kn.round(3).tolist()
        cs = [canonical_warped(r["_src"]["P"], r["frames"], r["hand"], r["height_m"], kn) for r in rs]
        cs = [face_forward_at_contact(q, ci) for q in cs if q is not None]
        if len(cs) >= 3:
            motion[typ] = np.mean(np.stack(cs), 0).round(4).tolist()
    n_strokes = {t: sum(1 for r in good if r["type"] == t) for t in stats}
    n_motion = {t: len(motion.get(t, [])) and sum(1 for r in good if r["type"] == t and canonical_warped(r["_src"]["P"], r["frames"], r["hand"], r["height_m"], np.array(knots[t])) is not None) for t in stats}
    fps_list = sorted({round(i["fps"]) for i in infos})
    prof = {
        "id": "pro:tt4d",
        "label": "Pro players in broadcast matches (TT4D sample, 3D from video)",
        "kind": "profile",
        "source": ("TT4D (Berkeley, arXiv 2605.01234): 3D reconstructions of professional broadcast rallies; "
                   f"{len(infos)}-clip sample, {fps_list} fps, per-frame SMPL (4DHumans) skeletons in the table frame. "
                   "Ball contact = TT4D hit frame. Metrics computed with this app's own code."),
        "licence": "CC BY-NC-SA 4.0 (TT4D repository). Derived numbers and motion: non-commercial, share-alike, credit TT4D.",
        "note": ("Forehands only: the sample gave too few backhands. Broadcast view from behind one end, 25-50 fps, per-frame 3D estimates: read angles as bands of about "
                 "±15-20°. Elbow and knee angles, phase times, speeds, accelerations and rotation-speed timing are left out "
                 "(see computed_not_published and unavailable in the file)."),
        "height_m": 1.75,
        "stats": {t: {k: {**v, "source": "TT4D pro rallies"} for k, v in ms.items()} for t, ms in stats.items()},
        "stats_not_published": stats_nb,
        "stats_near_player": stats_near,
        "stats_far_player": stats_far,
        "unavailable": UNAVAILABLE,
        "computed_not_published": NOT_PUBLISHED,
        "motion": motion,
        "motion_t_rel": {"t_before_s": 0.7, "t_after_s": 0.5, "hz": 60,
                         "time_warp_knots_s": knots, "note": "each stroke time-warped so start, backswing end, contact and end line up (median times), then averaged; hips face +z at contact"},
        "n_strokes": n_strokes,
        "n_strokes_in_motion": n_motion,
        "n_strokes_all_types": {t: sum(1 for r in good if r["type"] == t) for t in ("forehand", "backhand", "unknown")},
        "clips": [i["clip"] for i in infos],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(prof, indent=1))
    a.detail.parent.mkdir(parents=True, exist_ok=True)
    a.detail.write_text(json.dumps({
        "clips": infos, "log": log, "n_candidates": n_all, "n_used": len(good),
        "all_metric_stats": all_stats,
        "strokes": [{k: v for k, v in r.items() if k not in ("canonical", "_src")} | {"has_canonical": r["canonical"] is not None} for r in rows],
    }, indent=1, default=float))
    print(f"strokes: {n_all} candidates, {len(good)} used ({n_strokes}); wrote {a.out}")
    for i in infos:
        print(i["clip"][:16], i["fps"], [(p["player"], "near" if p["near_camera"] else "far", p["hand"], p["hand_votes"]["score"], p["hand_by_clip_speed"], p["sides_ok"], p["height_est_m"], p["chest_vs_table_deg"], p["floor_shift_m"], len(p["usable_hits"])) for p in i["players"]])
    for line in log:
        print("  ", line)


if __name__ == "__main__":
    main()
