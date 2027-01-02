"""Racket blade orientation (face normal, open / neutral / closed at contact) from one camera. Experimental.

Per stroke window (same frames as racket.py: contact-25 .. contact+12), per frame:
 1. Blob: the racket2d colour (red / dark rubber) & motion blob chosen by the racket2d Viterbi track, with its outline.
 2. Ellipse: cv2.fitEllipse on the convex hull of the outline -> centre, semi-axes a >= b, minor-axis direction m.
    The blade face is almost a circle (15.0 x 15.7 cm, radius r ~ 0.077 m), so |cos(theta)| = b / r_px where theta
    is the angle between the face normal and the viewing ray and r_px = r * f / Z (Z = blade depth from the 3D
    racket head / wrist, scale self-calibrated per video on sharp frames). Using r_px instead of the measured a makes
    the estimate less sensitive to motion blur, which stretches the blob along the motion (a grows, b much less).
 3. Two mirror solutions n = +-sin(theta) e_m - cos(theta) d (d = viewing ray, e_m = m made perpendicular to d), both
    facing the camera. The visible rubber colour says which rubber that normal belongs to (red -> n_red = n,
    dark -> n_red = -n). Image geometry cannot separate the two mirror solutions (they differ only in which end of
    the minor axis is nearer the camera). A 2-state Viterbi over the window decides with: the rim cue (the blade
    edge shows on the near end, rim_score), a weak forearm prior (the implied handle continues elbow -> hand) and
    smooth turning of the normal between frames.
 4. World frame: n_world = R_world @ n_cam (world y = up). The hitting face is the rubber whose normal points along the
    hand velocity at contact. Face angle = elevation of the hitting-face normal: > 0 open (face turned up), < 0 closed
    (face turned down), |angle| < 15 deg neutral.
 5. Quality per frame: blob big enough (major diameter >= 30 px), not streaked (a / r_px < 1.3 or the long axis
    not along the image motion), ellipse fills the blob. Uncertainty by Monte Carlo over b, r_px, the axis
    direction and the handle axis. The contact value is a quality-weighted linear fit over the sharp frames around
    the ball-contact frame (the contact frame itself is usually blurred at 60 fps), with the extrapolation distance
    added to the uncertainty.
Limits (see eval/blade/README.md): the open/closed sign rests on the tilt disambiguation, which is weak when the
handle lies across the image; at 60 fps the blade near contact is mostly streaked; a red floor or red shirt hides red
rubber. Report coarse classes with their probability, never raw degrees alone.
"""
from __future__ import annotations

import logging
import math

import cv2
import numpy as np

from . import kinematics as K
from . import racket2d as R2
from . import skeleton as S

log = logging.getLogger(__name__)

PRE, POST = 25, 12               # stroke window, as racket.py
R_BLADE = 0.077                  # blade face radius, m (15.0 x 15.7 cm)
NEUTRAL_DEG = 15.0               # |face angle| below this -> neutral
MIN_DIAM_PX = 30.0               # smaller blobs are not used
MAX_STREAK = 1.3                 # a / r_px above this with the long axis along the motion -> streaked (blurred)
CLASSES = ("closed", "neutral", "open")
RED_SCENE_MAX = 0.02             # above this fraction of red-rubber-coloured background pixels red blobs are ignored
W_FOREARM = 1.0                  # tilt prior weight: implied handle continues the forearm
W_RIM = 1.5                      # tilt cue weight per px of rim-width difference (times its consistency)
RIM_MIN_PX = 1.5                 # smaller rim-width differences are ignored


# ----------------------------------------------------------------------------------------------- geometry
def fit_ellipse(contour: np.ndarray) -> dict | None:
    """Ellipse on the convex hull of a blob outline (K,2 px). Returns centre, semi-axes a >= b, unit major / minor
    image directions, fill = blob area / ellipse area. None when the outline is too small."""
    if contour is None or len(contour) < 5:
        return None
    hull = cv2.convexHull(contour.astype(np.float32))
    if len(hull) < 5:
        return None
    (cx, cy), (w, h), ang = cv2.fitEllipse(hull)
    if not (np.isfinite([cx, cy, w, h, ang]).all() and w > 0 and h > 0):
        return None
    t = math.radians(ang)
    u_w = np.array([math.cos(t), math.sin(t)])  # direction of the 'w' axis (OpenCV RotatedRect convention)
    u_h = np.array([-math.sin(t), math.cos(t)])
    if w >= h:
        a, b, major, minor = w / 2, h / 2, u_w, u_h
    else:
        a, b, major, minor = h / 2, w / 2, u_h, u_w
    area = float(cv2.contourArea(contour.astype(np.float32)))
    return {"center": np.array([cx, cy]), "a": float(a), "b": float(b), "major": major, "minor": minor,
            "fill": area / (math.pi * a * b)}


def ray(uv: np.ndarray, f: float, W: int, H: int) -> np.ndarray:
    d = np.array([(uv[0] - W / 2) / f, (uv[1] - H / 2) / f, 1.0])
    return d / np.linalg.norm(d)


def candidate_normals(uv: np.ndarray, minor: np.ndarray, cos_t: np.ndarray | float, f: float, W: int, H: int) -> np.ndarray:
    """The two camera-facing unit normals of a circle seen as an ellipse centred at uv with minor-axis image
    direction `minor` and b / r = cos_t. cos_t and minor may be batched (N,) / (N,2). Returns (..., 2, 3)."""
    d = ray(uv, f, W, H)
    minor = np.atleast_2d(minor)
    m3 = np.concatenate([minor, np.zeros((len(minor), 1))], 1)
    e = m3 - (m3 @ d)[:, None] * d
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    c = np.clip(np.atleast_1d(cos_t), 0.0, 1.0)[:, None]
    s = np.sqrt(1 - c ** 2)
    n1, n2 = s * e - c * d, -s * e - c * d
    out = np.stack([n1, n2], 1)
    return out[0] if np.ndim(cos_t) == 0 and out.shape[0] == 1 else out


def face_angle(n_world: np.ndarray) -> np.ndarray:
    """Elevation of a face normal in degrees (world y = up): > 0 open, < 0 closed."""
    return np.degrees(np.arcsin(np.clip(n_world[..., 1], -1, 1)))


def classify(angle: float, unc: float) -> tuple[str, dict]:
    """Class with the largest probability under N(angle, unc) and the three probabilities."""
    def cdf(x):
        return 0.5 * (1 + math.erf((x - angle) / (max(unc, 1e-3) * math.sqrt(2))))
    p = {"closed": cdf(-NEUTRAL_DEG), "neutral": cdf(NEUTRAL_DEG) - cdf(-NEUTRAL_DEG), "open": 1 - cdf(NEUTRAL_DEG)}
    return max(p, key=p.get), {k: round(v, 3) for k, v in p.items()}


def implied_handle(A: np.ndarray, d_c: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """For each candidate blade normal (k,3): the handle axis lies in the blade plane and in the plane through the
    camera centre, the anchor A (3D hand point, camera frame) and the blade-centre ray d_c. Intersect the line
    through A along it with the ray -> implied blade centre C_k; returns unit(C_k - A) per candidate (k,3), NaN if
    degenerate. Note: the two mirror normals give the same anchor-ray distance; they differ only in whether the blade
    centre lies nearer to or farther from the camera than the hand, i.e. the sign of the handle's depth component.
    That depth sign is what decides open vs closed, and it can only come from a 3D prior (forearm direction)."""
    q = np.cross(A / np.linalg.norm(A), d_c)
    out = np.full((len(normals), 3), np.nan)
    if np.linalg.norm(q) < 1e-4:
        return out
    for k, n in enumerate(normals):
        hk = np.cross(q, n)
        if np.linalg.norm(hk) < 1e-6:
            continue
        hk /= np.linalg.norm(hk)
        M = np.stack([hk, -d_c], 1)
        sol, *_ = np.linalg.lstsq(M, -A, rcond=None)
        lam = sol[1]
        if lam <= 0:
            continue
        v = lam * d_c - A
        out[k] = v / max(np.linalg.norm(v), 1e-9)
    return out


def resolve_tilt(cands: list[np.ndarray | None], h: np.ndarray, w_axis: float = 1.0, sigma_turn_deg: float = 30.0,
                 unary: list | None = None):
    """2-state Viterbi over frames: cands[i] = (2,3) red-face normals (None where no measurement), h (N,3) unit
    handle axes (used when unary is None: |n . h| small). unary[i]: optional (2,) cost per branch.
    Returns the chosen index per frame (-1 where none) and a per-frame margin (unary difference)."""
    idx = [i for i, c in enumerate(cands) if c is not None]
    sel = np.full(len(cands), -1)
    margin = np.zeros(len(cands))
    if not idx:
        return sel, margin
    if unary is not None:
        un = [np.asarray(unary[i], float) for i in idx]
    else:
        un = [w_axis * (np.abs(cands[i] @ h[i]) / 0.25) ** 2 for i in idx]
    for k, i in enumerate(idx):
        margin[i] = abs(un[k][0] - un[k][1])
    cost = un[0].copy()
    back = []
    for k in range(1, len(idx)):
        a, b = cands[idx[k]], cands[idx[k - 1]]
        gap = idx[k] - idx[k - 1]
        ang = np.degrees(np.arccos(np.clip(a @ b.T, -1, 1)))  # 2x2: current x previous
        pw = 0.5 * (ang / (sigma_turn_deg * gap)) ** 2
        tot = cost[None, :] + pw
        back.append(tot.argmin(1))
        cost = un[k] + tot.min(1)
    j = int(cost.argmin())
    for k in range(len(idx) - 1, -1, -1):
        sel[idx[k]] = j
        if k:
            j = int(back[k - 1][j])
    return sel, margin


# ----------------------------------------------------------------------------------------------- helpers
def _get(obj, *names):
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
        try:
            return obj[n]
        except Exception:
            pass
    raise KeyError(names[0])


def _project(P: np.ndarray, f: float, W: int, H: int) -> np.ndarray:
    return f * P[..., :2] / P[..., 2:3] + np.array([W / 2, H / 2])


def _streaked(el: dict, r_px: float, v_img: np.ndarray) -> bool:
    if el["a"] <= MAX_STREAK * r_px:
        return False
    sp = np.linalg.norm(v_img)
    if not np.isfinite(sp) or sp < 1e-6:
        return True  # long but no motion known: do not trust
    return abs(el["major"] @ (v_img / sp)) > 0.6


def scene_red_fraction(video_path, n: int = 7) -> float:
    """Fraction of pixels that pass racket2d.red_map in the median of n frames spread over the video (static scene).
    A red floor (common in halls) gives ~0.2; a normal room ~0."""
    cap = cv2.VideoCapture(str(video_path))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ims = []
    for t in np.linspace(0, max(N - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, im = cap.read()
        if ok:
            ims.append(cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    cap.release()
    if not ims:
        return 0.0
    med = np.median(np.stack(ims), axis=0).astype(np.uint8)
    return float(R2.red_map(med).mean())


def measure_window(res: list[dict], ppm: float, fc, hand_ref: np.ndarray, wrist_z: np.ndarray) -> tuple[list, float]:
    """Pass 1 for one stroke window: racket2d detections made with contours=True (frames still in fc) -> per-frame
    rows {t, xy, kind, el (ellipse), rim, Z (wrist depth), v (image velocity)}. Called by blade_orientation, or by
    racket.track_racket (window_hook) so the frames are decoded only once."""
    xy, conf, kind = R2.track(res, ppm, hand_ref)
    rows = []
    for i, q in enumerate(res):
        t = q["t"]
        row = {"t": t, "xy": xy[i], "kind": kind[i], "el": None}
        if np.isfinite(xy[i]).all() and conf[i] >= 0.1 and q["cands"]:
            cand = min(q["cands"], key=lambda cc: np.linalg.norm(cc["xy"] - xy[i]))
            el_m = fit_ellipse(cand.get("contour"))
            el_c = fit_ellipse(cand.get("contour_color"))
            # the colour-only blob is fuller when the blade moves slowly (motion mask eats it); prefer it if sane
            el = el_c if (el_c is not None and el_m is not None and el_c["a"] <= 1.6 * el_m["a"]) else el_m
            row["el"] = el
            if el is not None:
                img = fc.get(t)
                row["rim"] = rim_score(img, el) if img is not None else (0.0, 0.0)
                row["Z"] = float(wrist_z[t])
        rows.append(row)
    for i, row in enumerate(rows):  # image velocity of the blob (px / frame), central difference
        a, b = rows[max(i - 1, 0)], rows[min(i + 1, len(rows) - 1)]
        row["v"] = (b["xy"] - a["xy"]) / max(b["t"] - a["t"], 1)
    return rows, ppm


# ----------------------------------------------------------------------------------------------- main
def blade_orientation(video_path, racket_track, fit_result, strokes: list[dict], fps: float, hand: str = "right",
                      pose=None, fc: R2.FrameCache | None = None, n_mc: int = 200, keep_frames: bool = False,
                      seed: int = 0, measurements: dict | None = None) -> dict:
    """Blade face normal per frame around each stroke and the face angle at ball contact.

    video_path: the job's video.mp4. racket_track: racket.RacketResult (head_world, source, L) or None (forearm axis
    used instead). fit_result: fit.Fit3D or a dict / npz with joints_cam, joints_world, R_world, origin_cam,
    focal_px (or focal). strokes: pipeline stroke dicts ("id", "frames": {"contact"}, optional "ball_contact_frame").
    pose: PoseTrack (or dict) with whole-body kp2d (F,133,2) and score (F,133) and width/height.
    keep_frames=True also returns per-frame debug (ellipse, candidates) under per_stroke[id]["debug"].

    Returns {"r_scale", "hitting_face": {stroke type -> colour}, "per_stroke": {id: {...}}} (see eval/blade/README.md).
    """
    if pose is None:
        raise ValueError("pose (whole-body kp2d/score) is required")
    kp2d, score = np.asarray(_get(pose, "kp2d")), np.asarray(_get(pose, "score"))
    Pc = np.asarray(_get(fit_result, "joints_cam"), float)
    Rw = np.asarray(_get(fit_result, "R_world"), float)
    org = np.asarray(_get(fit_result, "origin_cam"), float)
    f = float(np.asarray(_get(fit_result, "focal_px", "focal")))
    try:
        Pw = np.asarray(_get(fit_result, "joints_world"), float)
    except KeyError:
        Pw = (Pc - org) @ Rw.T
    cap = cv2.VideoCapture(str(video_path))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    T = len(Pc)
    h = "r" if hand == "right" else "l"
    iw, ie, ih = S.IDX[f"{h}_wrist"], S.IDX[f"{h}_elbow"], S.IDX[f"{h}_hand_mid"]
    uv = _project(Pc, f, W, H)
    hand_ref = uv[:, ih]
    head_cam = None
    if racket_track is not None:
        hw = np.asarray(_get(racket_track, "head_world"), float)
        head_cam = hw @ Rw + org
        src = np.asarray(_get(racket_track, "source"))
    hand_v = K.derivative(K.lowpass(Pw[:, ih], fps, min(12.0, 0.2 * fps)), fps)

    plan = sorted({t for s in strokes for t in range(max(s["frames"]["contact"] - PRE, 0) - 15,
                                                      min(s["frames"]["contact"] + POST, T - 1) + 16)})
    red_scene = scene_red_fraction(video_path)  # a red floor / wall makes red-rubber blobs meaningless
    if measurements is None:
        fc = fc or R2.FrameCache(str(video_path), plan=plan)

    # ---- pass 1: per-frame ellipse measurements (measurements: a previous result's "measurements", for re-runs)
    meas = {} if measurements is None else measurements
    for s in ([] if measurements is not None else strokes):
        c = s["frames"]["contact"]
        fr = list(range(max(c - PRE, 0), min(c + POST + 1, T)))
        res, ppm = R2.detect(str(video_path), kp2d, score, fr, hand, hand_ref=hand_ref, fc=fc, contours=True)
        meas[s["id"]] = measure_window(res, ppm, fc, hand_ref, Pc[:, iw, 2])
        fc.cache = {k: v for k, v in fc.cache.items() if k >= fr[-1] - 20}
    # depth of the blade: the 3D racket head where it was detected, else the wrist (set by measure_window)
    if head_cam is not None:
        for rows, _ in meas.values():
            for row in rows:
                t = row["t"]
                if row["el"] is not None and src[t] == 0 and np.isfinite(head_cam[t]).all():
                    row["Z"] = float(head_cam[t, 2])

    # ---- scale self-calibration: measured semi-major axis on slow, well-filled frames vs the nominal radius
    ratios = []
    for rows, _ in meas.values():
        for row in rows:
            el = row["el"]
            if el is None or not np.isfinite(row["v"]).all() or (row["kind"] == "red" and red_scene > RED_SCENE_MAX):
                continue
            r_nom = R_BLADE * f / row["Z"]
            if np.linalg.norm(row["v"]) < 0.25 * r_nom and el["fill"] > 0.75 and 2 * el["a"] >= MIN_DIAM_PX:
                ratios.append(el["a"] / r_nom)
    k_scale = float(np.clip(np.median(ratios), 0.8, 1.25)) if len(ratios) >= 8 else 1.0

    # ---- blur self-calibration: smear length = e * image speed (e = exposure / frame time). The fitted ellipse
    # grows by about half the smear along each axis; the true semi-major axis is r_px.
    es = []
    for rows, _ in meas.values():
        for row in rows:
            el = row["el"]
            if el is None or not np.isfinite(row["v"]).all() or (row["kind"] == "red" and red_scene > RED_SCENE_MAX):
                continue
            row["r_px"] = k_scale * R_BLADE * f / row["Z"]
            sp = float(np.linalg.norm(row["v"]))
            cM = abs(el["major"] @ row["v"]) / max(sp, 1e-9)
            if sp > 0.5 * row["r_px"] and cM > 0.5 and el["fill"] > 0.6:
                es.append(2 * (el["a"] - row["r_px"]) / (sp * cM))
    e_exp = float(np.clip(np.median(es), 0.0, 1.0)) if len(es) >= 8 else 0.3

    # ---- per frame: blur-corrected minor axis, two mirror normals, implied handle length per branch
    mus_all = []
    per = {}
    for s in strokes:
        rows, ppm = meas[s["id"]]
        N = len(rows)
        cands: list = [None] * N
        mus = np.full((N, 2, 3), np.nan)
        hax = np.zeros((N, 3))
        good = np.zeros(N, bool)
        for i, row in enumerate(rows):
            t = row["t"]
            if head_cam is not None and src[t] == 0 and np.isfinite(head_cam[t]).all():
                hv = head_cam[t] - Pc[t, iw]
            else:
                hv = Pc[t, iw] - Pc[t, ie]
            hax[i] = hv / max(np.linalg.norm(hv), 1e-9)
            el = row["el"]
            if el is None:
                continue
            r_px = k_scale * R_BLADE * f / row["Z"]
            row["r_px"] = r_px
            if not (0.5 * r_px <= el["a"] <= 1.8 * r_px) or (row["kind"] == "red" and red_scene > RED_SCENE_MAX):
                row["rejected"] = True  # arm / floor / partial blob, or red rubber on a red background
                continue
            v = row["v"] if np.isfinite(row["v"]).all() else np.zeros(2)
            smear = e_exp * float(np.linalg.norm(v))
            row["smear_px"] = smear
            row["b_corr"] = max(el["b"] - 0.5 * smear * abs(el["minor"] @ v) / max(np.linalg.norm(v), 1e-9), 0.0)
            row["cos"] = min(row["b_corr"] / r_px, 1.0)
            nn = candidate_normals(el["center"], el["minor"], row["cos"], f, W, H)
            cands[i] = nn if row["kind"] == "red" else -nn  # red-face normals
            row["streak"] = _streaked(el, r_px, v)
            good[i] = (2 * el["a"] >= MIN_DIAM_PX and not row["streak"] and el["fill"] > 0.6
                       and el["b"] <= 1.15 * r_px and 0.5 * smear <= 0.35 * r_px)
            mus[i] = implied_handle(Pc[t, ih], ray(el["center"], f, W, H), nn)
        per[s["id"]] = (cands, mus, hax, good)

    rng = np.random.default_rng(seed)
    out = {"red_scene_fraction": round(red_scene, 4), "r_scale": round(k_scale, 3), "n_scale_frames": len(ratios), "exposure_frac": round(e_exp, 3),
           "per_stroke": {}}
    votes: dict[str, list] = {}
    for s in strokes:
        rows, ppm = meas[s["id"]]
        N = len(rows)
        cands, mus, hax, good = per[s["id"]]
        # tilt prior: the implied handle (hand -> blade centre) should continue the forearm (elbow -> hand)
        unary = []
        for i, c in enumerate(cands):
            if c is None:
                unary.append(None)
                continue
            t = rows[i]["t"]
            fa = Pc[t, ih] - Pc[t, ie]
            fa /= max(np.linalg.norm(fa), 1e-9)
            cs = mus[i] @ fa
            u = np.where(np.isfinite(cs), W_FOREARM * (1 - cs), 1.0)
            # rim cue: the edge band shows on the near end of the minor axis; near end -minor <=> branch 0
            rs, rc = rows[i].get("rim", (0.0, 0.0))
            if abs(rs) >= RIM_MIN_PX and rc >= 0.5:
                u = u + np.array([1.0, 0.0] if rs > 0 else [0.0, 1.0]) * min(W_RIM * abs(rs) * rc, 8.0)
            unary.append(u)
        sel, margin = resolve_tilt(cands, hax, unary=unary)
        n_red_cam = np.full((N, 3), np.nan)
        for i in range(N):
            if sel[i] >= 0:
                n_red_cam[i] = cands[i][sel[i]]
        n_red_w = n_red_cam @ Rw.T

        # hitting face: the rubber whose normal points along the hand velocity around contact
        c = s["frames"]["contact"]
        bc = float(s.get("ball_contact_frame", c))
        ts = np.array([r["t"] for r in rows])
        near = np.flatnonzero((np.abs(ts - bc) <= 6) & np.isfinite(n_red_w).all(1))
        # horizontal parts only: a topspin swing goes mostly up while the face points forward-down
        v = hand_v[int(round(np.clip(bc, 0, T - 1)))] * [1.0, 0.0, 1.0]
        vu = v / max(np.linalg.norm(v), 1e-9)
        wq = np.where(good[near], 1.0, 0.3)
        nh = n_red_w[near] * [1.0, 0.0, 1.0]
        vote = float((np.sign(nh @ vu) * wq).sum()) if len(near) else 0.0
        hit = "red" if vote > 0 else ("black" if vote < 0 else None)
        if not good[near].any():
            hit = None  # only blurred / unusable frames near contact: do not guess the face
        sgn = 1.0 if hit != "black" else -1.0
        n_hit_w = sgn * n_red_w
        ang = face_angle(n_hit_w)

        # Monte Carlo uncertainty per frame
        unc = np.full(N, np.nan)
        for i in range(N):
            if sel[i] < 0:
                continue
            row, el = rows[i], rows[i]["el"]
            sb = 1.5 + 0.25 * row["smear_px"]
            bs = row["b_corr"] + rng.normal(0, sb, n_mc)
            rs = row["r_px"] * (1 + rng.normal(0, 0.08, n_mc))
            phi = math.atan2(el["minor"][1], el["minor"][0]) + rng.normal(0, math.radians(6), n_mc)
            mins = np.stack([np.cos(phi), np.sin(phi)], 1)
            nn = candidate_normals(el["center"], mins, np.clip(bs / rs, 0, 1), f, W, H)  # n_mc x 2 x 3
            if row["kind"] != "red":
                nn = -nn
            ref = n_red_cam[i]
            pick = np.argmax(nn @ ref, axis=1)
            ns = nn[np.arange(n_mc), pick] @ Rw.T * sgn
            unc[i] = float(np.std(face_angle(ns)))
        # frames whose tilt choice is weakly supported get the mirror spread added
        for i in range(N):
            if sel[i] >= 0 and margin[i] < 1.0:
                alt = face_angle((sgn * cands[i][1 - sel[i]]) @ Rw.T)
                unc[i] = math.hypot(unc[i], 0.5 * abs(alt - ang[i]) * (1 - margin[i]))

        # contact estimate: quality-weighted linear fit over sharp frames near the ball contact
        win = np.flatnonzero(good & (ts >= bc - 6) & (ts <= bc + 3) & np.isfinite(ang))
        est = {"face_angle_deg": None, "face_angle_unc_deg": None, "face_class": None, "class_prob": None}
        quality = "none"
        if len(win):
            wts = 1.0 / np.maximum(unc[win], 3.0) ** 2
            if len(win) >= 3 and np.ptp(ts[win]) >= 2:
                A = np.stack([np.ones(len(win)), ts[win] - bc], 1)
                Wm = np.diag(wts)
                cov = np.linalg.inv(A.T @ Wm @ A)
                beta = cov @ A.T @ Wm @ ang[win]
                resid = ang[win] - A @ beta
                s2 = max(float((wts * resid ** 2).sum() / max(len(win) - 2, 1)), 1.0)
                a_hat, a_unc = float(beta[0]), float(math.sqrt(cov[0, 0] * s2))
                a_unc = max(a_unc, float(np.median(unc[win])) / math.sqrt(len(win)))
                if not (ts[win].min() - 2 <= bc <= ts[win].max() + 2) or abs(a_hat) > 90:  # no long extrapolation
                    j = win[np.argmin(np.abs(ts[win] - bc))]
                    a_hat, a_unc = float(ang[j]), float(unc[j]) + 6.0 * abs(ts[j] - bc)
            else:
                j = win[np.argmin(np.abs(ts[win] - bc))]
                a_hat = float(ang[j])
                a_unc = float(unc[j]) + 6.0 * abs(ts[j] - bc)
            a_hat = float(np.clip(a_hat, -90, 90))
            a_unc = math.hypot(a_unc, 5.0)  # floor: the blade is not exactly a circle, hand occlusion, grip
            cls, prob = classify(a_hat, a_unc)
            est = {"face_angle_deg": round(a_hat, 1), "face_angle_unc_deg": round(a_unc, 1), "face_class": cls,
                   "class_prob": prob}
            quality = "good" if (len(win) >= 2 and a_unc <= 15 and prob[cls] >= 0.6) else "low"
        rec = {
            "contact_frame": bc, "quality": quality, "hitting_face": hit, "n_good_frames": int(good.sum()),
            "n_good_near_contact": int(len(win)), **est,
            "series": {
                "frames": ts.tolist(),
                "normal_cam": np.round(sgn * n_red_cam, 4).tolist(),
                "normal_world": np.round(n_hit_w, 4).tolist(),
                "face_angle_deg": np.round(ang, 1).tolist(),
                "face_angle_unc_deg": np.round(unc, 1).tolist(),
                "good": good.tolist(),
                "center_world": [None if rows[i]["el"] is None or cands[i] is None else
                                 np.round((np.array([(rows[i]["el"]["center"][0] - W / 2) * rows[i]["Z"] / f,
                                                     (rows[i]["el"]["center"][1] - H / 2) * rows[i]["Z"] / f,
                                                     rows[i]["Z"]]) - org) @ Rw.T, 4).tolist()
                                 for i in range(N)],
                "visible_face": [("red" if r["kind"] == "red" else "black") if cands[i] is not None else None
                                 for i, r in enumerate(rows)],
            },
        }
        rec = _nan_to_none(rec)
        if keep_frames:
            rec["debug"] = {"rows": rows, "cands": cands, "sel": sel, "margin": margin, "hax": hax, "mus": mus}
        out["per_stroke"][s["id"]] = rec
        if hit and quality != "none":
            votes.setdefault(s.get("type", "unknown"), []).append(hit)
    out["hitting_face"] = {k: max(set(v), key=v.count) for k, v in votes.items()}
    if keep_frames:
        out["measurements"] = meas
    log.info("blade: scale %.2f (%d frames), %d strokes", k_scale, len(ratios), len(strokes))
    return out


def _nan_to_none(x):
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_nan_to_none(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def rim_score(img: np.ndarray, el: dict, n_lines: int = 7, step: float = 0.5) -> tuple[float, float]:
    """Which end of the minor axis shows the blade edge (rim: wood / edge tape, 1-3 px wide). The rim is visible on
    the end of the disc that is nearer to the camera, which settles the mirror (tilt) ambiguity that geometry alone
    cannot. Profiles parallel to the minor axis through the central part of the blade; on each, the transition width
    between 'still rubber-coloured' and 'already background-coloured'. Returns (score, confidence): score > 0 means
    a wider transition (rim) at the +minor end, in px; confidence = how consistent the profiles are (0..1)."""
    c, a, b = el["center"], el["a"], el["b"]
    M, m = el["major"], el["minor"]
    ks = np.linspace(-0.45, 0.45, n_lines) * a
    xs = np.arange(0, b + 12, step)
    widths = {1: [], -1: []}
    imgf = img.astype(np.float32)
    for sgn in (1, -1):
        for k in ks:
            pts = c + k * M + sgn * xs[:, None] * m
            mx, my = pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)
            prof = cv2.remap(imgf, mx[None], my[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            # half-length of this chord of the ellipse: where the profile should leave the rubber
            chord = b * math.sqrt(max(1 - (k / a) ** 2, 0.0))
            inner = prof[(xs > 0.3 * chord) & (xs < max(chord - 3, 0.3 * chord + step))]
            outer = prof[(xs > chord + 7) & (xs < chord + 11)]
            if len(inner) < 2 or len(outer) < 2:
                continue
            ci, co = inner.mean(0), outer.mean(0)
            span = float(np.linalg.norm(ci - co))
            if span < 25:
                continue
            dr = np.linalg.norm(prof - ci, axis=1) / span
            db = np.linalg.norm(prof - co, axis=1) / span
            zone = (xs > chord - 5) & (xs < chord + 7)
            trans = zone & (dr > 0.4) & (db > 0.4)
            widths[sgn].append(trans.sum() * step)
    if len(widths[1]) < 3 or len(widths[-1]) < 3:
        return 0.0, 0.0
    d = float(np.median(widths[1]) - np.median(widths[-1]))
    # consistency: fraction of profile pairs agreeing with the sign
    pairs = [np.sign(p - q) for p in widths[1] for q in widths[-1] if p != q]
    conf = abs(float(np.mean(pairs))) if pairs else 0.0
    return d, conf
