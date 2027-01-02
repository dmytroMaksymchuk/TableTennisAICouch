"""Racket-head 3D position and speed, on top of the body fit (experimental; see eval/racket/README.md).

Per stroke window (contact-25 .. contact+12):
 1. 2D: red-rubber / dark-rubber blobs that move, near the fitted hand; a Viterbi pass picks a smooth track.
 2. Lift: the head centre lies on the camera ray through the detection at distance L from the 3D wrist
    (L self-calibrated from large, sharp red detections). Root (in front of / behind the wrist) by a 2-state Viterbi.
 3. Gaps: wrist->head offset interpolated over short gaps, else forearm extension W + L*unit(W-E).
 4. Speed: world frame, same low-pass and differences as the body.
Limits: tuned on red rubber facing a front-on camera; after contact the detections are unreliable.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from . import kinematics as K
from . import racket2d as R2
from . import skeleton as S

log = logging.getLogger(__name__)
PRE, POST = 25, 12


def project(P: np.ndarray, f: float, W: int, H: int) -> np.ndarray:
    return f * P[..., :2] / P[..., 2:3] + np.array([W / 2, H / 2])


def rays(uv: np.ndarray, f: float, W: int, H: int) -> np.ndarray:
    d = np.stack([(uv[:, 0] - W / 2) / f, (uv[:, 1] - H / 2) / f, np.ones(len(uv))], -1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def lift(uv: np.ndarray, Wc: np.ndarray, Ec: np.ndarray, L: float, f: float, Wimg: int, Himg: int, flip: bool = False):
    """Points on the rays through uv at distance L from the wrist Wc. Returns X (N,3), ambiguity flag (N)."""
    N = len(uv)
    X = np.full((N, 3), np.nan)
    amb = np.zeros(N)
    ok = np.isfinite(uv).all(1)
    if not ok.any():
        return X, amb
    r = rays(uv[ok], f, Wimg, Himg)
    W = Wc[ok]
    b = (r * W).sum(1)
    disc = b ** 2 - (W * W).sum(1) + L ** 2
    sq = np.sqrt(np.clip(disc, 0, None))
    near, far = (b - sq)[:, None] * r, (b + sq)[:, None] * r
    # 2-state Viterbi: prior = forearm direction, pairwise = continuity of the offset
    fdir = Wc[ok] - Ec[ok]
    fdir /= np.linalg.norm(fdir, axis=1, keepdims=True)
    cand = np.stack([near, far], 1)  # n x 2 x 3
    off = cand - W[:, None]
    unary = -((off / L) * fdir[:, None]).sum(-1)  # -cos to forearm direction
    n = len(W)
    cost = unary[0].copy()
    back = np.zeros((n, 2), int)
    for i in range(1, n):
        pw = np.linalg.norm(off[i][:, None] - off[i - 1][None], axis=-1) / 0.08  # 2x2
        tot = cost[None] + 0.5 * pw ** 2
        back[i] = tot.argmin(1)
        cost = unary[i] + tot.min(1)
    k = int(cost.argmin())
    sel = np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        sel[i] = k
        k = back[i][k]
    X[ok] = cand[np.arange(n), (1 - sel) if flip else sel]
    amb[ok] = sq / L  # 0 = both roots equal (well determined depth), 1 = offset along the ray (worst)
    return X, amb


def fill(X: np.ndarray, Wc: np.ndarray, Ec: np.ndarray, L: float, max_gap: int = 6):
    """Fill missing racket points: interpolate the wrist->racket offset over short gaps, else forearm model."""
    X = X.copy()
    src = np.where(np.isfinite(X).all(1), 0, 2)  # 0 detected, 1 interpolated, 2 model
    off = X - Wc
    good = np.flatnonzero(src == 0)
    for i in range(len(X)):
        if src[i] == 0:
            continue
        lo = good[good < i]
        hi = good[good > i]
        if len(lo) and len(hi) and hi[0] - lo[-1] <= max_gap + 1:
            a, b = lo[-1], hi[0]
            w = (i - a) / (b - a)
            o = (1 - w) * off[a] + w * off[b]
            X[i] = Wc[i] + L * o / np.linalg.norm(o)
            src[i] = 1
        else:
            d = Wc[i] - Ec[i]
            X[i] = Wc[i] + L * d / np.linalg.norm(d)
    return X, src


@dataclass
class RacketResult:
    L: float
    speed: np.ndarray          # (T,) m/s, NaN outside stroke windows
    head_world: np.ndarray     # (T,3), NaN outside windows
    source: np.ndarray         # (T,) -1 none, 0 detected, 1 interpolated, 2 forearm model
    per_stroke: dict           # stroke id -> {"peak_racket_speed", "racket_detected_fraction"}


def track_racket(video, kp2d, score,  # kp2d, score: whole-body (133) keypoints from PoseTrack
                 joints_cam, R_world, origin_cam, focal, fps, width, height,
                 strokes: list[dict], hand: str = "right", progress=None, frame_hook=None,
                 hook_frames=(), window_hook=None) -> RacketResult:
    """frame_hook(t, img) is called once for every frame in hook_frames, decoded in the same pass as the
    stroke windows (the pipeline makes the stroke thumbnails from them).
    window_hook(stroke_id, res, ppm, fc), if given, is called for each stroke window right after detection, with
    the racket2d results made with contours=True and the frames still cached in fc (blade.measure_window uses it,
    so the blade orientation needs no second decode). Exceptions in it are logged, not raised."""
    Pc, Rw, org, f = joints_cam, R_world, origin_cam, float(focal)
    h = "r" if hand == "right" else "l"
    iw, ie, ih = S.IDX[f"{h}_wrist"], S.IDX[f"{h}_elbow"], S.IDX[f"{h}_hand_mid"]
    T = len(Pc)
    uv_all = project(Pc, f, width, height)
    hand_ref = uv_all[:, ih]
    # every frame the stroke windows need (window +-15 for the background median), decoded ahead in order
    plan = sorted({t for s in strokes for t in range(max(s["frames"]["contact"] - PRE, 0) - 15,
                                                      min(s["frames"]["contact"] + POST, T - 1) + 16)})
    hook_frames = {int(t) for t in hook_frames if 0 <= int(t) < T}

    def hook(t, img):
        try:
            frame_hook(t, img)
        except Exception as e:  # pragma: no cover - never fail the racket stage for a thumbnail
            log.warning("frame hook failed at %d: %s", t, e)
    fc = R2.FrameCache(str(video), plan=sorted(set(plan) | hook_frames), hook=hook if frame_hook else None,
                       hook_frames=hook_frames)
    allres = {}
    for n, s in enumerate(strokes):
        c = s["frames"]["contact"]
        fr = list(range(max(c - PRE, 0), min(c + POST + 1, T)))
        allres[s["id"]] = R2.detect(str(video), kp2d, score, fr, hand, hand_ref=hand_ref, fc=fc,
                                    contours=window_hook is not None)
        if window_hook is not None:
            try:
                window_hook(s["id"], *allres[s["id"]], fc)
            except Exception as e:  # noqa: BLE001 - never fail the racket stage for the blade
                log.warning("window hook failed for stroke %s: %s", s["id"], e)
        fc.cache = {k: v for k, v in fc.cache.items() if k >= fr[-1] - 20}  # keep memory bounded
        if progress:
            progress(n + 1, len(strokes))
    if frame_hook is not None:
        fc.finish_hooks()

    d2 = []
    for res, ppm in allres.values():
        full = (0.15 * ppm) ** 2 * 0.8
        for q in res:
            reds = [c for c in q["cands"] if c["kind"] == "red" and c["area"] > 0.5 * full]
            if len(reds) == 1:
                t = q["t"]
                d2.append(np.linalg.norm(reds[0]["xy"] - uv_all[t, iw]) * Pc[t, iw, 2] / f)
    L = float(np.clip(np.percentile(d2, 90), 0.14, 0.26)) if len(d2) > 20 else 0.20

    Pw = (Pc - org) @ Rw.T
    cutoff = min(12.0, 0.2 * fps)
    speed = np.full(T, np.nan)
    head = np.full((T, 3), np.nan)
    source = np.full(T, -1, int)
    per = {}
    for s in strokes:
        res, ppm = allres[s["id"]]
        for q in res:
            t = q["t"]
            lim = 1.25 * L * f / Pc[t, iw, 2]
            torso = uv_all[t, [S.IDX["l_shoulder"], S.IDX["r_shoulder"], S.IDX["r_hip"], S.IDX["l_hip"]]].astype(np.float32)
            q["cands"] = [c for c in q["cands"] if np.linalg.norm(c["xy"] - uv_all[t, iw]) <= lim
                          and cv2.pointPolygonTest(torso, (float(c["xy"][0]), float(c["xy"][1])), True) < -0.07 * f / Pc[t, iw, 2]]
        xy, conf, _ = R2.track(res, ppm, hand_ref)
        xy[conf < 0.15] = np.nan
        fr = np.array([q["t"] for q in res])
        Wc, Ec = Pc[fr, iw], Pc[fr, ie]
        X, _ = lift(xy, Wc, Ec, L, f, width, height)
        Xf, src = fill(X, Wc, Ec, L)
        Xw = (Xf - org) @ Rw.T
        sp = np.linalg.norm(K.derivative(K.lowpass(Xw, fps, cutoff), fps), axis=1)
        c = s["frames"]["contact"]
        ci = int(np.flatnonzero(fr == c)[0])
        a, b = max(ci - 8, 0), min(ci + 4, len(fr))
        inner = slice(3, len(fr) - 3)  # drop filter edges
        speed[fr[inner]] = sp[inner]
        head[fr] = Xw
        source[fr] = src
        det = float((src[max(ci - 5, 0):ci + 1] == 0).mean())
        per[s["id"]] = {"peak_racket_speed": float(sp[a:b].max()), "racket_detected_fraction": det}
    log.info("racket: L=%.3f, %d strokes", L, len(strokes))
    return RacketResult(L=L, speed=speed, head_world=head, source=source, per_stroke=per)
