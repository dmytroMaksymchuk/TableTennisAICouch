"""Ball-based contact timing from 2D ball tracks (no torch; numpy only).

contact_from_ball(ball_xy, ball_ok, hand_xy, c_est, fps) -> dict | None
    ball_xy [n, 2] video px (NaN = no ball), ball_ok [n] bool, hand_xy [n, 2] video px of the playing hand,
    c_est = estimated contact frame (peak hand speed). Returns the sub-frame contact time t (frames)
    where a continuous two-segment linear fit of the ball path has its knot, plus a confidence in [0, 1].

Model: around contact the ball moves ~linearly in 2D on each side (gravity bends the path by < 10 px
over 0.1 s), the incoming and outgoing segments meet at the racket. For every candidate knot time tk
(0.1-frame grid within +-search_s of c_est) fit x(t), y(t) = p + v1*(t - tk) for t < tk and
p + v2*(t - tk) for t >= tk (continuous at tk) by truncated least squares (residuals capped at `trunc`
px, so the detector's frames on the racket / hand / a static false positive barely count), keep the tk
with the least mean truncated cost.

clean_track(ball_xy, ball_ok) drops static false positives (same spot >= 5 times in the clip): the
UpliftingTableTennis detector always returns a position, also when the ball is hidden.
"""

from __future__ import annotations

import numpy as np


def clean_track(ball_xy: np.ndarray, ball_ok: np.ndarray, cell: float = 4.0, min_repeat: int = 10) -> np.ndarray:
    ok = ball_ok & np.isfinite(ball_xy).all(1)
    q = np.full((len(ball_xy), 2), -1, dtype=np.int64)
    q[ok] = np.round(ball_xy[ok] / cell).astype(np.int64)
    keys = q[:, 0] * 100000 + q[:, 1]
    u, inv, cnt = np.unique(keys[ok], return_inverse=True, return_counts=True)
    static = np.zeros(len(ball_xy), bool)
    static[np.flatnonzero(ok)] = cnt[inv] >= min_repeat
    return ok & ~static


WARPS = tuple(np.round(np.linspace(-0.12, 0.06, 10), 3))  # per-frame projective warp grid, see _fit


def _fit(t: np.ndarray, xy: np.ndarray, tk: float, w: np.ndarray | None = None, quad: bool = False,
         warp: float = 0.0):
    s = np.maximum(t - tk, 0.0)
    # warp: a ball at constant 3D speed flying towards (warp < 0) or away from the camera moves
    # projectively in the image, x = p + v2 * s / (1 + warp * s); one parameter shared by x and y
    cols = [np.ones_like(t), np.minimum(t - tk, 0.0), s / (1.0 + warp * s)]
    if quad:  # outgoing ball's image speed changes when it flies towards / away from the camera
        cols.append(np.maximum(t - tk, 0.0) ** 2)
    A = np.stack(cols, 1)
    if w is None:
        w = np.ones(len(t))
    coef, *_ = np.linalg.lstsq(A * w[:, None], xy * w[:, None], rcond=None)
    r = np.linalg.norm(xy - A @ coef, axis=1)
    return coef, r


def contact_from_ball(ball_xy: np.ndarray, ball_ok: np.ndarray, hand_xy: np.ndarray, c_est: int, fps: float,
                      search_s: float = 0.15, fit_s: float = 0.10, post_s: float = 0.07, trunc: float = 50.0, near_px: float = 150.0,
                      min_side: int = 3, hand_excl_px: float = 0.0, quad: bool = False,
                      gap: float = 1.1, warps: tuple = WARPS) -> dict | None:
    n = len(ball_xy)
    hs = int(round(search_s * fps))
    fw = int(round(fit_s * fps))
    pw = int(round(post_s * fps))
    lo, hi = max(0, c_est - hs - fw), min(n, c_est + hs + fw + 1)
    idx = np.arange(lo, hi)
    ok = ball_ok[lo:hi] & np.isfinite(ball_xy[lo:hi]).all(1)
    if hand_excl_px > 0:  # detector often sits on the hand / racket while the ball is hidden
        hd = np.linalg.norm(ball_xy[lo:hi] - hand_xy[lo:hi], axis=1)
        ok &= ~(np.nan_to_num(hd, nan=1e9) < hand_excl_px)
    if ok.sum() < 2 * min_side:
        return None
    B = ball_xy[lo:hi]
    sel = ok & (idx >= c_est - hs - fw) & (idx <= c_est + pw)
    t_all, xy_all = idx[sel].astype(float), B[sel]
    best = None
    for tk in np.arange(c_est - hs, c_est + pw - 1 + 1e-9, 0.1):
        t, xy = t_all, xy_all  # same point set for every tk, so truncated costs compare fairly
        if (t < tk).sum() < min_side or (t >= tk).sum() < min_side:
            continue
        # frames within `gap` of the knot: ball on / behind the racket, the detector is often on the
        # racket or hand there -> they never count as inliers (constant cost for every tk)
        far = np.abs(t - tk) >= gap
        if (t[far] >= tk).sum() < 2:
            continue
        cost = np.inf
        for wp in warps:
            if wp < 0 and (t.max() - tk) * -wp >= 0.8:
                continue
            cf, r = _fit(t, xy, tk, far.astype(float), quad=quad, warp=wp)
            for _ in range(4):  # IRLS towards truncated LS: inliers only
                il = (r < trunc) & far
                if (t[il] < tk).sum() < 2 or (t[il] >= tk).sum() < 2:
                    break
                cf, r = _fit(t, xy, tk, il.astype(float), quad=quad, warp=wp)
            il = (r < trunc) & far
            cst = float((np.where(il, r, trunc) ** 2).sum())
            if cst < cost:
                cost, coef, inl, rr, wbest = cst, cf, il, r, wp
        if not np.isfinite(cost):
            continue
        r = rr
        npre, npost = int((t[inl] < tk).sum()), int((t[inl] >= tk).sum())
        if npre < min_side - 1 or npost < min_side - 1:
            continue
        cand = dict(t=float(tk), cost=cost, p=coef[0], v1=coef[1], v2=coef[2], n_pre=npre, n_post=npost,
                    n_out=int((~inl).sum()), rms_in=float(np.sqrt((r[inl] ** 2).mean())),
                    ti=t[inl], xyi=xy[inl], warp=wbest)
        if best is None or cost < best["cost"]:
            best = cand
    if best is None:
        return None
    # sub-frame refinement: the grid search is piecewise in tk (gap / inlier sets jump at frame
    # boundaries); with the inliers fixed, move the knot continuously between the last incoming
    # and the first outgoing inlier
    ti, xyi = best["ti"], best["xyi"]
    a_, b_ = ti[ti < best["t"]].max(), ti[ti >= best["t"]].min()
    sse_best = None
    for tk in np.linspace(a_, b_, max(2, int((b_ - a_) / 0.02) + 1)):
        if (ti < tk).sum() < 2 or (ti >= tk).sum() < 2:
            continue
        cf, r = _fit(ti, xyi, tk, quad=quad, warp=best["warp"])
        sse = float((r ** 2).sum())
        if sse_best is None or sse < sse_best:
            sse_best = sse
            best.update(t=float(tk), p=cf[0], v1=cf[1], v2=cf[2], rms_in=float(np.sqrt((r ** 2).mean())))
    v1, v2 = best["v1"], best["v2"]
    s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
    turn_deg = float(np.degrees(np.arccos(np.clip(v1 @ v2 / (s1 * s2 + 1e-9), -1, 1))))
    dv = float(np.linalg.norm(v2 - v1))
    f = int(np.clip(np.floor(best["t"]), 0, n - 2))
    w = best["t"] - f
    h = (1 - w) * hand_xy[f] + w * hand_xy[f + 1]
    hand_dist = float(np.linalg.norm(best["p"] - h))
    # timing precision: the knot moves by rms/|dv| frames for an rms-sized position error
    sigma_t = best["rms_in"] / max(dv, 1e-6)
    c_turn = float(np.clip((dv - 40) / 40, 0, 1))  # velocity change px/frame (real hits: 70-160 at 1080p)
    c_pts = float(np.clip((min(best["n_pre"], best["n_post"]) - 1) / 3, 0, 1))
    c_fit = float(np.clip(1 - (sigma_t - 0.2) / 0.6, 0, 1))              # 0.2 frame -> 1, 0.8 -> 0
    c_near = float(np.clip(1 - (hand_dist - near_px) / near_px, 0, 1)) if np.isfinite(hand_dist) else 0.0
    c_edge = 0.0 if abs(best["t"] - c_est) >= hs - 0.05 else 1.0
    conf = c_turn * c_pts * c_fit * c_near * c_edge
    return dict(t=round(best["t"], 2), conf=float(conf), sigma_t=float(sigma_t), turn_deg=turn_deg, dv_px=dv,
                rms_in=best["rms_in"], hand_dist=hand_dist, speed_in_px=float(s1), speed_out_px=float(s2),
                n_pre=best["n_pre"], n_post=best["n_post"], n_out=best["n_out"],
                contact_xy=[float(best["p"][0]), float(best["p"][1])],
                parts=dict(turn=c_turn, pts=c_pts, fit=c_fit, near=c_near, edge=c_edge))
