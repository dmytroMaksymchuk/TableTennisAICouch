"""Racket-head 3D position and speed from one video, on top of the motion3d body fit.

Usage: python eval/racket/racket3d.py <job_dir> <fit_npz> <out_prefix>
  job_dir: has video.mp4, pose.npz, result.json; fit_npz: from refit.py (camera-frame joints + world transform).

Steps per stroke window (contact-25 .. contact+12):
 1. 2D: candidates (red rubber / dark rubber blobs that move) around the fitted hand; Viterbi picks a smooth track.
 2. Lift: racket-head centre on the camera ray through the detection, at distance L from the 3D wrist
    (L self-calibrated: high percentile of the image-plane wrist->racket distance over sharp red detections).
    Two solutions (in front of / behind the wrist): chosen by a 2-state Viterbi with a forearm-direction prior and
    continuity of the wrist->racket offset.
 3. Gaps: offset (racket - wrist) interpolated in 3D over gaps <= 6 frames; otherwise the forearm-extension
    model racket = wrist + L * unit(wrist - elbow).
 4. Speed: same filter as the body pipeline (Butterworth 12 Hz, central differences), world frame.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import racket2d as R2  # noqa: E402
from motion3d import kinematics as K  # noqa: E402
from motion3d import skeleton as S  # noqa: E402

PRE, POST = 25, 12
L_PCT = float(os.environ.get('L_PCT', 90))
L_FIXED = float(os.environ['L_FIXED']) if 'L_FIXED' in os.environ else None
TORSO_MASK = os.environ.get('TORSO_MASK', '1') == '1'
FLIP = os.environ.get('FLIP') == '1'  # sensitivity: take the other depth root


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


def run(job: Path, fitp: Path, out_prefix: Path, hand: str = "right"):
    r = json.loads((job / "result.json").read_text())
    pose = np.load(job / "pose.npz")
    fz = np.load(fitp)
    Pc, Rw, org, f = fz["joints_cam"], fz["R_world"], fz["origin_cam"], float(fz["focal"])
    fps = r["video"]["fps"]
    Wimg, Himg = r["video"]["width"], r["video"]["height"]
    h = "r" if hand == "right" else "l"
    iw, ie, ih = S.IDX[f"{h}_wrist"], S.IDX[f"{h}_elbow"], S.IDX[f"{h}_hand_mid"]
    uv_all = project(Pc, f, Wimg, Himg)
    hand_ref = uv_all[:, ih]
    F = len(Pc)
    fc = R2.FrameCache(job / "video.mp4")

    # ---- 2D candidates around every stroke (cached: decoding is the slow part)
    strokes = r["strokes"]
    cache = Path(f"{out_prefix}_cands.pkl")
    if cache.exists():
        allres = pickle.loads(cache.read_bytes())
    else:
        allres = {}
        for s in strokes:
            c = s["frames"]["contact"]
            fr = list(range(max(c - PRE, 0), min(c + POST + 1, F)))
            res, ppm = R2.detect(str(job / "video.mp4"), pose["kp2d"], pose["score"], fr, hand, hand_ref=hand_ref, fc=fc)
            allres[s["id"]] = (res, ppm)
            print(f"stroke {s['id']:2d} c={c} frames with candidates {np.mean([len(q['cands']) > 0 for q in res]):.2f}", flush=True)
        cache.write_bytes(pickle.dumps(allres))

    # ---- self-calibrate L (wrist -> racket-head centre) from large (unblurred, face-on) red blobs
    d2 = []
    for res, ppm in allres.values():
        full = (0.15 * ppm) ** 2 * 0.8
        for q in res:
            reds = [c for c in q["cands"] if c["kind"] == "red" and c["area"] > 0.5 * full]
            if len(reds) == 1:
                t = q["t"]
                d2.append(np.linalg.norm(reds[0]["xy"] - uv_all[t, iw]) * Pc[t, iw, 2] / f)
    d2 = np.array(d2)
    L = float(np.percentile(d2, L_PCT)) if len(d2) > 20 else 0.19
    L = float(np.clip(L, 0.14, 0.26)) if L_FIXED is None else L_FIXED
    print(f"L calibration: n={len(d2)} p50={np.median(d2):.3f} p90={np.percentile(d2, 90):.3f} p97={np.percentile(d2, 97):.3f} -> L={L:.3f}")

    # ---- gate candidates (must be reachable: image distance to the fitted wrist <= 1.25 L) and track
    win = {}
    for s in strokes:
        res, ppm = allres[s["id"]]
        for q in res:
            t = q["t"]
            lim = 1.25 * L * f / Pc[t, iw, 2]
            # torso quad (shirt pattern is the main confuser); the racket is beside the body before contact
            torso = uv_all[t, [S.IDX["l_shoulder"], S.IDX["r_shoulder"], S.IDX["r_hip"], S.IDX["l_hip"]]].astype(np.float32)
            q["cands"] = [c for c in q["cands"] if np.linalg.norm(c["xy"] - uv_all[t, iw]) <= lim
                          and (not TORSO_MASK or cv2.pointPolygonTest(torso, (float(c["xy"][0]), float(c["xy"][1])), True)
                               < -0.07 * f / Pc[t, iw, 2])]
        xy, conf, kind = R2.track(res, ppm, hand_ref)
        xy[conf < 0.15] = np.nan
        win[s["id"]] = dict(frames=np.array([q["t"] for q in res]), xy=xy, conf=conf, kind=kind)

    # ---- lift, fill, speed per stroke (computed on a padded window, filtered like the body)
    Pw = (Pc - org) @ Rw.T
    cutoff = min(12.0, 0.2 * fps)
    Pf = K.lowpass(Pw, fps, cutoff)
    Vh = K.derivative(Pf, fps)
    hand_speed_all = np.linalg.norm(Vh[:, ih], axis=-1)
    rows = []
    for s in strokes:
        w = win[s["id"]]
        fr = w["frames"]
        Wc, Ec = Pc[fr, iw], Pc[fr, ie]
        X, amb = lift(w["xy"], Wc, Ec, L, f, Wimg, Himg, FLIP)
        Xf, src = fill(X, Wc, Ec, L)
        Xw = (Xf - org) @ Rw.T
        # forearm-extension model for comparison
        dfo = Wc - Ec
        Xm = Wc + L * dfo / np.linalg.norm(dfo, axis=1, keepdims=True)
        Xmw = (Xm - org) @ Rw.T
        sp = np.linalg.norm(K.derivative(K.lowpass(Xw, fps, cutoff), fps), axis=1)
        sp20 = np.linalg.norm(K.derivative(K.lowpass(Xw, fps, 20.0), fps), axis=1)
        spm = np.linalg.norm(K.derivative(K.lowpass(Xmw, fps, cutoff), fps), axis=1)
        c = s["frames"]["contact"]
        ci = int(np.flatnonzero(fr == c)[0])
        a, b = max(ci - 8, 0), min(ci + 4, len(fr))
        near = slice(max(ci - 5, 0), min(ci + 6, len(fr)))
        hs = hand_speed_all[fr]
        k = a + int(np.argmax(sp[a:b]))
        # pre-contact estimator: cubic fit to detected racket points c-7..c (no post-contact frames)
        def poly_speed(XX, mask, at):
            idx = np.flatnonzero(mask)
            idx = idx[(idx >= ci - 7) & (idx <= ci)]
            if len(idx) < 5:
                return np.nan
            tt = (idx - ci) / fps
            co = np.polyfit(tt, XX[idx], 3)
            return float(np.linalg.norm(sum(j * co[3 - j] * ((at - ci) / fps) ** (j - 1) for j in (1, 2, 3))))
        poly_c2 = poly_speed(Xw, src == 0, ci - 2)
        poly_c1 = poly_speed(Xw, src == 0, ci - 1)
        hand_poly_c2 = poly_speed((Pw[fr])[:, ih], np.ones(len(fr), bool), ci - 2)
        w.update(X=Xf, Xw=Xw, src=src, amb=amb, sp=sp, spm=spm, hs=hs, uv3=project(Xf, f, Wimg, Himg))
        rows.append(dict(
            id=s["id"], type=s["type"], contact=c,
            det_pm5=float((src[near] == 0).mean()), red_pm5=float(np.mean([kk == "red" for kk in w["kind"][near]])),
            det_pre=float((src[max(ci - 5, 0):ci + 1] == 0).mean()),
            hand_peak=float(hs[a:b].max()), racket_peak=float(sp[a:b].max()), racket_peak_20hz=float(sp20[a:b].max()),
            racket_at_contact=float(sp[ci]), t_racket_peak=int(k - ci), model_peak=float(spm[a:b].max()),
            amb_peak=float(amb[k]) if np.isfinite(amb[k]) else None, src_peak=int(src[k]),
            racket_c2=float(sp[ci - 2]), racket_c1=float(sp[ci - 1]), hand_c2=float(hs[ci - 2]),
            poly_c2=poly_c2, poly_c1=poly_c1, hand_poly_c2=hand_poly_c2,
        ))
    np.savez_compressed(f"{out_prefix}_tracks.npz", **{f"s{sid}_{k}": np.asarray(v) for sid, w in win.items()
                                                       for k, v in w.items() if k != "kind"},
                        **{f"s{sid}_kind": np.array(w["kind"]) for sid, w in win.items()}, L=L, d2=d2)
    Path(f"{out_prefix}_strokes.json").write_text(json.dumps(dict(L=L, rows=rows), indent=1))
    return rows, L


if __name__ == "__main__":
    rows, L = run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    fh = [q for q in rows if q["type"] == "forehand"]
    arr = lambda k: np.array([q[k] for q in fh], float)  # noqa: E731
    print(f"L={L:.3f} forehands n={len(fh)}")
    fh = [q for q in fh if q["hand_peak"] > 7.0]  # drop non-strokes (slow "forehands" are false detections)
    print(f"  after dropping hand_peak<7: n={len(fh)}")
    for k in ("det_pm5", "red_pm5", "det_pre", "hand_peak", "racket_peak", "racket_peak_20hz", "model_peak", "t_racket_peak",
              "racket_c2", "racket_c1", "hand_c2", "poly_c2", "poly_c1", "hand_poly_c2"):
        v = arr(k)
        print(f"  {k:18s} mean {np.nanmean(v):6.2f} sd {np.nanstd(v):5.2f} median {np.nanmedian(v):6.2f} [{np.nanmin(v):.2f}, {np.nanmax(v):.2f}] nan={np.isnan(v).sum()}")
    print("  ratio racket/hand peak", np.round(np.median(arr("racket_peak") / arr("hand_peak")), 2),
          " at c-2", np.round(np.median(arr("racket_c2") / arr("hand_c2")), 2),
          " poly c-2", np.round(np.nanmedian(arr("poly_c2") / arr("hand_poly_c2")), 2))
