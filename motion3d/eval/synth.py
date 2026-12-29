"""Study 1: synthetic camera test of fit.fit + kinematics + stroke metrics.

Ground truth = the 3D motion in work/6730/result.json (world frame). It is projected through a known
pinhole camera, 2D/depth noise is added (common.make_track), and the fake PoseTrack goes through
fit.fit and the same analysis steps as pipeline.analyse. Each run is saved to eval/out/synth/<name>.json.

usage: python eval/synth.py [grid|nominal|wrong|retime|all] [--iters N] [--only NAME] [--srcs a,b] [--out DIR]
  nominal = the 9 nominal camera placements (same as grid); --srcs picks the depth sources
  (fit.DEPTH_SOURCES; default motionbert,rtmw3d), --out writes runs to eval/out/<DIR> instead of eval/out/synth.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np

from motion3d import fit as FT
from motion3d import skeleton as S

import common as C

log = logging.getLogger("synth")
OUTD = C.OUT / "synth"
OUTD.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080
CROP = slice(360, 2340)


def configs(which: str, srcs: tuple[str, ...] = ("motionbert", "rtmw3d")) -> list[dict]:
    out = []
    if which in ("grid", "nominal", "all"):
        for src in srcs:
            for az in (90, 45, 0):
                for d in (3.0, 4.5, 6.0):
                    out.append(dict(name=f"{src}_az{az}_d{d:g}", src=src, az=az, dist=d))
    if which in ("wrong", "all"):
        for src, azs in (("motionbert", (90, 45)), ("rtmw3d", (45,))):
            for az in azs:
                for fm in (0.9, 1.1):
                    out.append(dict(name=f"{src}_az{az}_d4.5_f{fm:g}", src=src, az=az, dist=4.5, focal_mult=fm))
                for hm in (0.97, 1.03):
                    out.append(dict(name=f"{src}_az{az}_d4.5_h{hm:g}", src=src, az=az, dist=4.5, height_mult=hm))
    if which in ("diag", "all"):
        for src in ("motionbert", "rtmw3d"):
            out.append(dict(name=f"{src}_az45_d4.5_clean", src=src, az=45, dist=4.5, px_sigma=0.0, depth_sigma=0.0,
                            outlier_rate=0.0, swap_rate=0.0, drop_rate=0.0, frame_drop_rate=0.0, clean=True))
    if which in ("retime", "all"):
        for src in ("motionbert", "rtmw3d"):
            out.append(dict(name=f"{src}_az45_d4.5_fast", src=src, az=45, dist=4.5, speed=1.25))
            out.append(dict(name=f"{src}_az90_d4.5_noisy", src=src, az=90, dist=4.5, px_sigma=5.0, depth_sigma=0.12,
                            outlier_rate=0.03, swap_rate=0.01))
    return out


def retime(P: np.ndarray, valid: np.ndarray, speed: float) -> tuple[np.ndarray, np.ndarray]:
    F = len(P)
    n = int(F / speed)
    ts = np.arange(n) * speed
    Q = np.empty((n,) + P.shape[1:])
    for j in range(P.shape[1]):
        for k in range(3):
            Q[:, j, k] = np.interp(ts, np.arange(F), P[:, j, k])
    v = valid[np.round(ts).astype(int).clip(0, F - 1)]
    return Q, v


def run(cfg: dict, iters: int) -> dict:
    P, valid, fps, hand = C.load_gt()
    # drill segment only: the clip starts/ends with the subject walking 3-4 m, which would cross
    # some synthetic camera positions
    P, valid = P[CROP], valid[CROP]
    if cfg.get("speed"):
        P, valid = retime(P, valid, cfg["speed"])
    height = 1.80
    R, Cpos = C.camera_for(P, valid, cfg["az"], cfg["dist"])
    f_true = FT.default_focal(W, H)
    tr, info = C.make_track(P, valid, fps, R, Cpos, f_true, W, H, seed=cfg.get("seed", 0),
                            px_sigma=cfg.get("px_sigma", 3.0), depth_sigma=cfg.get("depth_sigma", 0.07),
                            outlier_rate=cfg.get("outlier_rate", 0.01), swap_rate=cfg.get("swap_rate", 0.004),
                            drop_rate=cfg.get("drop_rate", 0.02), frame_drop_rate=cfg.get("frame_drop_rate", 0.01),
                            depth_bias=0.0 if cfg.get("clean") else 0.03)
    if cfg.get("clean"):  # no AR / blur noise either
        uv, _ = C.project(P, R, Cpos, f_true, W, H)
        tr.kp2d[:, S.WB_INDEX] = np.where(tr.valid[:, None, None], uv, 0)
    # reference = what a perfect fit would output: world_frame() of the true camera-frame joints
    Pc_true = (P - Cpos) @ R.T
    Rw, ow, _ = FT.world_frame(Pc_true, valid)
    P_ref = (Pc_true - ow) @ Rw.T
    t0 = time.time()
    fr = FT.fit(tr, height_m=height * cfg.get("height_mult", 1.0), focal_px=f_true * cfg.get("focal_mult", 1.0),
                iters=iters, depth_source=cfg["src"])
    dt = time.time() - t0
    Pe = fr.joints_world
    # camera axes expressed in the reference world frame (rows)
    R_cam_in_world = np.stack([Rw[:, 0], Rw[:, 1], Rw[:, 2]])
    v = fr.valid & valid
    err = C.errors_3d(Pe, P_ref, v, R_cam_in_world)
    A_tmp = C.analyse_P(P_ref, fps, valid, hand)["strokes"]
    drill = np.zeros(len(P), bool)
    drill[max(0, A_tmp[0]["frames"]["start"] - 60):A_tmp[-1]["frames"]["end"] + 60] = True
    err["drill"] = C.errors_3d(Pe, P_ref, v & drill, R_cam_in_world)
    err["gt_vs_ref_mpjpe"] = float(np.linalg.norm(P_ref[valid] - P[valid], axis=-1).mean())
    # bone lengths vs truth
    gt_len = {n: float(np.median(np.linalg.norm(P[valid][:, S.IDX[a]] - P[valid][:, S.IDX[b]], axis=-1))) for n, a, b in S.BONES}
    bone_err = {n: fr.bone_lengths[n] - gt_len[n] for n in gt_len}
    # world-frame orientation error: angle between estimated and reference up / facing (expressed in cam frame)
    up_err = float(np.degrees(np.arccos(np.clip(fr.R_world[1] @ Rw[1], -1, 1))))
    fwd_err = float(np.degrees(np.arctan2(np.cross(Rw[2], fr.R_world[2]) @ Rw[1], Rw[2] @ fr.R_world[2])))

    A_ref = C.analyse_P(P_ref, fps, valid, hand)
    A_est = C.analyse_P(Pe, fps, fr.valid, None)
    pairs = C.match_strokes(A_ref["strokes"], A_est["strokes"])
    rows = []
    for i, j in pairs:
        g, e = A_ref["strokes"][i], A_est["strokes"][j]
        rows.append({"gt_type": g["type"], "est_type": e["type"], "d_contact": e["frames"]["contact"] - g["frames"]["contact"],
                     "gt": g["metrics"], "est": e["metrics"],
                     # same 3D estimate, but phase events (start/backswing_end/contact/end) taken from the truth:
                     # separates pose error from event-detection error
                     "est_oracle": C.ST.stroke_metrics(A_est["P"], A_est["series"], g["frames"], fps, A_est["hand"])})
    # time-series error on the playing hand speed (whole clip, valid frames)
    hs_r, hs_e = A_ref["series"]["hand_speed"][v], A_est["series"]["hand_speed"][v]
    res = dict(cfg=cfg, info=info, fit_s=dt, reproj_px=fr.reproj_px, depth_scale=fr.depth_scale, err=err,
               bone_err=bone_err, up_err_deg=up_err, facing_err_deg=fwd_err, hand_est=A_est["hand"],
               n_gt=len(A_ref["strokes"]), n_est=len(A_est["strokes"]), n_match=len(pairs), rows=rows,
               hand_speed_rmse=float(np.sqrt(((hs_e - hs_r) ** 2).mean())),
               hand_speed_ratio=float(np.median(hs_e[hs_r > 2] / hs_r[hs_r > 2])) if (hs_r > 2).any() else None)
    (OUTD / f"{cfg['name']}.json").write_text(json.dumps(res, default=float))
    log.warning("%s: %.0fs mpjpe %.3f rootrel %.3f depth %.3f strokes %d/%d/%d facing %.1f", cfg["name"], dt,
                err["mpjpe_world"], err["mpjpe_rootrel"], err["rmse_rootrel_cam_depth"], len(pairs), res["n_gt"], res["n_est"], fwd_err)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", default="grid", nargs="?")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--srcs", default="motionbert,rtmw3d")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        OUTD = C.OUT / a.out
        OUTD.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    for cfg in configs(a.which, tuple(a.srcs.split(","))):
        if a.only and a.only not in cfg["name"]:
            continue
        if a.skip_done and (OUTD / f"{cfg['name']}.json").exists():
            continue
        run(cfg, a.iters)
