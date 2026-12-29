"""Table calibration experiment on the real clips (see README.md in this folder).

usage: python eval/table/run.py [--clips 6730 6731] [--mc 200]

Writes out/bg_<clip>.png, out/overlay_<clip>.jpg, out/fits/<clip>_<variant>.npz (fit cache),
out/results_<clip>.json and out/summary.json. Never touches work/6730/result.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # eval/common.py

import common as C  # noqa: E402
import tablecal as T  # noqa: E402
from motion3d import fit as FT  # noqa: E402
from motion3d import skeleton as S  # noqa: E402
from motion3d.pose import PoseTrack  # noqa: E402

ROOT = HERE.parents[1]
CLIPS = {"6730": ROOT / "work/6730", "6731": ROOT / "eval/work/6731"}
OUT = HERE / "out"
FITS = OUT / "fits"
FITS.mkdir(parents=True, exist_ok=True)
HEIGHT = 1.80
KEY = ["peak_hand_speed", "trunk_rotation", "elbow_angle_contact", "contact_height", "pelvis_rotation",
       "contact_in_front", "trunk_lean_contact", "knee_flexion_backswing", "forward_path_length"]
warnings.filterwarnings("ignore", category=RuntimeWarning)
log = logging.getLogger("table")


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


# ------------------------------------------------------------------ calibration

def calibrate(clip: str, tr: PoseTrack, n_mc: int) -> dict:
    bgp = OUT / f"bg_{clip}.png"
    if not bgp.exists():
        cv2.imwrite(str(bgp), T.median_background(CLIPS[clip] / "video.mp4", n=80, boxes=tr.bbox))
    img = cv2.imread(str(bgp))
    h, w = img.shape[:2]
    side = T.detect_table_side(img)
    net = T.find_net_top(img, side)
    quad = T.detect_table_quad(img)
    x0, x1 = side["x_range"]
    res = dict(detection=dict(x_range=side["x_range"], near_edge=side["near_edge"], apron_bottom=side["apron_bottom"],
                              line_rms_px=side["rms"], apron_px_left=side["apron_px_left"],
                              apron_px_right=side["apron_px_right"], net_top_segment=net,
                              top_quad=None if quad is None else quad,
                              top_quad_note="table top is edge-on (camera ~ table height): no 4-corner quad" if quad is None else ""))
    # 1) table only, focal free
    cal_free, info_free = T.calib_side_view(img, side, net, None, n_mc=n_mc)
    # 2) room cross-check (rectangular room)
    room = T.focal_from_room(img, (x0 - 30, 420, w, 720), n_boot=100)
    # 3) combined focal (inverse variance; room sd floored at 40 px for the rectangular-room assumption)
    sd_t, sd_r = max(info_free["mc"]["f_sd"], 1.0), max(room["f_sd"], 40.0)
    wt, wr = 1 / sd_t ** 2, 1 / sd_r ** 2
    f_comb = (wt * cal_free.focal_px + wr * room["f"]) / (wt + wr)
    f_comb_sd = (wt + wr) ** -0.5
    f0 = FT.default_focal(w, h)
    cal_c, info_c = T.calib_side_view(img, side, net, f_comb, n_mc=n_mc)
    cal_0, info_0 = T.calib_side_view(img, side, net, f0, n_mc=n_mc)
    res["focal"] = dict(default_px=f0, default_hfov=T.focal_to_hfov(f0, w),
                        table_px=cal_free.focal_px, table_sd=info_free["mc"]["f_sd"], table_p5_p95=info_free["mc"]["f_p5_p95"],
                        room_px=room["f"], room_sd=room["f_sd"], room_p5_p95=room["f_boot_p5_p95"],
                        combined_px=f_comb, combined_sd=f_comb_sd, combined_hfov=T.focal_to_hfov(f_comb, w),
                        ratio_to_default=f_comb / f0)
    res["room"] = room
    res["cal_table_free_f"] = dict(cal_free.summary(), **info_free)
    res["cal_combined_f"] = dict(cal_c.summary(), **info_c)
    res["cal_default_f"] = dict(cal_0.summary(), **info_0)
    overlay(img, cal_c, side, net, OUT / f"overlay_{clip}.jpg")
    return dict(res=res, cal_c=cal_c, cal_0=cal_0, f0=f0, f_comb=f_comb)


def overlay(img, cal: T.TableCal, side, net, path):
    out = img.copy()
    w, h = cal.width, cal.height
    P = lambda X: T.project(np.atleast_2d(np.asarray(X, float)), cal.R, cal.t, cal.focal_px, w, h)  # noqa: E731

    def poly(X, col, th=2):
        X = np.asarray(X, float)
        Xc = X @ cal.R.T + cal.t
        if (Xc[:, 2] <= 0.1).any():
            return
        uv = P(X)
        cv2.polylines(out, [np.round(uv).astype(np.int32)], True, col, th, cv2.LINE_AA)

    poly(T.table_corners(), (0, 255, 255))                                         # top outline
    poly(T.table_corners() - [0, 0, T.TABLE_H], (0, 165, 255))                     # floor footprint
    poly([[T.HALF_L, -T.NET_OVERHANG, T.NET_H], [T.HALF_L, T.TABLE_W + T.NET_OVERHANG, T.NET_H],
          [T.HALF_L, T.TABLE_W + T.NET_OVERHANG, 0], [T.HALF_L, -T.NET_OVERHANG, 0]], (255, 0, 255))  # net
    for gx in np.arange(-2, 5.01, 0.5):                                            # 0.5 m floor grid
        poly([[gx, -3, -T.TABLE_H], [gx, 0, -T.TABLE_H]], (200, 200, 200), 1)
    for gy in np.arange(-3, 0.01, 0.5):
        poly([[-2, gy, -T.TABLE_H], [5, gy, -T.TABLE_H]], (200, 200, 200), 1)
    x0, x1 = side["x_range"]
    for ln in (side["near_edge"], side["apron_bottom"]):
        cv2.line(out, (x0, int(ln[0] * x0 + ln[1])), (x1, int(ln[0] * x1 + ln[1])), (0, 0, 255), 1, cv2.LINE_AA)
    if net is not None:
        cv2.line(out, tuple(np.int32(net[:2])), tuple(np.int32(net[2:])), (0, 0, 255), 2)
    cv2.putText(out, f"f={cal.focal_px:.0f}px  pitch={cal.pitch_deg:.2f}  roll={cal.roll_deg:.2f}  cam h={cal.cam_height_floor:.2f} m",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ------------------------------------------------------------------ fits

def get_fit(clip: str, tr: PoseTrack, name: str, height: float = HEIGHT, **kw) -> dict:
    p = FITS / f"{clip}_{name}.npz"
    if p.exists():
        d = np.load(p)
        return {k: d[k] for k in d}
    log.info("fit %s %s", clip, name)
    fr = FT.fit(tr, height_m=height, **kw)
    d = dict(P=fr.joints_world, cam=fr.joints_cam, kp2d=fr.kp2d, score=fr.score, valid=fr.valid, R=fr.R_world,
             origin=fr.origin_cam, f=np.array(fr.focal_px), reproj=np.array(fr.reproj_px), fps=np.array(tr.fps),
             bones=np.array([fr.bone_lengths[n] for n, _, _ in S.BONES]))
    np.savez_compressed(p, **d)
    return d


def stroke_table(A: dict) -> list[dict]:
    return [s for s in A["strokes"]]


def compare(base: list[dict], var: list[dict], typ: str = "forehand") -> dict:
    b = [s for s in base if s["type"] == typ]
    v = [s for s in var if s["type"] == typ]
    pairs = C.match_strokes(b, v)
    out = {}
    for k in KEY:
        x = np.array([b[i]["metrics"].get(k, np.nan) for i, _ in pairs], float)
        y = np.array([v[j]["metrics"].get(k, np.nan) for _, j in pairs], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        d = y[ok] - x[ok]
        out[k] = dict(base_mean=x[ok].mean(), var_mean=y[ok].mean(), mean_shift=d.mean(), sd_diff=d.std(ddof=1),
                      rel_shift=d.mean() / abs(x[ok].mean()) if abs(x[ok].mean()) > 1e-6 else None)
    return dict(n_base=len(b), n_var=len(v), n_match=len(pairs), metrics=out)


def angle_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def scale_check(d: dict, cal: T.TableCal, foot_h: float, height: float = HEIGHT) -> dict:
    """Metric depth of planted feet from the calibrated floor (independent of the height prior) vs the
    fitted depth. ratio > 1: the player is further away (=> taller) than the fit assumes."""
    feet = [S.IDX[n] for n in ("l_heel", "r_heel", "l_bigtoe", "r_bigtoe")]
    cam, kp, sc, valid = d["cam"], d["kp2d"], d["score"], d["valid"].astype(bool)
    vel = np.linalg.norm(np.gradient(cam[:, feet], axis=0), axis=-1) * float(d["fps"])  # m/s
    n, dd = cal.floor_plane_cam
    w, h, f = cal.width, cal.height, cal.focal_px
    rays = np.stack([(kp[..., 0] - w / 2) / f, (kp[..., 1] - h / 2) / f, np.ones(kp.shape[:2])], -1)[:, feet]
    s = -(dd - foot_h) / (rays @ n)
    Xf = rays * s[..., None]
    sel = valid[:, None] & (vel < 0.15) & (sc[:, feet] > 0.6) & (s > 0)
    zf, zc = Xf[..., 2][sel], cam[:, feet][..., 2][sel]
    ratio = zf / zc
    # camera height above the fitted floor (world y of the camera centre)
    cam_world_y = float(((-d["origin"]) @ d["R"].T)[1])
    return dict(n=int(sel.sum()), depth_ratio_median=float(np.median(ratio)),
                depth_ratio_iqr=np.percentile(ratio, [25, 75]).tolist(),
                height_prior_matching_floor_m=float(height * np.median(ratio)),
                fitted_cam_height_m=cam_world_y, calibrated_cam_height_m=cal.cam_height_floor,
                fitted_feet_depth_median_m=float(np.median(zc)), floor_feet_depth_median_m=float(np.median(zf)))


def run_clip(clip: str, n_mc: int) -> dict:
    tr = PoseTrack.load(CLIPS[clip] / "pose.npz")
    cb = calibrate(clip, tr, n_mc)
    res, cal_c, cal_0, f0, fc = cb["res"], cb["cal_c"], cb["cal_0"], cb["f0"], cb["f_comb"]
    variants = {
        "base": dict(focal_px=f0),
        "f_cal": dict(focal_px=fc),
        "up_cal": dict(focal_px=f0, up_cam=cal_0.up_cam),
        "f_up_cal": dict(focal_px=fc, up_cam=cal_c.up_cam),
        "f_floor_cal": dict(focal_px=fc, floor_plane_cam=cal_c.floor_plane_cam),
    }
    fits = {k: get_fit(clip, tr, k, **kw) for k, kw in variants.items()}
    A = {k: C.analyse_P(d["P"], float(d["fps"]), d["valid"].astype(bool), hand="right") for k, d in fits.items()}
    # table-consistent scale: shrink the height prior by the floor/fit depth ratio, then the calibrated floor
    # plane (up + camera height) is consistent with the fit and can be used as the world frame
    ratio = scale_check(fits["f_up_cal"], cal_c, 0.03)["depth_ratio_median"]
    variants["table_scale"] = dict(focal_px=fc, floor_plane_cam=cal_c.floor_plane_cam, height=HEIGHT * ratio)
    fits["table_scale"] = get_fit(clip, tr, "table_scale", **variants["table_scale"])
    res["table_scale_height_prior_m"] = HEIGHT * ratio
    # feet-on-the-calibrated-floor loss (fit.fit w_floor), with the entered height and with ~ the floor-measured stature
    for name, hh in (("floor_loss_h180", HEIGHT), ("floor_loss_h170", 1.70)):
        variants[name] = dict(focal_px=fc, floor_plane_cam=cal_c.floor_plane_cam, w_floor=1.0, height=hh)
        fits[name] = get_fit(clip, tr, name, **variants[name])
    A.update({k: C.analyse_P(fits[k]["P"], float(fits[k]["fps"]), fits[k]["valid"].astype(bool), hand="right")
              for k in ("table_scale", "floor_loss_h180", "floor_loss_h170")})
    res["fits"] = {}
    for k, d in fits.items():
        up_fit = d["R"][1]
        cal = cal_0 if float(d["f"]) == f0 else cal_c
        res["fits"][k] = dict(
            focal_px=float(d["f"]), reproj_px=float(d["reproj"]),
            n_strokes={t: sum(s["type"] == t for s in A[k]["strokes"]) for t in ("forehand", "backhand", "unknown")},
            up_vs_table_deg=angle_deg(up_fit, cal.up_cam),
            pitch_fit_deg=float(np.degrees(np.arcsin(np.clip(-up_fit[2], -1, 1)))),
            roll_fit_deg=float(np.degrees(np.arctan2(up_fit[0], -up_fit[1]))),
            bone_sum_check=float(d["bones"].sum()),
            height_prior_m=variants[k].get("height", HEIGHT),
            scale_check_foot0=scale_check(d, cal, 0.0, variants[k].get("height", HEIGHT)),
            scale_check_foot3cm=scale_check(d, cal, 0.03, variants[k].get("height", HEIGHT)),
            vs_base=compare(A["base"]["strokes"], A[k]["strokes"]) if k != "base" else None,
        )
    res["direct_contact_height"] = direct_contact_height(fits["base"], A["base"], cal_c, fits["f_up_cal"])
    res["stature_from_floor"] = stature_from_floor(fits["f_up_cal"], cal_c)
    return res


def stature_from_floor(d: dict, cal: T.TableCal) -> dict:
    """Standing height measured on the calibrated floor, independent of the height prior: frames with both
    knees straight (> 168 deg in the fit), heel depth from the floor ray (heel keypoint ~4 cm up), heel-to-nose
    pixel extent at that depth + 0.12 m nose-to-vertex + 0.04 m heel. Camera is level so px extent ~ vertical."""
    I = S.IDX
    P, kp, sc, v = d["P"], d["kp2d"], d["score"], d["valid"].astype(bool)
    n, dd = cal.floor_plane_cam
    f, w, h = cal.focal_px, cal.width, cal.height

    def knee(s):
        a, b, c = P[:, I[f"{s}_hip"]], P[:, I[f"{s}_knee"]], P[:, I[f"{s}_ankle"]]
        u, q = a - b, c - b
        return np.degrees(np.arccos(np.clip((u * q).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(q, axis=-1), -1, 1)))

    sel = v & (knee("l") > 168) & (knee("r") > 168) & (sc[:, [I["l_heel"], I["r_heel"], I["nose"]]].min(1) > 0.6)
    hy = kp[:, [I["l_heel"], I["r_heel"]], 1].max(1)
    hx = kp[:, [I["l_heel"], I["r_heel"]], 0].mean(1)
    rays = np.stack([(hx - w / 2) / f, (hy - h / 2) / f, np.ones_like(hx)], -1)
    Z = -(dd - 0.04) / (rays @ n)
    est = (hy - kp[:, I["nose"], 1]) * Z / f + 0.16
    if sel.sum() < 5:
        return dict(n=int(sel.sum()))
    return dict(n=int(sel.sum()), stature_median_m=float(np.median(est[sel])), iqr=np.percentile(est[sel], [25, 75]).tolist())


def direct_contact_height(d_base: dict, A: dict, cal: T.TableCal, d_cal: dict) -> dict:
    """Hand height at contact measured (almost) without the fit: camera ~ level and ~0.06 m above the table top,
    so height = h_cam + Z * (up . ray) depends only weakly on the hand depth Z. Z = calibrated-floor depth of the
    feet in that frame + (fit hand depth - fit feet depth) x (floor/fit depth ratio)."""
    feet = [S.IDX[n] for n in ("l_heel", "r_heel", "l_bigtoe", "r_bigtoe")]
    hand = S.IDX["r_hand_mid"]
    n, dd = cal.floor_plane_cam
    f, w, h = cal.focal_px, cal.width, cal.height
    kp, cam = d_cal["kp2d"], d_cal["cam"]
    ray = lambda p: np.array([(p[0] - w / 2) / f, (p[1] - h / 2) / f, 1.0])  # noqa: E731
    out = []
    for s in A["strokes"]:
        if s["type"] != "forehand":
            continue
        t = s["frames"]["contact"]
        zf = np.median([-(dd - 0.03) / (ray(kp[t, j]) @ n) for j in feet])
        ratio = zf / np.median(cam[t, feet, 2])
        zh = zf + (cam[t, hand, 2] - np.median(cam[t, feet, 2])) * ratio
        hz = dd + zh * (ray(kp[t, hand]) @ n)
        hz_lo = dd + (zh - 0.5) * (ray(kp[t, hand]) @ n)
        hz_hi = dd + (zh + 0.5) * (ray(kp[t, hand]) @ n)
        out.append((hz, hz_lo, hz_hi, s["metrics"]["contact_height"]))
    o = np.array(out)
    return dict(n=len(o), direct_median_m=float(np.median(o[:, 0])), direct_if_depth_minus_0p5m=float(np.median(o[:, 1])),
                direct_if_depth_plus_0p5m=float(np.median(o[:, 2])), fit_base_median_m=float(np.median(o[:, 3])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=list(CLIPS))
    ap.add_argument("--mc", type=int, default=200)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    summary = {}
    for clip in a.clips:
        r = run_clip(clip, a.mc)
        (OUT / f"results_{clip}.json").write_text(json.dumps(jsonable(r), indent=1))
        summary[clip] = r
        log.info("%s done", clip)
    print_summary(summary)


def print_summary(summary: dict) -> None:
    for clip, r in summary.items():
        f = r["focal"]
        print(f"\n== {clip}: focal default {f['default_px']:.0f} | table {f['table_px']:.0f}±{f['table_sd']:.0f} | "
              f"room {f['room_px']:.0f}±{f['room_sd']:.0f} | combined {f['combined_px']:.0f}±{f['combined_sd']:.0f} "
              f"(hfov {f['combined_hfov']:.1f}°, x{f['ratio_to_default']:.3f})")
        c = r["cal_combined_f"]
        print(f"   table cal: pitch {c['pitch_deg']:.2f}° roll {c['roll_deg']:.2f}° cam height {c['cam_height_floor_m']:.3f} m "
              f"(sd {c['mc']['cam_h_sd']:.3f}); up sd {c['mc']['up_median_dev_deg']:.2f}°; apron {c['apron_m']:.3f} m; "
              f"table-axis tilt vs horizon {c['x_up_deg']:.2f}°")
        for k, v in r["fits"].items():
            sc = v["scale_check_foot3cm"]
            print(f"   {k:12s} f={v['focal_px']:.0f} reproj={v['reproj_px']:.2f} up-vs-table={v['up_vs_table_deg']:.2f}° "
                  f"pitch={v['pitch_fit_deg']:.2f} roll={v['roll_fit_deg']:.2f} strokes={v['n_strokes']} | "
                  f"h={v['height_prior_m']:.2f} depth ratio {sc['depth_ratio_median']:.3f}; "
                  f"cam h fit {sc['fitted_cam_height_m']:.2f} vs table {sc['calibrated_cam_height_m']:.2f}")
            if v["vs_base"]:
                vb = v["vs_base"]
                print("      vs base (FH matched %d): " % vb["n_match"] + "; ".join(
                    f"{m} {x['base_mean']:.2f}->{x['var_mean']:.2f} ({x['mean_shift']:+.2f}±{x['sd_diff']:.2f})"
                    for m, x in vb["metrics"].items()))
        dc = r["direct_contact_height"]
        print(f"   contact height (FH, median): fit base {dc['fit_base_median_m']:.2f} m | direct from calibrated camera "
              f"{dc['direct_median_m']:.2f} m (hand depth -0.5 m: {dc['direct_if_depth_minus_0p5m']:.2f}, +0.5 m: "
              f"{dc['direct_if_depth_plus_0p5m']:.2f}); table-scale height prior {r['table_scale_height_prior_m']:.2f} m")
        st = r["stature_from_floor"]
        if "stature_median_m" in st:
            print(f"   stature on the calibrated floor (upright frames n={st['n']}): {st['stature_median_m']:.2f} m "
                  f"(IQR {st['iqr'][0]:.2f}-{st['iqr'][1]:.2f}); entered height {HEIGHT:.2f} m")


if __name__ == "__main__":
    main()
