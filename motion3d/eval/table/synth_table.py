"""Synthetic check of the 4-corner path (detect_table_quad + calib_from_corners) and of how well focal
length / up vector are conditioned as a function of camera height above the table.

A simple render of the table (dark top, white lines, apron) from a camera 3.5 m from the table's near
side, aimed at the table centre, f = 1507 px (65 deg), at several camera heights. For each: detect the
corners on the render, calibrate, and Monte-Carlo the corner noise (1 px and 3 px).

usage: python eval/table/synth_table.py   -> out/synth_table.json, out/synth_render_<h>.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tablecal as T  # noqa: E402

W, H = 1920, 1080
F_TRUE = 0.5 * W / np.tan(np.radians(32.5))


def camera(cam_h_floor: float, dist: float = 3.5, x_off: float = 0.3, yaw_target: float = 0.0):
    C = np.array([T.TABLE_L / 2 + x_off, -dist, cam_h_floor - T.TABLE_H])
    target = np.array([T.TABLE_L / 2 + yaw_target, T.TABLE_W / 2, 0.0])
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ C


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def main() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for hc in (0.85, 1.0, 1.2, 1.5, 2.0, 2.5):
        R, t = camera(hc)
        img = T.render_table(R, t, F_TRUE, W, H)
        img = np.clip(img.astype(float) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(HERE / "out" / f"synth_render_{hc:g}.png"), img)
        true_px = T.project(T.table_corners(), R, t, F_TRUE, W, H)
        quad = T.detect_table_quad(img)
        row = dict(cam_height_m=hc, elevation_deg=float(np.degrees(np.arctan2(hc - T.TABLE_H, 3.5 + T.TABLE_W / 2))),
                   top_px_thickness=float(min(true_px[0, 1] - true_px[3, 1], true_px[1, 1] - true_px[2, 1])),
                   detected=quad is not None)
        if quad is not None:
            row["corner_err_px"] = float(np.abs(quad - true_px).max())
            cal = T.calib_from_corners(quad, W, H)
            row.update(det_focal_px=cal.focal_px, det_focal_err_pct=100 * (cal.focal_px / F_TRUE - 1),
                       det_up_err_deg=angle(cal.up_cam, R[:, 2]), det_cam_h_err_m=cal.cam_height_floor - hc,
                       det_notes=cal.notes)
        for npx in (1.0, 3.0):
            fs, ups = [], []
            for _ in range(200):
                p = true_px + rng.normal(0, npx, true_px.shape)
                Hm, _ = cv2.findHomography(T.table_corners()[:, :2], p, 0)
                f = T.focal_from_homography(Hm, W, H)
                fs.append(f)
                Rf, tf, _ = T.pose_from_points(T.table_corners(), p, F_TRUE, W, H)  # pose with the right focal
                ups.append(angle(Rf[:, 2], R[:, 2]))
            fs = np.array(fs)
            ok = np.isfinite(fs)
            row[f"mc{npx:g}px"] = dict(
                focal_valid_frac=float(ok.mean()),
                focal_err_pct_median_abs=float(np.median(np.abs(fs[ok] / F_TRUE - 1)) * 100) if ok.any() else None,
                focal_err_pct_p90_abs=float(np.percentile(np.abs(fs[ok] / F_TRUE - 1), 90) * 100) if ok.any() else None,
                up_err_deg_median_known_f=float(np.median(ups)))
        rows.append(row)
        print(json.dumps(row))
    (HERE / "out" / "synth_table.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
