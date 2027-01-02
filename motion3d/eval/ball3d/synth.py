"""Synthetic check of ball3d.fit_flight: render flights through realistic cameras, add pixel noise, refit.
usage: python eval/ball3d/synth.py  -> prints a table and writes eval/ball3d/out/synth.json"""
import json, sys
from pathlib import Path
import numpy as np
from motion3d import ball3d as B, table as T

OUT = Path(__file__).with_name("out"); OUT.mkdir(exist_ok=True)


def look_at(cam, target, f=1506.9, w=1920, h=1080):
    z = target - cam; z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0])
    x = np.cross(z, up); x /= np.linalg.norm(x)   # camera x right
    y = np.cross(z, x)                            # camera y down
    R = np.stack([x, y, z])                       # table -> cam rows
    t = -R @ cam
    return T.TableCal(f, R, t, w, h, "synthetic")


CAMS = {
    "side_low_0.82m": look_at(np.array([0.6, -3.6, 0.06]), np.array([0.6, 0.76, 0.1])),
    "side_high_1.4m": look_at(np.array([1.0, -3.5, 0.64]), np.array([1.0, 0.76, 0.0])),
    "end_1.4m": look_at(np.array([-3.0, 0.2, 0.64]), np.array([1.37, 0.76, 0.0])),
}


def flights(rng, n):
    for _ in range(n):
        speed = rng.uniform(6, 16)
        spin = rng.choice([-1, 1]) * rng.uniform(20, 80)   # rev/s around the across-table axis
        side = rng.uniform(-15, 15)
        ang = np.radians(rng.uniform(-2, 12))
        v0 = speed * np.array([np.cos(ang), rng.uniform(-0.05, 0.05), np.sin(ang)])
        p0 = np.array([rng.uniform(-0.6, 0.1), rng.uniform(0.2, 1.3), rng.uniform(0.05, 0.35)])
        w = np.array([0.0, spin, side])
        yield p0, v0, w


def main():
    """Outgoing ball: leaves the racket (known from the 3D skeleton to ~anchor cm) and bounces on the far half
    (image point on the table plane). Scenarios: both anchors, bounce only, racket only."""
    rng = np.random.default_rng(1)
    rows = []
    for cam_name, cal in CAMS.items():
        if len(sys.argv) > 1 and cam_name not in sys.argv[1:]:
            continue
        for fps in (60, 120, 240):
            for scen in ("racket+bounce", "bounce", "racket"):
                noise = 1.5
                errs_v, errs_ve, errs_p, sign_ok, unclear, n = [], [], [], 0, 0, 0
                for p0, v0, w in flights(rng, 14):
                    v0 = v0.copy(); v0[2] = rng.uniform(0.5, 3.0)  # reach the far half
                    tt = np.arange(0, 0.8, 1 / fps)
                    P = B.simulate(p0, v0, w, tt)
                    below = np.nonzero(P[:, 2] <= 0)[0]
                    if not len(below):
                        continue
                    k = below[0]
                    if not (1.37 < P[k, 0] < 2.74) or k < 5:
                        continue
                    tt, P = tt[:k], P[:k]
                    uv = B.project(P, cal) + rng.normal(0, noise, (len(tt), 2))
                    a_s = p0 + rng.normal(0, 0.05, 3) if "racket" in scen else None
                    r = B.fit_flight(tt, uv, cal, bounce_end="bounce" in scen, anchor_start=a_s)
                    n += 1
                    errs_v.append(abs(r["speed_start"] - np.linalg.norm(v0)) / np.linalg.norm(v0))
                    v_end_true = np.linalg.norm(P[-1] - P[-2]) * fps
                    errs_ve.append(abs(r["speed_end"] - v_end_true) / v_end_true)
                    errs_p.append(np.linalg.norm(np.array(r["p0"]) - p0))
                    true_down = -(B.K_M * np.cross(w, v0))[2]
                    if r["spin_class"] == "unclear":
                        unclear += 1
                    elif (r["spin_class"] == "topspin") == (true_down > 0):
                        sign_ok += 1
                if not n:
                    continue
                rows.append(dict(cam=cam_name, fps=fps, anchors=scen, n=n,
                                 speed_err_pct=round(float(np.median(errs_v)) * 100, 1),
                                 speed_end_err_pct=round(float(np.median(errs_ve)) * 100, 1),
                                 start_err_cm=round(float(np.median(errs_p)) * 100, 1),
                                 spin_right=f"{sign_ok}/{n - unclear}", spin_unclear=unclear))
                print(json.dumps(rows[-1]), flush=True)
    (OUT / "synth.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
