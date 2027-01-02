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
    rng = np.random.default_rng(1)
    rows = []
    for cam_name, cal in CAMS.items():
        for fps in (60, 120, 240):
            for noise in (1.0, 2.0):
                errs_v, errs_p, sign_ok, unclear = [], [], 0, 0
                N = 25
                for p0, v0, w in flights(rng, N):
                    tt = np.arange(0, 0.5, 1 / fps)
                    P = B.simulate(p0, v0, w, tt)
                    keep = (P[:, 0] < 2.74) & (P[:, 2] > 0) if True else None
                    # stop at the bounce (first z<=0 on the table) or table end
                    k = np.argmax(~keep) if (~keep).any() else len(tt)
                    if k < 6:
                        continue
                    tt, P = tt[:k], P[:k]
                    bounce = P[-1, 0] < 2.74 and k < len(keep) and not keep[k] if k < len(keep) else False
                    uv = B.project(P, cal) + rng.normal(0, noise, (len(tt), 2))
                    r = B.fit_flight(tt, uv, cal, bounce_end=False)
                    errs_v.append(abs(r["speed_start"] - np.linalg.norm(v0)) / np.linalg.norm(v0))
                    errs_p.append(np.linalg.norm(np.array(r["p0"]) - p0))
                    true_down = -(B.K_M * np.cross(w, v0))[2]
                    if r["spin_class"] == "unclear":
                        unclear += 1
                    elif (r["spin_class"] == "topspin") == (true_down > 0):
                        sign_ok += 1
                n = len(errs_v)
                rows.append(dict(cam=cam_name, fps=fps, noise_px=noise, n=n,
                                 speed_err_med=round(float(np.median(errs_v)) * 100, 1),
                                 pos_err_med_cm=round(float(np.median(errs_p)) * 100, 1),
                                 spin_sign_correct=f"{sign_ok}/{n - unclear}", spin_unclear=unclear))
                print(json.dumps(rows[-1]), flush=True)
    (OUT / "synth.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
