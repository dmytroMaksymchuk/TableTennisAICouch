"""Synthetic check of fit_piece with the OpenTTGames side-on camera (calibrated on test_2): are spin classes,
speeds and bounce spots recovered, and is there a topspin bias?

Flights: a shot from behind one end line (racket height 0.2-0.45 m) that lands on the far half, spin
-40 (backspin) / 0 / +40 / +80 rev/s (topspin), 120 fps, 1.2 px noise, tracked from 0.05 s after the
contact to the bounce. Fitted three ways: seen bounce (anchor), bounce not seen (lands_on), and both with
the size cue (10 % noise).

    .venv\\Scripts\\python.exe -W ignore eval/ball3d/synth_ottg.py      -> out/synth_ottg.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion3d import ball3d as B  # noqa: E402
from ottg_rally import cal_full  # noqa: E402


def make(rng, spin, left=True):
    """Simulate until the ball lands on the far half; returns t, P (table frame) or None."""
    for _ in range(200):
        x0 = rng.uniform(-0.8, -0.2)
        y0 = rng.uniform(0.1, 1.4)
        z0 = rng.uniform(0.2, 0.45)
        sp = rng.uniform(7, 18)
        xt, yt = rng.uniform(1.9, 2.6), rng.uniform(0.15, 1.35)
        d = np.array([xt - x0, yt - y0, 0.0]); d /= np.linalg.norm(d)
        el = np.radians(rng.uniform(-2, 14))
        v0 = sp * np.array([d[0] * np.cos(el), d[1] * np.cos(el), np.sin(el)])
        p0 = np.array([x0, y0, z0])
        if not left:
            p0 = np.array([B.TABLE_LX - x0, y0, z0]); v0 = v0 * np.array([-1, 1, 1])
        t = np.arange(0, 0.8, 1 / 120)
        P = B._rk_batch(p0[None], v0[None], np.array([spin]), t)[0]
        land = B._first_landing(P, t)
        if land is None:
            continue
        tb, q = land
        half_ok = (B.NET_X < q[0] < B.TABLE_LX) if left else (0 < q[0] < B.NET_X)
        if not (half_ok and 0 < q[1] < B.TABLE_WY):
            continue
        # over the net?
        i = np.nonzero(np.diff(np.sign(P[:, 0] - B.NET_X)))[0]
        if not len(i) or P[i[0], 2] < B.NET_TOP + 0.03 or t[i[0]] > tb:
            continue
        return t, P, tb, q, v0
    return None


def main(n=25):
    cal = cal_full()
    rng = np.random.default_rng(1)
    rows = []
    for spin in (-40.0, 0.0, 40.0, 80.0):
        for k in range(n):
            m = make(rng, spin, left=bool(k % 2))
            if m is None:
                continue
            t, P, tb, q, v0 = m
            keep = (t >= 0.05) & (t < tb - 0.5 / 120)
            tt, PP = t[keep], P[keep]
            uv = B.project(PP, cal) + rng.normal(0, 1.2, (len(tt), 2))
            Zc = PP @ cal.R[2] + cal.t[2]
            size = Zc * np.exp(rng.normal(0, 0.10, len(tt)))
            buv = B.project(np.array([[q[0], q[1], B.R_BALL]]), cal)[0] + rng.normal(0, 1.5, 2)
            heading = "right" if v0[0] > 0 else "left"
            true_sp = float(np.linalg.norm(np.diff(PP[:2], axis=0)) * 120)
            for mode in ("bounce", "bounce+size", "lands", "lands+size"):
                kw = {}
                if mode.startswith("bounce"):
                    kw["bounce_end"] = (tb, buv)
                else:
                    kw["lands_on"] = heading
                if mode.endswith("size"):
                    kw["size_depth"] = size
                try:
                    r = B.fit_piece(tt, uv, cal, **kw)
                except Exception:  # noqa: BLE001
                    continue
                bb = [b for b in r["bounces"]]
                berr = float(np.hypot(*(np.array(bb[-1]["xy"]) - q[:2]))) if bb else None
                rows.append({"spin": spin, "mode": mode, "cls": r["spin_class"], "spin_fit": r["spin_rps"],
                             "speed_err": (r["speed_start"] - true_sp) / true_sp, "rms": r["rms_px"],
                             "bounce_err_m": berr, "bounce_dt_f": (bb[-1]["t"] - tb) * 120 if bb else None})
    out = {}
    for mode in ("bounce", "bounce+size", "lands", "lands+size"):
        R = [r for r in rows if r["mode"] == mode]
        o = {"n": len(R)}
        for spin in (-40.0, 0.0, 40.0, 80.0):
            S = [r for r in R if r["spin"] == spin]
            o[f"spin{int(spin)}"] = {c: sum(r["cls"] == c for r in S) for c in ("topspin", "backspin", "unclear")}
            o[f"spin{int(spin)}"]["fit_median"] = round(float(np.median([r["spin_fit"] for r in S])), 1) if S else None
        se = np.array([r["speed_err"] for r in R])
        be = np.array([r["bounce_err_m"] for r in R if r["bounce_err_m"] is not None])
        bt = np.array([r["bounce_dt_f"] for r in R if r["bounce_dt_f"] is not None])
        o["speed_err_abs_median_pct"] = round(100 * float(np.median(np.abs(se))), 1)
        o["speed_err_p90_pct"] = round(100 * float(np.percentile(np.abs(se), 90)), 1)
        o["bounce_err_m_median"] = round(float(np.median(be)), 3) if len(be) else None
        o["bounce_err_m_p90"] = round(float(np.percentile(be, 90)), 3) if len(be) else None
        o["bounce_dt_frames_p90"] = round(float(np.percentile(np.abs(bt), 90)), 2) if len(bt) else None
        out[mode] = o
    print(json.dumps(out, indent=1))
    (Path(__file__).resolve().parent / "out/synth_ottg.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
