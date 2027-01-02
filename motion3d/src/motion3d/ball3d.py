"""3D ball flight from one camera: a physics fit (gravity + drag + Magnus) to the 2D track of one flight.

Coordinates: the table frame of motion3d.table (metres; x along the table from the near-left top corner,
y across, z up from the table top). The camera is a table.TableCal (cam = R @ X + t, pinhole, principal
point at the image centre).

Why this works from one camera: gravity fixes the metric size of the arc, so the curvature of the flight in
the image tells how far away it is; a bounce on the table (z = 0) pins it further. Spin shows up as the
Magnus acceleration, perpendicular to the velocity: topspin pushes the ball down (the arc dips more than
gravity alone), backspin lifts it. Only the Magnus component in the image plane is observable, so a side view
gives top/backspin and an end view mostly sidespin.

Model: dv/dt = g - K_D |v| v + a_M,  a_M = K_M * (w x v)
  K_D = 0.5 rho C_D A / m = 0.5 * 1.2 * 0.40 * pi * 0.02^2 / 0.0027 ~ 0.112 1/m
  K_M chosen so w is in rev/s for a lift coefficient of ~0.6 at typical spin ratios (order-of-magnitude:
  the fitted spin is a rough magnitude, its sign and axis are the robust part).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

G = np.array([0.0, 0.0, -9.81])
K_D = 0.112
R_BALL = 0.02
K_M = 0.5 * 1.2 * np.pi * R_BALL ** 2 * R_BALL * 2 * np.pi / 0.0027 * 0.6  # a_M per (rev/s * m/s)


def simulate(p0: np.ndarray, v0: np.ndarray, spin_rps: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Positions (len(t) x 3) of a ball released at t[0] from p0 with velocity v0 and spin (rev/s vector)."""
    w = np.asarray(spin_rps, float)

    def f(_t, y):
        v = y[3:]
        a = G - K_D * np.linalg.norm(v) * v + K_M * np.cross(w, v)
        return np.r_[v, a]
    t = np.asarray(t, float)
    sol = solve_ivp(f, (t[0], t[-1] + 1e-9), np.r_[p0, v0], t_eval=t, rtol=1e-7, atol=1e-9)
    if not sol.success or sol.y.shape[1] != len(t):
        return np.full((len(t), 3), np.nan)
    return sol.y[:3].T


def _rk_positions(p0, v0, w, t, max_h: float = 0.004):
    """Fixed-step RK4 in plain floats (fast for the optimiser: ~0.5 ms per 0.3 s flight)."""
    import math
    t = np.asarray(t, float)
    out = np.empty((len(t), 3))
    px, py, pz = float(p0[0]), float(p0[1]), float(p0[2])
    vx, vy, vz = float(v0[0]), float(v0[1]), float(v0[2])
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    kd, km, g = K_D, K_M, -9.81

    def acc(vx, vy, vz):
        sp = math.sqrt(vx * vx + vy * vy + vz * vz)
        return (-kd * sp * vx + km * (wy * vz - wz * vy),
                -kd * sp * vy + km * (wz * vx - wx * vz),
                g - kd * sp * vz + km * (wx * vy - wy * vx))
    out[0] = (px, py, pz)
    tc = t[0]
    for i in range(1, len(t)):
        T = t[i] - tc
        n = max(1, int(math.ceil(abs(T) / max_h)))
        h = T / n
        for _ in range(n):
            a1 = acc(vx, vy, vz)
            b1 = (vx + 0.5 * h * a1[0], vy + 0.5 * h * a1[1], vz + 0.5 * h * a1[2])
            a2 = acc(*b1)
            b2 = (vx + 0.5 * h * a2[0], vy + 0.5 * h * a2[1], vz + 0.5 * h * a2[2])
            a3 = acc(*b2)
            b3 = (vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
            a4 = acc(*b3)
            px += h / 6 * (vx + 2 * b1[0] + 2 * b2[0] + b3[0])
            py += h / 6 * (vy + 2 * b1[1] + 2 * b2[1] + b3[1])
            pz += h / 6 * (vz + 2 * b1[2] + 2 * b2[2] + b3[2])
            vx += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
            vy += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
            vz += h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
        tc = t[i]
        out[i] = (px, py, pz)
    return out


def project(X: np.ndarray, cal) -> np.ndarray:
    Xc = X @ cal.R.T + cal.t
    return np.stack([cal.focal_px * Xc[:, 0] / Xc[:, 2] + cal.width / 2,
                     cal.focal_px * Xc[:, 1] / Xc[:, 2] + cal.height / 2], -1)


def backproject_depth(uv: np.ndarray, depth: float, cal) -> np.ndarray:
    d = np.array([(uv[0] - cal.width / 2) / cal.focal_px, (uv[1] - cal.height / 2) / cal.focal_px, 1.0])
    Xc = d * depth
    return cal.R.T @ (Xc - cal.t)


def fit_flight(t: np.ndarray, uv: np.ndarray, cal, bounce_end: bool = False, bounce_start: bool = False,
               spin: bool = True, sigma_px: float = 2.0, depth_guess: float | None = None,
               anchor_start: np.ndarray | None = None, anchor_end: np.ndarray | None = None,
               anchor_sd_m: float = 0.06, over_net: str | None = None,
               size_depth: np.ndarray | None = None, size_sd_log: float = 0.15) -> dict:
    """Fit one flight (no bounce or hit inside). t (s), uv (N x 2 px). bounce_end / bounce_start: the flight
    ends / starts on the table top (z = 0 there, a soft constraint). Returns p0, v0 (table frame, at t[0]),
    spin_rps vector, speeds at both ends, rms_px, topspin/backspin class with a confidence.

    One camera alone cannot fix the depth once spin is free: Magnus can bend the arc like gravity does at any
    distance. So the fit is anchored by points known in 3D: a bounce on the table (its pixel ray meets the
    table plane z = 0, a full 3D point), and/or where the racket met the ball (anchor_start / anchor_end, e.g.
    the racket head from the 3D skeleton, +- anchor_sd_m).
    over_net: "before" (an incoming ball: followed back in time it must have bounced on the player's half of
    the table) or "after" (an outgoing ball must cross the net 3-50 cm above the table later). A physical constraint on the depth when the
    tracked part of the flight is short.
    size_depth (N, camera depth in m from the ball's size in the image, NaN where unknown): a soft, robust cue
    (±size_sd_log in log depth) that tells near from far along the view direction."""
    t = np.asarray(t, float) - float(t[0])
    uv = np.asarray(uv, float)
    n = len(t)
    if n < 5:
        raise ValueError("need at least 5 points")
    cam_c = -cal.R.T @ cal.t
    tbl_c = np.array([1.37, 0.76, 0.0])
    D = depth_guess or float(np.linalg.norm(cam_c - tbl_c))

    def on_table(px):  # pixel ray meets the table plane z = 0
        d = cal.R.T @ np.array([(px[0] - cal.width / 2) / cal.focal_px, (px[1] - cal.height / 2) / cal.focal_px, 1.0])
        lam = -cam_c[2] / d[2] if abs(d[2]) > 1e-9 else np.nan
        return cam_c + lam * d if lam > 0 else None
    a_s = None if anchor_start is None else np.asarray(anchor_start, float)
    a_e = None if anchor_end is None else np.asarray(anchor_end, float)
    if bounce_start and a_s is None:
        a_s = on_table(uv[0])
    if bounce_end and a_e is None:
        a_e = on_table(uv[-1])
    sd_s = sd_e = anchor_sd_m

    def bounce_sd(pt):  # how well a pixel pins a point on the table: bad when the view grazes the table
        ray = pt - cam_c
        dist = np.linalg.norm(ray)
        sin_el = abs(ray[2]) / dist
        return float(np.hypot(0.03, dist * 3.0 * sigma_px / cal.focal_px / max(sin_el, 1e-3)))
    if bounce_start and anchor_start is None and a_s is not None:
        sd_s = bounce_sd(a_s)
        if sd_s > 0.4:
            a_s = None
    if bounce_end and anchor_end is None and a_e is not None:
        sd_e = bounce_sd(a_e)
        if sd_e > 0.4:
            a_e = None
    best = None
    for dscale in (0.7, 1.0, 1.4):
        p0 = a_s if a_s is not None else backproject_depth(uv[0], D * dscale, cal)
        p1 = a_e if a_e is not None else backproject_depth(uv[-1], D * dscale, cal)
        if a_s is None and a_e is not None:  # same depth ratio at the start as the anchored end
            p0 = backproject_depth(uv[0], np.linalg.norm(a_e - cam_c) * dscale, cal)
        if a_e is None and a_s is not None:
            p1 = backproject_depth(uv[-1], np.linalg.norm(a_s - cam_c) * dscale, cal)
        v0 = (p1 - p0) / max(t[-1], 1e-3)
        v0[2] += 0.5 * 9.81 * t[-1]
        x0 = np.r_[p0, v0, np.zeros(3)] if spin else np.r_[p0, v0]

        def res(x):
            w = x[6:9] if spin else np.zeros(3)
            P = _rk_positions(x[:3], x[3:6], w, t)
            r = ((project(P, cal) - uv) / sigma_px).ravel()
            extra = []
            if a_e is not None:
                extra.extend(list((P[-1] - a_e) / sd_e))
            if a_s is not None:
                extra.extend(list((P[0] - a_s) / sd_s))
            if bounce_end:
                extra.append(P[-1, 2] / 0.01)
            if bounce_start:
                extra.append(P[0, 2] / 0.01)
            if size_depth is not None:
                Zc = P @ cal.R[2] + cal.t[2]
                ok = np.isfinite(size_depth) & (Zc > 0.1)
                extra.extend(list(np.where(ok, np.log(np.maximum(Zc, 0.1) / np.where(ok, size_depth, 1.0)), 0.0) / size_sd_log))
            if over_net:
                tb = -np.linspace(0, 0.7, 29) if over_net == "before" else t[-1] + np.linspace(0, 0.7, 29)
                Q = _rk_positions(P[0] if over_net == "before" else P[-1], x[3:6] if over_net == "before" else
                                  (P[-1] - P[-2]) / max(t[-1] - t[-2], 1e-3), w, tb - tb[0])
                xn = 1.37
                if over_net == "before":  # incoming: followed back in time it bounced on the player's half
                    cz = np.nonzero(np.diff(np.sign(Q[:, 2])))[0]
                    if len(cz):
                        i = cz[0]
                        a_ = Q[i, 2] / (Q[i, 2] - Q[i + 1, 2] + 1e-12)
                        xb = Q[i, 0] + a_ * (Q[i + 1, 0] - Q[i, 0])
                        extra.append(max(0.0, 0.05 - xb) / 0.1 + max(0.0, xb - xn) / 0.1)
                    else:
                        extra.append(Q[:, 2].min() / 0.1)
                    cross = []
                else:
                    cross = np.nonzero(np.diff(np.sign(Q[:, 0] - xn)))[0]
                if over_net == "before":
                    pass
                elif len(cross):
                    i = cross[0]
                    a_ = (xn - Q[i, 0]) / (Q[i + 1, 0] - Q[i, 0] + 1e-12)
                    zn = Q[i, 2] + a_ * (Q[i + 1, 2] - Q[i, 2])
                    extra.append(max(0.0, 0.03 - zn) / 0.03 + max(0.0, zn - 0.5) / 0.1)
                else:
                    extra.append(abs(xn - Q[np.argmin(np.abs(Q[:, 0] - xn)), 0]) / 0.2)
            if spin:
                extra.extend(list(w / 150.0))  # weak prior: spin rarely above ~150 rev/s
            return np.r_[r, extra]
        try:
            sol = least_squares(res, x0, loss="soft_l1", f_scale=2.0, max_nfev=400)
        except Exception:  # noqa: BLE001
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    x = best.x
    w = x[6:9] if spin else np.zeros(3)
    P = _rk_positions(x[:3], x[3:6], w, t)
    rms = float(np.sqrt(np.mean(np.sum((project(P, cal) - uv) ** 2, -1))))
    v_end = (P[-1] - P[-2]) / (t[-1] - t[-2])
    # spin class from the Magnus push relative to the flight: topspin when it pushes the ball down
    vm = x[3:6] / np.linalg.norm(x[3:6])
    a_m = K_M * np.cross(w, x[3:6])
    down = -a_m[2]
    # confidence: Jacobian-based standard error of the vertical Magnus acceleration
    try:
        J = best.jac
        cov = np.linalg.pinv(J.T @ J)
        # d(a_m z)/dw = K_M * (v x e_z)... numerical: finite difference over w
        g = np.zeros(len(x))
        for k in range(6, 9) if spin else []:
            e = np.zeros(3); e[k - 6] = 1.0
            g[k] = -K_M * np.cross(e, x[3:6])[2]
        sd = float(np.sqrt(max(g @ cov @ g, 0.0)))
    except Exception:  # noqa: BLE001
        sd = float("inf")
    bounce_xy = None
    bounce_before_s = None  # incoming ball: when (s before the first point) it bounced, following the fit back
    if over_net == "before":
        tb = np.linspace(0, 0.7, 71)
        Q = _rk_positions(x[:3], x[3:6], w, -tb)
        cz = np.nonzero(Q[:, 2] <= 0)[0]
        if len(cz) and 0 <= Q[cz[0], 0] <= 1.5:
            bounce_before_s = float(tb[cz[0]])
            bounce_xy = [float(Q[cz[0], 0]), float(Q[cz[0], 1])]
    z = down / sd if sd > 0 else 0.0
    cls = "topspin" if z > 2 else "backspin" if z < -2 else "unclear"
    return {
        "p0": x[:3].tolist(), "v0": x[3:6].tolist(), "spin_rps": w.tolist(),
        "speed_start": float(np.linalg.norm(x[3:6])), "speed_end": float(np.linalg.norm(v_end)),
        "magnus_down_ms2": float(down), "magnus_down_sd": sd, "spin_class": cls,
        "rms_px": rms, "positions": P.tolist(), "direction": vm.tolist(), "bounce_before_s": bounce_before_s, "bounce_xy": bounce_xy,
    }


def _cam_to_table(Xc: np.ndarray, cal) -> np.ndarray:
    return (np.asarray(Xc, float) - cal.t) @ cal.R      # R^T (Xc - t), row vectors


def analyse_flights(ball_res: dict, cal, racket_cam: np.ndarray, fps: float, strokes: list[dict],
                    R_world: np.ndarray, origin_cam: np.ndarray, min_points: int = 6, max_rms_px: float = 4.0) -> dict:
    """3D flights from the 2D ball tracker (motion3d.ball.track_ball). Flights that end at the player's racket are
    the incoming balls, flights that leave it the outgoing ones; both are anchored at the racket head position
    from the 3D skeleton (racket_cam, T x 3 camera coordinates, NaN where unknown). Flights anchored only by a
    bounce are fitted when the camera sees the table from high enough. Adds ball_speed_in / _out and
    spin_in / _out to the strokes it can match (±0.1 s). Returns {"flights": [...], "ball3d": [{t, p}], "landings": [...]}."""
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=__name__)  # overflow while the optimiser explores
    T = len(racket_cam)
    out_flights, pts, landings = [], [], []
    by_contact = {int(round(s.get("ball_contact_frame", s["frames"]["contact"]))): s for s in strokes}
    tol = max(2, int(round(0.1 * fps)))

    def match(frame):
        best = None
        for c, s in by_contact.items():
            if abs(c - frame) <= tol and (best is None or abs(c - frame) < abs(best[0] - frame)):
                best = (c, s)
        return best[1] if best else None

    def head_at(frame):
        i = int(round(frame))
        if not 0 <= i < T:
            return None
        h = racket_cam[i]
        return None if not np.all(np.isfinite(h)) else _cam_to_table(h, cal)

    # ball size -> depth: Z = k * f * 40 mm / diameter; k (blur widens the streak's minor axis) is calibrated on
    # this video from the incoming flights whose last detection is at the racket (depth known from the skeleton)
    ks = []
    for fl in ball_res.get("flights", []):
        en = fl.get("end") or {}
        dm = fl.get("diam_px")
        if en.get("type") == "hit" and en.get("by") == "player" and dm and len(dm) >= 4:
            h = head_at(en["frame"])
            if h is not None:
                zc = float((h @ cal.R.T + cal.t)[2])
                ks.append(zc * float(np.median(dm[-3:])) / (cal.focal_px * 0.04))
    k_size = float(np.median(ks)) if len(ks) >= 3 else None
    for fl in ball_res.get("flights", []):
        fr = np.asarray(fl.get("frames", []), float)
        uv = np.asarray(fl.get("uv", []), float)
        if len(fr) < min_points or uv.shape != (len(fr), 2):
            continue
        st, en = fl.get("start") or {}, fl.get("end") or {}
        out_hit = st.get("type") == "hit" and st.get("by") == "player"
        in_hit = en.get("type") == "hit" and en.get("by") == "player"
        a_s = head_at(st["frame"]) if out_hit else None
        a_e = head_at(en["frame"]) if in_hit else None
        b_s, b_e = st.get("type") == "bounce", en.get("type") == "bounce"
        if a_s is None and a_e is None and not (b_s or b_e):
            continue  # nothing fixes the depth
        t = fr / fps
        dm = np.asarray(fl.get("diam_px") or [np.nan] * len(fr), float)
        size_depth = (k_size * cal.focal_px * 0.04 / np.where(dm > 2, dm, np.nan)) if k_size and len(dm) == len(fr) else None
        # a hit or bounce frame just outside the detections: extend the time axis to it via the anchor only
        try:
            r = fit_flight(t, uv, cal, bounce_end=b_e, bounce_start=b_s, anchor_start=a_s if a_s is not None and abs(st["frame"] - fr[0]) < 1.5 else None,
                           anchor_end=a_e if a_e is not None and abs(en["frame"] - fr[-1]) < 1.5 else None,
                           anchor_sd_m=0.10, over_net="before" if in_hit and not b_s else "after" if out_hit and not b_e else None,
                           size_depth=size_depth)
        except Exception:  # noqa: BLE001
            continue
        if r["rms_px"] > max_rms_px or not (1.0 < r["speed_start"] < 40.0):
            continue
        if (a_s is None or abs(st["frame"] - fr[0]) >= 1.5) and (a_e is None or abs(en["frame"] - fr[-1]) >= 1.5) \
                and not (b_s or b_e):
            continue
        Pt = np.asarray(r["positions"])
        if Pt[:, 2].min() < -0.15:  # went through the table: wrong depth
            continue
        # inside the playing area (table frame): a few metres around the table, below 3 m; a rally ball is 2-30 m/s
        if not (np.all((Pt[:, 0] > -4) & (Pt[:, 0] < 6.7) & (np.abs(Pt[:, 1] - 0.76) < 3.5) & (Pt[:, 2] < 3.0))
                and 3.0 <= r["speed_start"] <= 30.0):
            continue
        on_tbl = lambda q: -0.1 < q[0] < 2.84 and -0.1 < q[1] < 1.625  # noqa: E731
        b_e = b_e and on_tbl(Pt[-1])
        b_s = b_s and on_tbl(Pt[0])
        kind = "out" if out_hit else "in" if in_hit else "other"
        item = {"start_frame": float(fr[0]), "end_frame": float(fr[-1]), "kind": kind,
                "speed_start": round(r["speed_start"], 2), "speed_end": round(r["speed_end"], 2),
                "spin_class": r["spin_class"], "magnus_down_ms2": round(r["magnus_down_ms2"], 2),
                "rms_px": round(r["rms_px"], 2),
                "anchors": [k for k, v in (("racket_start", a_s), ("racket_end", a_e), ("bounce_start", b_s), ("bounce_end", b_e)) if v is not None and v is not False],
                "positions_table": np.round(Pt, 3).tolist()}
        # landings on the table: where the player's shots bounced (kind "out") and where the incoming balls
        # bounced on the player's side (kind "in", seen or followed back along the fit)
        if b_e and kind == "out":
            landings.append({"x": round(float(Pt[-1, 0]), 3), "y": round(float(Pt[-1, 1]), 3), "frame": float(fr[-1]), "kind": "out"})
        if kind == "in":
            bxy = (Pt[0, :2].tolist() if b_s else r.get("bounce_xy"))
            # a bounce the fit put right at the limits it was held to (end line / net) is not a measurement
            if bxy is not None and on_tbl(bxy) and (b_s or 0.12 < bxy[0] < 1.3):
                bfr = fr[0] - (r.get("bounce_before_s") or 0.0) * fps
                landings.append({"x": round(float(bxy[0]), 3), "y": round(float(bxy[1]), 3), "frame": round(float(bfr), 2), "kind": "in"})
        out_flights.append(item)
        Pc = Pt @ cal.R.T + cal.t
        Pw = (Pc - origin_cam) @ R_world.T
        pts.extend({"t": round(float(ti), 4), "p": [round(float(v), 3) for v in p]} for ti, p in zip(t, Pw))
        s = match(en["frame"]) if in_hit else match(st["frame"]) if out_hit else None
        if s is not None:
            key = "in" if in_hit else "out"
            s.setdefault("ball", {})[key] = {"speed": item["speed_end"] if key == "in" else item["speed_start"],
                                             "spin": item["spin_class"], "anchors": item["anchors"]}
            if key == "in":
                bf = fr[0] - r["bounce_before_s"] * fps if r.get("bounce_before_s") is not None else \
                    (fr[0] if b_s else None)
                if bf is not None:
                    s["ball"]["in"]["bounce_frame"] = round(float(bf), 2)
    for key in ("in", "out"):  # one-off wrong depths: far off the clip's typical speed
        sp = [s["ball"][key]["speed"] for s in strokes if (s.get("ball") or {}).get(key)]
        if len(sp) >= 5:
            med = float(np.median(sp))
            for s in strokes:
                b = (s.get("ball") or {}).get(key)
                if b and not (med / 2.2 <= b["speed"] <= med * 2.2):
                    del s["ball"][key]
    pts.sort(key=lambda d: d["t"])
    return {"flights": out_flights, "ball3d": pts, "landings": landings, "size_depth_k": k_size}
