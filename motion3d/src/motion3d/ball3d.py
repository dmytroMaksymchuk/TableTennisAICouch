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
    """Fixed-step RK4 in plain floats (fast for the optimiser: ~0.1 ms per 0.3 s flight). The acceleration
    g - K_D |v| v + K_M (w x v) is written out inline (a function call per stage cost 4x the time)."""
    import math
    t = np.asarray(t, float)
    tl = t.tolist()
    m = len(tl)
    px, py, pz = float(p0[0]), float(p0[1]), float(p0[2])
    vx, vy, vz = float(v0[0]), float(v0[1]), float(v0[2])
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    kd, km, g = float(K_D), float(K_M), -9.81
    sqrt = math.sqrt
    ceil = math.ceil
    res = [(px, py, pz)]
    tc = tl[0]
    for i in range(1, m):
        ti = tl[i]
        T = ti - tc
        n = max(1, int(ceil(abs(T) / max_h)))
        h = T / n
        hh = 0.5 * h
        h6 = h / 6
        for _ in range(n):
            sp = sqrt(vx * vx + vy * vy + vz * vz)
            a1x = -kd * sp * vx + km * (wy * vz - wz * vy)
            a1y = -kd * sp * vy + km * (wz * vx - wx * vz)
            a1z = g - kd * sp * vz + km * (wx * vy - wy * vx)
            b1x = vx + hh * a1x; b1y = vy + hh * a1y; b1z = vz + hh * a1z
            sp = sqrt(b1x * b1x + b1y * b1y + b1z * b1z)
            a2x = -kd * sp * b1x + km * (wy * b1z - wz * b1y)
            a2y = -kd * sp * b1y + km * (wz * b1x - wx * b1z)
            a2z = g - kd * sp * b1z + km * (wx * b1y - wy * b1x)
            b2x = vx + hh * a2x; b2y = vy + hh * a2y; b2z = vz + hh * a2z
            sp = sqrt(b2x * b2x + b2y * b2y + b2z * b2z)
            a3x = -kd * sp * b2x + km * (wy * b2z - wz * b2y)
            a3y = -kd * sp * b2y + km * (wz * b2x - wx * b2z)
            a3z = g - kd * sp * b2z + km * (wx * b2y - wy * b2x)
            b3x = vx + h * a3x; b3y = vy + h * a3y; b3z = vz + h * a3z
            sp = sqrt(b3x * b3x + b3y * b3y + b3z * b3z)
            a4x = -kd * sp * b3x + km * (wy * b3z - wz * b3y)
            a4y = -kd * sp * b3y + km * (wz * b3x - wx * b3z)
            a4z = g - kd * sp * b3z + km * (wx * b3y - wy * b3x)
            px += h6 * (vx + 2 * b1x + 2 * b2x + b3x)
            py += h6 * (vy + 2 * b1y + 2 * b2y + b3y)
            pz += h6 * (vz + 2 * b1z + 2 * b2z + b3z)
            vx += h6 * (a1x + 2 * a2x + 2 * a3x + a4x)
            vy += h6 * (a1y + 2 * a2y + 2 * a3y + a4y)
            vz += h6 * (a1z + 2 * a2z + 2 * a3z + a4z)
        tc = ti
        res.append((px, py, pz))
    return np.array(res, float).reshape(m, 3)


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
    # side-on camera: the whole-rally builder (bounce / net / size anchored) fills what the racket-anchored fits missed
    rally = None
    if is_side_on(cal) and strokes:
        xs = [h[0] for h in (head_at(c) for c in by_contact) if h is not None]
        if xs:
            side = "right" if float(np.median(xs)) > NET_X else "left"
            win = [(c - 0.6 * fps, c + 0.6 * fps) for c in by_contact]
            try:
                rf = rally_flights(ball_res, cal, fps, windows=win)
                n_att = attach_rally_to_strokes(rf, strokes, side, fps)
                for b in rf["bounces"]:
                    if not b["on_table"] or any(abs(b["frame"] - l_["frame"]) < 3 for l_ in landings):
                        continue
                    landings.append({"x": b["x"], "y": b["y"], "frame": b["frame"],
                                     "kind": "in" if b["half"] == side else "out", "source": "rally"})
                rally = {"side": side, "n_pieces": sum(p["fitted"] for p in rf["pieces"]), "n_attached": n_att,
                         "size_k": rf["size_k"]}
            except Exception:  # noqa: BLE001 - the rally builder is an extra, never fail the flights
                rally = None
    for key in ("in", "out"):  # one-off wrong depths: far off the clip's typical speed
        sp = [s["ball"][key]["speed"] for s in strokes if (s.get("ball") or {}).get(key)]
        if len(sp) >= 5:
            med = float(np.median(sp))
            for s in strokes:
                b = (s.get("ball") or {}).get(key)
                if b and not (med / 2.2 <= b["speed"] <= med * 2.2):
                    del s["ball"][key]
    pts.sort(key=lambda d: d["t"])
    landings.sort(key=lambda l_: l_["frame"])
    return {"flights": out_flights, "ball3d": pts, "landings": landings, "size_depth_k": k_size,
            **({"rally": rally} if rally else {})}


# ================================================================================ whole-rally flights
# Both players' shots from a side-on view (e.g. OpenTTGames): the tracker's segments are chained into a rally,
# split at bounces and hits, and every piece is fitted in 3D. From the side the camera sees x (along the table)
# and z (height) well; y (across, the depth) is fixed by the bounces on the table (their pixel ray meets the
# table plane), by the net (a ball crossing it is above the net, between the posts) and by the ball's size.

NET_X, NET_TOP, TABLE_LX, TABLE_WY = 1.37, 0.1525, 2.74, 1.525


def _poly_fit(fr: np.ndarray, uv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    tm = float(fr.mean())
    t = fr - tm
    deg = 2 if len(fr) >= 4 else 1
    return tm, np.polyfit(t, uv[:, 0], deg), np.polyfit(t, uv[:, 1], deg)


def _pv(c: np.ndarray, t):
    return np.polyval(c, t), np.polyval(np.polyder(c), t)


def rally_pieces(ball_res: dict, fps: float | None = None, d0: float | None = None, min_points: int = 6,
                 max_rms_px: float = 3.0) -> list[dict]:
    """Chain the 2D tracker's flight segments (motion3d.ball.track_ball) into rallies.

    Keeps ball-like segments (fast enough, falling with about gravity in the image, ball-sized), at most one at
    a time (longest and most confident first), merges pieces of one flight the tracker split, and labels each
    junction: "bounce" (same direction along x, vertical motion turns from down to up), "hit" (x direction
    reverses within 0.3 s), otherwise the piece starts / ends "free". Image scale from d0 (ball diameter px).
    Returns pieces [{frames, uv, diam, start: {type, frame, uv}, end: {...}, dir (+1 = moving to +u), rally}]."""
    meta = ball_res.get("meta", {})
    fps = float(fps or meta.get("fps") or 30.0)
    d0 = float(d0 or meta.get("d0_px") or 12.0)
    px_m = d0 / (2 * R_BALL)                      # image px per metre near the ball
    g_pxf = 9.81 * px_m / fps ** 2                # gravity, px / frame^2
    v_min = 1.5 * px_m / fps                      # 1.5 m/s
    cand = []
    for fl in ball_res.get("flights", []):
        fr = np.asarray(fl.get("frames", []), float)
        uv = np.asarray(fl.get("uv", []), float)
        if len(fr) < min_points or uv.shape != (len(fr), 2) or (fl.get("rms_px") or 0) > max_rms_px:
            continue
        tm, cx, cy = _poly_fit(fr, uv)
        sp = float(np.median(np.hypot(*(np.diff(uv, axis=0).T / np.diff(fr)))))
        ay = 2 * cy[0] if len(cy) == 3 else 0.0
        dm = np.asarray(fl.get("diam_px") or [np.nan] * len(fr), float)
        dmed = float(np.nanmedian(dm)) if np.isfinite(dm).any() else d0
        if sp < v_min or not (0.2 * g_pxf < ay < 7.0 * g_pxf) or not (0.55 * d0 < dmed < 1.6 * d0):
            continue
        cand.append({"frames": fr, "uv": uv, "diam": dm, "score": len(fr) * float(fl.get("conf") or 0.5)})
    cand.sort(key=lambda c: -c["score"])
    acc: list[dict] = []
    for c in cand:                                 # one ball in play: drop segments overlapping a better one
        if all(c["frames"][-1] < a["frames"][0] + 2 or c["frames"][0] > a["frames"][-1] - 2 for a in acc):
            acc.append(c)
    acc.sort(key=lambda c: c["frames"][0])

    def ends(c):
        tm, cx, cy = _poly_fit(c["frames"], c["uv"])
        return tm, cx, cy

    def junction(a, b):
        gap = b["frames"][0] - a["frames"][-1]
        ta, cxa, cya = ends(a)
        tb, cxb, cyb = ends(b)
        _, vxa = _pv(cxa, a["frames"][-1] - ta)
        _, vya = _pv(cya, a["frames"][-1] - ta)
        _, vxb = _pv(cxb, b["frames"][0] - tb)
        _, vyb = _pv(cyb, b["frames"][0] - tb)
        # where the two curves come closest between the last point of a and the first of b
        ts = np.linspace(a["frames"][-1] - 1.5, b["frames"][0] + 1.5, 61)
        pa = np.stack([np.polyval(cxa, ts - ta), np.polyval(cya, ts - ta)], -1)
        pb = np.stack([np.polyval(cxb, ts - tb), np.polyval(cyb, ts - tb)], -1)
        dist = np.linalg.norm(pa - pb, axis=1)
        i = int(np.argmin(dist))
        meet = {"frame": float(ts[i]), "uv": (0.5 * (pa[i] + pb[i])).tolist(), "miss_px": float(dist[i])}
        same_dir = np.sign(vxa) == np.sign(vxb) and min(abs(vxa), abs(vxb)) > 0.3 * v_min
        if same_dir and gap <= 0.1 * fps + 1:
            if vya > 0.5 * g_pxf and vyb < -0.5 * g_pxf and dist[i] < 3 * d0:
                return "bounce", meet
            # one parabola through both: the tracker split one flight
            fr2 = np.r_[a["frames"], b["frames"]]
            uv2 = np.r_[a["uv"], b["uv"]]
            _, cx2, cy2 = _poly_fit(fr2, uv2)
            tm2 = fr2.mean()
            rms2 = float(np.sqrt(np.mean((np.polyval(cx2, fr2 - tm2) - uv2[:, 0]) ** 2
                                         + (np.polyval(cy2, fr2 - tm2) - uv2[:, 1]) ** 2)))
            if dist[i] < 2 * d0 and rms2 <= 2.0:
                return "join", meet
            # drag makes a fast flight a little off a parabola: a cubic through both, nearly continuous
            if gap <= 4 and dist[i] < 0.8 * d0 and len(fr2) >= 8:
                cx3, cy3 = np.polyfit(fr2 - tm2, uv2[:, 0], 3), np.polyfit(fr2 - tm2, uv2[:, 1], 3)
                rms3 = float(np.sqrt(np.mean((np.polyval(cx3, fr2 - tm2) - uv2[:, 0]) ** 2
                                             + (np.polyval(cy3, fr2 - tm2) - uv2[:, 1]) ** 2)))
                if rms3 <= 1.8:
                    return "join", meet
            # a bounce whose rising part starts late / flat: the downward motion is cut at a low point
            if vya > 0.5 * g_pxf and vyb < 0.3 * vya and dist[i] < 3 * d0:
                return "bounce", meet
        if np.sign(vxa) != np.sign(vxb) and gap <= 0.3 * fps:
            return "hit", meet
        return None, meet

    # merge segments of one flight
    merged: list[dict] = []
    for c in acc:
        if merged:
            kind, _ = junction(merged[-1], c)
            if kind == "join":
                m = merged[-1]
                m["frames"] = np.r_[m["frames"], c["frames"]]
                m["uv"] = np.r_[m["uv"], c["uv"]]
                m["diam"] = np.r_[m["diam"], c["diam"]]
                continue
        merged.append(dict(c))
    pieces, rally = [], 0
    for i, c in enumerate(merged):
        st = {"type": "free", "frame": float(c["frames"][0]), "uv": c["uv"][0].tolist()}
        en = {"type": "free", "frame": float(c["frames"][-1]), "uv": c["uv"][-1].tolist()}
        if i > 0:
            kind, meet = junction(merged[i - 1], c)
            if kind in ("bounce", "hit"):
                st = {"type": kind, **meet}
            elif c["frames"][0] - merged[i - 1]["frames"][-1] > 1.0 * fps:
                rally += 1
        if i + 1 < len(merged):
            kind, meet = junction(c, merged[i + 1])
            if kind in ("bounce", "hit"):
                en = {"type": kind, **meet}
        tm, cx, _ = _poly_fit(c["frames"], c["uv"])
        pieces.append({"frames": c["frames"].tolist(), "uv": c["uv"].tolist(), "diam": c["diam"].tolist(),
                       "start": st, "end": en, "dir": int(np.sign(_pv(cx, 0.0)[1]) or 1), "rally": rally})
    return pieces


def _ray_table(uv, cal, z: float = R_BALL):
    cam_c = -cal.R.T @ cal.t
    d = cal.R.T @ np.array([(uv[0] - cal.width / 2) / cal.focal_px, (uv[1] - cal.height / 2) / cal.focal_px, 1.0])
    if abs(d[2]) < 1e-9:
        return None
    lam = (z - cam_c[2]) / d[2]
    return cam_c + lam * d if lam > 0 else None


def _bounce_sd(pt, cal, sigma_px: float) -> float:
    cam_c = -cal.R.T @ cal.t
    ray = pt - cam_c
    dist = np.linalg.norm(ray)
    sin_el = abs(ray[2]) / dist
    return float(np.hypot(0.02, dist * sigma_px / cal.focal_px / max(sin_el, 1e-3)))


def _topspin_axis(v: np.ndarray) -> np.ndarray:
    """Unit spin axis of topspin for a ball moving with velocity v (horizontal, perpendicular to the flight)."""
    h = np.array([v[0], v[1], 0.0])
    n = np.linalg.norm(h)
    h = h / n if n > 1e-6 else np.array([1.0, 0, 0])
    return np.cross([0, 0, 1.0], h)              # z x v_h: w x v points down for this axis


def _rk_batch(p0: np.ndarray, v0: np.ndarray, s: np.ndarray, grid: np.ndarray, max_h: float = 1 / 118) -> np.ndarray:
    """Positions (B x len(grid) x 3) of B balls integrated forward over grid (increasing) with fixed-step RK4,
    vectorised over the batch (the finite-difference Jacobian of fit_piece in one call). Spin s (B,) rev/s
    of top (+) / back (-) spin about the axis fixed by the initial velocity (_topspin_axis)."""
    p = np.array(p0, float, copy=True)
    v = np.array(v0, float, copy=True)
    h_ = np.stack([v[:, 0], v[:, 1], np.zeros(len(v))], -1)
    hn = np.linalg.norm(h_, axis=1, keepdims=True)
    h_ = np.where(hn > 1e-6, h_ / np.maximum(hn, 1e-9), np.array([1.0, 0, 0]))
    w = s[:, None] * np.stack([-h_[:, 1], h_[:, 0], np.zeros(len(v))], -1)   # z x h
    out = np.empty((len(p), len(grid), 3))
    out[:, 0] = p
    gz = np.array([0, 0, -9.81])

    wx, wy = w[:, 0:1], w[:, 1:2]                 # w has no z component

    def acc(v):
        sp = np.sqrt((v * v).sum(1, keepdims=True))
        m = np.concatenate([wy * v[:, 2:3], -wx * v[:, 2:3], wx * v[:, 1:2] - wy * v[:, 0:1]], 1)
        return gz - K_D * sp * v + K_M * m
    for i in range(1, len(grid)):
        T = grid[i] - grid[i - 1]
        n = max(1, int(np.ceil(abs(T) / max_h)))
        h = T / n
        for _ in range(n):
            a1 = acc(v)
            v2 = v + 0.5 * h * a1
            a2 = acc(v2)
            v3 = v + 0.5 * h * a2
            a3 = acc(v3)
            v4 = v + h * a3
            a4 = acc(v4)
            p = p + h / 6 * (v + 2 * v2 + 2 * v3 + v4)
            v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        out[:, i] = p
    return out


def _first_landing(P: np.ndarray, grid: np.ndarray):
    """First time the ball centre comes down to R_BALL above the table plane: (t, point) or None."""
    z = P[:, 2] - R_BALL
    j = np.nonzero((z[:-1] > 0) & (z[1:] <= 0))[0]
    if not len(j):
        return None
    j = int(j[0])
    a = z[j] / (z[j] - z[j + 1])
    return float(grid[j] + a * (grid[j + 1] - grid[j])), P[j] + a * (P[j + 1] - P[j])


def _fit_piece_once(t: np.ndarray, uv: np.ndarray, cal, bounce_start=None, bounce_end=None, sigma_px: float = 1.5,
              net: bool = True, lands_on: str | None = None, size_depth: np.ndarray | None = None,
              size_sd_log: float = 0.12, spin_prior_rps: float = 150.0, max_nfev: int = 80,
              points: list | None = None) -> dict:
    """Fit one ball flight between two events (no bounce or hit inside).

    t (s, N), uv (N x 2 px). bounce_start / bounce_end: (t_b, uv_b) of a bounce on the table at the start / end
    (the pixel ray meets the table plane: a 3D anchor; the time may lie outside t). net: a path that crosses
    the net plane x = 1.37 must pass above the net, between the posts. lands_on: "left" / "right" half: the
    flight continued forward must land on that half (for a shot whose bounce was not seen). size_depth (N,
    camera depth in m from the ball size, NaN unknown). Spin has one parameter, top (+) / back (-) spin in
    rev/s about the horizontal axis across the flight; side spin is not observable from the side.
    Returns p0/v0 at the start of the simulation, speeds, spin with its z score and class, rms_px, positions
    (at t), the fitted bounce spots."""
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    n = len(t)
    if n < 5:
        raise ValueError("need at least 5 points")
    cam_c = -cal.R.T @ cal.t
    anchors = []                                   # (time, 3D point, sd)
    for b in (bounce_start, bounce_end):
        if b is None:
            continue
        X = _ray_table(b[1], cal)
        if X is None or not (-0.3 < X[0] < TABLE_LX + 0.3 and -0.3 < X[1] < TABLE_WY + 0.3):
            continue
        sd = _bounce_sd(X, cal, 2.0)
        if sd < 0.4:
            anchors.append((float(b[0]), X, sd))
    n_bounce_anchors = len(anchors)
    for tp, Xp, sdp in points or []:              # other 3D points the ball went through (e.g. a fitted neighbour)
        anchors.append((float(tp), np.asarray(Xp, float), float(sdp)))
    # simulation grid starts at the earliest time (observation or anchor); params = state there
    ta = [a[0] for a in anchors]
    t_lo = min([t[0]] + ta)
    t_hi = max([t[-1]] + ta)
    ahead = t_hi + np.linspace(0, 0.35, 22)[1:] if lands_on else np.zeros(0)
    grid = np.unique(np.r_[t, ta, ahead])
    i_obs = np.searchsorted(grid, t)
    i_anc = [int(np.searchsorted(grid, a)) for a in ta]
    i_last = int(i_obs[-1])
    A = np.array([a[1] for a in anchors]).reshape(-1, 3)
    Asd = np.array([a[2] for a in anchors])
    lo_hi = (0.0, NET_X) if lands_on == "left" else (NET_X, TABLE_LX)
    if size_depth is not None:
        size_depth = np.asarray(size_depth, float)
        s_ok = np.isfinite(size_depth)
        if not s_ok.any():
            size_depth = None

    def res_batch(X):
        P = _rk_batch(X[:, :3], X[:, 3:6], X[:, 6], grid)        # B x G x 3
        Po = P[:, i_obs]
        Xc = Po @ cal.R.T + cal.t
        zc = np.maximum(Xc[..., 2], 1e-3)
        pu = cal.focal_px * Xc[..., 0] / zc + cal.width / 2
        pv = cal.focal_px * Xc[..., 1] / zc + cal.height / 2
        parts = [((pu - uv[:, 0]) / sigma_px), ((pv - uv[:, 1]) / sigma_px)]
        if len(anchors):
            parts.append(((P[:, i_anc] - A) / Asd[:, None]).reshape(len(X), -1))
        if size_depth is not None:
            parts.append(np.where(s_ok, np.log(zc / np.where(s_ok, size_depth, 1.0)), 0.0) / size_sd_log)
        ext = np.zeros((len(X), 6))
        for b in range(len(X)):
            Pb = P[b]
            if net:
                seg = Pb[: i_last + 1]
                cr = np.nonzero(np.diff(np.sign(seg[:, 0] - NET_X)))[0]
                if len(cr):
                    i = cr[0]
                    a = (NET_X - seg[i, 0]) / (seg[i + 1, 0] - seg[i, 0] + 1e-12)
                    q = seg[i] + a * (seg[i + 1] - seg[i])
                    ext[b, 0] = max(0.0, NET_TOP + R_BALL - q[2]) / 0.02
                    ext[b, 1] = (max(0.0, -0.1525 - q[1]) + max(0.0, q[1] - (TABLE_WY + 0.1525))) / 0.05
            if lands_on:
                land = _first_landing(Pb, grid)
                if land is None:
                    ext[b, 2] = (Pb[i_last:, 2].min() - R_BALL) / 0.05
                else:
                    q = land[1]
                    ext[b, 2] = (max(0.0, lo_hi[0] - q[0]) + max(0.0, q[0] - lo_hi[1])) / 0.05
                    ext[b, 3] = (max(0.0, -q[1]) + max(0.0, q[1] - TABLE_WY)) / 0.05
        ext[:, 4] = X[:, 6] / spin_prior_rps
        return np.concatenate(parts + [ext], axis=1), P

    eps = np.array([1e-4] * 3 + [1e-3] * 3 + [0.05])

    def fun(x):
        return res_batch(x[None])[0][0]

    def jac(x):
        Xb = np.vstack([x[None], x[None] + np.diag(eps)])
        R = res_batch(Xb)[0]
        return ((R[1:] - R[0]) / eps[:, None]).T

    # initial guesses: depth from an anchor, else the size, else the table centre
    if anchors:
        D = float(np.linalg.norm(anchors[0][1] - cam_c))
    elif size_depth is not None:
        D = float(np.nanmedian(size_depth))
    else:
        D = float(np.linalg.norm(cam_c - np.array([NET_X, TABLE_WY / 2, 0.0])))
    best = None
    for dsc in ((1.0,) if anchors or size_depth is not None else (0.8, 1.0, 1.25)):
        pa = backproject_depth(uv[0], D * dsc, cal)
        pb = backproject_depth(uv[-1], D * dsc, cal)
        v0 = (pb - pa) / max(t[-1] - t[0], 1e-3)
        v0[2] += 0.5 * 9.81 * (t[-1] - t[0])
        p_start = pa - v0 * (t[0] - t_lo)          # rough state at the start of the grid
        try:
            sol = least_squares(fun, np.r_[p_start, v0, 0.0], jac=jac, loss="soft_l1", f_scale=2.0,
                                max_nfev=max_nfev, x_scale=np.r_[0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 20.0])
        except Exception:  # noqa: BLE001
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise RuntimeError("fit failed")
    x = best.x
    _, Pall = res_batch(x[None])
    P = Pall[0]
    Po = P[i_obs]
    rms = float(np.sqrt(np.mean(np.sum((project(Po, cal) - uv) ** 2, -1))))
    V = np.diff(Po, axis=0) / np.maximum(np.diff(t), 1e-6)[:, None]
    sp_obs = np.linalg.norm(V, axis=1)
    try:
        J = best.jac
        cov = np.linalg.pinv(J.T @ J)
        s_sd = float(np.sqrt(max(cov[6, 6], 0.0)))
    except Exception:  # noqa: BLE001
        s_sd = float("inf")
    z = float(x[6] / s_sd) if s_sd > 0 else 0.0
    cls = "topspin" if z > 2 else "backspin" if z < -2 else "unclear"
    bounces = []
    for ta_, ia in list(zip(ta, i_anc))[:n_bounce_anchors]:
        bounces.append({"t": float(grid[ia]), "xy": P[ia, :2].tolist(), "seen": True})
    if lands_on:
        land = _first_landing(P, grid)
        # reported only when the fit honours the rule it was held to (lands on that half): otherwise the
        # piece was not a shot to that half (a toss, a ball going long) and the spot means nothing
        if land is not None and lo_hi[0] - 0.1 <= land[1][0] <= lo_hi[1] + 0.1 and -0.1 <= land[1][1] <= TABLE_WY + 0.1:
            bounces.append({"t": land[0], "xy": land[1][:2].tolist(), "seen": False})
    v_first = V[0] if len(V) else x[3:6]
    return {"p0": Po[0].tolist(), "v0": v_first.tolist(), "spin_rps": float(x[6]), "spin_sd": s_sd, "spin_z": z,
            "spin_class": cls, "speed_start": float(sp_obs[0]) if len(sp_obs) else float(np.linalg.norm(x[3:6])),
            "speed_end": float(sp_obs[-1]) if len(sp_obs) else float(np.linalg.norm(x[3:6])),
            "speed_max": float(sp_obs.max()) if len(sp_obs) else float(np.linalg.norm(x[3:6])),
            "rms_px": rms, "positions": Po.tolist(), "bounces": bounces, "n_anchors": len(anchors),
            "cost": float(best.cost)}


def fit_piece(t: np.ndarray, uv: np.ndarray, cal, outlier_px: float = 6.0, max_outlier_frac: float = 0.2,
              **kw) -> dict:
    """Fit one ball flight between two events (see _fit_piece_once for the model and the keywords). Points off
    the fitted path by more than outlier_px (a detection on the racket or the hand next to the ball) are dropped
    and the fit is repeated once, when they are at most max_outlier_frac of the points; rms_px is then over
    the kept points and n_outliers says how many were dropped."""
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    r = _fit_piece_once(t, uv, cal, **kw)
    e = np.hypot(*(project(np.asarray(r["positions"]), cal) - uv).T)
    bad = e > outlier_px
    r["n_outliers"] = 0
    r["kept"] = np.ones(len(t), bool)
    if bad.any() and bad.sum() <= max_outlier_frac * len(t) and (~bad).sum() >= 5:
        kw2 = dict(kw)
        if kw2.get("size_depth") is not None:
            kw2["size_depth"] = np.asarray(kw2["size_depth"], float)[~bad]
        r2 = _fit_piece_once(t[~bad], uv[~bad], cal, **kw2)
        r2["n_outliers"] = int(bad.sum())
        r2["kept"] = ~bad
        return r2
    return r


def rally_flights(ball_res: dict, cal, fps: float | None = None, max_rms_px: float = 3.0,
                  pieces: list[dict] | None = None, windows: list[tuple[float, float]] | None = None) -> dict:
    """3D flights for a whole match video seen from the side: every piece of every rally (both players).

    Pieces come from rally_pieces. Each is fitted with fit_piece: bounce anchors where a bounce was seen, the
    net, and for a shot whose bounce was not seen the rule that it lands on the half it flies to. The ball's
    size in the image becomes a depth cue once its scale is calibrated on the bounce-anchored pieces.
    Returns {"pieces": [...], "shots": [...], "bounces": [...], "size_k": k}. A shot is a flight from one
    player's racket to the other's (its pieces); hitter "left" / "right" = the player at low / high table x."""
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning, module=__name__)
    fps = float(fps or ball_res.get("meta", {}).get("fps") or 30.0)
    pieces = pieces if pieces is not None else rally_pieces(ball_res, fps)

    def args(pc):
        fr = np.asarray(pc["frames"], float)
        bs = (pc["start"]["frame"] / fps, pc["start"]["uv"]) if pc["start"]["type"] == "bounce" else None
        be = (pc["end"]["frame"] / fps, pc["end"]["uv"]) if pc["end"]["type"] == "bounce" else None
        lands = None
        if be is None and pc["end"]["type"] != "bounce":
            # a shot that flies on towards the other half and whose bounce was not seen: it lands there
            heading = "right" if pc["dir"] > 0 else "left"
            if pc["start"]["type"] in ("hit", "free") and not bs:
                lands = heading
        return fr / fps, np.asarray(pc["uv"], float), bs, be, lands

    def sane(r):
        P = np.asarray(r["positions"])
        return (r["rms_px"] <= max_rms_px and 2.0 < r["speed_start"] < 45.0 and P[:, 2].min() > -0.1
                and np.all((P[:, 0] > -5) & (P[:, 0] < 7.7) & (np.abs(P[:, 1] - 0.76) < 4) & (P[:, 2] < 4)))

    fits: list[dict | None] = [None] * len(pieces)

    def wanted(pc):  # windows (frames): fit only the pieces that overlap one (e.g. around the strokes)
        return windows is None or any(pc["frames"][0] <= hi and pc["frames"][-1] >= lo for lo, hi in windows)
    # pass 1: bounce-anchored pieces, no size cue -> calibrate size -> depth
    ks = []
    for i, pc in enumerate(pieces):
        t, uv, bs, be, lands = args(pc)
        if len(t) < 5 or not (bs or be) or not wanted(pc):
            continue
        try:
            r = fit_piece(t, uv, cal, bounce_start=bs, bounce_end=be, lands_on=None)
        except Exception:  # noqa: BLE001
            continue
        if r["n_anchors"] and sane(r):
            fits[i] = r
            P = np.asarray(r["positions"])
            Zc = P @ cal.R[2] + cal.t[2]
            dm = np.asarray(pc["diam"], float)[r["kept"]]
            ok = np.isfinite(dm) & (dm > 3)
            ks.extend((Zc[ok] * dm[ok] / (cal.focal_px * 2 * R_BALL)).tolist())
    k = float(np.median(ks)) if len(ks) >= 20 else None
    # pass 2: the rest, with the size cue (a long bounce-anchored fit from pass 1 is kept: the bounce fixes its
    # depth; a short one still gains from the size)
    for i, pc in enumerate(pieces):
        t, uv, bs, be, lands = args(pc)
        if len(t) < 5 or not wanted(pc) or (fits[i] is not None and len(t) >= 12):
            continue
        dm = np.asarray(pc["diam"], float)
        size = k * cal.focal_px * 2 * R_BALL / np.where(dm > 3, dm, np.nan) if k else None
        try:
            r = fit_piece(t, uv, cal, bounce_start=bs, bounce_end=be, lands_on=lands, size_depth=size)
        except Exception:  # noqa: BLE001
            continue
        if sane(r):
            fits[i] = r
    # pass 3: a piece with no bounce of its own that continues a bounce-anchored neighbour of the same flight
    # (the tracker split it, or it is the short bit off the racket) is pinned to that neighbour's end
    for _ in range(2):
        for i, pc in enumerate(pieces):
            if fits[i] is not None and fits[i]["n_anchors"]:
                continue
            t, uv, bs, be, lands = args(pc)
            if len(t) < 5 or not wanted(pc):
                continue
            pts3 = []
            for j, at_start in ((i - 1, True), (i + 1, False)):
                if not 0 <= j < len(pieces) or fits[j] is None or not fits[j]["n_anchors"]:
                    continue
                q = pieces[j]
                if q["dir"] != pc["dir"] or q["rally"] != pc["rally"]:
                    continue
                gap = pc["frames"][0] - q["frames"][-1] if at_start else q["frames"][0] - pc["frames"][-1]
                if not 0 < gap <= 4 or (pc["start"]["type"] if at_start else pc["end"]["type"]) in ("bounce", "hit"):
                    continue
                Pq = fits[j]["positions"]
                fq = np.asarray(q["frames"], float)[fits[j]["kept"]]
                pts3.append(((fq[-1] if at_start else fq[0]) / fps, Pq[-1] if at_start else Pq[0], 0.05))
            if not pts3:
                continue
            dm = np.asarray(pc["diam"], float)
            size = k * cal.focal_px * 2 * R_BALL / np.where(dm > 3, dm, np.nan) if k else None
            try:
                r = fit_piece(t, uv, cal, bounce_start=bs, bounce_end=be, lands_on=None, size_depth=size, points=pts3)
            except Exception:  # noqa: BLE001
                continue
            if sane(r):
                r["chained"] = True
                fits[i] = r
    out_p, bounces = [], []
    for pc, r in zip(pieces, fits):
        item = {"start_frame": pc["frames"][0], "end_frame": pc["frames"][-1], "rally": pc["rally"], "dir": pc["dir"],
                "start": pc["start"]["type"], "end": pc["end"]["type"], "fitted": r is not None}
        if r is not None:
            item.update({"speed_start": round(r["speed_start"], 2), "speed_end": round(r["speed_end"], 2),
                         "speed_max": round(r["speed_max"], 2), "spin_class": r["spin_class"],
                         "spin_rps": round(r["spin_rps"], 1), "spin_z": round(r["spin_z"], 2),
                         "rms_px": round(r["rms_px"], 2), "n_anchors": r["n_anchors"], "chained": bool(r.get("chained")),
                         "rising_start": bool(r["v0"][2] > 0),
                         "positions_table": np.round(np.asarray(r["positions"]), 3).tolist()})
            for b in r["bounces"]:
                bounces.append({"frame": round(b["t"] * fps, 2), "x": round(b["xy"][0], 3), "y": round(b["xy"][1], 3),
                                "seen": b["seen"], "rally": pc["rally"]})
        out_p.append(item)
    # one bounce per junction: the two pieces around a seen bounce both report it -> average
    bounces.sort(key=lambda b: b["frame"])
    merged = []
    for b in bounces:
        if merged and abs(b["frame"] - merged[-1]["frame"]) < 3:
            m = merged[-1]
            m["x"], m["y"] = round((m["x"] + b["x"]) / 2, 3), round((m["y"] + b["y"]) / 2, 3)
            m["seen"] = m["seen"] or b["seen"]
            continue
        merged.append(dict(b))
    for b in merged:
        b["on_table"] = bool(-0.1 <= b["x"] <= TABLE_LX + 0.1 and -0.1 <= b["y"] <= TABLE_WY + 0.1)
        b["half"] = "left" if b["x"] < NET_X else "right"
    # shots: consecutive pieces of one rally with the same direction, cut at hits
    shots, cur = [], []
    for i, pc in enumerate(pieces):
        if cur and (pc["rally"] != pieces[cur[-1]]["rally"] or pc["dir"] != pieces[cur[-1]]["dir"]
                    or pc["start"]["type"] == "hit"):
            shots.append(cur)
            cur = []
        cur.append(i)
    if cur:
        shots.append(cur)
    out_s = []
    for idx in shots:
        f = [out_p[i] for i in idx]
        ok = [x for x in f if x["fitted"]]
        first, last = f[0], f[-1]
        out_s.append({"start_frame": first["start_frame"], "end_frame": last["end_frame"], "rally": first["rally"],
                      "hitter": "left" if first["dir"] > 0 else "right", "pieces": idx,
                      "fitted": bool(ok) and len(ok) == len(f),
                      "speed_out": first.get("speed_start"), "speed_in": last.get("speed_end"),
                      "spin_class": first.get("spin_class") if first["fitted"] else None,
                      "bounces": [b for b in merged if first["start_frame"] - 3 <= b["frame"] <= last["end_frame"] + 45
                                  and b["rally"] == first["rally"]]})
    return {"pieces": out_p, "shots": out_s, "bounces": merged, "size_k": k}


def is_side_on(cal) -> bool:
    """The camera looks across the table (its optical axis mostly along table y): the rally builder applies."""
    return bool(abs(cal.R[2, 0]) < 0.5)


def attach_rally_to_strokes(rf: dict, strokes: list[dict], side: str, fps: float, tol_s: float = 0.25,
                            overwrite: bool = False) -> int:
    """Copy ball speed / spin from rally_flights onto the filmed player's strokes.

    side: the player's end of the table, "left" (x < 1.37) or "right". For a stroke with contact frame c:
    "in" = the fitted piece flying towards the player that ends in [c - tol, c + 2 frames] (its end speed, the
    last bounce before c on the player's half as bounce_frame); "out" = the fitted piece flying away that starts in
    [c - 2 frames, c + tol] (its start speed and spin). Fills only missing entries unless overwrite.
    Returns the number of entries written."""
    tol = tol_s * fps
    toward = 1 if side == "right" else -1
    P = [p for p in rf.get("pieces", []) if p.get("fitted") and len(p.get("positions_table") or []) >= 2]

    def dx(p):
        q = p["positions_table"]
        return q[-1][0] - q[0][0]
    n = 0
    for s in strokes:
        c = float(s.get("ball_contact_frame", s["frames"]["contact"]))
        ball = s.setdefault("ball", {})
        ins = [p for p in P if np.sign(dx(p)) == toward and c - tol <= p["end_frame"] <= c + 2]
        outs = [p for p in P if np.sign(dx(p)) == -toward and c - 2 <= p["start_frame"] <= c + tol]
        if ins and (overwrite or "in" not in ball):
            p = max(ins, key=lambda q: q["end_frame"])
            # measured at the end of the tracked piece: right before the racket, or (when the ball was lost
            # after its bounce) before that bounce: frames_before_contact says which
            e = {"speed": p["speed_end"], "spin": p["spin_class"], "anchors": ["rally"], "source": "rally",
                 "frames_before_contact": round(c - p["end_frame"], 1)}
            bs = [b for b in rf.get("bounces", []) if b["frame"] < c and c - b["frame"] < 0.6 * fps
                  and b["half"] == side and b["on_table"]]
            if bs:
                e["bounce_frame"] = bs[-1]["frame"]
            ball["in"] = e
            n += 1
        if outs and (overwrite or "out" not in ball):
            p = min(outs, key=lambda q: q["start_frame"])
            ball["out"] = {"speed": p["speed_start"], "spin": p["spin_class"], "anchors": ["rally"], "source": "rally",
                           "frames_after_contact": round(p["start_frame"] - c, 1)}
            n += 1
        if not ball:
            del s["ball"]
    return n
