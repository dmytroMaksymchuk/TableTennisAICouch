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


def _rk_positions(p0, v0, w, t):
    """Fast fixed-step RK4 (dt ~ 2 ms) for the optimiser."""
    t = np.asarray(t, float)
    out = np.empty((len(t), 3))
    y = np.r_[p0, v0].astype(float)
    tc = t[0]
    out[0] = y[:3]

    def acc(v):
        return G - K_D * np.linalg.norm(v) * v + K_M * np.cross(w, v)
    for i in range(1, len(t)):
        T = t[i] - tc
        n = max(1, int(np.ceil(abs(T) / 0.002)))
        h = T / n
        for _ in range(n):
            p, v = y[:3], y[3:]
            k1v, k1p = acc(v), v
            k2v, k2p = acc(v + 0.5 * h * k1v), v + 0.5 * h * k1v
            k3v, k3p = acc(v + 0.5 * h * k2v), v + 0.5 * h * k2v
            k4v, k4p = acc(v + h * k3v), v + h * k3v
            y = np.r_[p + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p), v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)]
        tc = t[i]
        out[i] = y[:3]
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
               spin: bool = True, sigma_px: float = 2.0, depth_guess: float | None = None) -> dict:
    """Fit one flight (no bounce or hit inside). t (s), uv (N x 2 px). bounce_end / bounce_start: the flight
    ends / starts on the table top (z = 0 there, a soft constraint). Returns p0, v0 (table frame, at t[0]),
    spin_rps vector, speeds at both ends, rms_px, topspin/backspin class with a confidence."""
    t = np.asarray(t, float) - float(t[0])
    uv = np.asarray(uv, float)
    n = len(t)
    if n < 5:
        raise ValueError("need at least 5 points")
    cam_c = -cal.R.T @ cal.t
    tbl_c = np.array([1.37, 0.76, 0.0])
    D = depth_guess or float(np.linalg.norm(cam_c - tbl_c))
    best = None
    for dscale in (0.7, 1.0, 1.4):
        p0 = backproject_depth(uv[0], D * dscale, cal)
        p1 = backproject_depth(uv[-1], D * dscale, cal)
        v0 = (p1 - p0) / max(t[-1], 1e-3)
        v0[2] += 0.5 * 9.81 * t[-1]
        x0 = np.r_[p0, v0, np.zeros(3)] if spin else np.r_[p0, v0]

        def res(x):
            w = x[6:9] if spin else np.zeros(3)
            P = _rk_positions(x[:3], x[3:6], w, t)
            r = ((project(P, cal) - uv) / sigma_px).ravel()
            extra = []
            if bounce_end:
                extra.append(P[-1, 2] / 0.01)
            if bounce_start:
                extra.append(P[0, 2] / 0.01)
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
    z = down / sd if sd > 0 else 0.0
    cls = "topspin" if z > 2 else "backspin" if z < -2 else "unclear"
    return {
        "p0": x[:3].tolist(), "v0": x[3:6].tolist(), "spin_rps": w.tolist(),
        "speed_start": float(np.linalg.norm(x[3:6])), "speed_end": float(np.linalg.norm(v_end)),
        "magnus_down_ms2": float(down), "magnus_down_sd": sd, "spin_class": cls,
        "rms_px": rms, "positions": P.tolist(), "direction": vm.tolist(),
    }
