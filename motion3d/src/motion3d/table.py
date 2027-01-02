"""Camera calibration from a table-tennis table (experiment, see README.md in this folder).

Coordinates
- image: pixels, x right, y down; principal point assumed at the image centre, square pixels.
- camera: x right, y down, z forward (same as motion3d.fit).
- table: origin at the near-left top corner (the corner on the camera side, at the end the player
  stands at); X along the long side (towards the net), Y across (away from the camera), Z up.
  Floor plane = table top plane minus 0.76 m.

Pieces
- median_background: median of N frames, removes the moving player.
- detect_table_quad: table-top quadrilateral for views that look down on the table (dark top +
  white lines, convex hull, 4-side fit). Returns None when the top is (nearly) edge-on.
- detect_table_side: for side views at about table height (6730/6731): the near apron, its top
  edge (= near edge of the top), its bottom edge, the far edge of the visible top sliver, the table
  end and the net post.
- calib_from_corners: 4 pixel corners (detected or clicked) -> focal (Zhang, one homography), pose,
  floor plane; Monte-Carlo conditioning (focal spread for 1 px corner noise).
- calib_pnp_focal_search: any 3D-2D correspondences (also non-coplanar, e.g. net-post tops) -> focal by
  1-D search over the PnP reprojection error.
- vanishing points from line segments (LSD) and focal / up vector from orthogonal vanishing points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TABLE_L, TABLE_W, TABLE_H = 2.74, 1.525, 0.76
NET_H, NET_OVERHANG = 0.1525, 0.1525
HALF_L = TABLE_L / 2


def table_corners(half: bool = False) -> np.ndarray:
    """Top corners in table coords, order: near-left, near-right, far-right, far-left."""
    L = HALF_L if half else TABLE_L
    return np.array([[0, 0, 0], [L, 0, 0], [L, TABLE_W, 0], [0, TABLE_W, 0]], float)


def K_of(f: float, w: int, h: int) -> np.ndarray:
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def project(Xt: np.ndarray, R: np.ndarray, t: np.ndarray, f: float, w: int, h: int) -> np.ndarray:
    Xc = Xt @ R.T + t
    return np.stack([f * Xc[:, 0] / Xc[:, 2] + w / 2, f * Xc[:, 1] / Xc[:, 2] + h / 2], -1)


def focal_to_hfov(f: float, w: int) -> float:
    return float(np.degrees(2 * np.arctan(0.5 * w / f)))


# ---------------------------------------------------------------- result

@dataclass
class TableCal:
    focal_px: float
    R: np.ndarray            # table -> camera rotation (cam = R @ X_table + t)
    t: np.ndarray
    width: int
    height: int
    method: str
    focal_sd_px: float = float("nan")   # Monte-Carlo / bootstrap spread
    reproj_px: float = float("nan")
    notes: list[str] = field(default_factory=list)

    @property
    def up_cam(self) -> np.ndarray:
        """World up (table +Z) in camera coordinates."""
        return self.R[:, 2].copy()

    @property
    def floor_plane_cam(self) -> tuple[np.ndarray, float]:
        """(n, d) with n = up_cam and n . X + d = 0 for floor points X (camera coords, metres)."""
        n = self.up_cam
        top_d = -n @ self.t                # table top: n . X + top_d = 0 (origin of table is on it)
        return n, top_d + TABLE_H          # floor is 0.76 m below: n . X = n.t - 0.76

    @property
    def cam_height_floor(self) -> float:
        n, d = self.floor_plane_cam
        return float(d)                    # camera centre is X=0: signed height = n.0 + d

    @property
    def pitch_deg(self) -> float:
        """Camera pitch: + = optical axis tilted down."""
        return float(np.degrees(np.arcsin(np.clip(-self.up_cam @ np.array([0, 0, 1.0]), -1, 1))))

    @property
    def roll_deg(self) -> float:
        u = self.up_cam
        return float(np.degrees(np.arctan2(u[0], -u[1])))

    def summary(self) -> dict:
        return dict(method=self.method, focal_px=round(self.focal_px, 1), focal_sd_px=round(self.focal_sd_px, 1),
                    hfov_deg=round(focal_to_hfov(self.focal_px, self.width), 1), reproj_px=round(self.reproj_px, 2),
                    up_cam=[round(float(v), 4) for v in self.up_cam], pitch_deg=round(self.pitch_deg, 2),
                    roll_deg=round(self.roll_deg, 2), cam_height_floor_m=round(self.cam_height_floor, 3),
                    notes=self.notes)


# ---------------------------------------------------------------- frames

def median_background(video: str, n: int = 80, boxes: np.ndarray | None = None, pad: float = 0.15) -> np.ndarray:
    """Per-pixel median of n frames spread over the clip. If player boxes (F x 4 xyxy, e.g. PoseTrack.bbox)
    are given, each frame's (padded) player box is excluded from the median, so a player who keeps
    standing in front of the table end does not leave a ghost."""
    cap = cv2.VideoCapture(str(video))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, masks = [], []
    want = set(np.linspace(0, N - 1, n).astype(int).tolist())
    last = max(want)
    for i in range(last + 1):  # sequential grab: much faster than seeking in long-GOP phone video
        if not cap.grab():
            break
        if i not in want:
            continue
        ok, im = cap.retrieve()
        if not ok:
            continue
        mk = np.ones(im.shape[:2], bool)
        if boxes is not None and i < len(boxes) and np.isfinite(boxes[i]).all() and boxes[i][2] > boxes[i][0]:
            x0, y0, x1, y1 = boxes[i]
            px, py = pad * (x1 - x0), pad * (y1 - y0)
            mk[max(int(y0 - py), 0): int(y1 + py), max(int(x0 - px), 0): int(x1 + px)] = False
        frames.append(im)
        masks.append(mk)
    cap.release()
    Fs, Ms = np.stack(frames), np.stack(masks)
    try:  # GPU masked median: ~50x faster than np.nanmedian on 1080p
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError
        out = np.empty(Fs.shape[1:], np.uint8)
        for r in range(0, Fs.shape[1], 270):
            a = torch.from_numpy(Fs[:, r:r + 270]).cuda().float()
            m = torch.from_numpy(Ms[:, r:r + 270]).cuda()
            allbad = ~m.any(0)
            a = torch.where(m[..., None], a, torch.tensor(float("nan"), device=a.device))
            med = torch.nanmedian(a, dim=0).values
            if allbad.any():
                plain = torch.median(torch.from_numpy(Fs[:, r:r + 270]).cuda().float(), dim=0).values
                med[allbad] = plain[allbad]
            out[r:r + 270] = med.round().clamp(0, 255).byte().cpu().numpy()
        return out
    except Exception:  # noqa: BLE001
        pass
    out = np.empty(Fs.shape[1:], np.uint8)
    for r in range(0, Fs.shape[1], 90):  # strips keep memory small
        a = Fs[:, r:r + 90].astype(np.float32)
        m = Ms[:, r:r + 90]
        a[~m] = np.nan
        med = np.nanmedian(a, axis=0)
        allbad = ~m.any(0)
        if allbad.any():
            med[allbad] = np.median(Fs[:, r:r + 90], axis=0)[allbad]
        out[r:r + 90] = np.round(med).astype(np.uint8)
    return out


# ---------------------------------------------------------------- lines and vanishing points

def lsd_segments(img: np.ndarray, min_len: float = 40) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    L = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(g)[0]
    if L is None:
        return np.zeros((0, 4))
    L = L.reshape(-1, 4).astype(float)
    return L[np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) >= min_len]


def seg_angle(L: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(L[:, 3] - L[:, 1], L[:, 2] - L[:, 0])) % 180


def _seg_lines(L: np.ndarray, scale: float) -> np.ndarray:
    """Homogeneous lines (normalised coords: x/scale) of segments, unit normal."""
    p = np.c_[L[:, :2] / scale, np.ones(len(L))]
    q = np.c_[L[:, 2:] / scale, np.ones(len(L))]
    l = np.cross(p, q)
    return l / np.linalg.norm(l[:, :2], axis=1, keepdims=True)


def vanishing_point(L: np.ndarray, w: int, h: int, iters: int = 500, thr_deg: float = 1.0,
                    rng=None) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC + weighted least squares VP of segments L (N x 4, px). Returns (vp homogeneous in px,
    unit-norm, may be at infinity; inlier mask). Inlier test: angle between the segment and the line
    from its midpoint to the VP."""
    rng = rng or np.random.default_rng(0)
    c = np.array([w / 2, h / 2])
    s = float(max(w, h))
    Ln = L.copy()
    Ln[:, :2] -= c
    Ln[:, 2:] -= c
    lines = _seg_lines(Ln, s)
    mid = 0.5 * (Ln[:, :2] + Ln[:, 2:]) / s
    d = (Ln[:, 2:] - Ln[:, :2])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ln = np.hypot(*(L[:, 2:] - L[:, :2]).T)

    def err(v):
        # direction from midpoint to v (v homogeneous)
        to = v[:2][None] - mid * v[2]
        to /= np.linalg.norm(to, axis=1, keepdims=True) + 1e-12
        cs = np.abs((to * d).sum(1)).clip(0, 1)
        return np.degrees(np.arccos(cs))

    best, best_score = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(L), 2, replace=False)
        v = np.cross(lines[i], lines[j])
        if np.linalg.norm(v) < 1e-12:
            continue
        v /= np.linalg.norm(v)
        inl = err(v) < thr_deg
        score = ln[inl].sum()
        if score > best_score:
            best, best_score = inl, score
    inl = best
    for _ in range(3):  # refine: smallest singular vector of weighted line matrix
        A = lines[inl] * np.sqrt(ln[inl])[:, None]
        v = np.linalg.svd(A)[2][-1]
        inl = err(v) < thr_deg
    v = v.copy()
    v[:2] *= s
    v[:2] += c * v[2]
    return v / np.linalg.norm(v), inl


def vp_dir(v: np.ndarray, f: float, w: int, h: int) -> np.ndarray:
    """3D camera direction of a vanishing point (homogeneous px)."""
    d = np.array([v[0] - v[2] * w / 2, v[1] - v[2] * h / 2, v[2] * f])
    return d / np.linalg.norm(d)


def focal_from_orthogonal_vps(v1: np.ndarray, v2: np.ndarray, w: int, h: int) -> float:
    """f^2 = -(v1 - c).(v2 - c) for two finite VPs of orthogonal directions (NaN if not real)."""
    c = np.array([w / 2, h / 2])
    if abs(v1[2]) < 1e-12 or abs(v2[2]) < 1e-12:
        return float("nan")
    a, b = v1[:2] / v1[2] - c, v2[:2] / v2[2] - c
    f2 = -(a @ b)
    return float(np.sqrt(f2)) if f2 > 0 else float("nan")


def up_from_vertical_vp(vz: np.ndarray, f: float, w: int, h: int) -> np.ndarray:
    u = vp_dir(vz, f, w, h)
    return u if u[1] < 0 else -u   # up points to camera -y


# ---------------------------------------------------------------- table detection

def table_mask(img: np.ndarray, v_max: int = 70) -> np.ndarray:
    """Dark pixels (table top / apron / net are dark blue-black). Largest wide component."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 2] < v_max).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros_like(m, bool)
    score = st[1:, 2] * (st[1:, 2] > 2 * st[1:, 3])  # wide components only
    if score.max() == 0:
        score = st[1:, 4]
    return lab == 1 + int(np.argmax(score))


def _line_fit(x: np.ndarray, y: np.ndarray, thr: float = 1.5, rng=None) -> tuple[np.ndarray, float]:
    """Robust y = a x + b: Theil-Sen start, then iterative trimming. Returns ((a, b), rms of inliers)."""
    rng = rng or np.random.default_rng(1)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    i, j = rng.integers(0, len(x), (2, 4000))
    k = np.abs(x[i] - x[j]) > 0.2 * np.ptp(x)
    a = float(np.median((y[j[k]] - y[i[k]]) / (x[j[k]] - x[i[k]])))
    b = float(np.median(y - a * x))
    keep = np.abs(y - (a * x + b)) < 3 * thr
    for _ in range(5):
        a, b = np.polyfit(x[keep], y[keep], 1)
        r = np.abs(y - (a * x + b))
        s = max(1.4826 * np.median(r[keep]), 0.3)
        keep = r < max(thr, 3 * s)
    return np.array([a, b]), float(np.sqrt(np.mean(r[keep] ** 2)))


def _subpix_edge(col: np.ndarray, i: int) -> float:
    """Sub-pixel refine of an edge at index i using the parabola through |gradient|."""
    g = np.abs(np.gradient(col.astype(float)))
    if 1 <= i < len(g) - 1:
        a, b, c = g[i - 1], g[i], g[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-9:
            return i + 0.5 * (a - c) / den
    return float(i)


def detect_table_side(img: np.ndarray) -> dict:
    """Side view at about table height: near apron + sliver of the top. Per image column:
    - near edge  = first dark (apron) row below the white edge line / blue top,
    - apron bottom = first row of >= 6 consecutive wall-like rows below it (logos are brighter than the wall),
    - far edge   = first blue (top surface) row above the near edge (wall above it is grey).
    Robust straight-line fits y = a x + b. Returns lines, x-range of the apron, per-column samples."""
    m = table_mask(img)
    ys, xs = np.nonzero(m)
    x0, x1 = int(xs.min()), int(xs.max())
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    H_, S_, V_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cols = np.arange(x0 + 12, x1 - 12)
    top, bot, far = (np.full(len(cols), np.nan) for _ in range(3))
    for k, x in enumerate(cols):
        yy = np.flatnonzero(m[:, x])
        if len(yy) == 0:
            continue
        y_m = yy.min()
        dark = V_[:, x] < 90
        # near edge: scan from 30 px above the mask top downwards for the first dark row after a bright row
        y = max(y_m - 30, 1)
        while y < y_m + 15 and not (dark[y] and not dark[y - 1]):
            y += 1
        if y >= y_m + 15:
            continue
        v = V_[y - 1: y + 1, x].astype(float)
        top[k] = y - 0.5 + (0.5 - (v[0] - 90) / max(v[0] - v[1], 1)) if v[0] > v[1] else y - 0.5
        # apron bottom
        wall = (V_[:, x] > 120) & (V_[:, x] < 200) & (S_[:, x] < 35)
        yb = y + 10
        while yb < min(y + 200, len(wall) - 6) and not wall[yb: yb + 6].all():
            yb += 1
        if yb < y + 200:
            bot[k] = yb - 0.5
        # far edge of the visible top: topmost blue row of the run just above the near edge
        blue = (S_[:, x] > 28) & (H_[:, x] > 98) & (H_[:, x] < 128) & (V_[:, x] > 120)
        white = V_[:, x] > 230
        yf = y - 1
        while yf > y - 40 and (white[yf] or dark[yf]):
            yf -= 1
        if blue[yf]:
            while yf > y - 40 and blue[yf - 1]:
                yf -= 1
            far[k] = yf - 0.5
    ln_top, rms_top = _line_fit(cols, top)
    ln_bot, rms_bot = _line_fit(cols, bot)
    okf = np.isfinite(far)
    ln_far, rms_far = _line_fit(cols[okf], far[okf]) if okf.sum() > 20 else (np.array([np.nan, np.nan]), np.nan)
    yl = lambda ln, x: ln[0] * x + ln[1]  # noqa: E731
    return dict(
        x_range=(x0, x1), cols=cols, top=top, bot=bot, far=far,
        near_edge=ln_top, apron_bottom=ln_bot, far_edge=ln_far,
        rms=dict(near=rms_top, bottom=rms_bot, far=rms_far),
        apron_px_left=float(yl(ln_bot, x0) - yl(ln_top, x0)), apron_px_right=float(yl(ln_bot, x1) - yl(ln_top, x1)),
        sliver_px_left=float(yl(ln_top, x0) - yl(ln_far, x0)), sliver_px_right=float(yl(ln_top, x1) - yl(ln_far, x1)),
    )


def detect_table_quad(img: np.ndarray, min_area_frac: float = 0.01, min_thickness_px: float = 25) -> np.ndarray | None:
    """Table-top quadrilateral for a view from above: largest dark-blue region, convex hull, the 4 hull
    edges that best explain it (cv2.approxPolyDP with growing epsilon), corners refined by
    intersecting lines fitted to the hull points of each side. Returns 4x2 px corners ordered
    near-left, near-right, far-right, far-left (near = larger y), or None if edge-on / not found."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # dark top (blue or green or black) incl. the white lines: close small gaps
    Hh, Ss, Vv = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    top = (Ss > 60) & (Hh > 35) & (Hh < 135) & (Vv > 40)            # blue or green playing surface
    top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    white = ((Vv > 200) & (Ss < 40)).astype(np.uint8)              # edge lines: keep only white next to the top
    near_top = cv2.dilate(top, np.ones((15, 15), np.uint8))
    m = top | (white & near_top)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area_frac * img.shape[0] * img.shape[1]:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.005, 0.1, 40):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            quad = a.reshape(4, 2).astype(float)
            break
    if quad is None:
        return None
    # refine each side by a line fit to hull points close to it
    hp = c.reshape(-1, 2).astype(float)
    lines = []
    for k in range(4):
        p, q = quad[k], quad[(k + 1) % 4]
        d = q - p
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        tpar = ((hp - p) @ d) / (d @ d)
        dist = np.abs((hp - p) @ n)
        sel = (dist < 6) & (tpar > 0.1) & (tpar < 0.9)
        pts = hp[sel] if sel.sum() > 10 else np.stack([p, q])
        mu = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - mu)
        dd = vt[0]
        lines.append(np.cross(np.r_[mu, 1], np.r_[mu + dd, 1]))
    corners = []
    for k in range(4):
        v = np.cross(lines[k - 1], lines[k])
        corners.append(v[:2] / v[2])
    corners = np.array(corners)
    # order: near (bottom) two first, left to right; then far right, far left
    o = np.argsort(-corners[:, 1])
    near, farp = corners[o[:2]], corners[o[2:]]
    near = near[np.argsort(near[:, 0])]
    farp = farp[np.argsort(-farp[:, 0])]
    q = np.vstack([near, farp])
    # edge-on check: smallest height of the quad
    thick = min(abs(q[3, 1] - q[0, 1]), abs(q[2, 1] - q[1, 1]))
    if thick < min_thickness_px:
        return None
    h, w = img.shape[:2]
    if (q[:, 0] < 3).any() or (q[:, 0] > w - 4).any() or (q[:, 1] < 3).any() or (q[:, 1] > h - 4).any():
        return None  # cut by the image border: not a whole table top (or not a table, e.g. a floor mat)
    return q


# ---------------------------------------------------------------- calibration from 4 corners

def focal_from_homography(Hm: np.ndarray, w: int, h: int) -> float:
    """Zhang with one view: square pixels, known principal point -> f from the two constraints
    h1' W h2 = 0 and h1' W h1 = h2' W h2 (W = K^-T K^-1). Least squares on 1/f^2. NaN if ill-posed."""
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    Hc = T @ Hm
    h1, h2 = Hc[:, 0], Hc[:, 1]
    # W = diag(a, a, 1), a = 1/f^2 -> rows: a*(x1x2+y1y2) + z1z2 = 0 ; a*(x1^2+y1^2-x2^2-y2^2) + (z1^2 - z2^2) = 0
    A = np.array([h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2])
    b = -np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
    a = float(A @ b / (A @ A))
    return float(1 / np.sqrt(a)) if a > 0 else float("nan")


def pose_from_points(obj: np.ndarray, img: np.ndarray, f: float, w: int, h: int) -> tuple[np.ndarray, np.ndarray, float]:
    K = K_of(f, w, h)
    planar = np.allclose(obj[:, 2], 0)
    flag = cv2.SOLVEPNP_IPPE if (planar and len(obj) >= 4) else cv2.SOLVEPNP_SQPNP
    ok, rv, tv = cv2.solvePnP(obj.astype(np.float64), img.astype(np.float64), K, None, flags=flag)
    ok, rv, tv = cv2.solvePnP(obj.astype(np.float64), img.astype(np.float64), K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    R = cv2.Rodrigues(rv)[0]
    t = tv.ravel()
    e = project(obj, R, t, f, w, h) - img
    return R, t, float(np.sqrt((e ** 2).sum(1).mean()))


def calib_from_corners(px: np.ndarray, w: int, h: int, obj: np.ndarray | None = None, focal_px: float | None = None,
                       noise_px: float = 1.0, n_mc: int = 200, rng=None) -> TableCal:
    """Calibrate from the 4 table-top corners (pixel order near-left, near-right, far-right, far-left; or
    pass obj for other planar points, e.g. table end + net line = half table). If focal_px is given it is
    kept fixed (pose only)."""
    rng = rng or np.random.default_rng(0)
    obj = table_corners() if obj is None else np.asarray(obj, float)
    px = np.asarray(px, float)
    notes = []

    def focal(p):
        Hm, _ = cv2.findHomography(obj[:, :2], p, 0)
        return focal_from_homography(Hm, w, h)

    if focal_px is None:
        f = focal(px)
        fs = np.array([focal(px + rng.normal(0, noise_px, px.shape)) for _ in range(n_mc)])
        ok = np.isfinite(fs)
        f_sd = float(1.4826 * np.median(np.abs(fs[ok] - np.median(fs[ok])))) if ok.sum() > 10 else float("inf")
        if not np.isfinite(f) or (1 - ok.mean()) > 0.2 or f_sd > 0.15 * (f if np.isfinite(f) else 1e9):
            notes.append(f"focal ill-conditioned from these corners: f={f:.0f}px, MC sd={f_sd:.0f}px, "
                         f"{100 * (1 - ok.mean()):.0f}% of noisy draws had no real solution")
        method = "corners_zhang"
    else:
        f, f_sd, method = float(focal_px), 0.0, "corners_fixed_f"
    f_use = f if np.isfinite(f) else (focal_px or 0.5 * max(w, h) / np.tan(np.radians(32.5)))
    R, t, rep = pose_from_points(obj, px, f_use, w, h)
    if R[:, 2] @ np.array([0, -1.0, 0]) < 0:
        notes.append("table +Z points down in the camera: corner order is probably mirrored")
    return TableCal(f_use, R, t, w, h, method, f_sd, rep, notes)


def calib_pnp_focal_search(obj: np.ndarray, px: np.ndarray, w: int, h: int, f_lo: float = 500, f_hi: float = 4000,
                           n: int = 120) -> tuple[TableCal, np.ndarray]:
    """1-D search of focal length minimising the PnP reprojection RMS. Needs >= 5 points (or 4 coplanar
    + 1 off-plane) to carry focal information. Returns (cal, curve[f, rms])."""
    fs = np.geomspace(f_lo, f_hi, n)
    rms = np.array([pose_from_points(obj, px, f, w, h)[2] for f in fs])
    i = int(np.argmin(rms))
    lo, hi = fs[max(i - 1, 0)], fs[min(i + 1, n - 1)]
    for _ in range(30):  # golden section refine
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if pose_from_points(obj, px, a, w, h)[2] < pose_from_points(obj, px, b, w, h)[2]:
            hi = b
        else:
            lo = a
    f = 0.5 * (lo + hi)
    R, t, rep = pose_from_points(obj, px, f, w, h)
    # flatness: focal range within +0.5 px RMS of the minimum
    near = fs[rms < rep + 0.5]
    cal = TableCal(f, R, t, w, h, "pnp_focal_search", float(0.5 * (near.max() - near.min())) if len(near) else float("nan"), rep)
    return cal, np.c_[fs, rms]


# ---------------------------------------------------------------- synthetic renders (for tests)

def render_table(R: np.ndarray, t: np.ndarray, f: float, w: int = 1920, h: int = 1080) -> np.ndarray:
    """Very simple render: gray floor/wall, dark blue table top with white 2 cm edge lines + centre line,
    black 5 cm apron. Enough to exercise the detectors."""
    img = np.full((h, w, 3), (150, 150, 140), np.uint8)
    K = K_of(f, w, h)

    def poly(P, col):
        Xc = P @ R.T + t
        if (Xc[:, 2] < 0.05).any():
            return
        uv = project(P, R, t, f, w, h)
        cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], col, cv2.LINE_AA, shift=4)

    L, W = TABLE_L, TABLE_W
    poly(np.array([[0, 0, -0.05], [L, 0, -0.05], [L, 0, 0], [0, 0, 0]]), (20, 20, 20))           # near apron
    poly(np.array([[0, 0, -0.05], [0, W, -0.05], [0, W, 0], [0, 0, 0]]), (20, 20, 20))           # left apron
    poly(table_corners(), (240, 240, 240))
    e = 0.02
    poly(np.array([[e, e, 0], [L - e, e, 0], [L - e, W - e, 0], [e, W - e, 0]]), (110, 60, 25))  # BGR blue
    poly(np.array([[e, W / 2 - 0.0015, 0], [L - e, W / 2 - 0.0015, 0], [L - e, W / 2 + 0.0015, 0], [e, W / 2 + 0.0015, 0]]),
         (240, 240, 240))
    del K
    return img


# ---------------------------------------------------------------- side view (camera ~ table height)

def _hline(ln: np.ndarray) -> np.ndarray:
    """y = a x + b -> homogeneous line."""
    return np.array([ln[0], -1.0, ln[1]])


def _meet(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    v = np.cross(l1, l2)
    return v / np.linalg.norm(v)


def find_net_top(img: np.ndarray, side: dict, min_len: float = 30) -> np.ndarray | None:
    """Longest near-horizontal LSD segment right of the apron end, 60-160 px above the near edge (the net's
    top tape, upper edge = the smaller y of the parallel pair). Returns [x1, y1, x2, y2] or None."""
    L = lsd_segments(img, min_len)
    if not len(L):
        return None
    a = seg_angle(L)
    x1 = side["x_range"][1]
    ln = side["near_edge"]
    mx, my = 0.5 * (L[:, 0] + L[:, 2]), 0.5 * (L[:, 1] + L[:, 3])
    above = (ln[0] * mx + ln[1]) - my
    sel = (np.minimum(L[:, 0], L[:, 2]) > x1 - 10) & ((a < 15) | (a > 165)) & (above > 60) & (above < 200)
    if not sel.any():
        return None
    S = L[sel]
    lens = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    # the top tape's upper edge: among segments >= 60 % of the longest, the highest one
    cand = S[lens >= 0.6 * lens.max()]
    my = 0.5 * (cand[:, 1] + cand[:, 3])
    return cand[int(np.argmin(my))]


def calib_side_view(img: np.ndarray, side: dict | None = None, net_seg: np.ndarray | None = None,
                    focal_px: float | None = None, n_mc: int = 300, rng=None) -> tuple[TableCal, dict]:
    """Camera ~ at table height, looking at the near long side (6730/6731 set-up).

    VP_x  = near edge x apron bottom (both along the table's long axis)
    up    = vertical vanishing point (LSD verticals: wall bars, legs, posts; well conditioned for roll/pitch)
    horizon = line through VP_x perpendicular to (VP_z - c)
    VP_y  = net top line x horizon  ->  f^2 = -(VP_x - c).(VP_y - c)   (only if the net is visible enough)
    scale = the net top is 0.1525 m above the top at X = 1.37 m: one linear equation for the distance
            along the ray of the near-left corner.
    Uncertainty by Monte Carlo: line params from bootstrapped columns, net segment endpoints +-1 px,
    verticals resampled."""
    rng = rng or np.random.default_rng(0)
    h, w = img.shape[:2]
    c = np.array([w / 2, h / 2])
    side = side or detect_table_side(img)
    if net_seg is None:
        net_seg = find_net_top(img, side)
    L = lsd_segments(img, 50)
    vert = L[(seg_angle(L) > 70) & (seg_angle(L) < 110)]
    x0, x1 = side["x_range"]
    cols, top, bot = side["cols"], side["top"], side["bot"]
    okt, okb = np.isfinite(top), np.isfinite(bot)

    def solve(ln_top, ln_bot, vz, seg, f_fixed):
        vx = _meet(_hline(ln_top), _hline(ln_bot))
        vxp = vx[:2] / vx[2]
        dz = vz[:2] - c * vz[2]                      # direction c -> vz (homogeneous safe)
        nrm = dz / np.linalg.norm(dz)
        horizon = np.array([nrm[0], nrm[1], -nrm @ vxp])
        if f_fixed is None:
            if seg is None:
                return None
            netl = np.cross(np.r_[seg[:2], 1], np.r_[seg[2:], 1])
            vy = _meet(netl, horizon)
            f = focal_from_orthogonal_vps(vx, vy, w, h)
            if not np.isfinite(f):
                return None
        else:
            f = f_fixed
        up = up_from_vertical_vp(vz, f, w, h)
        X = vp_dir(vx, f, w, h)
        A = np.array([x0, ln_top[0] * x0 + ln_top[1]])
        B = np.array([x1, ln_top[0] * x1 + ln_top[1]])
        rA = np.r_[(A - c) / f, 1.0]
        rB = np.r_[(B - c) / f, 1.0]
        # X must point from the table end (A) towards the net (B)
        if X @ (rB / np.linalg.norm(rB) - rA / np.linalg.norm(rA)) < 0:
            X = -X
        x_up = float(X @ up)                         # consistency: table axis should be horizontal
        Xh = X - x_up * up
        Xh /= np.linalg.norm(Xh)
        Y = np.cross(up, Xh)
        R = np.stack([Xh, Y, up], 1)                 # columns = table axes in camera coords
        if seg is not None:
            netl = np.cross(np.r_[seg[:2], 1], np.r_[seg[2:], 1])
            K = K_of(f, w, h)
            p = R @ np.array([HALF_L, 0.0, NET_H])
            lam = -(netl @ (K @ p)) / (netl @ (K @ rA))
        else:
            return None
        t = lam * rA
        return dict(f=f, R=R, t=t, vx=vxp, x_up_deg=float(np.degrees(np.arcsin(np.clip(x_up, -1, 1)))),
                    apron_m=float((ln_bot[0] * x0 + ln_bot[1] - A[1]) * t[2] / f))

    vz0, inl = vanishing_point(vert, w, h, thr_deg=0.7, rng=rng)
    base = solve(side["near_edge"], side["apron_bottom"], vz0, net_seg, focal_px)
    if base is None:
        raise RuntimeError("side-view calibration impossible (no net line and no focal given)")
    draws = []
    for _ in range(n_mc):
        it = rng.choice(np.flatnonzero(okt), okt.sum())
        ib = rng.choice(np.flatnonzero(okb), okb.sum())
        lt, _ = _line_fit(cols[it], top[it])
        lb, _ = _line_fit(cols[ib], bot[ib])
        vs = vert[rng.choice(len(vert), len(vert))]
        vz, _ = vanishing_point(vs, w, h, iters=150, thr_deg=0.7, rng=rng)
        seg = None if net_seg is None else net_seg + rng.normal(0, 1.0, 4)
        r = solve(lt, lb, vz, seg, focal_px)
        if r is not None:
            draws.append(r)
    fs = np.array([d["f"] for d in draws])
    ups = np.array([d["R"][:, 2] for d in draws])
    ts = np.array([d["t"] for d in draws])
    hts = np.array([-(d["R"][:, 2] @ d["t"]) + TABLE_H for d in draws])
    up_sd = float(np.degrees(np.median(np.arccos(np.clip(ups @ base["R"][:, 2], -1, 1)))))
    info = dict(vx=base["vx"].tolist(), vz=(vz0[:2] / vz0[2]).tolist() if abs(vz0[2]) > 1e-12 else None,
                n_vert=int(len(vert)), n_vert_inl=int(inl.sum()), net_seg=None if net_seg is None else net_seg.tolist(),
                x_up_deg=base["x_up_deg"], apron_m=base["apron_m"],
                mc=dict(n=len(draws), f_sd=float(fs.std()), f_p5_p95=np.percentile(fs, [5, 95]).tolist(),
                        up_median_dev_deg=up_sd, t_sd=ts.std(0).tolist(), cam_h_sd=float(hts.std())))
    notes = []
    if focal_px is None and fs.std() > 0.05 * base["f"]:
        notes.append(f"focal poorly conditioned: MC sd {fs.std():.0f}px")
    cal = TableCal(base["f"], base["R"], base["t"], w, h, "side_vp" if focal_px is None else "side_vp_fixed_f",
                   float(fs.std()), float("nan"), notes)
    return cal, info


def focal_from_room(img: np.ndarray, exclude: tuple | None = None, n_boot: int = 100, rng=None) -> dict:
    """Cross-check that does not use the table: the two dominant horizontal vanishing points of the room
    (wall/floor junctions, wall-bar rungs, ...) are assumed orthogonal (rectangular room) ->
    f^2 = -(v1 - c).(v2 - c). exclude = (x0, y0, x1, y1) px box to ignore (the table). Bootstrap over segments."""
    rng = rng or np.random.default_rng(0)
    h, w = img.shape[:2]
    L = lsd_segments(img, 50)
    a = seg_angle(L)
    hor = L[(a < 35) | (a > 145)]
    if exclude is not None:
        mx, my = 0.5 * (hor[:, 0] + hor[:, 2]), 0.5 * (hor[:, 1] + hor[:, 3])
        x0, y0, x1, y1 = exclude
        hor = hor[~((mx > x0) & (mx < x1) & (my > y0) & (my < y1))]

    def est(S, r):
        v1, in1 = vanishing_point(S, w, h, iters=300, thr_deg=0.7, rng=r)
        v2, in2 = vanishing_point(S[~in1], w, h, iters=300, thr_deg=0.7, rng=r)
        return focal_from_orthogonal_vps(v1, v2, w, h), v1, v2, int(in1.sum()), int(in2.sum())

    f, v1, v2, n1, n2 = est(hor, rng)
    fb = np.array([est(hor[rng.choice(len(hor), len(hor))], rng)[0] for _ in range(n_boot)])
    fb = fb[np.isfinite(fb)]
    fin = lambda v: (v[:2] / v[2]).tolist() if abs(v[2]) > 1e-12 else None  # noqa: E731
    return dict(f=f, f_sd=float(1.4826 * np.median(np.abs(fb - np.median(fb)))) if len(fb) > 10 else float("nan"),
                f_boot_p5_p95=np.percentile(fb, [5, 95]).tolist() if len(fb) else None,
                vp1=fin(v1), vp2=fin(v2), n1=n1, n2=n2, n_segments=int(len(hor)))


def side_from_clicks(near_left, near_right, bottom_left, bottom_right) -> dict:
    """Manual fallback for calib_side_view: 4 clicked pixels - both ends of the visible near top edge (left = the
    table-end corner, right = where it is last visible, e.g. at the net post) and two points on the bottom edge
    of the near apron. Pass the net top as net_seg=[x1, y1, x2, y2] (two clicks) to calib_side_view."""
    (x0, y0), (x1, y1) = near_left, near_right
    (u0, v0), (u1, v1) = bottom_left, bottom_right
    a = (y1 - y0) / (x1 - x0)
    ab = (v1 - v0) / (u1 - u0)
    cols = np.arange(int(round(x0)), int(round(x1)) + 1)
    ln_t = np.array([a, y0 - a * x0])
    ln_b = np.array([ab, v0 - ab * u0])
    return dict(x_range=(int(round(x0)), int(round(x1))), cols=cols, top=ln_t[0] * cols + ln_t[1],
                bot=ln_b[0] * cols + ln_b[1], far=np.full(len(cols), np.nan), near_edge=ln_t, apron_bottom=ln_b,
                far_edge=np.array([np.nan, np.nan]), rms=dict(near=0.0, bottom=0.0, far=np.nan))


# ---------------------------------------------------------------- pipeline entry

def calibrate(video: str, track, focal_default: float, n_mc: int = 10) -> tuple[TableCal | None, dict]:
    """Find the table in a clip and calibrate the camera from it.

    Tries the 4-corner top (camera above the table), then the low side view (vanishing points + net).
    Returns (cal or None, info). cal.R, cal.t map table coords (origin near-left top corner, X along the
    table, Y away from the camera, Z up) to camera coords."""
    info: dict = {}
    try:
        import cv2 as _cv2
        bgp = Path(video).with_name("background.jpg")
        img = _cv2.imread(str(bgp)) if bgp.exists() else None
        if img is None:
            img = median_background(str(video), n=40, boxes=getattr(track, "bbox", None))
            _cv2.imwrite(str(bgp), img, [_cv2.IMWRITE_JPEG_QUALITY, 92])
    except Exception as e:  # noqa: BLE001
        return None, {"error": f"background: {e}"}
    h, w = img.shape[:2]
    quad = None
    try:
        quad = detect_table_quad(img)
    except Exception as e:  # noqa: BLE001
        info["quad_error"] = str(e)
    if quad is not None:
        try:
            cal = calib_from_corners(np.asarray(quad, float), w, h, focal_px=None)
            if np.isfinite(cal.focal_px) and 0.5 * focal_default < cal.focal_px < 2.0 * focal_default and cal.reproj_px < 5:
                info["method"] = "corners"
                return cal, info
            cal = calib_from_corners(np.asarray(quad, float), w, h, focal_px=focal_default)
            if cal.reproj_px < 8:
                info["method"] = "corners_default_focal"
                return cal, info
        except Exception as e:  # noqa: BLE001
            info["corners_error"] = str(e)
    try:
        side = detect_table_side(img)
        net = find_net_top(img, side)
        cal, mc = calib_side_view(img, side, net, focal_default, n_mc=n_mc)
        info["method"] = "side_view"
        info["mc"] = {k: v for k, v in mc.items() if isinstance(v, (int, float, str))} if isinstance(mc, dict) else {}
        return cal, info
    except Exception as e:  # noqa: BLE001
        info["side_error"] = str(e)
    return None, info


def plausible(cal: TableCal) -> bool:
    """Reject calibrations that cannot be right for a phone filming a table-tennis table."""
    if cal is None:
        return False
    d = float(np.linalg.norm(cal.t))
    return 0.2 < cal.cam_height_floor < 3.5 and 1.0 < d < 15.0 and cal.up_cam[1] < -0.7


def scene_table(cal: TableCal, joints_cam: np.ndarray, kp2d: np.ndarray, score: np.ndarray, valid: np.ndarray,
                R_world: np.ndarray, origin_cam: np.ndarray, fps: float, focal_px: float, width: int, height: int,
                contact: np.ndarray | None = None, foot_points: tuple = ()) -> dict:
    """The table in the fit's world frame (y up, floor y = 0), placed so the player's planted feet stand where the
    calibrated floor says they stand.

    The body fit's absolute depth comes from the height prior and is ~15-20 % off on low side views
    (eval/scale); the table calibration's depth is reliable. So the table is shifted horizontally by the median
    offset between (a) planted foot points from the fit and (b) the same pixels' rays intersected with the
    calibrated floor (3 cm up). Returns origin (near-left top corner), x_axis (long side), z_axis (across,
    away from the camera), size, and the foot offset that was applied."""
    from . import skeleton as S
    n, d0 = cal.floor_plane_cam
    cx, cy = width / 2, height / 2
    offs = []
    if contact is not None and len(foot_points):
        for j, name in enumerate(foot_points):
            i = S.IDX[name]
            fr = np.flatnonzero(contact[:, j] & valid)
            if not len(fr):
                continue
            uv = kp2d[fr, i]
            rays = np.c_[(uv[:, 0] - cx) / focal_px, (uv[:, 1] - cy) / focal_px, np.ones(len(fr))]
            h = 0.03 if "ankle" not in name else 0.08
            s = (h - d0) / (rays @ n)
            X = rays * s[:, None]
            offs.append((X - joints_cam[fr, i]) @ R_world.T)
    off = np.median(np.concatenate(offs), axis=0) if offs else np.zeros(3)
    off[1] = 0.0
    corners_t = np.array([[0, 0, 0], [TABLE_L, 0, 0], [TABLE_L, TABLE_W, 0], [0, TABLE_W, 0]], float)
    C_cam = corners_t @ cal.R.T + cal.t
    C_w = (C_cam - origin_cam) @ R_world.T - off
    C_w[:, 1] = TABLE_H  # world floor is y = 0
    xa = C_w[1] - C_w[0]; xa[1] = 0; xa /= np.linalg.norm(xa)
    za = C_w[3] - C_w[0]; za -= (za @ xa) * xa; za[1] = 0; za /= np.linalg.norm(za)
    return {
        "origin": [round(float(v), 4) for v in C_w[0]],
        "x_axis": [round(float(v), 4) for v in xa],
        "z_axis": [round(float(v), 4) for v in za],
        "size": [TABLE_L, TABLE_W, TABLE_H],
        "net_height": NET_H,
        "foot_offset_m": [round(float(v), 3) for v in off],
        "method": cal.method,
        "camera_height_m": round(float(cal.cam_height_floor), 3),
    }


def to_table_frame(P_world: np.ndarray, tbl: dict) -> np.ndarray:
    """World points (..., 3) -> table coords: x along the table from the near-left corner, y across (away from the
    camera), z up from the table top."""
    o = np.array(tbl["origin"]); xa = np.array(tbl["x_axis"]); za = np.array(tbl["z_axis"])
    q = P_world - o
    return np.stack([q @ xa, q @ za, q[..., 1]], -1)


def calib_from_taps(px: np.ndarray, w: int, h: int, focal_default: float) -> tuple[TableCal | None, dict]:
    """4 tapped points going round the table top: the two corners at the player's end of the table (an edge
    1.525 m long), then the two far points on the same sides: the far corners, or where the side lines meet the
    net when the far half is hidden. Tries full / half table and both turning directions, and keeps the layout
    whose focal length (from the homography) is closest to a normal phone lens and whose table faces up."""
    px = np.asarray(px, float)
    best, best_score, tried = None, np.inf, []
    for half in (False, True):
        Lx = HALF_L if half else TABLE_L
        for long_first in (False,):
            if long_first:
                obj = np.array([[0, 0, 0], [Lx, 0, 0], [Lx, TABLE_W, 0], [0, TABLE_W, 0]], float)
            else:   # first edge = table end (width), then along the sides
                obj = np.array([[0, 0, 0], [0, TABLE_W, 0], [Lx, TABLE_W, 0], [Lx, 0, 0]], float)
            for mirror in (False, True):
                o = obj.copy()
                if mirror:
                    o[:, 1] = TABLE_W - o[:, 1]
                try:
                    Hm, _ = cv2.findHomography(o[:, :2], px, 0)
                    f = focal_from_homography(Hm, w, h)
                except Exception:  # noqa: BLE001
                    continue
                if not np.isfinite(f):
                    continue
                cal = calib_from_corners(px, w, h, obj=o, focal_px=f)
                up_ok = cal.R[:, 2] @ np.array([0, -1.0, 0]) > 0.5
                score = abs(np.log(f / focal_default)) + (0 if up_ok else 10) + (0 if plausible(cal) else 5)
                tried.append({"half": half, "long_first": long_first, "mirror": mirror, "f": round(float(f), 1),
                              "score": round(float(score), 3)})
                if score < best_score:
                    best, best_score = cal, score
    if best is None or best_score > 1.0:
        # focal not recoverable: fix the default focal and pick the layout with the least reprojection error
        for half in (False, True):
            Lx = HALF_L if half else TABLE_L
            for long_first in (False,):
                obj = (np.array([[0, 0, 0], [Lx, 0, 0], [Lx, TABLE_W, 0], [0, TABLE_W, 0]], float) if long_first else
                       np.array([[0, 0, 0], [0, TABLE_W, 0], [Lx, TABLE_W, 0], [Lx, 0, 0]], float))
                cal = calib_from_corners(px, w, h, obj=obj, focal_px=focal_default)
                sc = cal.reproj_px + (0 if plausible(cal) else 50)
                if sc < best_score + 100 and (best is None or sc < getattr(best, "_sc", np.inf)):
                    cal._sc = sc  # type: ignore[attr-defined]
                    best = cal
    return best, {"method": "taps", "tried": tried}
