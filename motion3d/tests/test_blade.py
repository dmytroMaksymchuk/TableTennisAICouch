"""Blade orientation: geometry (ellipse -> normals), rim cue, tilt Viterbi, classes, racket2d contour flag."""
import math

import cv2
import numpy as np

from motion3d import blade as BL
from motion3d import racket2d as R2

F, W, H = 1500.0, 1920, 1080


def _disc_points(C, n, r=BL.R_BLADE, k=400):
    n = n / np.linalg.norm(n)
    u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return C + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)


def _project(P):
    return F * P[:, :2] / P[:, 2:3] + [W / 2, H / 2]


def test_fit_ellipse_axes_and_direction():
    img = np.zeros((300, 300), np.uint8)
    cv2.ellipse(img, ((150, 150), (120, 60), 30), 1, -1)
    cs, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    el = BL.fit_ellipse(cs[0][:, 0, :].astype(float))
    assert abs(el["a"] - 60) < 2 and abs(el["b"] - 30) < 2
    major_deg = math.degrees(math.atan2(el["major"][1], el["major"][0])) % 180
    assert abs(major_deg - 30) < 3
    assert abs(el["major"] @ el["minor"]) < 1e-6
    assert el["fill"] > 0.95


def test_candidate_normals_contain_truth():
    rng = np.random.default_rng(1)
    for _ in range(20):
        C = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3), rng.uniform(2.0, 3.5)])
        d = C / np.linalg.norm(C)
        n = -d + rng.normal(0, 0.7, 3)
        n /= np.linalg.norm(n)
        if n @ d > -0.3:  # keep faces clearly visible (not edge-on)
            continue
        uv = _project(_disc_points(C, n))
        el = BL.fit_ellipse(uv)
        r_px = BL.R_BLADE * F / C[2]
        cands = BL.candidate_normals(el["center"], el["minor"], el["b"] / r_px, F, W, H)
        err = min(math.degrees(math.acos(np.clip(c @ n, -1, 1))) for c in cands)
        assert err < 6.0, err
        assert (cands @ d < 0).all()  # both face the camera


def test_face_angle_and_classes():
    assert BL.face_angle(np.array([0, 1.0, 0])) == 90
    assert BL.face_angle(np.array([0, -0.5, math.sqrt(0.75)])) < -29
    assert BL.classify(-30, 5)[0] == "closed"
    assert BL.classify(0, 5)[0] == "neutral"
    c, p = BL.classify(30, 5)
    assert c == "open" and abs(sum(p.values()) - 1) < 1e-2
    # an uncertain estimate spreads the probability
    assert max(BL.classify(14, 20)[1].values()) < 0.6


def test_resolve_tilt_prefers_continuity_and_unary():
    a = np.array([0, 0.6, -0.8])
    b = np.array([0, -0.6, -0.8])
    cands = [np.stack([a, b]), np.stack([a, b]), None, np.stack([b, a])]
    h = np.zeros((4, 3))
    unary = [np.array([0.0, 3.0]), np.array([0.0, 0.0]), None, np.array([0.0, 0.0])]
    sel, margin = BL.resolve_tilt(cands, h, unary=unary)
    assert sel[2] == -1
    chosen = [cands[i][sel[i]] for i in (0, 1, 3)]
    assert all(np.allclose(c, a) for c in chosen)  # frame 0 unary decides, continuity carries it through
    assert margin[0] == 3.0


def _render_blade(rim_side: int):
    """Red ellipse on grey with a 3 px tan rim band on one end of the minor axis (+1: +minor end)."""
    img = np.full((240, 240, 3), (120, 120, 120), np.uint8)
    c, ax, ang = (120, 120), (100, 50), 20.0
    el = {"center": np.array(c, float), "a": 50.0, "b": 25.0,
          "major": np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))]),
          "minor": np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])}
    shift = rim_side * 3 * el["minor"]
    cv2.ellipse(img, ((c[0] + shift[0], c[1] + shift[1]), ax, ang), (150, 190, 220), -1)  # rim colour
    cv2.ellipse(img, (c, ax, ang), (30, 30, 170), -1)  # red rubber on top
    return cv2.GaussianBlur(img, (3, 3), 0), el


def test_rim_score_sign():
    for side in (1, -1):
        img, el = _render_blade(side)
        s, conf = BL.rim_score(img, el)
        assert np.sign(s) == side and abs(s) >= 1.5 and conf > 0.8, (side, s, conf)
    img = np.full((240, 240, 3), (120, 120, 120), np.uint8)
    cv2.ellipse(img, ((120, 120), (100, 50), 20.0), (30, 30, 170), -1)
    s, _ = BL.rim_score(cv2.GaussianBlur(img, (3, 3), 0), _render_blade(1)[1])
    assert abs(s) < 1.0  # no rim -> no preference


def test_rim_branch_convention():
    """Branch 0 of candidate_normals has its -minor end nearer to the camera (that is where the rim shows)."""
    C = np.array([0.1, 0.05, 2.5])
    el_minor = np.array([0.0, 1.0])
    n0, n1 = BL.candidate_normals(_project(C[None])[0], el_minor, 0.6, F, W, H)
    d = C / np.linalg.norm(C)
    for n, near_sign in ((n0, -1), (n1, +1)):
        u = np.array([0.0, 1.0, 0.0]) - (np.array([0.0, 1.0, 0.0]) @ n) * n  # in-plane, towards image +y
        u /= np.linalg.norm(u)
        P_plus = C + 0.07 * u
        assert np.sign(P_plus @ d - C @ d) == -near_sign  # +minor end farther for branch 0


class _FakeFC:
    def __init__(self, frames):
        self.frames = frames
        self.n = len(frames)

    def get(self, t):
        return self.frames[int(np.clip(t, 0, self.n - 1))]


def test_racket2d_contours_flag_keeps_outputs():
    frames = []
    for t in range(40):
        img = np.full((400, 600, 3), (110, 110, 110), np.uint8)
        cx = 200 + 6 * t
        cv2.ellipse(img, ((cx, 200), (60, 40), 10), (40, 30, 150), -1)  # rubber red: passes red_map
        frames.append(img)
    kp = np.zeros((133, 2))
    sc = np.ones(133) * 0.9
    side = R2.R_HAND
    kp[side["hand"]] = [320, 200]
    kp[side["wrist"]] = [340, 200]
    kp[23:91] = [-1000, -1000]  # no face in view
    fc = _FakeFC(frames)
    t = 20
    a = R2.detect_frame(fc, t, kp, sc, side, 400.0)
    b = R2.detect_frame(fc, t, kp, sc, side, 400.0, contours=True)
    assert np.allclose(a["xy"], b["xy"]) and a["area"] == b["area"] and a["kind"] == b["kind"] == "red"
    c = b["cands"][0]
    assert c["contour"].shape[1] == 2 and len(c["contour"]) > 20
    el = BL.fit_ellipse(c["contour"])
    assert abs(el["center"][0] - (200 + 6 * t)) < 3 and 25 < el["a"] < 36
