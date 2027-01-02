import numpy as np

from motion3d import ball3d as B, table as T


def _cam():
    cam = np.array([1.0, -3.5, 0.64]); tgt = np.array([1.0, 0.76, 0.0])
    z = tgt - cam; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return T.TableCal(1500.0, R, -R @ cam, 1920, 1080, "synthetic")


def test_rk_matches_reference():
    t = np.arange(0, 0.3, 1 / 120)
    a = B.simulate(np.zeros(3), np.array([10, 0, 1.0]), np.array([0, 50, 0.0]), t)
    b = B._rk_positions(np.zeros(3), np.array([10, 0, 1.0]), np.array([0, 50, 0.0]), t)
    assert np.abs(a - b).max() < 1e-5


def test_racket_anchored_fit_recovers_speed_and_spin():
    cal = _cam(); rng = np.random.default_rng(0)
    for spin in (60.0, -50.0):  # topspin (+y axis with +x flight pushes down), backspin
        p0 = np.array([-0.2, 0.7, 0.25]); v0 = np.array([11.0, 0.1, 1.5])
        t = np.arange(0, 0.25, 1 / 120)
        P = B.simulate(p0, v0, np.array([0, spin, 0.0]), t)
        uv = B.project(P, cal) + rng.normal(0, 1.0, (len(t), 2))
        r = B.fit_flight(t, uv, cal, anchor_start=p0 + 0.03)
        assert abs(r["speed_start"] - np.linalg.norm(v0)) / np.linalg.norm(v0) < 0.05
        assert r["spin_class"] == ("topspin" if spin > 0 else "backspin")
