"""Speed changes of round 6 (eval/ROUND6.md C) must not change outputs: the fast versions against the plain ones."""
import math

import numpy as np
import pytest


def _rk_ref(p0, v0, w, t, max_h=0.004):
    """The RK4 of ball3d before it was inlined (acc() as a function)."""
    from motion3d.ball3d import K_D, K_M
    t = np.asarray(t, float)
    out = np.empty((len(t), 3))
    px, py, pz = map(float, p0)
    vx, vy, vz = map(float, v0)
    wx, wy, wz = map(float, w)
    kd, km, g = K_D, K_M, -9.81

    def acc(vx, vy, vz):
        sp = math.sqrt(vx * vx + vy * vy + vz * vz)
        return (-kd * sp * vx + km * (wy * vz - wz * vy), -kd * sp * vy + km * (wz * vx - wx * vz),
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


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rk_positions_bit_identical():
    from motion3d.ball3d import _rk_positions
    rng = np.random.default_rng(0)
    for k in range(200):
        t = np.sort(rng.uniform(0, 0.5, rng.integers(2, 25))) * (1 if k % 2 else -1)
        args = (rng.normal(size=3), rng.normal(size=3) * 8, rng.normal(size=3) * 80, t)
        assert np.array_equal(_rk_positions(*args), _rk_ref(*args), equal_nan=True)  # NaN: overflow on wild inputs


def _red_ref(img):
    import cv2
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    h = np.where(hsv[..., 0] > 90, hsv[..., 0] - 180, hsv[..., 0])
    return ((lab[..., 1] > 145) & (hsv[..., 1] > 90) & (h >= -6) & (h <= 6) & (hsv[..., 2] < 215) &
            (lab[..., 2] >= 136) & (lab[..., 2] <= 155)).astype(np.uint8)


def _dark_ref(img, bg):
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    vb = bg.astype(np.int16).max(-1)
    return ((hsv[..., 2] < 145) & (vb - hsv[..., 2] > 45) & (hsv[..., 1] < 90)).astype(np.uint8)


def test_colour_maps_and_median_exact():
    from motion3d import racket2d as R2
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = [rng.integers(0, 256, (31, 37, 3), dtype=np.uint8) for _ in range(4)]
        assert np.array_equal(R2._median4(*a), np.median(np.stack(a), axis=0).astype(np.int16))
        img = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)[2:33, 4:41]  # a crop (non-contiguous view)
        assert np.array_equal(R2.red_map(img), _red_ref(img))
        assert np.array_equal(R2.dark_map(img, a[0]), _dark_ref(img, a[0]))


def test_pool_workers_are_light():
    from motion3d import flightpool as FP
    torch_in, cv2_in = FP.pool().submit(FP._probe).result(timeout=120)
    assert not torch_in  # workers must not re-import the parent's __main__ (torch: ~1 GB each)
    assert FP._workers() <= 3 or "MOTION3D_POOL_WORKERS" in __import__("os").environ
