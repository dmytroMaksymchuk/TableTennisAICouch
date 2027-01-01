"""Jitter fixes (ACCURACY.md, 'Jitter'): child-joint depth smoothing, speed-adaptive joint filter, 2D display filter."""

import numpy as np

from motion3d import kinematics as K
from motion3d import skeleton as S
from motion3d.fit import CHILD_PARENT, smooth_2d_display, smooth_child_depth

FPS = 60.0


def _swing_clip(F=600, seed=0):
    """A still body with one joint doing fast 'swings' (peak ~12 m/s), plus white noise on every joint."""
    rng = np.random.default_rng(seed)
    t = np.arange(F) / FPS
    P = np.zeros((F, S.J, 3))
    P[:, :, 1] = 1.0
    swing = np.zeros(F)
    for c in (2.0, 4.0, 6.0, 8.0):  # 80 ms wide position ramps -> speed pulses
        swing += 0.5 * (1 + np.tanh((t - c) / 0.04))
    hm = S.IDX["r_hand_mid"]
    P[:, hm, 0] = swing * 1.0
    return P + rng.normal(0, 0.004, P.shape), P, hm


def test_smooth_child_depth_removes_offset_flicker_keeps_parents():
    rng = np.random.default_rng(1)
    F = 600
    t = np.arange(F) / FPS
    dz = np.zeros((F, S.J))
    for n, j in S.IDX.items():
        dz[:, j] = 0.1 * np.sin(2 * np.pi * 0.5 * t + j)  # slow true depth
    clean = dz.copy()
    noisy = dz.copy()
    kids = [S.IDX[n] for n in CHILD_PARENT]
    noisy[:, kids] += rng.normal(0, 0.05, (F, len(kids)))  # RTMW3D-like 5 cm per-frame flicker
    noisy[100, S.IDX["l_bigtoe"]] += 0.6  # a spike
    out = smooth_child_depth(noisy, FPS, 4.0)
    parents = [j for j in range(S.J) if j not in kids]
    assert np.allclose(out[:, parents], noisy[:, parents])
    err_before = np.sqrt(((noisy - clean)[:, kids] ** 2).mean())
    err_after = np.sqrt(((out - clean)[:, kids] ** 2).mean())
    assert err_after < 0.45 * err_before
    assert abs(out[100, S.IDX["l_bigtoe"]] - clean[100, S.IDX["l_bigtoe"]]) < 0.05


def test_adaptive_lowpass_keeps_swing_peaks_and_calms_still_joints():
    P, truth, hm = _swing_clip()
    fixed = K.lowpass(P, FPS, 12.0)
    adapt = K.adaptive_lowpass(P, FPS, hi_hz=12.0, lo_hz=3.0, v_lo=0.6, v_hi=2.0)
    sp_f = np.linalg.norm(np.gradient(fixed[:, hm], 1 / FPS, axis=0), axis=-1)
    sp_a = np.linalg.norm(np.gradient(adapt[:, hm], 1 / FPS, axis=0), axis=-1)
    for c in (2.0, 4.0, 6.0, 8.0):
        k = int(c * FPS)
        w = slice(k - 15, k + 15)
        assert sp_f[w].max() > 8  # it is a fast swing
        assert abs(sp_a[w].max() / sp_f[w].max() - 1) < 0.01  # peak kept
        assert abs(int(np.argmax(sp_a[w])) - int(np.argmax(sp_f[w]))) == 0  # timing kept
    still = [j for j in range(S.J) if j != hm]
    jit = lambda X: np.sqrt(((X - truth)[:, still] ** 2).mean())  # noqa: E731
    assert jit(adapt) < 0.6 * jit(fixed)


def test_series_default_is_adaptive_and_peak_preserving():
    P, _, hm = _swing_clip(seed=2)
    ser_a, _, _ = K.series(P, FPS, "right")
    ser_f, _, _ = K.series(P, FPS, "right", adaptive=False)
    assert abs(ser_a["hand_speed"].max() / ser_f["hand_speed"].max() - 1) < 0.01


def test_smooth_2d_display_removes_spikes_and_flicker():
    rng = np.random.default_rng(3)
    F = 300
    truth = np.zeros((F, S.J, 2))
    truth[..., 0] = 500 + np.arange(S.J) * 10
    truth[..., 1] = 400
    kp = truth + rng.normal(0, 2.0, truth.shape)
    sc = np.full((F, S.J), 0.9)
    kp[150, 3] += [200, -150]  # a low-confidence jump to another spot
    sc[150, 3] = 0.35
    out = smooth_2d_display(kp, sc, np.ones(F, bool), FPS, px_per_m=300.0)
    assert np.linalg.norm(out[150, 3] - truth[150, 3]) < 5
    assert np.sqrt(((out - truth) ** 2).mean()) < 0.5 * np.sqrt(((kp - truth) ** 2).mean())
