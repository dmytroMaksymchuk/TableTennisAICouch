"""NLF helpers that need no model: interpolation of the sampled joints and the 2D fill of unsure keypoints."""
import numpy as np

from motion3d import nlf as NL
from motion3d import skeleton as S
from motion3d.fit import nlf_fill_2d


def _fake(F=30, step=3, f=1000.0, w=1920, h=1080):
    fr = np.arange(0, F, step)
    J = np.zeros((len(fr), 24, 3), np.float32)
    J[..., 2] = 4.0
    J[:, :, 0] = (fr[:, None] * 0.01).astype(np.float32)  # moves 1 cm per frame in x
    return {"frames": fr, "joints": J, "unc": np.full((len(fr), 24), 0.05, np.float32),
            "meta": np.array([f, step, 0.5, w, h])}


def test_dense_interpolates_between_samples():
    d = _fake()
    Jd, Ud = NL.dense(d, 30, max_gap=7)
    assert np.allclose(Jd[4, 0, 0], 0.04, atol=1e-6)
    assert np.isfinite(Ud[:28]).all()
    assert not np.isfinite(Jd[29, 0, 0])  # after the last sample: no value


def test_fill_2d_only_touches_unsure_joints():
    d = _fake()
    F = 30
    kp = np.full((F, S.J, 2), 100.0)
    sc = np.full((F, S.J), 0.9)
    sc[:, S.IDX["r_wrist"]] = 0.0           # lost wrist
    sc[:, S.IDX["l_wrist"]] = 0.9           # confident wrist
    valid = np.ones(F, bool)
    k2, s2 = nlf_fill_2d(kp, sc, valid, d, 1920, 1080)
    j = S.IDX["r_wrist"]
    # NLF wrist at x = 0.01 t m, z = 4 m -> u = 960 + 1000 * 0.01 t / 4
    assert np.allclose(k2[6, j, 0], 960 + 1000 * 0.06 / 4, atol=1e-3)
    assert 0.4 < s2[6, j] <= 1.0
    assert np.array_equal(k2[:, S.IDX["l_wrist"]], kp[:, S.IDX["l_wrist"]])
    assert np.array_equal(k2[:, S.IDX["nose"]], kp[:, S.IDX["nose"]])
