import numpy as np

from motion3d import fit as FT
from motion3d import skeleton as S


def test_world_frame_fixed_up_and_floor():
    rng = np.random.default_rng(0)
    F = 50
    P = rng.normal(0, 0.2, (F, S.J, 3)) + np.array([0.0, 0.0, 4.0])
    for n in ("l_hip", "l_shoulder"):
        P[:, S.IDX[n], 0] += 0.2  # subject's left = camera +x
    valid = np.ones(F, bool)
    up = np.array([0.02, -0.999, 0.03])
    up /= np.linalg.norm(up)
    R, origin, _ = FT.world_frame(P, valid, up=up, floor_d=0.9)
    assert np.allclose(R[1], up)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    # camera centre is 0.9 m above the given floor
    assert abs(((-origin) @ R.T)[1] - 0.9) < 1e-9
    # defaults unchanged: feet-based frame still works
    R0, _, _ = FT.world_frame(P, valid)
    assert np.allclose(R0 @ R0.T, np.eye(3), atol=1e-9)
