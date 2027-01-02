"""Tests for the classical ball tracker (motion3d.ball)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from motion3d import ball as B


# ---------------------------------------------------------------- helpers

def _trajectory(n=80, fps=60.0):
    """Ball path in a 640x540 frame: launch, fall, bounce at y=450, rise again. Returns (xy [n,2], bounce frame)."""
    xy = np.zeros((n, 2))
    x, y, vx, vy, ay = 40.0, 150.0, 7.0, -3.0, 0.5
    tb = None
    for i in range(n):
        xy[i] = x, y
        x, y, vy = x + vx, y + vy, vy + ay
        if y > 450 and vy > 0:
            y, vy = 900 - y, -0.8 * vy
            tb = tb or i + 1
    return xy, tb


def _write_video(path, xy, W=640, H=540, fps=60.0, d=8):
    rng = np.random.default_rng(1)
    bg = np.full((H, W, 3), 90, np.uint8)
    bg += rng.integers(0, 12, (H, W, 1), dtype=np.uint8)          # static texture
    cv2.rectangle(bg, (0, 455), (W, H), (60, 80, 40), -1)         # "table"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    assert vw.isOpened()
    for i in range(len(xy) + 20):
        f = bg.copy()
        if i < len(xy):
            cv2.circle(f, (int(round(xy[i, 0])), int(round(xy[i, 1]))), d // 2, (245, 245, 245), -1, cv2.LINE_AA)
        vw.write(f)
    vw.release()


# ---------------------------------------------------------------- unit tests

def test_robust_parabola_rejects_outliers():
    t = np.arange(20, dtype=float)
    xy = np.stack([3 + 5 * t, 100 - 4 * t + 0.25 * t * t], 1)
    xy[[4, 11]] += [40, -30]
    model, inl = B._robust_parabola(t, xy, tol=2.0)
    assert not inl[4] and not inl[11] and inl.sum() == 18
    assert np.abs(B._eval(model, t[inl]) - xy[inl]).max() < 1e-6


def test_interval_sse_finds_the_break():
    t = np.arange(30, dtype=float)
    y = np.where(t < 17, 0.3 * (t - 17) ** 2, 0.3 * (t - 17) ** 2 * -0.5)   # kink (bounce) at 17
    xy = np.stack([4 * t, y], 1)
    left, right = B._interval_sse(t, xy)
    k = int(np.argmin(left + right))
    assert abs(k - 17) <= 1
    assert left[10] < 1e-3 and right[20] < 1e-3        # each side alone is an exact parabola


def test_med3_is_elementwise_median():
    rng = np.random.default_rng(0)
    a, b, c = (rng.integers(0, 255, (7, 9), dtype=np.uint8) for _ in range(3))
    assert np.array_equal(B._med3(a, b, c), np.median(np.stack([a, b, c]), 0).astype(np.uint8))


def test_body_mask_covers_torso_not_far_away():
    kp = np.zeros((133, 2), np.float32)
    sc = np.zeros(133, np.float32)
    pts = {0: (100, 40), 1: (104, 36), 2: (96, 36), 3: (108, 40), 4: (92, 40), 5: (120, 70), 6: (80, 70),
           7: (128, 100), 8: (72, 100), 9: (132, 130), 10: (68, 130), 11: (112, 140), 12: (88, 140),
           13: (114, 190), 14: (86, 190), 15: (116, 240), 16: (84, 240)}
    for j, p in pts.items():
        kp[j], sc[j] = p, 0.9
    m = B.body_mask(kp, sc, (300, 300), 1.0, "right", thick=15.0, thr=0.3, hand_r=4.0)
    assert m.dtype == np.uint8
    assert m[105, 100] == 1            # chest
    assert m[220, 100] == 1            # between the legs (hull)
    assert m[40, 250] == 0 and m[280, 20] == 0


# ---------------------------------------------------------------- end to end

@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    xy, tb = _trajectory()
    path = tmp_path_factory.mktemp("ball") / "synth.mp4"
    _write_video(path, xy)
    res = B.track_ball(path, pose_track=None, fps=60.0)
    return xy, tb, res


def test_track_recall_and_accuracy(synth):
    xy, _, res = synth
    fx, fy = np.asarray(res["frames"]["x"], float), np.asarray(res["frames"]["y"], float)
    n = len(xy)
    # the first and last two frames lack a neighbour for the motion test
    sl = slice(2, n - 2)
    have = np.isfinite(fx[sl])
    assert have.mean() > 0.85, have.mean()
    err = np.hypot(fx[sl] - xy[sl, 0], fy[sl] - xy[sl, 1])[have]
    assert np.median(err) < 1.5 and np.percentile(err, 95) < 4.0
    # nothing reported once the ball is gone
    assert np.isfinite(fx[n + 3:]).sum() == 0


def test_segments_split_at_bounce_and_event(synth):
    xy, tb, res = synth
    segs = res["segments"]
    assert 2 <= len(segs) <= 3
    bounces = [e for e in res["events"] if e["type"] == "bounce"]
    assert len(bounces) == 1
    assert abs(bounces[0]["frame"] - tb) <= 1.5
    assert abs(bounces[0]["y"] - 450) < 10
    fl = res["flights"]
    assert any(f["ends_at_bounce"] and abs(f["bounce_frame"] - tb) <= 1.5 for f in fl)
    for f in fl:
        assert len(f["frames"]) == len(f["uv"]) and f["frames"] == sorted(f["frames"])


def test_meta_and_json(synth):
    _, _, res = synth
    m = res["meta"]
    assert m["width"] == 640 and m["height"] == 540 and m["fps"] == 60.0
    js = B.to_json(res)
    import json
    s = json.dumps(js)                  # JSON-safe (no NaN arrays)
    assert "NaN" not in s
