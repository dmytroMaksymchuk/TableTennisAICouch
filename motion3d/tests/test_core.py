import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from motion3d import kinematics as K
from motion3d import skeleton as S
from motion3d import strokes as ST
from motion3d.compare import compare, load_rules
from motion3d.fit import fill_gaps, fix_left_right
from motion3d.references import literature_refs

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "work" / "6730"


def test_skeleton_consistent():
    assert len(S.JOINTS) == len(S.WB_INDEX) == S.J == 25
    assert all(0 <= a < S.J and 0 <= b < S.J for a, b in S.BONE_PAIRS)
    assert len(S.symmetric_pairs()) >= 10


def test_fill_gaps_and_lr_swap():
    x = np.arange(10, dtype=float)[:, None].repeat(2, 1)
    v = np.ones(10, bool); v[3:5] = False
    y, nv = fill_gaps(x, v, max_gap=3)
    assert nv.all() and np.allclose(y[:, 0], np.arange(10))
    kp = np.zeros((3, S.J, 2)); kp[:, [S.IDX["l_" + p] for p in ["shoulder", "elbow", "wrist"]], 0] = 100
    kp2 = kp.copy()
    li = [S.IDX["l_" + p] for p in ["shoulder", "elbow", "wrist", "hand_index", "hand_mid", "hand_pinky"]]
    ri = [S.IDX["r_" + p] for p in ["shoulder", "elbow", "wrist", "hand_index", "hand_mid", "hand_pinky"]]
    kp2[1, li], kp2[1, ri] = kp[1, ri], kp[1, li]
    fixed, _, n = fix_left_right(kp2, np.ones((3, S.J)), np.ones(3, bool))
    assert n >= 1 and np.allclose(fixed, kp)


def test_lowpass_keeps_slow_signal():
    t = np.arange(600) / 60
    x = np.sin(2 * np.pi * 2 * t)
    y = K.lowpass(x[:, None], 60, 12)[:, 0]
    assert np.max(np.abs(y[60:-60] - x[60:-60])) < 0.02


def test_synthetic_swings_detected():
    fps = 60.0
    t = np.arange(int(6 * fps)) / fps
    P = np.zeros((len(t), S.J, 3)); P[:, :, 1] = 1.0
    for n, x in (("l_hip", 0.15), ("r_hip", -0.15), ("l_shoulder", 0.2), ("r_shoulder", -0.2)):
        P[:, S.IDX[n], 0] = x
    hand = S.IDX["r_hand_mid"]
    # three forward swings: hand moves forward (+z) and across (+x) fast, returns slowly
    for c in (1.5, 3.0, 4.5):
        ph = np.clip((t - (c - 0.15)) / 0.3, 0, 1)
        P[:, hand, 2] += 0.8 * (np.sin(np.pi * (ph - 0.5)) + 1) / 2
    sp = np.linalg.norm(np.gradient(P[:, hand], 1 / fps, axis=0), axis=-1)
    v = np.gradient(P[:, hand], 1 / fps, axis=0)
    found = ST.find_strokes(sp, fps, np.ones(len(t), bool), hand_vel=v)
    assert len(found) == 3
    assert [round(f["contact"] / fps, 1) for f in found] == [1.5, 3.0, 4.5]


def test_rules_and_literature_load():
    rules = load_rules()
    assert all({"id", "title", "message", "reason", "when"} <= set(r) for r in rules)
    refs = literature_refs()
    assert refs and all(r.stats for r in refs)


@pytest.mark.skipif(not (REAL / "result.json").exists(), reason="real clip not processed")
def test_real_clip_compare(tmp_path):
    res = json.loads((REAL / "result.json").read_text())
    assert res["summary"]["n_strokes"] >= 15
    fh = res["summary"]["by_type"]["forehand"]
    assert fh["n"] >= 15
    assert 5 < fh["metrics"]["peak_hand_speed"]["mean"] < 25
    c = compare(res, literature_refs()[0], REAL)
    assert c["by_type"]["forehand"]
    for t in c["tips"]:
        assert t["reason"] and t["evidence"] and t["stroke_ids"]
    assert "you_mean" in c and c["you_mean"]["forehand"]["pose3d"]


@pytest.mark.skipif(not (REAL / "result.json").exists(), reason="real clip not processed")
def test_api_roundtrip(tmp_path):
    from fastapi.testclient import TestClient

    from motion3d.api import create_app
    data = tmp_path / "data"
    jd = data / "jobs" / "job1"
    jd.mkdir(parents=True)
    for f in ("result.json", "canonical.npz"):
        shutil.copy(REAL / f, jd / f)
    (jd / "job.json").write_text(json.dumps({"id": "job1", "label": "x", "created": "2026-12-29T10:00:00", "status": "done",
                                             "stage": "Done", "progress": 1.0, "height_m": 1.8, "handedness": "auto"}))
    c = TestClient(create_app(data, start_worker=False))
    assert c.get("/api/jobs").json()[0]["id"] == "job1"
    assert c.get("/api/jobs/job1/result").status_code == 200
    refs = c.get("/api/references").json()
    assert any(r["kind"] == "literature" for r in refs)
    r = c.post("/api/jobs/job1/reference", json={"label": "Me, Dec"}).json()
    assert r["id"] == "clip:job1" and r["has_motion"]
    cmp = c.get("/api/jobs/job1/compare", params={"ref": "clip:job1"}).json()
    assert cmp["ghost"]["forehand"]["pose3d"] and cmp["by_type"]["forehand"]
    # identical clip: nothing should be flagged against itself
    assert all(row["verdict"] in ("within", "unclear") for row in cmp["by_type"]["forehand"])
    assert c.get("/api/jobs/../../etc/compare", params={"ref": "x"}).status_code == 404
    assert c.delete("/api/references/clip:job1").json()["ok"]


def test_racket_lift_geometry():
    """The lifted racket head lies on the camera ray through the detection, at distance L from the wrist."""
    from motion3d import racket as RK
    f, W, H, L = 1000.0, 1920, 1080, 0.22
    Wc = np.array([[0.1, 0.0, 3.0]] * 5)
    Ec = Wc - np.array([0.0, 0.0, 0.25])          # forearm pointing away from the camera
    true = Wc + L * np.array([0.6, 0.0, 0.8])
    uv = RK.project(true[:, None], f, W, H)[:, 0]
    X, amb = RK.lift(uv, Wc, Ec, L, f, W, H)
    assert np.allclose(np.linalg.norm(X - Wc, axis=1), L, atol=1e-6)
    assert np.allclose(RK.project(X[:, None], f, W, H)[:, 0], uv, atol=1e-6)
    assert np.allclose(X, true, atol=1e-6)        # forearm prior picks the far root here


def test_depth_sources_map_to_known_lifter_checkpoints():
    from motion3d import fit as FT
    from motion3d import lifter

    assert FT.DEPTH_SOURCES["motionbert"] == ["ft_h36m"] and FT.DEPTH_SOURCES["rtmw3d"] == []
    for v in FT.DEPTH_SOURCES.values():
        assert set(v) <= set(lifter.VARIANTS)
