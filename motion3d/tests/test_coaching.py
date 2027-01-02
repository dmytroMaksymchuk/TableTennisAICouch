import json

import numpy as np

from motion3d import coaching as CO
from motion3d import strokes as ST
from motion3d.uncertainty import metric_uncertainty


def _stroke(i, typ="forehand", **vals):
    base = {"contact_in_front": 0.3, "elbow_angle_contact": 130, "swing_up_angle": 35, "finish_height_ratio": 0.92,
            "t_trunk_peak": -60, "t_pelvis_peak": -90, "chain_lag_pelvis_trunk": 30, "weight_transfer": 0.4,
            "weight_rear_backswing": 0.3, "weight_finish": 0.7, "knee_flexion_backswing": 55, "contact_height_ratio": 0.62,
            "peak_hand_speed": 11.0, "peak_pelvis_angvel": 350, "peak_trunk_angvel": 550, "elbow_angle_finish": 95,
            "stance_width_ratio": 1.8, "free_arm_elevation": 50, "contact_side": 0.5, "contact_height": 1.1}
    base.update(vals)
    return {"id": i, "type": typ, "type_confidence": 0.9, "frames": {"start": 10 * i, "backswing_end": 10 * i + 3, "contact": 10 * i + 5, "end": 10 * i + 8},
            "metrics": {k: {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": "", "value": v,
                            "uncertainty": metric_uncertainty(k, v)} for k, v in base.items()}}


def _result(strokes):
    return {"video": {"fps": 60}, "subject": {"height_m": 1.75}, "strokes": strokes}


def test_clean_player_gets_strengths_not_faults():
    co = CO.coach(_result([_stroke(i) for i in range(1, 9)]), pro=None)
    d = co["by_type"]["forehand"]
    assert d["focus"] == []
    assert len(d["strengths"]) >= 4
    assert d["style"]["label"] == "topspin"


def test_clear_fault_is_prioritised_with_confidence_and_drill():
    ss = [_stroke(i, t_trunk_peak=40, contact_in_front=0.3) for i in range(1, 9)]
    d = CO.coach(_result(ss), pro=None)["by_type"]["forehand"]
    f = d["focus"][0]
    assert f["id"] == "chain_shoulders_late"
    assert f["confidence"] == "medium"  # proxy target: capped at medium even with a large gap
    assert f["drill"] and f["why"] and f["cue"] and f["good"] and "ms" in f["saw"]
    assert len(d["focus"]) <= 3


def test_gap_within_error_is_not_coached():
    # elbow 150 vs band top 145: gap 5 < error 9 -> watch, not focus
    ss = [_stroke(i, elbow_angle_contact=150) for i in range(1, 9)]
    d = CO.coach(_result(ss), pro=None)["by_type"]["forehand"]
    assert all(f["id"] != "elbow_straight" for f in d["focus"] + d["also"])
    assert any(w["id"] == "elbow_straight" for w in d["watch"])


def test_reference_profile_overrides_targets(tmp_path):
    prof = {"label": "Pro X", "forehand": {"elbow_angle_contact": {"primary": {"mean": 100, "sd": 5, "n": 3, "source": "test"}}}}
    p = tmp_path / "p.json"
    p.write_text(json.dumps(prof))
    ref = CO.load_profile(p, "clip:prox")
    t = CO.targets_for(ref, "forehand")["elbow_angle_contact"]
    assert (t.lo, t.hi) == (95, 105)
    ss = [_stroke(i) for i in range(1, 9)]  # elbow 130: far above the pro's 100 +- 5
    d = CO.coach(_result(ss), ref, pro=None)["by_type"]["forehand"]
    assert any(f["id"] == "elbow_straight" for f in d["focus"] + d["also"])
    tips = CO.as_tips(CO.coach(_result(ss), ref, pro=None))
    assert tips and all(t["stroke_ids"] and t["reason"] for t in tips)


def test_worst_stroke_and_quality():
    ss = [_stroke(i) for i in range(1, 9)] + [_stroke(9, peak_hand_speed=5.0, swing_up_angle=3, finish_height_ratio=0.6)]
    d = CO.coach(_result(ss), pro=None)["by_type"]["forehand"]
    assert d["strokes"]["worst"]["id"] == 9
    for s in ss:
        s["metrics"]["backswing_time"] = {"value": 0.3}
        s["metrics"]["forward_swing_time"] = {"value": 0.3}
    ss[0]["metrics"]["forward_swing_time"] = {"value": 0.3}
    valid = np.ones(200, bool)
    ST.stroke_quality(ss, np.full(200, 0.9), valid, 60.0)
    assert all(0 <= s["quality"] <= 1 for s in ss)
    assert ss[-1]["quality"] < ss[1]["quality"] and ss[-1]["quality_notes"]


def test_new_metrics_on_synthetic_swing():
    from motion3d import kinematics as K
    from motion3d import skeleton as S
    fps = 60.0
    t = np.arange(int(3 * fps)) / fps
    P = np.zeros((len(t), S.J, 3))
    I = S.IDX
    pos = {"l_hip": (0.15, 0.9, 0), "r_hip": (-0.15, 0.9, 0), "l_shoulder": (0.2, 1.4, 0), "r_shoulder": (-0.2, 1.4, 0),
           "l_knee": (0.2, 0.5, 0.05), "r_knee": (-0.2, 0.5, 0.05), "l_ankle": (0.4, 0.08, 0), "r_ankle": (-0.4, 0.08, 0),
           "l_elbow": (0.3, 1.15, 0.1), "r_elbow": (-0.35, 1.15, 0.1), "l_wrist": (0.3, 1.0, 0.3), "r_wrist": (-0.4, 1.0, 0.3),
           "nose": (0, 1.6, 0.1), "l_ear": (0.07, 1.6, 0), "r_ear": (-0.07, 1.6, 0)}
    for n, p in pos.items():
        P[:, I[n]] = p
    for n in S.JOINTS:
        if np.allclose(P[:, I[n]], 0):
            P[:, I[n]] = P[:, I[("l" if n.startswith("l") else "r") + "_wrist"]] if "hand" in n else P[:, I["l_ankle" if n.startswith("l") else "r_ankle"]]
    # hand swings forward and up (45 deg) around t = 1.5 s
    ph = np.clip((t - 1.35) / 0.3, 0, 1)
    sm = (1 - np.cos(np.pi * ph)) / 2
    P[:, I["r_hand_mid"]] = np.array([-0.5, 0.9, 0.0]) + sm[:, None] * np.array([0.0, 0.6, 0.6])
    ser, _, P2 = K.series(P, fps, "right", adaptive=False)
    fr = {"start": 60, "backswing_end": 80, "contact": 90, "end": 100}
    m = ST.stroke_metrics(P2, ser, fr, fps, "right", height_m=1.75)
    for k in ST.METRIC_INFO:
        if k not in ("peak_racket_speed", "racket_detected_fraction", "distance_behind_table", "position_across_table", "ball_speed_in", "ball_speed_out", "ready_before_bounce",
                     "racket_face_angle"):
            assert k in m, k
    assert 35 < m["swing_up_angle"] < 55
    assert abs(m["stance_width"] - 0.8) < 0.02
    assert 0 <= m["weight_rear_backswing"] <= 1


def test_coaching_blocked_on_poor_quality():
    from motion3d import coaching
    good = {"quality": {"mean_keypoint_score": 0.8, "valid_fraction": 0.96, "reprojection_px": 5, "bone_length_cv": 0.03},
            "video": {"fps": 60}}
    assert coaching.coaching_blocked(good) is None
    low_fps = {**good, "video": {"fps": 24}}
    assert "24 fps" in coaching.coaching_blocked(low_fps)
    bad_kp = {**good, "quality": {**good["quality"], "mean_keypoint_score": 0.55}}
    assert "keypoints" in coaching.coaching_blocked(bad_kp)
