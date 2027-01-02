"""ROUND6 D1-D4: tips against pro ranges, the 1.5x combined-uncertainty rule, at most 3 tips, no contradictions."""

import json
import math

import pytest

from motion3d import coaching as CO
from motion3d import coaching_pro as P
from motion3d import strokes as ST
from motion3d.uncertainty import metric_uncertainty

BASE = {"contact_in_front": 0.3, "elbow_angle_contact": 135, "swing_up_angle": 35, "finish_height_ratio": 0.93,
        "t_trunk_peak": -60, "t_pelvis_peak": -90, "chain_lag_pelvis_trunk": 30, "weight_transfer": 0.25,
        "weight_rear_backswing": 0.3, "weight_finish": 0.55, "knee_flexion_backswing": 82, "contact_height_ratio": 0.6,
        "peak_hand_speed": 11.0, "peak_pelvis_angvel": 400, "peak_trunk_angvel": 650, "elbow_angle_finish": 115,
        "stance_width_ratio": 2.2, "free_arm_elevation": 50, "forward_swing_time": 0.15, "accel_time_25": 80,
        "recovery_time": 0.4}


def _stroke(i, typ="forehand", **vals):
    m = {**BASE, **vals}
    return {"id": i, "type": typ, "type_confidence": 0.9,
            "frames": {"start": 10 * i, "backswing_end": 10 * i + 3, "contact": 10 * i + 5, "end": 10 * i + 8},
            "metrics": {k: {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": "", "value": v,
                            "uncertainty": metric_uncertainty(k, v)} for k, v in m.items()}}


def _result(ss):
    return {"video": {"fps": 60}, "subject": {"height_m": 1.75}, "strokes": ss}


def _pro(ranges: dict, n=39, u_ref=None, typ="forehand"):
    """Pro dict as coaching_pro.load() returns it; ranges: metric -> (lo, hi)."""
    rs = {}
    for k, (lo, hi) in ranges.items():
        u = u_ref if u_ref is not None else (metric_uncertainty(k, (lo + hi) / 2) or 0) / math.sqrt(2)
        rs[k] = P.ProRange(lo=lo, hi=hi, median=(lo + hi) / 2, n=n, n_players=2, thin=n < P.THIN_N, u_ref=u,
                           players={"A": {"median": lo, "n": n // 2}, "B": {"median": hi, "n": n - n // 2}})
    return {"id": "pro:test", "label": "Test pros", "players": ["A", "B"], "n_strokes": {typ: n}, "excluded": [],
            "ranges": {typ: rs}}


def _tips(co, typ="forehand"):
    d = co["by_type"][typ]
    return d["focus"] + d["also"]


FST_U = metric_uncertainty("forward_swing_time", 0.3)   # 0.055 s, absolute


def _fst_case(gap_over_combined: float, u_ref: float):
    hi = 0.28
    uc = math.hypot(FST_U, u_ref)
    v = hi + gap_over_combined * uc
    co = CO.coach(_result([_stroke(i, forward_swing_time=v) for i in range(1, 9)]),
                  pro=_pro({"forward_swing_time": (0.07, hi)}, u_ref=u_ref))
    return [t for t in _tips(co) if t["metrics"][0]["metric"] == "forward_swing_time"], co


def test_no_tip_when_uncertainty_larger_than_gap():
    tips, co = _fst_case(0.8, 0.03)            # gap smaller than the combined uncertainty
    assert tips == []
    assert any(w["metrics"][0]["metric"] == "forward_swing_time" for w in co["by_type"]["forehand"]["watch"])


def test_tip_threshold_is_1_5x_combined():
    assert _fst_case(1.4, 0.03)[0] == []       # just under 1.5x: no tip
    tips, _ = _fst_case(1.7, 0.03)             # just over: a tip
    assert len(tips) == 1 and tips[0]["tip"]["ratio"] == pytest.approx(1.7, abs=0.05)


def test_reference_uncertainty_is_counted():
    # gap = 1.7x our own error alone, but the pro range has its own error too: combined it is < 1.5x -> no tip
    hi, u_ref = 0.28, 0.04
    v = hi + 1.7 * FST_U
    co = CO.coach(_result([_stroke(i, forward_swing_time=v) for i in range(1, 9)]),
                  pro=_pro({"forward_swing_time": (0.07, hi)}, u_ref=u_ref))
    assert all(t["metrics"][0]["metric"] != "forward_swing_time" for t in _tips(co))


def test_tip_card_has_metric_value_unc_range_reason_drill():
    tips, _ = _fst_case(2.5, 0.02)
    t = tips[0]["tip"]
    assert t["metric"] == "forward_swing_time" and t["ref_kind"] == "pro" and t["ref_n"] == 39
    assert t["you"] > t["ref_hi"] and t["you_unc"] == pytest.approx(FST_U, rel=1e-3)
    assert t["combined_unc"] == pytest.approx(math.hypot(FST_U, 0.02), rel=1e-3)
    assert t["reason"] and "\n" not in t["reason"] and t["drill"]
    assert "±" in t["text"] and "pros" in t["text"]
    assert tips[0]["evidence_level"] == "pro" and tips[0]["metrics"][0]["target_n"] == 39


def test_at_most_three_tips_and_no_contradictions():
    bad = dict(forward_swing_time=0.6, accel_time_25=250, stance_width_ratio=3.6, elbow_angle_contact=175,
               contact_in_front=-0.2, finish_height_ratio=0.6, weight_transfer=-0.1, peak_trunk_angvel=200,
               peak_pelvis_angvel=80, knee_flexion_backswing=30, swing_up_angle=0, elbow_angle_finish=170)
    pro = _pro({"forward_swing_time": (0.07, 0.28), "accel_time_25": (39, 143), "stance_width_ratio": (1.8, 2.7),
                "elbow_angle_contact": (121, 162), "contact_in_front": (0.0, 0.4), "finish_height_ratio": (0.88, 0.99),
                "weight_transfer": (0.19, 0.34), "peak_trunk_angvel": (443, 917), "peak_pelvis_angvel": (164, 789),
                "knee_flexion_backswing": (74, 92), "swing_up_angle": (15, 50), "elbow_angle_finish": (100, 133)})
    co = CO.coach(_result([_stroke(i, **bad) for i in range(1, 9)]), pro=pro)
    tips = _tips(co)
    assert 1 <= len(tips) <= 3
    assert len(CO.as_tips(co)) <= 3
    themes = [t["theme"] for t in tips]
    assert len(set(themes)) == len(themes)
    ids = {t["id"] for t in tips}
    assert not any(pair <= ids for pair in CO.CONFLICTS)
    assert all(t["tip"]["ratio"] > CO.TIP_RATIO for t in tips)


def _cand(cid, theme, direction, metric, score=1.0, area="arm"):
    return {"id": cid, "theme": theme, "direction": direction, "area": area, "confidence": "medium", "score": score,
            "metrics": [{"metric": metric}]}


def test_select_never_keeps_opposite_advice():
    # "turn hips earlier" vs "turn hips later": same theme, opposite ways -> only the stronger one
    f, a = CO._select([_cand("hips_earlier", "hip_timing", "earlier", "t_pelvis_peak", 2.0),
                       _cand("hips_later", "hip_timing", "later", "t_pelvis_peak_b", 1.0, area="rotation")])
    assert [c["id"] for c in f + a] == ["hips_earlier"]
    # known cross-theme conflict
    f, a = CO._select([_cand("contact_late", "contact_distance", "further forward", "contact_in_front", 2.0, "contact"),
                       _cand("elbow_straight", "elbow_contact", "more bent", "elbow_angle_contact", 1.0)])
    assert len(f + a) == 1
    # every built-in check has a theme and a one-line reason
    assert all(c.theme and c.direction and c.reason for c in CO.CHECKS)


def test_thin_pro_range_is_not_a_target():
    pro = _pro({"forward_swing_time": (0.07, 0.28)}, n=6)
    assert "forward_swing_time" not in CO.targets_for(None, "forehand", pro)
    co = CO.coach(_result([_stroke(i, forward_swing_time=0.8) for i in range(1, 9)]), pro=pro)
    assert all(t["metrics"][0]["metric"] != "forward_swing_time" for t in _tips(co))
    assert co["pro_ref"]["by_type"]["forehand"]["metrics"]["forward_swing_time"]["thin"] is True


def test_pro_range_beats_literature_target():
    # built-in elbow target 115-145 flags 165 deg (2.2x); the pro range 121-162 does not (Fan measures 155)
    ss = [_stroke(i, elbow_angle_contact=165) for i in range(1, 9)]
    assert any(t["id"] == "elbow_straight" for t in _tips(CO.coach(_result(ss), pro=None)))
    co = CO.coach(_result(ss), pro=_pro({"elbow_angle_contact": (121, 162)}))
    assert all(t["id"] != "elbow_straight" for t in _tips(co))


def test_build_profile_weights_players_equally_and_marks_thin(tmp_path):
    def job(name, fh_vals, bh_vals):
        ss = [_stroke(i, forward_swing_time=v) for i, v in enumerate(fh_vals)]
        ss += [_stroke(100 + i, typ="backhand", forward_swing_time=v) for i, v in enumerate(bh_vals)]
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps(_result(ss)))
    job("a", [0.1] * 30, [0.2] * 3)
    job("b", [0.3] * 10, [0.2] * 2)
    d = P.build_profile(tmp_path, [{"job": "a", "player": "A", "fps": 60, "note": ""},
                                   {"job": "b", "player": "B", "fps": 60, "note": ""}], "pro:t", "T", "pro")
    fh = d["stats"]["forehand"]["forward_swing_time"]
    assert fh["n"] == 40 and fh["thin"] is False and fh["n_players"] == 2
    assert fh["range"] == [pytest.approx(0.1), pytest.approx(0.3)]   # B's 10 strokes count as much as A's 30
    assert d["stats"]["backhand"]["forward_swing_time"]["thin"] is True   # 5 strokes < 10
    assert fh["u_ref"] == pytest.approx(metric_uncertainty("forward_swing_time", fh["mean"]) / math.sqrt(2), abs=1e-4)


def test_shipped_pro_profile():
    pro = P.load()
    assert pro is not None and set(pro["players"]) == {"Fan Zhendong", "Ma Long"}
    assert pro["n_strokes"]["forehand"] >= 30
    fh = pro["ranges"]["forehand"]
    assert fh["elbow_angle_contact"].hi > 150      # Fan's 155 deg is inside the pro range
    assert {e["job"] for e in pro["excluded"]} == {"20270102T102550-360e6d", "20270101T223626-e2bdde"}
