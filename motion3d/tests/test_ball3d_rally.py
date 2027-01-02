"""Whole-rally ball flights (side-on view): batched integrator, piece fit, rally chaining, stroke attach."""
import numpy as np

from motion3d import ball3d as B
from motion3d.table import calib_from_corners


def _side_cal():  # the OpenTTGames test_2 camera (corners tapped on the full frame)
    return calib_from_corners(np.array([[355, 632], [1484, 657], [1337.5, 536], [551, 519]], float), 1920, 1080)


def _shot(spin, p0=(-0.4, 0.6, 0.3), v0=(12.0, 0.9, 1.2)):
    t = np.arange(0, 1.0, 1 / 120)
    P = B._rk_batch(np.array([p0]), np.array([v0]), np.array([spin]), t)[0]
    tb, q = B._first_landing(P, t)
    return t, P, tb, q


def test_rk_batch_matches_scalar_integrator():
    t = np.arange(0, 0.3, 1 / 120)
    v = np.array([10.0, 0.5, 1.0])
    for s in (60.0, -40.0):
        a = B._rk_positions(np.zeros(3), v, s * B._topspin_axis(v), t)
        b = B._rk_batch(np.zeros((1, 3)), v[None], np.array([s]), t)[0]
        assert np.abs(a - b).max() < 1e-6
    # topspin pushes the ball down
    dn = B._rk_batch(np.zeros((2, 3)), np.stack([v, v]), np.array([60.0, -60.0]), t)[:, -1, 2]
    assert dn[0] < dn[1]


def test_fit_piece_with_seen_bounce_recovers_speed_spin_and_spot():
    cal = _side_cal()
    rng = np.random.default_rng(3)
    for spin, v0 in ((50.0, (12.0, 0.9, 1.2)), (-30.0, (6.0, 0.4, 0.6))):   # drive, push
        t, P, tb, q = _shot(spin, v0=v0)
        keep = (t >= 0.04) & (t < tb - 0.004)
        uv = B.project(P[keep], cal) + rng.normal(0, 1.0, (keep.sum(), 2))
        buv = B.project(np.array([[q[0], q[1], B.R_BALL]]), cal)[0]
        r = B.fit_piece(t[keep], uv, cal, bounce_end=(tb, buv))
        true_sp = np.linalg.norm(P[keep][1] - P[keep][0]) * 120
        assert abs(r["speed_start"] - true_sp) / true_sp < 0.04
        assert r["spin_class"] == ("topspin" if spin > 0 else "backspin")
        assert np.hypot(*(np.array(r["bounces"][0]["xy"]) - q[:2])) < 0.06


def test_fit_piece_unseen_bounce_predicts_landing_with_size_cue():
    cal = _side_cal()
    rng = np.random.default_rng(4)
    t, P, tb, q = _shot(40.0)
    keep = (t >= 0.04) & (t < tb - 0.004)
    uv = B.project(P[keep], cal) + rng.normal(0, 1.0, (keep.sum(), 2))
    Zc = P[keep] @ cal.R[2] + cal.t[2]
    r = B.fit_piece(t[keep], uv, cal, lands_on="right", size_depth=Zc * np.exp(rng.normal(0, 0.08, keep.sum())))
    b = [x for x in r["bounces"] if not x["seen"]]
    assert b and abs(b[0]["t"] - tb) * 120 < 2.5 and np.hypot(*(np.array(b[0]["xy"]) - q[:2])) < 0.15


def _flight_dict(fr, uv):
    return {"frames": list(map(float, fr)), "uv": uv.tolist(), "diam_px": [13.0] * len(fr), "rms_px": 1.0, "conf": 0.8}


def test_rally_pieces_labels_bounce_and_hit():
    cal = _side_cal()
    # left player's shot bounces on the right half, then (unseen racket) the right player's return flies back
    t, P, tb, q = _shot(30.0)
    fr = np.round(t * 120).astype(int)
    pre = (t >= 0.03) & (t < tb)
    nb = int(np.ceil(tb * 120))
    # after the bounce: reflect vz (e = 0.9), keep going 0.12 s
    v = (P[nb] - P[nb - 1]) * 120
    Pb = B._rk_batch(np.array([[q[0], q[1], B.R_BALL]]), np.array([[v[0] * 0.8, v[1], -v[2] * 0.9]]), np.array([0.0]),
                     np.arange(0, 0.13, 1 / 120))[0]
    fb = nb + np.arange(len(Pb))
    # return: from the right racket back to the left
    t2 = np.arange(0, 0.35, 1 / 120)
    Pr = B._rk_batch(np.array([Pb[-1] + [0.1, 0, 0.05]]), np.array([[-11.0, -0.5, 1.5]]), np.array([30.0]), t2)[0]
    fr_r = fb[-1] + 8 + np.arange(len(t2))
    flights = [_flight_dict(fr[pre], B.project(P[pre], cal)), _flight_dict(fb[1:], B.project(Pb[1:], cal)),
               _flight_dict(fr_r, B.project(Pr, cal))]
    res = {"meta": {"fps": 120.0, "d0_px": 13.0}, "flights": flights}
    pcs = B.rally_pieces(res, 120.0)
    assert len(pcs) == 3
    assert pcs[0]["end"]["type"] == "bounce" and pcs[1]["start"]["type"] == "bounce"
    assert abs(pcs[0]["end"]["frame"] - tb * 120) < 1.5
    assert pcs[1]["end"]["type"] == "hit" and pcs[2]["start"]["type"] == "hit"
    assert pcs[0]["dir"] == pcs[1]["dir"] == -pcs[2]["dir"]


def test_attach_rally_to_strokes():
    def piece(s, e, x0, x1, sp0, sp1, spin="topspin"):
        return {"fitted": True, "start_frame": s, "end_frame": e, "speed_start": sp0, "speed_end": sp1,
                "spin_class": spin, "positions_table": [[x0, 0.5, 0.3], [x1, 0.6, 0.1]]}
    rf = {"pieces": [piece(100, 140, 0.0, 2.6, 12.0, 9.5), piece(152, 190, 3.0, 0.3, 11.0, 8.0)],
          "bounces": [{"frame": 135.0, "half": "right", "on_table": True}]}
    strokes = [{"frames": {"contact": 148}}, {"frames": {"contact": 400}}]
    n = B.attach_rally_to_strokes(rf, strokes, "right", 120.0)
    assert n == 2
    assert strokes[0]["ball"]["in"]["speed"] == 9.5 and strokes[0]["ball"]["in"]["bounce_frame"] == 135.0
    assert strokes[0]["ball"]["out"]["speed"] == 11.0
    assert "ball" not in strokes[1]
    assert B.is_side_on(_side_cal())
