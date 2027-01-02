"""Pro reference ranges per metric and stroke type, measured by this pipeline on pro footage (ROUND6 D2).

Why: built-in targets come from lab studies with other instruments (IMU, marker mocap). Our single-camera
3D has its own biases (e.g. elbow angle reads ~6° high on the synthetic test, uncertainty.json), and the old
built-in elbow target 115-145° flagged Fan Zhendong (median 155° in our measurement). A target the pros
themselves violate is suspect; measuring pros with the same pipeline cancels most of the shared bias.

Sources (jobs under data/jobs, analysed with this pipeline; the footage is not redistributed, only the numbers):
- 20270101T232722-82f30c  Fan Zhendong, forehand multiball, China NT training centre 2015, 60 fps, cropped to
  the player (TableTennisDaily on YouTube, personal analysis). USED: best fit (reprojection 5.6 px).
- 20270102T102550-360e6d  the same Fan clip, full frame. NOT USED: same strokes (would double count), and worse:
  9 of the forehands were typed backhand and 8 unknown in a forehand-only drill, pelvis speed 2540 deg/s.
- 20270101T233549-f5601d  Ma Long, topspin training, real-time part only, 50 fps (TTFootage on YouTube). USED.
- 20270101T225243-04d3e7  OpenTTGames test_2, right player, 120 fps side-on (CC BY-NC-SA 4.0). Club level,
  not pro: kept as a separate "club" profile, never pooled with the pros.
- 20270101T223626-e2bdde  pro warm-up (Commons clip, CC BY 2.5), 24 fps, handheld zooming camera with cuts.
  NOT USED: below our 30 fps coaching floor, keypoint score 0.59 (< 0.6 "Poor"), the moving camera breaks the
  fixed world frame, identity switches at cuts and the tracked player holds the racket left-handed, so it is
  probably not Fan (eval/pros/RESULTS.md, "Commons training clip").
TT4D broadcast profile (references/profiles/pro_tt4d.json) is not pooled either: 25-30 fps SMPL from a
behind-the-table view, a different 3D method (eval/pros/RESULTS.md section 1).

Range: players weighted equally (each player's strokes share weight 1), pooled 10th-90th percentile of the
per-stroke values. With two players this covers both styles; it is a "what pros do" band, not a norm.
Reference uncertainty `u_ref`: our measurement uncertainty (uncertainty.json) at the pooled median divided by
sqrt(number of players), since the systematic error is per video. "thin": fewer than THIN_N pro strokes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .strokes import METRIC_INFO
from .uncertainty import metric_uncertainty

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / "references" / "profiles"
PRO_FILE = PROFILE_DIR / "pro_video.json"
CLUB_FILE = PROFILE_DIR / "club_openttgames.json"
THIN_N = 10
Q_LO, Q_HI = 0.10, 0.90

PRO_SOURCES = [
    {"job": "20270101T232722-82f30c", "player": "Fan Zhendong", "fps": 60,
     "note": "forehand multiball, China NT training centre 2015, cropped (TableTennisDaily, YouTube)"},
    {"job": "20270101T233549-f5601d", "player": "Ma Long", "fps": 50,
     "note": "topspin training, real-time part (TTFootage, YouTube)"},
]
CLUB_SOURCES = [
    {"job": "20270101T225243-04d3e7", "player": "OpenTTGames test_2 right player", "fps": 120,
     "note": "club-level league match, 120 fps side-on, CC BY-NC-SA 4.0"},
]
EXCLUDED = [
    {"job": "20270102T102550-360e6d", "why": "same Fan clip in full frame: same strokes (no double count) and a worse "
                                             "fit (half the forehands mistyped, pelvis speed 2540 deg/s)"},
    {"job": "20270101T223626-e2bdde", "why": "24 fps handheld zooming camera with cuts, keypoint score 0.59, identity "
                                             "switches; below the 30 fps coaching floor"},
]
# Metrics that are not technique (tracking bookkeeping or match context): no range.
SKIP = {"racket_detected_fraction", "distance_behind_table", "position_across_table", "racket_face_angle",
        "ball_speed_in", "ball_speed_out", "ready_before_bounce"}


@dataclass
class ProRange:
    lo: float
    hi: float
    median: float
    n: int
    n_players: int
    thin: bool
    u_ref: float
    players: dict          # player -> {"median", "n"}


def _weighted_quantile(groups: list[np.ndarray], q: float) -> float:
    x = np.concatenate(groups)
    w = np.concatenate([np.full(len(g), 1.0 / len(g)) for g in groups])
    o = np.argsort(x)
    x, cw = x[o], np.cumsum(w[o])
    cw = (cw - 0.5 * w[o]) / cw[-1]   # midpoint rule, so one player's block does not shift the ends
    return float(np.interp(q, cw, x))


def _stroke_values(result: dict, typ: str, key: str) -> np.ndarray:
    v = [s["metrics"].get(key, {}).get("value") for s in result.get("strokes", []) if s.get("type") == typ]
    return np.array([x for x in v if x is not None and math.isfinite(float(x))], float)


def build_profile(jobs_dir: Path, sources: list[dict], rid: str, label: str, level: str) -> dict:
    """Profile JSON in the clip-reference format (references.load_clip_ref reads it) plus range metadata."""
    results = {}
    for s in sources:
        p = Path(jobs_dir) / s["job"] / "result.json"
        if p.exists():
            results[s["player"]] = json.loads(p.read_text())
    stats: dict[str, dict] = {}
    n_strokes: dict[str, int] = {}
    for typ in ("forehand", "backhand"):
        n_strokes[typ] = int(sum(sum(1 for s in r.get("strokes", []) if s.get("type") == typ) for r in results.values()))
        keys = sorted({k for r in results.values() for s in r.get("strokes", []) if s.get("type") == typ for k in s["metrics"]})
        for k in keys:
            if k in SKIP or k not in METRIC_INFO:
                continue
            groups = {pl: _stroke_values(r, typ, k) for pl, r in results.items()}
            groups = {pl: g for pl, g in groups.items() if len(g)}
            if not groups:
                continue
            gl = list(groups.values())
            n = int(sum(len(g) for g in gl))
            med = _weighted_quantile(gl, 0.5)
            lo, hi = _weighted_quantile(gl, Q_LO), _weighted_quantile(gl, Q_HI)
            u = metric_uncertainty(k, med) or 0.0
            stats.setdefault(typ, {})[k] = {
                "mean": round(med, 4), "sd": None, "range": [round(lo, 4), round(hi, 4)], "n": n,
                "n_players": len(gl), "thin": n < THIN_N, "u_ref": round(u / math.sqrt(len(gl)), 4),
                "per_player": {pl: {"median": round(float(np.median(g)), 4), "n": len(g)} for pl, g in groups.items()},
                "source": label, "note": f"{level}: 10th-90th percentile of {n} strokes, players weighted equally"
                                         + (" (thin: fewer than 10 strokes)" if n < THIN_N else ""),
            }
    return {"id": rid, "label": label, "kind": "profile", "level": level,
            "source": "; ".join(f"{s['player']} ({s['note']}, {s['fps']} fps)" for s in sources if s["player"] in results),
            "licence": "Numbers measured by this app from the listed videos for personal analysis; the footage is not included.",
            "note": "Measured with this app's own single-camera 3D, so its biases are shared with your numbers. "
                    "Range = 10th-90th percentile of all strokes, each player weighted equally; 'thin' = fewer than 10 strokes.",
            "height_m": None, "players": [s["player"] for s in sources if s["player"] in results],
            "jobs": [s["job"] for s in sources if s["player"] in results],
            "excluded": EXCLUDED if level == "pro" else [],
            "stats": stats, "n_strokes": n_strokes, "thin_n": THIN_N}


def suspect_targets(profile: dict, builtin: dict) -> list[dict]:
    """Built-in targets that the pooled pro median (beyond u_ref) or one pro's own median (beyond our
    single-video uncertainty) falls outside of."""
    def outside(m, u, t):
        return (t.lo is not None and m < t.lo - u) or (t.hi is not None and m > t.hi + u)
    out = []
    for typ, ms in builtin.items():
        for k, t in ms.items():
            st = profile.get("stats", {}).get(typ, {}).get(k)
            if not st or st["thin"]:
                continue
            by = [pl for pl, v in st["per_player"].items() if outside(v["median"], metric_uncertainty(k, v["median"]) or 0.0, t)]
            if outside(st["mean"], st["u_ref"], t) or by:
                out.append({"type": typ, "metric": k, "builtin": [t.lo, t.hi], "pro_median": st["mean"], "pro_range": st["range"],
                            "violated_by": by or ["pooled median"], "per_player": st["per_player"]})
    return out


def load(path: Path = PRO_FILE) -> dict | None:
    """The pro profile as {"id", "label", "players", "ranges": {type: {metric: ProRange}}}, or None."""
    path = Path(path)
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    ranges = {typ: {k: ProRange(lo=v["range"][0], hi=v["range"][1], median=v["mean"], n=int(v["n"]),
                                n_players=int(v.get("n_players", 1)), thin=bool(v.get("thin", v["n"] < THIN_N)),
                                u_ref=float(v.get("u_ref", 0.0)), players=v.get("per_player", {}))
                    for k, v in ms.items() if v.get("range")}
              for typ, ms in d.get("stats", {}).items()}
    return {"id": d["id"], "label": d["label"], "players": d.get("players", []), "n_strokes": d.get("n_strokes", {}),
            "excluded": d.get("excluded", []), "ranges": ranges}


def players_text(r: ProRange) -> str:
    return " + ".join(f"{pl} {v['n']}" for pl, v in r.players.items())
