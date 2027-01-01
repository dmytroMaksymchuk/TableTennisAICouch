"""Turn eval/pros/elite_template_draft.json into the app profile "Published: national-level players".

    .venv/Scripts/python eval/pros/build_national_profile.py

Uses each metric's 'primary' entry (closest to our definition, adult national-level players) with its
citation; band_of_means becomes the range. Entries whose definition does not match ours closely enough to
judge a user by are left out (listed in 'left_out' with the reason), so the coaching engine never scores
against them. Adds only what references/literature.yaml does not already give, but keeps the overlapping
metrics too, so this profile stands on its own.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "eval" / "pros" / "elite_template_draft.json"
OUT = ROOT / "references" / "profiles" / "lit_national.json"

# metric -> reason it is not comparable with our definition
LEAVE_OUT = {
    ("forehand", "pelvis_rotation"): "published value is the pelvis rotation RANGE over the whole stroke (backswing + forward); ours is the forward swing only",
    ("forehand", "forward_path_length"): "published value is the RACKET path, longer than our hand (knuckle) path",
    ("forehand", "peak_pelvis_angvel"): "female juniors; already in the 'elite and advanced' literature profile",
    ("forehand", "peak_trunk_angvel"): "female juniors; already in the 'elite and advanced' literature profile",
    ("backhand", "peak_pelvis_angvel"): "female juniors, SD larger than the mean",
    ("backhand", "peak_trunk_angvel"): "female juniors, SD about half the mean",
}
# extra caveat shown next to the number
NOTES = {
    "contact_height": "Racket-centre height at peak racket speed, not hand height; depends on player height and the incoming ball.",
    "x_factor_max": "Shoulder-hip separation at the end of the backswing: a lower bound on the maximum.",
    "follow_through_time": "Published rounded to 0.1 s, so there is no usable SD.",
    "peak_racket_speed": "Marker on the racket at 100 Hz; our blade-centre tracking at 60 fps reads lower (about ±20%).",
    "peak_hand_accel": "Hand-worn accelerometer (IMU); ours is from video.",
    "elbow_angle_contact": "Converted from elbow flexion (180 - flexion).",
    "elbow_angle_backswing": "Converted from elbow flexion (180 - flexion).",
    "knee_flexion_backswing": "Studies disagree on whether better players bend more; read as a range.",
}


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    stats, left_out, cites = {}, [], set()
    for typ in ("forehand", "backhand"):
        for k, e in (d.get(typ) or {}).items():
            p = e.get("primary") or {}
            if p.get("mean") is None:
                continue
            if (typ, k) in LEAVE_OUT:
                left_out.append({"type": typ, "metric": k, "reason": LEAVE_OUT[(typ, k)], "source": p.get("source", "")})
                continue
            note = "; ".join(x for x in (p.get("level_label", ""), NOTES.get(k, "")) if x)
            stats.setdefault(typ, {})[k] = {
                "mean": p["mean"], "sd": p.get("sd"), "n": p.get("n") or 0,
                "range": e.get("band_of_means"), "source": p.get("source", ""), "note": note, "level": p.get("level"),
                "url": p.get("url"),
            }
            cites.add(p.get("source", "").split("(")[0].split(",")[0].strip())
    prof = {
        "id": "lit:national",
        "label": "Published: national-level players (lab studies)",
        "kind": "literature",
        "source": "Lab motion-capture and IMU studies of national-level / national-team players; citation on each number. "
                  "Built from eval/pros/elite_template_draft.json.",
        "licence": "Numbers quoted from the cited papers with attribution.",
        "note": "No study measured current world top-50 players. Use the spread between studies as the realistic band.",
        "stats": stats,
        "n_strokes": {t: 0 for t in stats},
        "left_out": left_out,
        "motion": {},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(prof, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}: " + ", ".join(f"{t} {len(m)} metrics" for t, m in stats.items()) + f"; left out {len(left_out)}")


if __name__ == "__main__":
    main()
