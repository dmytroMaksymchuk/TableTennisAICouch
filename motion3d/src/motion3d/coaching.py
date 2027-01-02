"""Coaching engine: turn a result (+ optional reference profile) into prioritised, honest coaching.

What it produces (SCHEMA.md, `Coaching`):
- focus: the top 2-3 things to work on. Each says what we saw (numbers, which strokes), why it matters
  (mechanism), how sure we are given measurement error, a drill and a "what good looks like" cue.
- strengths: what is already good (inside the target band, by more than the measurement error where possible).
- watch: gaps we noticed but cannot separate from measurement error (not coached on).
- strokes: best / worst stroke and a short note per stroke.
- style: what kind of stroke this looks like (drive / topspin / loop vs backspin), from the swing path.

Targets (later wins): built-in TARGETS below (published values or coach heuristics, each marked) < a literature
reference < the pro ranges (coaching_pro.py: Fan Zhendong + Ma Long measured by this app, non-thin metrics only)
< a clip reference the user made from a job. Measuring pros with our own pipeline cancels most of our bias; the
built-in targets the pros violate are listed in references/profiles/pro_video.json ("suspect_builtin_targets",
e.g. elbow at contact 115-145° vs Fan's 155°, knee bend 40-67° vs both pros' ~84°).

Tip rule (ROUND6 D1-D3; do not coach on noise): gap = distance from your median to the nearest edge of the
target range; combined = sqrt(u² + u_ref²), u = our measurement uncertainty for that metric (uncertainty.json,
one SD, systematic, so not divided by sqrt(n)), u_ref = the reference's own (pro ranges: u / sqrt(n players);
published numbers: 0). ratio = gap / combined.
- ratio <= 1.5        -> no tip (goes to `watch` if ratio > 0.5)
- 1.5 < ratio <= 2    -> low (medium if >= 80 % of strokes are outside the range)
- ratio > 2           -> medium; high only when the target is measured (pro / published / clip)
Heuristic or proxy targets are capped at medium. At most MAX_TIPS = 3 tips, no two on one theme (opposite =
contradiction, same way = repeat) or in CONFLICTS.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import coaching_pro
from .strokes import METRIC_INFO, consistency
from .uncertainty import metric_uncertainty

# ---------------------------------------------------------------- targets

@dataclass
class Target:
    lo: float | None
    hi: float | None
    kind: str            # "measured" | "heuristic" | "proxy" (other sport) | "reference" (chosen profile) | "pro" (pro range)
    source: str
    note: str = ""
    ideal: float | None = None
    n: int | None = None           # pro strokes behind a "pro" range
    thin: bool = False             # fewer than coaching_pro.THIN_N pro strokes
    u_ref: float = 0.0             # uncertainty of the target edges (pro ranges are measured with our own error)

    def text(self, unit: str) -> str:
        if self.lo is not None and self.hi is not None:
            return f"{fmt(self.lo, unit, False)}–{fmt(self.hi, unit)}"
        if self.lo is not None:
            return f"at least {fmt(self.lo, unit)}"
        return f"at most {fmt(self.hi, unit)}"


SRC = {
    "BW18": "Bańkosz & Winiarski 2018, J Sports Sci Med 17:330 (10 elite junior players, IMU)",
    "BW20a": "Bańkosz & Winiarski 2020, Appl Bionics Biomech 8413948 (7 national-team men, IMU)",
    "BWL20": "Bańkosz, Winiarski & Malagoli Lanzoni 2020, IJERPH 17:5742 (12 national-level players)",
    "B26": "Bańkosz et al. 2026, Appl Sci 16:5345 (plantar pressure, elite vs sub-elite)",
    "IK09": "Iino & Kojima 2009, J Sports Sci 27:1311 (9 advanced vs 8 intermediate)",
    "ML21": "Malagoli Lanzoni et al. 2021, Appl Sci 11:5178 (10 top-200 players)",
    "X20": "Xia et al. 2020, J Sports Sci Med 19:637 (27 national-level players)",
    "Mao23": "Mao et al. 2023, Appl Sci 13:8119 (8 national-level players)",
    "W21": "Winiarski, Malagoli Lanzoni & Bańkosz 2021, Symmetry 13:2054 (free arm, 12 players)",
    "L10": "Landlinger et al. 2010, J Sports Sci Med 9:643 (tennis forehand, elite)",
    "He21": "He et al. 2021, PeerJ 9:e10841 (elite vs medium players)",
    "COACH": "Coaching consensus (ITTF / Table Tennis England / USATT coaching material)",
}

# Built-in targets for a right- or left-handed forehand topspin in a regular rally (values are in our
# metric definitions; conversions noted). Backhand has fewer published numbers.
# SUSPECT (round 6): the forehand targets for t_trunk_peak, peak_pelvis_angvel, peak_trunk_angvel,
# knee_flexion_backswing, elbow_angle_contact, contact_in_front, contact_height_ratio and weight_finish are violated
# by Fan Zhendong and/or Ma Long measured with this app (eval/pros/build_pro_ranges.py ->
# references/profiles/pro_video.json "suspect_builtin_targets"); the pro ranges replace them whenever they load.
# They stay here only as the fallback without pro data (and for backhands, where we have no pro strokes yet).
TARGETS: dict[str, dict[str, Target]] = {
    "forehand": {
        "t_pelvis_peak": Target(-150, -50, "proxy", SRC["L10"],
                                "Tennis forehand: hips fastest ~75-93 ms before impact; our times are relative to peak hand speed, ~25 ms after ball contact."),
        "t_trunk_peak": Target(-120, -25, "proxy", SRC["L10"],
                               "Tennis forehand: shoulders fastest ~57-75 ms before impact (after the hips, before the arm). No table-tennis timing study found."),
        "chain_lag_pelvis_trunk": Target(0, 50, "proxy", SRC["L10"], "Hips peak ~15-20 ms before the shoulders in elite tennis forehands."),
        "trunk_pelvis_speed_ratio": Target(1.3, None, "measured", SRC["BW18"], "Shoulder-girdle peak ~1.5x the hip peak in elite forehand topspin."),
        "peak_pelvis_angvel": Target(250, 500, "measured", SRC["BW18"], "Means 312-392 deg/s (SD 95-145)."),
        "peak_trunk_angvel": Target(420, 700, "measured", SRC["BW18"], "Means 513-579 deg/s."),
        "knee_flexion_backswing": Target(40, 67, "measured", SRC["BW20a"] + "; " + SRC["BWL20"],
                                         "52-58 deg at end of backswing (BW20a), 67 +- 10 at max acceleration (BWL20). Studies disagree on whether better players bend more."),
        "ready_knee_flexion": Target(30, 60, "measured", SRC["BW20a"], "41-43 deg in the ready position."),
        "elbow_angle_contact": Target(115, 145, "measured", SRC["BW20a"] + "; " + SRC["X20"],
                                      "Elbow flexion 44-59 deg at contact = elbow angle ~121-136 deg (180 = straight)."),
        "contact_in_front": Target(0.15, None, "heuristic", SRC["COACH"], "Contact clearly in front of the body."),
        "contact_height_ratio": Target(0.52, 0.70, "measured", SRC["ML21"],
                                       "Racket centre at contact at 61 % of body height (1.08 m); our hand sits ~0-10 cm above the racket centre."),
        "swing_up_angle": Target(25, 50, "measured", SRC["Mao23"],
                                 "Racket path at impact ~36 deg up against topspin, ~55 deg against backspin (from the published velocity components)."),
        "finish_height_ratio": Target(0.80, 1.05, "measured", SRC["ML21"],
                                      "Racket highest point in the follow-through at 92 % of body height (hand a little lower)."),
        "weight_transfer": Target(0.3, None, "heuristic", SRC["COACH"] + "; " + SRC["B26"],
                                  "Coaches: ~70/30 on the rear leg at end of backswing to ~30/70 at the finish. Sub-elite players stay on the rear foot in the follow-through (B26)."),
        "weight_finish": Target(0.6, None, "heuristic", SRC["COACH"] + "; " + SRC["B26"], "Finish with most weight over the front foot."),
        "stance_width_ratio": Target(1.3, 2.4, "heuristic", SRC["COACH"],
                                     "Feet a bit wider than the shoulders (ankle centres ~1.3-2.4x the shoulder-joint width)."),
        "free_arm_elevation": Target(30, 100, "measured", SRC["W21"],
                                     "Free shoulder ~40 deg abducted and ~30 deg flexed during the stroke (read from graphs)."),
        "recovery_time": Target(None, 0.6, "measured", SRC["BW20a"], "Return to ready ~0.4 s (CV 26 %); definitions differ."),
        "elbow_angle_finish": Target(75, 125, "measured", SRC["BW20a"], "Elbow flexion ~87 deg at the end of the forward swing = elbow angle ~93 deg."),
        "accel_time_25": Target(None, 113, "measured", SRC["IK09"],
                                "Racket from 25 % of impact speed to impact: 94 ms (advanced) vs 113 ms (intermediate). Ours is the hand, filtered, so it reads longer."),
    },
    "backhand": {
        "elbow_angle_contact": Target(100, 150, "heuristic", SRC["COACH"]),
        "contact_in_front": Target(0.15, None, "heuristic", SRC["COACH"]),
        "knee_flexion_backswing": Target(30, 70, "heuristic", SRC["COACH"]),
        "swing_up_angle": Target(15, 50, "heuristic", SRC["COACH"]),
        "recovery_time": Target(None, 0.6, "heuristic", SRC["COACH"]),
    },
}

# Racket speed bands (context only; ours is a colour-tracked blade at ~±20 %).
RACKET_LEVELS = [
    (12.0, "recreational"),
    (14.5, "club / sub-elite (lab studies: 13-14 m/s)"),
    (17.0, "elite (lab studies: 14.5-16 m/s)"),
    (99.0, "advanced men (lab studies: 18-20 m/s)"),
]


# ---------------------------------------------------------------- checks (faults and their coaching text)

@dataclass
class Check:
    id: str
    area: str                      # legs | rotation | arm | contact | follow_through | balance | free_arm | recovery | consistency
    metric: str
    weight: float                  # how much it matters for this player's stroke (1 = most)
    side: str                      # "low" fault when below band, "high" fault when above
    title: str
    why: str
    fix: str
    drill: str
    cue: str
    good: str                      # what good looks like (filled with target text)
    support: list[str] = field(default_factory=list)   # other metrics to quote as evidence
    types: tuple[str, ...] = ("forehand",)
    max_conf: str = "high"           # cap (e.g. when our quantity differs from the published one)
    theme: str = ""                  # what the advice changes; two tips on one theme must not point opposite ways
    direction: str = ""              # which way this tip moves the theme ("earlier", "narrower", ...)
    reason: str = ""                 # one-line reason for the tip card


CHECKS: list[Check] = [
    Check("chain_shoulders_late", "rotation", "t_trunk_peak", 1.0, "high",
          "Turn the shoulders before the arm, not after",
          "Speed is built from the ground up: legs and hips, then trunk, then arm (the kinetic chain). When the shoulders "
          "reach their fastest turn only at or after contact, the arm has already done the work on its own, so the "
          "racket gets less speed from the body and the stroke is harder to repeat.",
          "Start the forward swing with the hip and shoulder turn and let the arm come through last, like the end of a whip.",
          "Shadow forehands in slow motion saying 'hips - shoulders - arm'; then multiball at 50 % pace keeping that order, "
          "speeding up only when the order stays.",
          "Chest turns towards the target first; the racket arrives last.",
          "Hips fastest first, then the shoulders about 25-120 ms before the hand reaches full speed, then the arm (target for shoulder peak timing: {target}).",
          support=["t_pelvis_peak", "chain_lag_pelvis_trunk"]),
    Check("chain_hips_weak", "rotation", "peak_pelvis_angvel", 0.8, "low",
          "Drive the stroke with a faster hip turn",
          "Faster hip rotation gives every later segment more to build on; advanced players get more of their racket "
          "speed from lower-trunk rotation than intermediate players (Iino & Kojima 2009).",
          "Push off the playing-side leg and turn the hips towards the ball as the forward swing starts.",
          "Racket hand on the chest: practise only the leg push and hip turn; then add the arm.",
          "Belt buckle turns to face the ball's direction before the arm swings.",
          "Peak hip turn speed {target}."),
    Check("chain_trunk_weak", "rotation", "peak_trunk_angvel", 0.8, "low",
          "Turn the shoulders faster through the ball",
          "Trunk rotation is one of the largest contributors to racket speed in the forehand; an arm-only swing is slower "
          "and loads the shoulder.",
          "Let the shoulders rotate hard towards the target in the forward swing.",
          "Multiball forehands finishing with the chest facing the target, racket in front of the forehead.",
          "Finish with the chest facing where the ball went.",
          "Peak shoulder-line speed {target}."),
    Check("accel_late", "arm", "accel_time_25", 0.5, "high",
          "Accelerate later and sharper",
          "The clearest difference between advanced and intermediate players in the lab was not the final racket speed "
          "but how quickly it was reached just before impact. A long, even swing gives less spin and more time for the "
          "racket angle to drift.",
          "Keep the start of the forward swing relaxed, then snap the last part into the ball.",
          "Topspin against backspin multiball thinking 'slow, slow, FAST'; listen for a sharp brush sound.",
          "Relaxed start, whip at the end.",
          "Hand from a quarter of its contact speed to contact in {target}.",
          support=["forward_swing_time"], max_conf="low"),
    Check("swing_long", "arm", "forward_swing_time", 0.7, "high",
          "Make the forward swing shorter and sharper",
          "In our own measurements of Fan Zhendong and Ma Long the forward swing (end of the backswing to contact) takes "
          "about 0.07-0.28 s, and lab studies of national-level players report ~0.11 s (eval/pros/RESULTS.md). A long "
          "forward swing is usually a slow, even push: the speed comes late and from the arm, and it eats the time you "
          "need for the next ball. (The pro clips are fast training balls; if your drill ball was slow, part of the gap "
          "is the ball, not you.)",
          "Keep the backswing, then make the forward swing one short, fast move into the ball.",
          "Multiball at a steady pace: hold the end of the backswing until the ball bounces, then one short, fast swing; "
          "say 'bounce - hit'. 3 x 20 balls.",
          "Wait, then snap.",
          "Forward swing {target}.",
          support=["accel_time_25"]),
    Check("weight_stays_back", "balance", "weight_transfer", 0.9, "low",
          "Move your weight from the back leg to the front leg",
          "The legs start the chain. Elite players load the front foot strongly during the hit, while sub-elite players "
          "stay on the back foot in the follow-through (Bańkosz et al. 2026). Moving the body's mass into the ball adds "
          "speed without more arm effort and brings you back into position.",
          "Sit on the playing-side leg at the end of the backswing, then push off it so you finish over the front foot.",
          "Shadow strokes with checkpoints: hold 70/30 on the back leg, swing, hold the finish 1 s with ~70 % on the front "
          "foot. Then the same in a slow forehand-to-forehand rally.",
          "Back knee loaded, finish on the front foot's ball.",
          "Centre of mass moves by {target} of the stance width towards the front foot (about 70/30 to 30/70).",
          support=["weight_rear_backswing", "weight_finish", "stance_width_ratio"]),
    Check("stance_too_wide", "balance", "stance_width_ratio", 0.4, "high",
          "Narrow your stance a little",
          "A very wide stance makes it hard to move the weight from one leg to the other and slows the first step to the next ball.",
          "Stand with the feet a little wider than the shoulders, not much more.",
          "Falkenberg footwork drill with a slightly narrower base, staying on the balls of the feet.",
          "Feet about one and a half shoulder widths apart.",
          "Ankles {target} shoulder widths apart."),
    Check("stance_too_narrow", "balance", "stance_width_ratio", 0.5, "low",
          "Widen your stance",
          "A narrow base gives little to push against, so the legs cannot start the stroke and balance suffers.",
          "Set the feet wider than the shoulders with the playing-side foot a little back.",
          "Shadow play from a wide base, checking the stance between strokes.",
          "Stable, wide base; you could be pushed and not wobble.",
          "Ankles {target} shoulder widths apart."),
    Check("legs_straight", "legs", "knee_flexion_backswing", 0.7, "low",
          "Bend the knees more in the backswing",
          "A loaded, bent leg lets you push off and turn the hips; standing tall leaves the arm to make the speed.",
          "Sit into the playing-side leg as the racket goes back.",
          "Mirror shadow strokes, pausing at the end of the backswing to check the knee bend.",
          "Thighs working; head stays level through the stroke.",
          "Knee bend {target} at the end of the backswing."),
    Check("contact_late", "contact", "contact_in_front", 1.0, "low",
          "Meet the ball further in front of you",
          "Contact in front lets the body rotation finish into the ball and keeps the racket angle under control; late "
          "contact beside the body turns the stroke into an arm swing.",
          "Move your feet earlier so the ball arrives in front of your front hip.",
          "Slow regular balls: focus only on the contact point; film side-on to check.",
          "Contact in front of the body, where you can see ball and racket together.",
          "Hand in front of the hips at contact by {target}."),
    Check("elbow_straight", "arm", "elbow_angle_contact", 0.6, "high",
          "Keep a bend in the elbow at contact",
          "A straight arm usually means the ball is too far away or the swing is a long sweep: slower to recover and harder to control.",
          "Meet the ball with the elbow bent, roughly an open L, and move to the ball instead of reaching.",
          "Footwork drill: small adjusting steps before each forehand so contact happens at a comfortable distance.",
          "Elbow bent about 120-135 degrees, a fist or two away from the body.",
          "Elbow angle {target} at contact."),
    Check("elbow_cramped", "arm", "elbow_angle_contact", 0.5, "low",
          "Give yourself more room at contact",
          "A very closed elbow at contact often means the ball got too close to the body; it cramps the swing and lowers racket speed.",
          "Take a small step away from the ball so the arm can open into the stroke.",
          "A regular drill with a small side step before each forehand.",
          "Arm relaxed and slightly open at contact.",
          "Elbow angle {target} at contact."),
    Check("path_flat", "follow_through", "swing_up_angle", 0.6, "low",
          "Swing more upward through the ball",
          "Topspin comes from brushing the ball with an upward path; a flat path gives less spin and less margin over the net.",
          "Start the racket lower and swing forward-and-up, finishing high.",
          "Multiball topspin against backspin; aim the ball high over the net with heavy spin.",
          "Racket travels up about as much as forward at contact against backspin, less against topspin.",
          "Path {target} upwards at contact."),
    Check("finish_low", "follow_through", "finish_height_ratio", 0.6, "low",
          "Finish the stroke higher",
          "A low finish usually means the stroke stopped early or went too flat; elite forehand topspins finish with the racket at about forehead height.",
          "Let the racket finish in front of your forehead.",
          "Freeze-the-finish drill: hold the end of each stroke for a second and check the racket is at forehead height.",
          "Racket ends near the forehead, elbow about 90 degrees.",
          "Highest hand point {target} of your height."),
    Check("finish_arm_straight", "follow_through", "elbow_angle_finish", 0.5, "high",
          "Close the elbow in the follow-through",
          "In elite forehand topspins the elbow closes to about 90 degrees at the finish (racket in front of the forehead). "
          "An arm that stays long pushes the ball forward instead of brushing it and is slow to bring back.",
          "Let the forearm fold up towards the forehead after contact instead of reaching towards the target.",
          "Freeze-the-finish drill: hold each finish 1 s and check the 90/90 position (upper arm and elbow both about 90 degrees).",
          "Salute finish: racket in front of the forehead.",
          "Elbow angle {target} at the finish."),
    Check("free_arm_idle", "free_arm", "free_arm_elevation", 0.4, "low",
          "Use the free arm",
          "The free arm balances the body and helps the trunk rotate; a hanging free arm limits the turn and hurts balance.",
          "Lift the free arm in front of you in the backswing and pull it in towards the body as you swing.",
          "Shadow play with a free-arm 'pull': free elbow pulls back as the racket arm swings.",
          "Free arm up and in front, moving in time with the racket arm.",
          "Free arm lifted {target} from the body."),
    Check("slow_recovery", "recovery", "recovery_time", 0.4, "high",
          "Recover faster to the ready position",
          "The next ball arrives about 1-1.5 s after the last one; a slow return leaves you late for it.",
          "After the finish, relax the arm straight back to the ready position in front of the body.",
          "Regular two-point forehand drill (corner and middle) at a fast rhythm.",
          "Racket back in front of the body right after the finish.",
          "Back in front of the body in {target}."),
]
for _typ in ("backhand",):
    for _c in list(CHECKS):
        if _c.id in ("contact_late", "legs_straight") and _typ not in _c.types:
            _c.types = _c.types + (_typ,)

# Theme, direction and one-line reason per check (the tip card; contradiction guard in _select).
TIP_META: dict[str, tuple[str, str, str]] = {
    "chain_shoulders_late": ("shoulder_timing", "earlier", "Pros' shoulders peak before the hand reaches full speed; late shoulders leave the arm to make the speed."),
    "chain_hips_weak": ("hip_speed", "faster", "The hip turn feeds every later segment; a slow hip turn caps racket speed."),
    "chain_trunk_weak": ("trunk_speed", "faster", "Trunk rotation is one of the biggest sources of racket speed; an arm-only swing is slower."),
    "accel_late": ("swing_tempo", "shorter", "Pros reach contact speed in a short, late burst; a long, even acceleration gives less spin."),
    "swing_long": ("swing_tempo", "shorter", "Pros' forward swing is short and fast; a long one is slow, arm-driven and leaves you late for the next ball."),
    "weight_stays_back": ("weight_shift", "more", "Moving your mass onto the front foot adds speed without more arm effort."),
    "stance_too_wide": ("stance_width", "narrower", "A very wide stance slows the weight shift and the first step to the next ball."),
    "stance_too_narrow": ("stance_width", "wider", "A narrow base gives the legs nothing to push against."),
    "legs_straight": ("knee_bend", "more", "Bent legs let you push off and turn the hips."),
    "contact_late": ("contact_distance", "further forward", "Contact in front lets the body rotation finish into the ball."),
    "elbow_straight": ("elbow_contact", "more bent", "A straight arm at contact usually means reaching: slower to recover and harder to control."),
    "elbow_cramped": ("elbow_contact", "more open", "A very closed elbow means the ball got too close and cramps the swing."),
    "path_flat": ("swing_path", "steeper", "Topspin needs an upward brush; a flat path gives less spin and less net margin."),
    "finish_low": ("finish_height", "higher", "A low finish usually means the stroke was cut short."),
    "finish_arm_straight": ("elbow_finish", "more bent", "A long arm at the finish pushes the ball instead of brushing it and is slow to bring back."),
    "free_arm_idle": ("free_arm", "more", "The free arm balances the body and helps the trunk turn."),
    "slow_recovery": ("recovery", "faster", "A slow return to ready leaves you late for the next ball."),
}
for _c in CHECKS:
    _c.theme, _c.direction, _c.reason = TIP_META.get(_c.id, (_c.metric, _c.side, ""))
# Pairs of tips that pull against each other even though they are on different themes.
CONFLICTS = {frozenset(("contact_late", "elbow_straight")),   # "reach further in front" vs "don't reach"
             frozenset(("contact_late", "elbow_cramped"))}    # both move the contact point; one at a time
TIP_RATIO = 1.5   # ROUND6 D1: a tip only when the gap is larger than 1.5x the combined uncertainty
WATCH_RATIO = 0.5
MAX_TIPS = 3      # ROUND6 D3

AREA_LABEL = {"rotation": "Body rotation", "arm": "Arm", "contact": "Contact point", "follow_through": "Swing path & finish",
              "balance": "Legs & weight", "legs": "Legs & weight", "free_arm": "Free arm", "recovery": "Recovery",
              "consistency": "Consistency", "speed": "Racket speed"}

DEEPER_OK = {"knee_flexion_backswing"}  # above the band is not a fault (more knee bend than lab players)

# Strength wording: metric -> (title, short why)
STRENGTH_TEXT: dict[str, tuple[str, str]] = {
    "contact_in_front": ("You meet the ball in front of the body", "That is where the body rotation can finish into the ball."),
    "elbow_angle_contact": ("Good elbow angle at contact", "Close enough to control, open enough for speed (like national-level players)."),
    "swing_up_angle": ("Good upward swing path", "The path matches a topspin stroke against a topspin ball."),
    "finish_height_ratio": ("High, complete follow-through", "You finish at forehead height like elite players, so the stroke is not cut short."),
    "knee_flexion_backswing": ("Low, loaded stance", "Bent knees in the backswing give the legs something to push with."),
    "ready_knee_flexion": ("Good ready position", "Knees bent before the stroke starts, as in elite players."),
    "free_arm_elevation": ("Active free arm", "The free arm is up and working, which helps balance and rotation."),
    "peak_trunk_angvel": ("Strong shoulder rotation", "Your shoulder-line turn speed is in the range measured in elite players."),
    "peak_pelvis_angvel": ("Good hip rotation speed", "Your hips turn as fast as in lab studies of elite players."),
    "trunk_pelvis_speed_ratio": ("The trunk speeds the turn up", "The shoulders turn faster than the hips, as the kinetic chain should."),
    "t_pelvis_peak": ("Hips start the stroke on time", "Your hip turn peaks well before contact."),
    "recovery_time": ("Quick recovery", "You are back in front of the body quickly after each stroke."),
    "contact_height_ratio": ("Good contact height", "Close to the height elite players meet a topspin ball."),
    "stance_width_ratio": ("Good stance width", "A stable base without being too wide to move."),
    "elbow_angle_finish": ("Compact finish", "The elbow folds up after contact like in elite forehands, so the racket comes back quickly."),
    "weight_transfer": ("Weight moves into the stroke", "You move from the back leg towards the front leg."),
}


# ---------------------------------------------------------------- helpers

def fmt(v: float, unit: str, with_unit: bool = True) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if unit == "deg":
        return f"{v:.0f}°" if with_unit else f"{v:.0f}"
    if unit in ("deg/s", "ms", "m/s²"):
        return f"{v:.0f} {unit}" if with_unit else f"{v:.0f}"
    if unit == "s":
        return f"{v:.2f} s" if with_unit else f"{v:.2f}"
    if unit == "m":
        return f"{v * 100:.0f} cm" if with_unit else f"{v * 100:.0f}"
    if unit == "m/s":
        return f"{v:.1f} m/s" if with_unit else f"{v:.1f}"
    if unit == "":
        return f"{v:.2f}"
    return f"{v:.2f} {unit}" if with_unit else f"{v:.2f}"


def _pct(v: float) -> str:
    return f"{v * 100:.0f} %"


def _fmt_metric(key: str, v: float, unit: str) -> str:
    if key in ("weight_transfer", "weight_rear_backswing", "weight_finish", "contact_height_ratio", "finish_height_ratio"):
        return _pct(v)
    if key in ("stance_width_ratio", "trunk_pelvis_speed_ratio"):
        return f"{v:.1f}×"
    return fmt(v, unit)


def _target_text(key: str, t: Target, unit: str) -> str:
    f = lambda v: _fmt_metric(key, v, unit)  # noqa: E731
    if t.lo is not None and t.hi is not None:
        return f"{f(t.lo)} to {f(t.hi)}"
    if t.lo is not None:
        return f"at least {f(t.lo)}"
    return f"at most {f(t.hi)}"


def pro_targets(pro: dict | None, typ: str) -> dict[str, Target]:
    """Targets from the pro ranges (coaching_pro), non-thin metrics only."""
    out = {}
    for k, r in ((pro or {}).get("ranges", {}).get(typ, {}) or {}).items():
        if r.thin:
            continue
        out[k] = Target(r.lo, r.hi, "pro", f"{pro['label']}: {coaching_pro.players_text(r)} strokes",
                        f"10th-90th percentile of {r.n} pro strokes ({coaching_pro.players_text(r)}), measured by this app.",
                        ideal=r.median, n=r.n, thin=False, u_ref=r.u_ref)
    return out


def targets_for(ref, typ: str, pro: dict | None = None) -> dict[str, Target]:
    """Targets for a stroke type. Precedence (later wins): built-in TARGETS < a literature reference < the pro
    ranges (measured by this app on pros, non-thin only) < a clip reference the user made from a job.
    Built-in profiles (pro:tt4d, club:openttgames, lit:national) rank with literature: below the pro ranges."""
    out = dict(TARGETS.get(typ, {}))
    clip = ref is not None and getattr(ref, "kind", "") == "clip"
    if ref is not None and not clip:
        _override(out, ref, typ)
    out.update(pro_targets(pro, typ))
    if clip:
        _override(out, ref, typ)
    return out


def _override(out: dict, ref, typ: str) -> None:
    for k, st in (getattr(ref, "stats", {}) or {}).get(typ, {}).items():
        if st.sd:
            lo, hi = st.mean - st.sd, st.mean + st.sd
        elif st.range is not None:
            lo, hi = st.range
        else:
            continue
        kind = "measured" if ref.kind in ("clip", "literature", "profile") else "reference"
        # a video reference is measured with our own error; a published one is taken as exact
        u_ref = 0.0 if ref.kind == "literature" else float(metric_uncertainty(k, st.mean) or 0.0)
        out[k] = Target(lo, hi, kind, f"{ref.label}: {st.source}" if st.source and st.source != ref.label else ref.label,
                        getattr(st, "note", ""), ideal=st.mean, n=st.n or None, u_ref=u_ref)


def _gap(v: float, t: Target) -> float:
    """Signed distance outside the band: <0 below lo, >0 above hi, 0 inside."""
    if t.lo is not None and v < t.lo:
        return v - t.lo
    if t.hi is not None and v > t.hi:
        return v - t.hi
    return 0.0


def _margin(v: float, t: Target) -> float:
    """Distance inside the band to the nearest edge (positive inside)."""
    ds = []
    if t.lo is not None:
        ds.append(v - t.lo)
    if t.hi is not None:
        ds.append(t.hi - v)
    return min(ds) if ds else 0.0


def _vals(ss: list[dict], key: str) -> list[tuple[int, float]]:
    out = []
    for s in ss:
        v = s["metrics"].get(key, {}).get("value")
        if v is not None and math.isfinite(v):
            out.append((s["id"], float(v)))
    return out


def _unc(key: str, v: float) -> float:
    u = metric_uncertainty(key, v)
    return float(u) if u else 0.0


def _derived(result: dict) -> None:
    """Fill metrics that older results lack but can be derived (in place, only if missing)."""
    h = result.get("subject", {}).get("height_m")
    for s in result.get("strokes", []):
        m = s["metrics"]
        if h and "contact_height_ratio" not in m and m.get("contact_height", {}).get("value") is not None:
            v = m["contact_height"]["value"] / h
            info = METRIC_INFO["contact_height_ratio"]
            m["contact_height_ratio"] = {"label": info[0], "unit": info[1], "help": info[2], "value": round(v, 4),
                                         "uncertainty": metric_uncertainty("contact_height_ratio", v)}


def _strokes_text(ids: list[int], n_total: int) -> str:
    if not ids:
        return ""
    if len(ids) == n_total:
        return "all strokes"
    if len(ids) > 8:
        return f"{len(ids)} of {n_total} strokes"
    return "strokes " + ", ".join(f"#{i}" for i in ids)


# ---------------------------------------------------------------- main entry

def coaching_blocked(result: dict) -> str | None:
    """Reason not to give technique advice, or None. Mirrors the web app's "Poor" quality level
    (web/src/components/Panels.tsx qualityLevel) and adds a frame-rate floor."""
    q = result.get("quality", {})
    fps = float(result.get("video", {}).get("fps") or 0)
    reasons = []
    if q.get("mean_keypoint_score", 1) < 0.6:
        reasons.append("the body keypoints were uncertain")
    if q.get("valid_fraction", 1) < 0.8:
        reasons.append("the player was lost in too many frames")
    if q.get("reprojection_px", 0) > 15 or q.get("bone_length_cv", 0) > 0.15:
        reasons.append("the 3D fit was unstable")
    if 0 < fps < 30:
        reasons.append(f"the video is {fps:.0f} fps, too slow for fast swings")
    if not reasons:
        return None
    return ("measurement quality is too low (" + "; ".join(reasons) + "), so any tip could come from the footage rather "
            "than the technique. Film side-on, whole body in view, phone steady, at 60 fps or more.")


def coach(result: dict, ref=None, pro="auto") -> dict:
    """Coaching for every stroke type with >= 3 strokes. Returns the `Coaching` object (SCHEMA.md).
    pro: the pro ranges (coaching_pro.load()); "auto" loads references/profiles/pro_video.json, None = built-in only."""
    _derived(result)
    if pro == "auto":
        pro = coaching_pro.load()
    strokes = result.get("strokes", [])
    out = {"version": 1, "ref_id": getattr(ref, "id", None), "by_type": {}, "caveats": _caveats(result),
           "tip_rule": f"A tip only when the gap between your median and the target range is more than {TIP_RATIO}x the "
                       f"combined uncertainty (yours and the reference's); at most {MAX_TIPS} tips, no two pulling opposite ways.",
           "pro_ref": _pro_summary(pro)}
    for typ in ("forehand", "backhand"):
        ss = [s for s in strokes if s["type"] == typ]
        if len(ss) < 3:
            continue
        out["by_type"][typ] = _coach_type(result, ss, typ, ref, pro)
    main = max(out["by_type"], key=lambda t: out["by_type"][t]["n"], default=None)
    out["main_type"] = main
    why_not = coaching_blocked(result)
    if why_not:  # measurement too weak to coach from: keep per-stroke notes, drop advice and praise
        out["blocked"] = why_not
        for c in out["by_type"].values():
            c["focus"], c["also"], c["strengths"] = [], [], []
            c["headline"] = f"No coaching for this video: {why_not}"
    out["headline"] = out["by_type"][main]["headline"] if main else (
        "Not enough strokes of one kind to coach (need at least 3 forehands or backhands)." if strokes else "No strokes found.")
    return out


def _pro_summary(pro: dict | None) -> dict | None:
    """Coaching.pro_ref: which pro data the tips use, per type n strokes and per metric range / n / thin."""
    if not pro:
        return None
    by_type = {}
    for typ in ("forehand", "backhand"):
        rs = pro["ranges"].get(typ, {})
        n = int(pro.get("n_strokes", {}).get(typ, 0))
        by_type[typ] = {"n_strokes": n, "thin": n < coaching_pro.THIN_N,
                        "metrics": {k: {"lo": round(r.lo, 4), "hi": round(r.hi, 4), "median": round(r.median, 4), "n": r.n,
                                        "thin": r.thin, "u_ref": round(r.u_ref, 4),
                                        "per_player": r.players} for k, r in sorted(rs.items())}}
    return {"id": pro["id"], "label": pro["label"], "players": pro["players"], "thin_n": coaching_pro.THIN_N,
            "excluded": pro.get("excluded", []), "by_type": by_type}


def _coach_type(result: dict, ss: list[dict], typ: str, ref, pro: dict | None = None) -> dict:
    n = len(ss)
    tg = targets_for(ref, typ, pro)
    pro_typ = bool(pro_targets(pro, typ))   # this stroke type has pro ranges: every tip must be against one
    candidates, watch, strengths = [], [], []
    used_metrics = set()

    for ch in CHECKS:
        if typ not in ch.types or ch.metric not in tg:
            continue
        vals = _vals(ss, ch.metric)
        if len(vals) < 3:
            continue
        t = tg[ch.metric]
        unit = METRIC_INFO.get(ch.metric, ("", "", ""))[1]
        arr = np.array([v for _, v in vals])
        mean = float(np.median(arr))  # median: robust to one mis-detected stroke
        g = _gap(mean, t)
        if (ch.side == "low" and g >= 0) or (ch.side == "high" and g <= 0):
            continue
        u = _unc(ch.metric, mean)
        uc = math.hypot(u, t.u_ref)          # combined: ours and the reference's (pro ranges are measured too)
        ratio = abs(g) / uc if uc > 0 else 3.0
        bad_ids = [i for i, v in vals if (_gap(v, t) < 0 if ch.side == "low" else _gap(v, t) > 0)]
        share = len(bad_ids) / len(vals)
        metric_rows = [_metric_row(ch.metric, mean, u, t, unit, share)]
        for sk in ch.support:
            sv = _vals(ss, sk)
            if sv:
                smean = float(np.median([v for _, v in sv]))
                su = METRIC_INFO.get(sk, ("", "", ""))[1]
                metric_rows.append(_metric_row(sk, smean, _unc(sk, smean), tg.get(sk), su, None))
        if ratio <= TIP_RATIO:
            if ratio > WATCH_RATIO:
                watch.append(_watch_item(ch, typ, metric_rows[0], t, ratio))
            continue
        if pro_typ and t.kind not in ("pro", "measured", "reference"):
            continue  # pro data exists for this type but not for this metric: not a tip without a pro range
        conf = "medium" if ratio > 2.0 else "low"
        if conf == "low" and share >= 0.8:
            conf = "medium"
        if conf == "medium" and ratio > 2.0 and t.kind in ("measured", "reference", "pro") and share >= 0.7:
            conf = "high"
        if t.kind in ("heuristic", "proxy") and conf == "high":
            conf = "medium"
        rank = {"low": 0, "medium": 1, "high": 2}
        if rank[conf] > rank[ch.max_conf]:
            conf = ch.max_conf
        score = ch.weight * min(ratio, 3.0) * (0.4 + 0.6 * share)
        saw = _saw(ch, mean, u, t, unit, share, bad_ids, n, metric_rows[1:])
        candidates.append({
            "id": ch.id, "area": ch.area, "area_label": AREA_LABEL.get(ch.area, ch.area), "stroke_type": typ,
            "title": ch.title, "saw": saw, "why": ch.why, "fix": ch.fix, "drill": ch.drill, "cue": ch.cue,
            "good": ch.good.format(target=_target_text(ch.metric, t, unit)),
            "confidence": conf, "confidence_note": _conf_note(ratio, t, share),
            "evidence_level": t.kind, "sources": [t.source], "metrics": metric_rows,
            "stroke_ids": bad_ids, "score": round(score, 3),
            "reason": ch.reason, "theme": ch.theme, "direction": ch.direction,
            "tip": _tip(ch, typ, mean, u, uc, g, ratio, t, unit, len(vals)),
        })
        used_metrics.add(ch.metric)

    # consistency (noise-corrected): swing speed and contact point
    cons = _consistency_items(result, ss, typ)
    if pro_typ:  # no pro range for stroke-to-stroke spread: shown, not a tip
        for c in cons:
            if c.get("confidence") != "watch":
                c["confidence"] = "watch"
                c["saw"] += " (No pro comparison for this yet, so it is not a tip.)"
    candidates += [c for c in cons if c.get("confidence") != "watch"]
    watch += [c for c in cons if c.get("confidence") == "watch"]

    focus, also = _select(candidates)
    all_ids = [s_["id"] for s_ in ss]
    for c in focus + also:
        if not c.get("stroke_ids"):
            c["stroke_ids"] = all_ids
    for i, c in enumerate(focus):
        c["priority"] = "high" if i == 0 else "medium"
    for c in also:
        c["priority"] = "low"

    # strengths: inside the band by a margin, or at least clearly not outside it
    for key, (title, why) in STRENGTH_TEXT.items():
        if key not in tg or key in used_metrics:
            continue
        vals = _vals(ss, key)
        if len(vals) < 3:
            continue
        t = tg[key]
        unit = METRIC_INFO.get(key, ("", "", ""))[1]
        mean = float(np.median([v for _, v in vals]))
        deeper_ok = key in DEEPER_OK and _gap(mean, t) > 0
        if _gap(mean, t) != 0 and not deeper_ok:
            continue
        u = _unc(key, mean)
        share_in = float(np.mean([_gap(v, t) == 0 or (deeper_ok and _gap(v, t) > 0) for _, v in vals]))
        if share_in < 0.6:
            continue
        sure = _margin(mean, t) > math.hypot(u, t.u_ref) or deeper_ok
        if deeper_ok:
            why = why + f" You bend more than the lab players ({_target_text(key, t, unit)}); that is fine as long as it does not slow your recovery."
        strengths.append({
            "id": f"good_{key}", "area": _area_of(key), "area_label": AREA_LABEL.get(_area_of(key), ""), "stroke_type": typ,
            "title": title, "saw": f"{METRIC_INFO[key][0]}: {_fmt_metric(key, mean, unit)} ± {_fmt_metric(key, u, unit) if u else '?'} "
                                    f"({_tname(t)} {_target_text(key, t, unit)}; {share_in * 100:.0f} % of strokes {'at or beyond it' if deeper_ok else 'inside'}).",
            "why": why, "confidence": "high" if sure and t.kind in ("measured", "pro") else ("medium" if sure else "low"),
            "evidence_level": t.kind, "sources": [t.source],
            "metrics": [_metric_row(key, mean, u, t, unit, 1 - share_in)],
        })
    order = {"high": 0, "medium": 1, "low": 2}
    strengths.sort(key=lambda s: (order[s["confidence"]], s["id"]))

    style = _style(ss)
    speed = _speed_context(ss)
    per_stroke = _per_stroke(ss, tg)
    headline = _headline(typ, n, focus, strengths, style)
    return {"n": n, "headline": headline, "style": style, "speed": speed, "focus": focus, "also": also,
            "watch": watch, "strengths": strengths[:6], "strokes": per_stroke}


def _conflicts(c: dict, chosen: list[dict]) -> bool:
    """Same theme (opposite = contradiction, same way = repeat), same metric, or a known conflicting pair."""
    th, m = c.get("theme") or c["id"], c["metrics"][0]["metric"] if c.get("metrics") else None
    for a in chosen:
        if (a.get("theme") or a["id"]) == th or (m and a.get("metrics") and a["metrics"][0]["metric"] == m) \
                or frozenset((a["id"], c["id"])) in CONFLICTS:
            return True
    return False


def _select(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """At most MAX_TIPS tips, best first, none conflicting; focus = one per area with confidence >= medium."""
    rank = {"high": 2, "medium": 1, "low": 0}
    chosen = []
    for c in sorted(candidates, key=lambda c: -rank[c["confidence"]] * 0.5 - c["score"]):
        if len(chosen) < MAX_TIPS and not _conflicts(c, chosen):
            chosen.append(c)
    focus, also, areas = [], [], set()
    for c in chosen:
        if c["area"] not in areas and c["confidence"] in ("high", "medium"):
            focus.append(c)
            areas.add(c["area"])
        else:
            also.append(c)
    if not focus and also:  # only low-confidence findings: still show the best one, clearly marked
        focus.append(also.pop(0))
    return focus, also


def _tip(ch: Check, typ, mean, u, uc, g, ratio, t: Target, unit, n) -> dict:
    """The tip card (ROUND6 D1): metric, your value +- uncertainty, the range it is compared to, reason, drill."""
    f = lambda v: _fmt_metric(ch.metric, v, unit)  # noqa: E731
    lab = METRIC_INFO[ch.metric][0]
    who = f"pros {_target_text(ch.metric, t, unit)} ({t.source.split(': ', 1)[-1]})" if t.kind == "pro" \
        else f"target {_target_text(ch.metric, t, unit)} ({t.source})"
    return {"metric": ch.metric, "label": lab, "unit": unit, "stroke_type": typ,
            "you": round(mean, 4), "you_unc": round(u, 4), "combined_unc": round(uc, 4),
            "ref_lo": None if t.lo is None else round(t.lo, 4), "ref_hi": None if t.hi is None else round(t.hi, 4),
            "ref_kind": t.kind, "ref_n": t.n, "ref_thin": t.thin, "ref_source": t.source,
            "gap": round(abs(g), 4), "ratio": round(ratio, 2),
            "text": f"{lab}: you {f(mean)} ± {f(u)} (median of {n}) vs {who}. Gap {f(abs(g))} = {ratio:.1f}× the "
                    f"combined uncertainty (± {f(uc)}).",
            "reason": ch.reason, "drill": ch.drill}


def _metric_row(key, mean, u, t: Target | None, unit, share_outside) -> dict:
    return {"metric": key, "label": METRIC_INFO.get(key, (key,))[0], "unit": unit, "you": round(mean, 4),
            "you_unc": round(u, 4) if u else None, "display": _fmt_metric(key, mean, unit),
            "display_unc": _fmt_metric(key, u, unit) if u else None,
            "target_lo": None if t is None or t.lo is None else round(t.lo, 4),
            "target_hi": None if t is None or t.hi is None else round(t.hi, 4),
            "target_text": _target_text(key, t, unit) if t else None,
            "target_kind": t.kind if t else None, "target_source": t.source if t else None,
            "target_note": t.note if t else None,
            "target_n": t.n if t else None, "target_thin": t.thin if t else None,
            "target_unc": round(t.u_ref, 4) if t and t.u_ref else None,
            "share_outside": None if share_outside is None else round(share_outside, 2)}


def _saw(ch: Check, mean, u, t: Target, unit, share, bad_ids, n, support_rows) -> str:
    lab = METRIC_INFO[ch.metric][0]
    s = (f"{lab}: {_fmt_metric(ch.metric, mean, unit)} ± {_fmt_metric(ch.metric, u, unit) if u else '?'} (median of {n}), "
         f"{_tname(t)} {_target_text(ch.metric, t, unit)}. Outside that range in {_strokes_text(bad_ids, n)} "
         f"({share * 100:.0f} %).")
    if ch.id == "chain_shoulders_late":
        tp = next((r for r in support_rows if r["metric"] == "t_pelvis_peak"), None)
        lo_ms, hi_ms = (-t.hi if t.hi is not None else 0), (-t.lo if t.lo is not None else 0)
        s = (f"Your hips turn fastest {abs(tp['you']):.0f} ms before the hand reaches full speed" + (" (on time)" if tp and tp["you"] < -50 else "") +
             f", but your shoulders only {abs(mean):.0f} ms {'after' if mean > 0 else 'before'} it; they should peak about "
             f"{lo_ms:.0f}–{hi_ms:.0f} ms before. So the arm is already at full speed while the trunk is still turning. "
             f"Seen in {_strokes_text(bad_ids, n)}.") if tp else s
    elif ch.id == "weight_stays_back":
        r = {x["metric"]: x for x in support_rows}
        s = (f"Your centre of mass shifts by only {mean * 100:.0f} % (± {u * 100:.0f}) of your stance width towards the front foot "
             f"during the stroke (target {_target_text(ch.metric, t, unit)}; coaches teach ~70/30 on the back leg to ~30/70 on the front)")
        if "weight_finish" in r and "weight_rear_backswing" in r:
            s += (f": from {r['weight_rear_backswing']['you'] * 100:.0f} % of the way to the front foot at the end of the backswing "
                  f"to {r['weight_finish']['you'] * 100:.0f} % at the finish" + (", i.e. still about the middle" if r['weight_finish']['you'] < 0.6 else ""))
        s += f". Seen in {_strokes_text(bad_ids, n)}."
        if "stance_width_ratio" in r and r["stance_width_ratio"]["you"] > 2.4:
            s += (f" Your stance is also very wide ({r['stance_width_ratio']['you']:.1f} shoulder widths between the ankles), "
                  "which makes the shift harder.")
    elif support_rows:
        s += " Also: " + "; ".join(f"{r['label'].lower()} {r['display']}" + (f" (target {r['target_text']})" if r["target_text"] else "")
                                   for r in support_rows) + "."
    return s


def _tname(t: Target) -> str:
    return f"pros ({t.n} strokes)" if t.kind == "pro" else "target"


def _conf_note(ratio, t: Target, share) -> str:
    kind = {"measured": "a published / measured target", "heuristic": "a coaching rule of thumb",
            "proxy": "a target borrowed from tennis studies", "reference": "the chosen reference",
            "pro": f"the pro range ({t.n} strokes, measured by this app)"}[t.kind]
    return (f"The gap is {ratio:.1f}× the combined measurement error (yours and the reference's), in {share * 100:.0f} % of strokes; "
            f"compared with {kind}.")


def _watch_item(ch: Check, typ, row, t, ratio) -> dict:
    return {"id": ch.id, "area": ch.area, "area_label": AREA_LABEL.get(ch.area, ch.area), "stroke_type": typ,
            "title": ch.title, "saw": f"{row['label']}: {row['display']} ± {row['display_unc']} vs {_tname(t)} {row['target_text']}: "
                                      f"the gap is only {ratio:.1f}× the combined measurement error (a tip needs more than "
                                      f"{TIP_RATIO}×), so we are not coaching on it.",
            "confidence": "watch", "metrics": [row], "sources": [t.source], "evidence_level": t.kind}


def _area_of(key: str) -> str:
    for c in CHECKS:
        if c.metric == key:
            return c.area
    return {"t_pelvis_peak": "rotation", "trunk_pelvis_speed_ratio": "rotation", "ready_knee_flexion": "legs",
            "contact_height_ratio": "contact"}.get(key, "arm")


def _consistency_items(result, ss, typ) -> list[dict]:
    items = []
    n = len(ss)
    # racket (if seen) or hand speed
    key = "peak_racket_speed" if len(_vals(ss, "peak_racket_speed")) >= max(4, 0.6 * n) else "peak_hand_speed"
    vals = _vals(ss, key)
    if len(vals) >= 5:
        arr = np.array([v for _, v in vals])
        med = float(np.median(arr))
        sd = float(1.4826 * np.median(np.abs(arr - med)))  # robust SD: one odd ball does not dominate
        noise = _unc(key, med) * (0.5 if key == "peak_hand_speed" else 0.6)  # random part of the per-stroke error
        true_sd = math.sqrt(max(sd ** 2 - noise ** 2, 0.0))
        cv = true_sd / med if med > 0 else 0.0
        slow = [i for i, v in vals if v < med - 1.5 * max(sd, 1e-6)]
        unit = "m/s"
        lab = "racket" if key == "peak_racket_speed" else "hand"
        base = {"id": "speed_consistency", "area": "consistency", "area_label": "Consistency", "stroke_type": typ,
                "metrics": [{"metric": key, "label": METRIC_INFO[key][0], "unit": unit, "you": round(med, 3), "you_unc": round(true_sd, 3),
                             "display": fmt(med, unit), "display_unc": fmt(true_sd, unit), "target_lo": None, "target_hi": None,
                             "target_text": "variation below ~10 %", "target_kind": "measured", "target_source": SRC["BW20a"],
                             "target_note": "Advanced players: hand acceleration CV 1-10 % within a player.", "share_outside": None}],
                "sources": [SRC["BW20a"]], "evidence_level": "measured"}
        if cv > 0.12:
            items.append({**base, "title": "Hit every ball with the same swing speed",
                          "saw": f"Your {lab} speed at contact varies by about {cv * 100:.0f} % between {typ}s "
                                 f"(robust SD {fmt(sd, unit)} around {fmt(med, unit)}; after removing our measurement noise "
                                 f"~{fmt(true_sd, unit)})." + (f" Clearly slower: {_strokes_text(slow, n)}." if slow else ""),
                          "why": "In a regular drill, big changes in swing speed come from late footwork or balance, not from choice. "
                                 "Advanced players repeat their peak hand speed within a few percent.",
                          "fix": "Keep the same rhythm and effort every ball; if a ball is hard to reach, move the feet rather than slowing the arm.",
                          "drill": "Regular forehand-to-forehand at a steady 70 % pace, counting 20 in a row with the same sound and feel.",
                          "cue": "Same sound, same finish, every ball.", "good": "Stroke-to-stroke speed variation under ~10 %.",
                          "confidence": "medium" if cv > 0.18 else "low",
                          "confidence_note": "Noise-corrected spread; if the drill itself mixed soft and hard balls, ignore this.",
                          "stroke_ids": slow, "score": round(0.5 * min(cv / 0.1, 3.0), 3)})
        elif cv > 0.08:
            items.append({**base, "title": "Swing speed consistency", "confidence": "watch",
                          "saw": f"{lab.capitalize()} speed varies by ~{cv * 100:.0f} % after removing measurement noise: near the 10 % seen in advanced players."})
    # contact point scatter vs what we can measure
    c = consistency(result["strokes"], typ)
    if c:
        noise = 0.15  # 3D, from the real stroke-to-stroke SDs of contact_in_front / side / height (ACCURACY.md)
        spread = c["contact_spread"]
        true = math.sqrt(max(spread ** 2 - noise ** 2, 0.0))
        worst = sorted(c["offsets"].items(), key=lambda kv: -kv[1])[:3]
        row = {"metric": "contact_spread", "label": "Contact point scatter", "unit": "m", "you": round(spread, 3), "you_unc": noise,
               "display": fmt(spread, "m"), "display_unc": fmt(noise, "m"), "target_lo": None, "target_hi": 0.10,
               "target_text": "within ~10 cm", "target_kind": "heuristic", "target_source": SRC["COACH"], "target_note": "", "share_outside": None}
        if true > 0.10:
            items.append({"id": "contact_consistency", "area": "consistency", "area_label": "Consistency", "stroke_type": typ,
                          "title": "Meet the ball at the same place every time",
                          "saw": f"Your contact point moves by ~{fmt(spread, 'm')} (RMS, relative to the hips) between strokes; our noise "
                                 f"is ~{fmt(noise, 'm')}. Furthest from your usual point: " + ", ".join(f"#{i} ({fmt(d, 'm')})" for i, d in worst) + ".",
                          "why": "A repeatable contact point gives a repeatable racket angle and timing; big changes come from late footwork.",
                          "fix": "Move the feet so the ball always arrives at the same spot in front of your hip.",
                          "drill": "One-point regular drill, then two-point, keeping the contact spot the same.",
                          "cue": "Same spot, in front of the front hip.", "good": "Contact point within ~10 cm stroke to stroke.",
                          "confidence": "low", "confidence_note": "Contact point scatter is close to our measurement noise.",
                          "evidence_level": "heuristic", "sources": [SRC["COACH"]], "metrics": [row],
                          "stroke_ids": [i for i, _ in worst], "score": round(0.4 * min(true / 0.1, 3.0), 3)})
        else:
            items.append({"id": "contact_consistency", "area": "consistency", "area_label": "Consistency", "stroke_type": typ,
                          "title": "Contact point consistency", "confidence": "watch", "metrics": [row], "sources": [SRC["COACH"]],
                          "evidence_level": "heuristic",
                          "saw": f"Contact point scatter ~{fmt(spread, 'm')} (RMS) is within our measurement noise (~{fmt(noise, 'm')}), "
                                 "so we cannot tell how consistent it really is."})
    return items


def _style(ss) -> dict:
    vals = [v for _, v in _vals(ss, "swing_up_angle")]
    if len(vals) < 3:
        return {"label": "unknown", "text": ""}
    a = float(np.median(vals))
    if a < 22:
        lab, txt = "drive", "a forward drive / counter-hit (flat path)"
    elif a < 45:
        lab, txt = "topspin", "a topspin stroke against a topspin or block ball"
    else:
        lab, txt = "loop", "a loop against backspin (steep upward path)"
    return {"label": lab, "swing_up_angle": round(a, 1),
            "text": f"Your swing path at contact rises ~{a:.0f}° ± 8°: this looks like {txt}. Targets below assume that."}


def _speed_context(ss) -> dict | None:
    vals = [v for _, v in _vals(ss, "peak_racket_speed")]
    if len(vals) < 3:
        return None
    v = float(np.median(vals))
    u = _unc("peak_racket_speed", v)
    lvl = next(lab for thr, lab in RACKET_LEVELS if v < thr)
    return {"racket_speed": round(v, 2), "unc": round(u, 2), "level": lvl,
            "text": f"Racket speed ~{v:.1f} ± {u:.1f} m/s (experimental): typical of {lvl}. "
                    "Lab values: sub-elite men 13.7, elite men 15.8 (Bańkosz et al. 2026), advanced college men 19.5 m/s (Iino & Kojima 2009)."}


# metrics that make a stroke good or bad, for the per-stroke notes
STROKE_KEYS = ["contact_in_front", "elbow_angle_contact", "swing_up_angle", "finish_height_ratio", "t_trunk_peak",
               "weight_transfer", "knee_flexion_backswing", "contact_height_ratio", "elbow_angle_finish"]
NOTE_TEXT = {  # key: (below the band, above the band, inside)
    "contact_in_front": ("late contact", "contact very far in front", "contact well in front"),
    "elbow_angle_contact": ("elbow cramped at contact", "arm straight at contact", "good elbow angle"),
    "swing_up_angle": ("flat swing path", "very steep swing path", "good swing path"),
    "finish_height_ratio": ("short / low finish", "very high finish", "high finish"),
    "t_trunk_peak": ("shoulders very early", "shoulders late", "shoulders on time"),
    "weight_transfer": ("weight stayed back", "big weight shift", "weight moved forward"),
    "knee_flexion_backswing": ("legs straight", None, "legs loaded"),  # deeper than the band is not a fault
    "contact_height_ratio": ("low contact", "high contact", "good contact height"),
    "elbow_angle_finish": ("elbow very closed at finish", "arm long at finish", "compact finish"),
}


def _per_stroke(ss, tg) -> dict:
    speed_key = "peak_racket_speed" if len(_vals(ss, "peak_racket_speed")) >= 0.6 * len(ss) else "peak_hand_speed"
    sp = dict(_vals(ss, speed_key))
    med_sp = float(np.median(list(sp.values()))) if sp else None
    notes = []
    for s in ss:
        m = s["metrics"]
        pen, good, bad = 0.0, [], []
        for k in STROKE_KEYS:
            t = tg.get(k)
            v = m.get(k, {}).get("value")
            if t is None or v is None:
                continue
            u = _unc(k, v) or 1e-6
            g = abs(_gap(v, t)) / u
            txt = NOTE_TEXT[k][0 if _gap(v, t) < 0 else 1]
            if g > 1.0 and txt is None:
                continue
            if g > 1.0:
                pen += min(g, 3.0)
                bad.append((g, txt, k, v))
            elif _gap(v, t) == 0 and _margin(v, t) > 0.5 * u:
                good.append(NOTE_TEXT[k][2])
        v_sp = sp.get(s["id"])
        if v_sp is not None and med_sp:
            rel = v_sp / med_sp - 1
            pen -= 2.0 * rel  # faster than usual is better, slower is worse
        bad.sort(key=lambda x: -x[0])
        notes.append({"id": s["id"], "score": round(-pen, 2), "speed": None if v_sp is None else round(v_sp, 2),
                      "speed_key": speed_key, "good": good[:3],
                      "issues": [f"{txt} ({_fmt_metric(k, v, METRIC_INFO[k][1])})" for _, txt, k, v in bad[:3]]})
    if not notes:
        return {"best": None, "worst": None, "notes": []}
    qual = {s_["id"]: s_.get("quality", 1.0) for s_ in ss}
    trusted = [x for x in notes if qual.get(x["id"], 1.0) >= 0.6] or notes  # do not praise a doubtful detection
    for x in notes:
        x["quality"] = qual.get(x["id"])
    best = max(trusted, key=lambda x: x["score"])
    worst = min(notes, key=lambda x: x["score"])
    unit = "m/s"

    def why(nn, best_: bool) -> str:
        parts = []
        if nn["speed"] is not None and med_sp:
            parts.append(f"{'racket' if speed_key == 'peak_racket_speed' else 'hand'} speed {nn['speed']:.1f} {unit} "
                         f"(your usual {med_sp:.1f})")
        parts += (nn["good"] if best_ else nn["issues"]) or []
        if best_ and nn["issues"]:
            parts.append("still: " + nn["issues"][0])
        return "; ".join(parts)
    return {"best": {"id": best["id"], "why": why(best, True)},
            "worst": {"id": worst["id"], "why": why(worst, False)} if worst["id"] != best["id"] else None,
            "notes": notes}


def _headline(typ, n, focus, strengths, style) -> str:
    s = f"{n} {typ}s analysed."
    if focus:
        s += f" Main thing to work on: {focus[0]['title'].lower()}."
    if len(focus) > 1:
        s += " Then: " + "; ".join(f["title"].lower() for f in focus[1:]) + "."
    if strengths:
        s += " Already good: " + ", ".join(x["title"].lower() for x in strengths[:3]) + "."
    return s


def _caveats(result) -> list[str]:
    c = ["One camera: depth (towards/away from the camera) is the least certain direction, so numbers carry the ± shown; "
         "we only coach on gaps larger than that error.",
         "Contact is estimated from the hand's speed peak (ball contact ≈ 25 ms earlier); we see the hand, the racket only approximately.",
         "Targets come from small lab studies (6-27 players) or coaching rules of thumb; each is marked as such."]
    fps = result.get("video", {}).get("fps", 60)
    if fps < 90:
        c.append(f"At {fps:.0f} fps timing numbers are good to about ±{1000 / fps:.0f} ms per stroke; 120+ fps helps.")
    return c


# ---------------------------------------------------------------- legacy Tip list (Comparison.tips)

def as_tips(co: dict) -> list[dict]:
    """Old `Tip` objects (SCHEMA.md) from the coaching focus/also lists, for clients that read `tips`."""
    tips = []
    for typ, d in co.get("by_type", {}).items():
        for c in d["focus"] + d["also"]:
            ev = c["saw"]
            tips.append({"id": c["id"], "stroke_type": typ, "priority": c["priority"], "title": c["title"],
                         "message": c["fix"], "reason": c["why"], "evidence": ev, "confidence": c["confidence"],
                         "stroke_ids": c.get("stroke_ids", []), "drill": c.get("drill"), "cue": c.get("cue"),
                         "good": c.get("good")})
    order = {"high": 0, "medium": 1, "low": 2}
    tips.sort(key=lambda t: (order[t["priority"]], order[t["confidence"]]))
    return tips


# ---------------------------------------------------------------- reference profiles from JSON

def profile_to_ref_json(d: dict, rid: str | None = None) -> dict:
    """Normalise a top-player / literature profile into the clip-reference JSON that references.load_clip_ref
    reads (so it plugs into /api/references and coaching). Accepts either
    {stats: {type: {metric: {mean, sd, range?, n?, source?}}}} or the eval/pros template
    {type: {metric: {primary: {mean, sd, n, source, ...}, band_of_means?: [lo, hi]}}}."""
    if "stats" in d:
        stats = d["stats"]
    else:
        stats = {}
        for typ in ("forehand", "backhand"):
            for k, e in (d.get(typ) or {}).items():
                p = e.get("primary") or {}
                if p.get("mean") is None:
                    continue
                stats.setdefault(typ, {})[k] = {"mean": p["mean"], "sd": p.get("sd"), "n": p.get("n") or 0,
                                                "range": e.get("band_of_means"), "source": p.get("source", "")}
    return {"id": rid or d.get("id", "clip:profile"), "label": d.get("label", "Top-player profile"), "kind": "clip",
            "source": d.get("source", "profile"), "height_m": d.get("height_m"), "stats": stats,
            "motion": d.get("motion", {}), "n_strokes": d.get("n_strokes", {t: 0 for t in stats})}


def load_profile(path: Path, rid: str | None = None):
    from .references import RefStat, Reference
    d = profile_to_ref_json(json.loads(Path(path).read_text(encoding="utf-8")), rid)
    ref = Reference(id=d["id"], label=d["label"], kind="profile", source=d["source"], n_strokes=d["n_strokes"])
    for typ, ms in d["stats"].items():
        ref.stats[typ] = {k: RefStat(mean=float(v["mean"]), sd=v.get("sd"), range=tuple(v["range"]) if v.get("range") else None,
                                     n=int(v.get("n") or 0), source=v.get("source") or d["label"]) for k, v in ms.items()}
    return ref
