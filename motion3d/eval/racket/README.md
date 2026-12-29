# Racket-head position and speed from one video (experiment)

Goal: report racket-head speed (what studies report: ~13–20 m/s at impact for forehand topspins) instead of only
hand speed. Everything here is outside `src/`; it reads `pose.npz`, `result.json`, `video.mp4` and a re-run of
`fit.fit` (needed because `result.json` doesn't store camera-frame joints or the world transform).

## Files

| file | what |
|---|---|
| `racket2d.py` | per-frame 2D candidates: red-rubber blobs (Lab a* high, hue −6..6, b* 136–155, not bright skin) and dark-rubber blobs (unsaturated, ≥45 darker than the background), both gated by motion (difference to a per-pixel median of frames t±10/15) and outside the face hull; `track()` = Viterbi over candidates + "missing", pairwise cost = change of the hand→racket image offset |
| `racket3d.py` | full run on one job: candidates around every stroke (contact −25..+12), self-calibrates L, gates candidates (reachable from the fitted wrist, ≥7 cm outside the torso quad), tracks, lifts to 3D, fills gaps, speeds. Env knobs for sensitivity: `L_FIXED`, `L_PCT`, `FLIP=1`, `TORSO_MASK=0` |
| `refit.py` | re-runs `fit.fit` → `out/fit_<clip>.npz` (camera-frame joints, R_world, origin, focal); matches result.json to 4 mm |
| `viz_contacts.py`, `viz2d.py`, `dump.py` | contact sheets for visual checking (`out/r6731_sheet_2.jpg`, `out/r6730_sheet_3.jpg`: 10 strokes × frames −5..+5 each) |
| `inplane.py` | sanity check: raw image-plane speeds from detections, no filtering |
| `summary.py` | per-clip distribution and mean speed profiles |

Run: `python eval/racket/refit.py <job> out/fit_X.npz` then `python eval/racket/racket3d.py <job> out/fit_X.npz out/rX`
(~4 min for 52 strokes, almost all of it video decoding; candidates cached in `out/rX_cands.pkl`).

## Method

1. **2D**: search a disc of ~0.55 m around the fitted hand (reprojected `r_hand_mid` — steadier than the raw hand
   keypoints, which jump onto the face/chest in blurred contact frames). Red rubber faces the camera from the
   backswing to just after ball contact in these front-on clips; after contact the wrist turns over and the black
   side shows. The pink/magenta shirt and the lips/cheeks are the confusers; hue/b* limits, the face hull and the
   torso gate remove most of them.
2. **3D lift**: the head centre is on the camera ray through the detection, at distance L from the 3D wrist
   (`|s·ray − W| = L`, two roots). Root choice: 2-state Viterbi (prior: closer to the forearm direction; pairwise:
   smooth wrist→head offset). L is self-calibrated as the 90th percentile of the image-plane wrist→blob distance
   (metres at wrist depth) over large, unblurred red blobs: **L = 0.243 m (6731), 0.231 m (6730)**.
3. **Gaps**: offset interpolated in 3D for gaps ≤ 6 frames, else forearm-extension model `W + L·unit(W−E)`.
4. **Speed**: world frame, same 12 Hz Butterworth + central difference as `hand_speed`.

## Results (forehands with peak hand speed > 7 m/s: 52 in 6731, 22 in 6730)

Detection (after gating + Viterbi), frames contact±5 ("contact" = peak hand speed; on the sheets the ball touches
the racket at about −2..−1): **71 % (6731) / 67 % (6730) detected**, rest interpolated or modelled;
contact −5..0: 89 % / 89 %.
Visual check of 220 frames (20 strokes, −5..+5, sheets in `out/`): marker on the racket head in **100/100 frames
from −5 to −1** (ball contact is in this span), ~15/20 at the contact frame, ~60–75 % from +1 to +5 (blurred blade
in front of face/shirt; follow-through gaps filled by the forearm model sit 10–15 cm off).

| | 6731 | 6730 |
|---|---|---|
| peak racket-head speed, 12 Hz (m/s) mean ± sd [p10, p50, p90] | 15.1 ± 1.4 [13.4, 14.8, 17.3] | 14.2 ± 1.1 [13.1, 14.4, 15.3] |
| same, 20 Hz filter | 15.9 ± 1.9 | 14.9 ± 1.2 |
| racket speed at contact −1 (≈ ball contact) | 14.3 ± 1.5 | 13.8 ± 1.2 |
| peak hand speed (pipeline) | 12.2 ± 1.2 | 11.8 ± 1.0 |
| racket / hand, at peaks | 1.25 | 1.20 |
| racket / hand, at contact −2 | 1.35 | 1.36 |
| raw image-plane racket speed at −1 (lower bound, no filter) | 13.5 (p10–p90 11.7–16.9) | 13.7 (12.5–14.6) |
| forearm-extension model only (no detection), peak | 14.5 | 13.7 |
| corr(racket peak, hand peak) over strokes | 0.65 | 0.57 |

Mean profiles (m/s, frames from contact, 6731):

```
offset           -6   -5   -4   -3   -2   -1    0   +1   +2   +3
racket head     3.5  4.2  6.3  9.7 12.7 14.3 14.6 13.9 12.0  9.5
hand            4.8  5.1  5.8  7.2  9.2 11.2 12.2 11.5  9.9  8.0
forearm model   5.2  6.0  7.3  9.0 11.0 12.9 14.0 13.4 11.5  9.1
```

The detected racket head lags the hand early in the forward swing and then overtakes it (whip / wrist release) —
a real proximal-to-distal pattern that the forearm model cannot show. That is the main evidence the detections
add information beyond the skeleton.

Sensitivity (both clips, mean peak): L = 0.19 m → −0.6 / −0.25 m/s, L = 0.27 m → −0.1 / +0.3 m/s; forcing the
other depth root everywhere → +1.1 / +1.0 m/s; torso gate off → −0.2 / +0.1 m/s. So ~14–16 m/s is robust to the lifting choices; the scale
error of the body itself (hand speed ±12 %, height) carries over 1:1.

**Literature** (`references/literature.yaml`): forehand topspin racket speed at impact 19.4–19.6 (advanced male
collegiate, Iino 2009), 17.9–18.4 (intermediate male), 18.6–18.8 peak (Chinese national level), 13.0–14.6 (elite
junior females, Bańkosz 2018). Our 14–15 m/s (p90 ~17) sits at the low end of the range: plausible for club-level
rallying drives in practice, but the 12 Hz filter and 60 fps both bias peaks low (literature.yaml flags the same
for 100 Hz capture), so I would expect the true values ~5–10 % higher.

## How trustworthy

- 2D position before and at ball contact: good on these clips (red rubber facing a front-on camera, plain wall).
- Speed at contact: plausible, internally consistent (raw in-plane lower bound 13.5 m/s ≤ 3D 14.3 m/s), robust to
  L and root choice to ~±1 m/s, but **not validated against ground truth** (no racket markers / radar). Quote it
  with ±20 % and as "racket head, estimated".
- Per-stroke differences: weaker (corr with hand speed 0.6; per-stroke noise ~1 m/s).
- Follow-through (after contact): unreliable; don't report racket path there.

## Proposed integration (new `src/motion3d/racket.py`)

```python
@dataclass
class RacketTrack:
    head_world: np.ndarray  # F x 3 world-frame metres; NaN outside stroke windows
    head_px: np.ndarray     # F x 2 image px (detected or reprojected)
    source: np.ndarray      # F int8: -1 not computed, 0 detected, 1 interpolated, 2 forearm model
    conf: np.ndarray        # F 0..1
    speed: np.ndarray       # F m/s, same filter as series["hand_speed"]
    lever_m: float          # wrist -> head-centre distance used (self-calibrated)

def track_racket(video: Path, track: PoseTrack, fit: Fit3D, strokes: list[dict], hand: str,
                 window: tuple[int, int] = (25, 12)) -> RacketTrack: ...
```

Called in `pipeline.analyse` after `find_strokes` (needs `fit.joints_cam`, `R_world`, `origin_cam`, `focal_px`,
all already in `Fit3D`). Outputs: `series["racket_speed"]`, per-stroke metrics `peak_racket_speed`
(uncertainty ~±20 %) and `racket_detected_fraction` (contact −5..0; hide the metric below ~0.6), and optionally
`racket3d` for the 3D view. Decode once: either reuse the pose pass (collect hand crops while decoding) or a single
sequential pass over stroke windows (seeking in 1080p H.264 is what made the first version slow).

## Risks / limits

- Colour-specific: red + black rubbers and a front-on camera. Other rubber colours (blue/green/pink are legal),
  a red/black shirt, a red background, a side view (blade edge-on) or backhands (black side to the camera only)
  will need tuning; dark-only detection is clearly weaker. A small learned detector would generalise better;
  none is installed (YOLO-World / Grounding-DINO not tried: open-vocabulary detectors are 100–700 MB and typically
  fail on motion-blurred blades anyway).
- Depth of the head relative to the wrist is from a geometric constraint, not observed; a wrong root costs ~1 m/s.
- At 60 fps the head moves ~25 cm per frame at contact; the blur-smear centroid is the mid-exposure position, OK,
  but the peak itself is between frames. 120/240 fps video would help more than any algorithm change.
- Inherits all body-fit errors (scale from height, contact = peak hand speed, not ball contact).
- Two clips, one player, one setting. No ground truth.
