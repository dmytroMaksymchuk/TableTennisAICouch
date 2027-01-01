# How accurate is motion3d? (accuracy study, Dec 2026)

Everything here can be re-run from `eval/` (see "Reproduce" at the end). Numbers are ±1 SD unless
stated. "Robust SD" = 1.4826 × median absolute deviation (insensitive to the occasional wild stroke).

**Short answer.** With one phone at 60 fps, the pipeline gets **timing (who peaks when) to about one or
two frames (±25–50 ms)**, **peak hand speed to about ±12 %** (if the camera is not looking along the swing
direction), **joint angles to about ±6–13°** (worse for angles that turn about the vertical axis, like
hip and shoulder rotation), and **positions to about ±7–12 cm**. Depth (towards or away from the camera) is
the weak axis: 9–25 cm RMS error relative to the pelvis. Acceleration peaks, angular-speed peaks and
backswing/follow-through durations are **not trustworthy** for coaching decisions on single strokes.
Stroke detection misses about 1 in 6 forehands with a side-on camera (a bug, see below).

## 1. Synthetic camera test (fit + kinematics + stroke metrics)

**Method** (`eval/synth.py`, `eval/common.py`). Ground truth = the 3D motion of the forehand drill in
`work/6730/result.json` (frames 360–2340, 21 forehands; the walk-in/out at the ends was cut because it
crossed some synthetic camera positions). It was projected through a known pinhole camera (1920×1080,
focal from the pipeline's 65° FOV default; camera 1.2 m high, aimed at the pelvis). Fake RTMW3D output:
2D keypoints at the 25 used indices of the 133 layout with white Gaussian noise 3 px + slow correlated
noise 2 px + motion blur on wrist/hand (0.15 × per-frame image motion) + 1 % outliers (20–60 px) + 2 %
dropped (low-score) joints + far-side joints with 1.5× noise and −0.3 score + short left/right limb swaps
(≈ every 250 frames) + ≈ 1 % invalid frames; `kp3d` z = true depth relative to the pelvis + 7 cm white +
3 cm slowly drifting per-joint bias. Then `fit.fit` and exactly the analysis steps of `pipeline.analyse`.
The estimate is compared with what a *perfect* fit would output (the true camera-frame joints passed
through `fit.world_frame`), so differences are fitting errors only. Strokes are matched by contact frame
(±6 frames).

Camera azimuth is measured from the subject's chest direction (world +z). **In this forehand drill the
chest faces ~perpendicular to the table** (sideways forehand stance), so: **az 0° = camera at the side of
the table facing the player's chest (this is how 6730 and 6731 were filmed)**, az 90° = camera behind
the player on the table's long axis (looking along the swing), 45° = in between. Distances 3 / 4.5 / 6 m.

**Caveats.** (1) MotionBERT here sees clean, smooth synthetic 2D from a motion that our own pipeline
produced; real 2D is messier, so the MotionBERT numbers are probably flattering. (2) The truth was produced
by the same skeleton model (constant bones, same body proportions), so bone-length and proportion priors
are exactly right here — they won't be for a real person. (3) My RTMW3D depth noise model (7 cm white) is a
guess; on real clips the `rtmw3d` depth path behaves much worse than in this test (see §3).

### 3D error (MotionBERT depth, the default), per run

| camera | MPJPE world | MPJPE pelvis-relative | depth RMSE (pelvis-rel.) | hand (pelvis-rel.) | floor tilt error | strokes found (true 21) |
|---|---|---|---|---|---|---|
| az 0°, 3 / 4.5 / 6 m | 12 / 15 / 24 cm | 11 / 10 / 16 cm | 11 / 9 / 8 cm | 16 / 13 / 17 cm | 4 / 6 / 12° | **7 / 12 / 13** |
| az 45°, 3 / 4.5 / 6 m | 19 / 18 / 19 cm | 16 / 12 / 12 cm | 17 / 12 / 10 cm | 18 / 15 / 14 cm | 15 / 10 / 11° | 21 / 21 / 21 |
| az 90°, 3 / 4.5 / 6 m | 23 / 27 / 26 cm | 18 / 19 / 19 cm | 21 / 20 / 21 cm | 22 / 21 / 22 cm | 3 / 9 / 10° | 21 / 20 / 21 |
| az 45° 4.5 m, **no noise at all** | 13 cm | 9 cm | 9 cm | 12 cm | 4° | 21 |
| az 45° 4.5 m, RTMW3D depth, no noise | 10 cm | 6 cm | 5 cm | 5 cm | 6° | 21 |

- Bone lengths come out within 1–2 cm (mean |error| 1.1–1.7 cm) — but the priors were exactly right here.
- Fitted depth scale 0.70–0.82 with noise (0.95 without): the fit shrinks depth by ~20–30 % when the
  input is noisy (the `log_dscale` prior, fit.py:227, plus the smoothness terms win). Real clips: 0.79 / 0.82.
- **Even with perfect 2D**, MotionBERT's depth is off by ~9 cm RMS; this is the floor of the method.
- The floor plane (world "up") is off by 4–15°. That tilts heights and "trunk lean".
- Wrong focal (±10 %) or height (±3 %) adds only 1–4 cm to MPJPE; peak hand speed moves ±1–2 %
  (focal) and roughly in proportion to the height error (scale is set by height).
- 25 % faster swings: no change in accuracy. Heavier noise (5 px, 12 cm depth, 3 % outliers, 4× swaps)
  side-view: hand speed reads 7–30 % low.

### Stroke metrics (MotionBERT, all 9 nominal placements pooled, 157 matched strokes)

"Truth SD" is the real stroke-to-stroke variation in the truth motion: an error bigger than it means the
metric cannot tell one of this player's strokes from another.

| metric | truth mean ± SD | bias | robust SD | 90th pct of abs error | same, with true phase events (pose error only) |
|---|---|---|---|---|---|
| peak hand speed | 11.5 ± 1.6 m/s | −0.7 % (median) | 12 % | 4.1 m/s | 17 % |
| peak hand accel | 158 ± 27 m/s² | +11 % | 23 % | 50 m/s² | 23 % |
| backswing time | 0.46 ± 0.29 s | +0.02 s | 0.25 s | 0.53 s | – |
| forward swing time | 0.26 ± 0.08 s | +0.05 s | 0.10 s | 0.22 s | – |
| follow-through time | 0.37 ± 0.22 s | −0.04 s | 0.10 s | 0.45 s | – |
| forward path length | 1.13 ± 0.18 m | +8 % | 37 % | 0.65 m | 11 % |
| contact height | 1.54 ± 0.10 m | +0.02 m | 0.09 m | 0.16 m | 0.07 m (bias +0.10) |
| contact in front | 0.41 ± 0.04 m | −0.05 m | 0.10 m | 0.15 m | 0.07 m |
| contact to side | 0.41 ± 0.07 m | +0.07 m | 0.10 m | 0.21 m | 0.13 m |
| elbow angle at contact | 109 ± 6° | −8° | 17° | 35° | 17° |
| elbow angle, end of backswing | 111 ± 16° | +26° | 21° | 50° | 16° (bias +17) |
| shoulder rotation (fwd swing) | 44 ± 13° | −8° | 10° | 26° | 10° |
| hip rotation (fwd swing) | 40 ± 11° | −9° | 8° | 22° | 7° |
| max shoulder–hip separation | 14 ± 7° | +4° | 7° | 16° | 5° |
| peak hip rotation speed | 250 ± 40 °/s | +8 % | 41 % | 181 °/s | 38 % |
| peak shoulder rotation speed | 370 ± 87 °/s | +13 % | 40 % | 189 °/s | 38 % |
| hip speed peak timing | −90 ± 82 ms | +42 ms | 50 ms | 134 ms | 25 ms |
| shoulder speed peak timing | −12 ± 76 ms | +1 ms | 50 ms | 117 ms | 50 ms |
| elbow speed peak timing | 25 ± 25 ms | −12 ms | 25 ms | 34 ms | 25 ms |
| knee bend, end of backswing | 64 ± 6° | −13° | 9° | 31° | 8° |
| deepest knee bend | 67 ± 5° | +1.5° | 8° | 15° | 7° |
| weight shift (fwd swing) | 0.22 ± 0.08 m | 0.00 m | 0.09 m | 0.17 m | 0.07 m |
| COM lowering | 0.07 ± 0.06 m | −0.03 m | 0.08 m | 0.12 m | 0.02 m |
| trunk lean at contact | 7 ± 4° | +6° | 7° | 14° | 7° |

Per camera placement (MotionBERT, bias / robust SD):

| camera | peak hand speed | peak accel | contact height | elbow @contact | shoulder rot. | hip rot. | trunk lean |
|---|---|---|---|---|---|---|---|
| az 0° (side of table) | +6 % / 3 % | +18 % / 11 % | +0.09 / 0.04 m | −4 / 14° | **−19** / 15° | **−21** / 7° | +10 / 6° |
| az 45° | +5 % / 7 % | +15 % / 21 % | −0.02 / 0.09 m | −19 / 17° | −6 / 6° | −6 / 6° | +10 / 4° |
| az 90° (along the swing) | **−30 %** / 7 % | −7 % / 23 % | +0.03 / 0.13 m | +2 / 11° | −6 / 13° | −6 / 8° | 0 / 3° |

The RTMW3D-depth option (`depth_source != "motionbert"`) is comparable for positions but useless for
rotation *speeds* (peak hip rotation speed +200 %, shoulder +75 %: per-frame depth noise on the hips
differentiates into huge angular speeds) and shoulder–hip separation (+44°). Full tables:
`eval/out/synth_summary.md`.

**What drives the errors.** With the true phase events plugged in, timing metrics improve a lot (hip peak
timing 50 → 25 ms), so much of the timing/duration error is event detection (`start`/`backswing_end` are
"slowest moment" argmins on a noisy speed curve). Angle errors barely change → they are 3D pose error,
mainly depth.

## 2. Real-data repeatability (stroke-to-stroke SD, forehands)

`eval/real.py` (fit recomputed with the default settings). This SD is real variation **plus** measurement
noise, so it is an upper bound on the random part of the error for a consistent drill.

| metric | 6730 (24 FH) mean / SD / robust SD | 6731 (43 FH) mean / SD / robust SD |
|---|---|---|
| peak hand speed (m/s) | 11.2 / 2.1 / 1.2 | 12.3 / 1.2 / 1.3 |
| peak hand accel (m/s²) | 167 / 35 / 23 | 173 / 33 / 30 |
| backswing time (s) | 0.43 / 0.27 / 0.36 | 0.25 / 0.28 / 0.10 |
| forward swing time (s) | 0.29 / 0.11 / 0.05 | 0.31 / 0.05 / 0.05 |
| follow-through (s) | 0.38 / 0.22 / 0.15 | 0.27 / 0.17 / 0.05 |
| forward path (m) | 1.18 / 0.22 / 0.23 | 1.37 / 0.23 / 0.24 |
| contact height (m) | 1.50 / 0.15 / 0.07 | 1.54 / 0.07 / 0.07 |
| contact in front (m) | 0.40 / 0.05 / 0.03 | 0.50 / 0.06 / 0.08 |
| contact to side (m) | 0.46 / 0.08 / 0.06 | 0.53 / 0.12 / 0.10 |
| elbow @contact (°) | 108 / 7 / 8 | 110 / 8 / 10 |
| elbow @backswing end (°) | 118 / 18 / 20 | 110 / 14 / 15 |
| shoulder rotation (°) | 40 / 18 / 8 | 52 / 8 / 9 |
| hip rotation (°) | 36 / 16 / 7 | 50 / 7 / 6 |
| shoulder–hip sep. (°) | 13 / 6 / 4 | 12 / 5 / 6 |
| peak hip rot. speed (°/s) | 252 / 40 / 36 | 269 / 28 / 25 |
| peak shoulder rot. speed (°/s) | 369 / 94 / 63 | 374 / 46 / 27 |
| hip peak timing (ms) | −109 / 110 / 25 | −90 / 29 / 25 |
| shoulder peak timing (ms) | −31 / 135 / 37 | −23 / 22 / 25 |
| elbow peak timing (ms) | 30 / 23 / 0 | 33 / 15 / 25 |
| knee bend, backswing end (°) | 62 / 7 / 7 | 57 / 11 / 5 |
| deepest knee bend (°) | 67 / 5 / 5 | 60 / 10 / 5 |
| weight shift (m) | 0.23 / 0.10 / 0.07 | 0.15 / 0.10 / 0.07 |
| COM lowering (m) | 0.06 / 0.08 / 0.08 | 0.05 / 0.05 / 0.04 |
| trunk lean (°) | 11 / 5 / 3 | 16 / 4 / 5 |

Timing resolution is one frame (16.7 ms), so robust SDs of 25 ms are ~1.5 frames. The gap between SD and
robust SD (e.g. shoulder peak timing 135 vs 37 ms in 6730) shows a few strokes where an event or a peak
lands on the wrong bump: per-stroke values have outliers, per-session medians are much more reliable.

## 3. Sensitivity on the real clip 6730 (and 6731)

Mean shift of each per-stroke metric versus the default run (matched strokes):

| change | peak hand speed | peak accel | contact height | contact in front / side | angles (elbow, rotations, knees) | timings |
|---|---|---|---|---|---|---|
| height −5 cm / +5 cm (∓2.8 %) | −2.8 % / +2.9 % | −2.7 % / +2.7 % | −4.7 / +4.0 cm | ≤ 2 cm | < 0.2° | ≤ 1 ms |
| focal −15 % | −2.2 % (6731 −2.7 %) | −2 % | 0 / +5 cm | **−8 / +10 cm (6730)**, −6 cm (6731) | < 2°, trunk lean +1…−3° | ≤ 10 ms |
| focal +15 % | +1.5 % (+2.1 %) | +1.4 % | 0 / +6 cm | ≤ 5 cm | < 2°, trunk lean −1…−3° | ≤ 16 ms |
| filter 8 Hz (vs 12) | −3.7 % / −5.9 % | **−18 %** | ≤ 2 cm | ≤ 3 cm | 1–4° | 5–22 ms |
| filter 16 Hz | +2.4 % / +4.1 % | **+16 % / +21 %** | ≤ 1 cm | ≤ 3 cm | 1–4° | 3–16 ms |
| RTMW3D depth instead of MotionBERT | 6730: only 1 of 25 strokes found; 6731: 17 found, 13 matching the default's 45; on those shoulder/hip rotation −44°/−39°, elbow −45° | | | | | |

- Height and focal mostly scale things; height error passes straight through to all lengths and speeds.
- Focal −15 % on 6730 rotated the whole world frame (pelvis-relative joints moved 13 cm), shifting
  "in front" vs "to the side" by ~9 cm each — those two metrics depend on the (unstable) facing direction.
- Peak acceleration depends as much on the filter choice as on the measurement (±18 % for 8 vs 16 Hz).
- MotionBERT vs RTMW3D depth on the same real clip differ by 13–14 cm pelvis-relative MPJPE: on real data
  at least one of them is that far off — a realistic lower bound on real depth error.

## 4. Physical check against the table

Partly feasible. The camera in 6730 is ~at table height, so the table top is invisible and no 4-point
calibration is possible. From the apron's thickness shrinking from ~57 to ~50 px between the table end and
the net (1.37 m), the table's long axis recedes ~16° from the image plane (crude, ±10°). The fitted
forehand hand direction at contact is −10° (6730) / −19° (6731), i.e. along the table within ~25–35° —
consistent with forehands played along the table, given how crude the measurement is. The same check shows
the world **+z ("facing") is 67–72° away from the swing direction** — it is the chest direction, not
"towards the table" as SCHEMA.md says. No scale check was possible (the player and table legs are at
unknown, different depths). Recommendation: a cheap real calibration would be 4 marked floor points or a
second short clip from behind the table.

## 5. Second clip end to end: IMG_6731 (77 s, 60 fps, player fully visible; IMG_6734 has the legs hidden by the net)

`eval/work/6731/` (run with `work/run_pipe.py eval/work/6731 ../videos/IMG_6731.MOV 1.80`, ~4 min).
45 strokes found: 43 forehand, 1 backhand, 1 unknown; handedness right (correct); 100 % valid frames,
reprojection 4.8 px. Checked visually (`eval/frames/6731_*.jpg`):
- Contact frames of strokes 1, 2, 10, 29, 31 are real forehands, but "contact" (= peak hand speed) is
  ~1 frame **after** ball contact (stroke 10: ball struck between frames 1201 and 1203, peak at 1203); at
  11 m/s one frame is ~18 cm of hand travel, so contact height/position read slightly late (hand higher,
  further into the follow-through).
- Stroke 30 "backhand" (frame 2912) is **not a stroke**: it is the hand dropping back after the forehand
  at 2890 (same pattern in 6730: "backhand" at 2175, 22 frames after a forehand).
- Stroke 45 "unknown" (4372) is a slow push/serve-like movement over the table — label fine.
- **Missed forehands**: 9 clear forehand peaks (frames 243, 381, 753, 1126, 2428, 2502, 2822, 3349, 4012,
  11–13 m/s) were dropped; frames 381, 753, 1126 checked visually: real forehands hitting the ball. Recall
  ≈ 43/52 ≈ 83 %. Cause: the forward-motion gate (bug 1). In the synthetic test the same gate drops
  40–65 % of strokes with the camera at the side of the table (az 0°).

## What to trust

| trust level | metrics | typical ± |
|---|---|---|
| good | peak hand speed (not with camera along the swing), elbow/hip/shoulder peak *timing* relative to contact, deepest knee bend, forward swing time | ±12 %, ±25–50 ms, ±6°, ±0.07 s |
| usable for session averages, not single strokes | contact height / in front / to side, shoulder & hip rotation, shoulder–hip separation, elbow angle at contact, trunk lean, weight shift | ±7–12 cm, ±7–13° |
| not trustworthy | peak hand acceleration, peak hip/shoulder rotation speed, backswing & follow-through time, elbow angle at end of backswing, knee bend at end of backswing, forward path length, COM lowering | ±20–40 % or larger than the real stroke-to-stroke variation |

Per-metric ±1 SD values are in `src/motion3d/uncertainty.json` (written by `eval/build_uncertainty.py`:
synthetic robust SD capped by the largest real stroke-to-stroke robust SD, plus synthetic bias, plus ±3.6 %
scale for height ±3 % and focal ±10 %, plus ±10 % filter dependence for acceleration). Comparisons with
references should only be called "different" when the gap is larger than about 2× these values.

## Recommendations for recording

1. **Camera at the side of the table, roughly perpendicular to the swing (as in 6730/6731), 4–5 m away.**
   Avoid filming from behind/in front of the player along the table: hand speed reads ~30 % low.
   A 45° position (diagonal, behind-side) gave the best balance of rotations and speeds in the test.
2. **60 fps minimum, 120 fps if the phone can do it at 1080p** (one frame at 60 fps = 18 cm of hand travel
   at contact; timing resolution 17 ms). Good light, fast shutter (less blur on the hand).
3. Camera **still** (tripod), **level**, at about hip-to-chest height (1.0–1.3 m); whole body including feet
   in frame for the whole clip with some margin above the racket; only one person fully visible.
4. **Enter the real height** (to the centimetre); every length and speed scales with it (5 cm ≈ 3 %).
5. Use the phone's main (1×) lens, no digital zoom (the focal default assumes ~65° FOV; ±15 % focal error
   costs only ~2 % in speed but rotates the "in front / to the side" split).
6. Record 20+ strokes of the same type and look at medians, not single strokes.

## Bugs / issues found in src/ (not fixed)

1. **Forward gate drops real forehands** — `strokes.py:77` (`v[2]/|v| < min_forward`, `min_forward=0.15`
   at `:64`). World +z is the mean chest direction (`fit.py:313`), which in a sideways forehand stance is
   ~70° from the swing direction, so many forehands have a forward fraction < 0.15 (6731: 9 of ~52 missed;
   synthetic side-of-table camera: 40–65 % missed). Fix: derive the stroke direction from the data (e.g.
   median hand-velocity direction at the top 10 speed peaks) and gate on that, or reject recovery
   movements by another rule (fix 2) and drop this gate.
2. **Recovery movement counted as a stroke** — `strokes.py:71`: `distance=int(0.35*fps)` allows a peak
   21 frames after a forehand; the hand dropping back from the follow-through becomes a "backhand"
   (6730 frame 2175, 6731 frame 2912). Fix: skip peaks that start before the previous stroke's `end`, or
   require ≥ 0.5 s between contacts, or require the peak to be ≥ 60 % of the neighbouring stroke peaks.
3. **NaN uncertainty in JSON** — `uncertainty.py:30` multiplies `rel` by `abs(value)`; for a NaN metric
   (`pipeline.py:91` keeps `value: None` but passes the NaN on) this returns NaN and `json.dumps` writes
   `NaN`, which is invalid JSON for the browser (verified). Fix: `if not math.isfinite(value): return None`.
4. **SCHEMA.md:11 says +z is "towards the table"**; it is the average chest direction (`fit.py:308-313`),
   ~70–90° from the table direction in a forehand drill. `contact_in_front` / `contact_side`
   (`strokes.py:132-133`) inherit this and also swap with small facing changes (focal −15 % moved each by
   ~9 cm). Fix: document it, or define +z from the hand's stroke direction / table axis.
5. **Depth gets shrunk** — `fit.py:227` (`log_dscale` prior σ = 0.3) together with smoothness terms gives
   depth scale 0.70–0.82 on noisy input (0.95 on clean input; real clips 0.79/0.82). Suggest fixing the
   depth scale to 1 for MotionBERT (already metric-consistent after `relative_depth`) or a tighter prior.
6. **Floor tilt error 4–15°** — `fit.py:296-302`: the floor normal comes from the slowest 40 % of foot
   points of the *noisy* fit. Suggest fitting the plane to per-frame minimum foot heights over planted
   intervals, and/or blending with a "camera roughly level" prior; trunk lean and contact height inherit it.
7. **Phase events are fragile** — `strokes.py:79-82`: `backswing_end`/`start`/`end` are argmins of speed,
   which jump between bumps (backswing time error SD 0.25 s, elbow-at-backswing bias +26°). Suggest using
   the reversal of the hand's velocity along the stroke direction instead of the speed minimum.
8. `contact` = peak hand speed lands ~1 frame after ball contact (checked visually); consider defining
   contact-position metrics 1 frame earlier, or interpolating the speed peak to sub-frame time.

## Reproduce

```
cd motion3d/eval
../.venv/Scripts/python synth.py all            # ~36 fits, ~15 s each on an RTX 3070 → out/synth/*.json
../.venv/Scripts/python summarize_synth.py      # → out/synth_summary.md / .json
../.venv/Scripts/python real.py ../work/6730 1.80   # repeatability + sensitivity → out/real/6730_summary.json
../.venv/Scripts/python real.py work/6731 1.80
../.venv/Scripts/python build_uncertainty.py    # → ../src/motion3d/uncertainty.json
```
(set `PYTHONIOENCODING=utf-8` on Windows consoles.)

## Update after the study (fixes applied)

- **Stroke gate (bugs 1 and 2) fixed** in `strokes.find_strokes`: a peak now counts when the hand moves along the
  clip's dominant swing direction (speed-weighted mean of the hand direction at all candidate peaks), not along
  the chest direction. Re-run: IMG_6731 finds all 52 forehands with no false strokes (was 43 + 2 false);
  synthetic side-of-table camera at 4.5 m matches 23 of 23 strokes (was 12 of 21). IMG_6730 still has two
  low-speed "strokes" in the walk-in before the drill starts.
- **NaN uncertainty (bug 3) fixed**: `metric_uncertainty` returns `None` for a missing or non-finite value.
- **SCHEMA (bug 4) fixed**: `+z` is documented as the chest direction.
- Still open: depth-scale shrinkage (bug 5), floor tilt (bug 6), fragile phase events (bug 7), contact one
  frame late (bug 8). These are next on the improvement list.

## Update 2: new fit defaults, steadier events, racket head, ball contact

**Fit defaults from an ablation** (`eval/ablate.py`, 8 variants × 4 synthetic cameras, results in `eval/out/ablate/`).
The learned depth scale shrank depth by 20–30% and biased angles; it is now fixed (`learn_depth_scale=False`), the
depth weight is 3, and the floor normal blends the planted-feet plane with camera-up.

| variant (pooled over 4 cameras) | root-rel. error (m) | up error (°) | trunk rotation err median / robust SD (°) | elbow (°) | knee (°) | trunk ang. speed (°/s) |
|---|---|---|---|---|---|---|
| old default (learned depth scale) | 0.144 | 10.1 | −8.2 / 8.8 | −11.2 / 20.6 | −14.3 / 13.6 | −48 / 153 |
| fixed depth scale, depth weight 3 | — | — | 0.0 / 9.8 | 8.1 / 16.0 | −7.1 / 15.9 | 9 / 66 |
| + blended floor (new default) | 0.134 | 6.4 | | | | |

**Phase events** now come from the hand position along the swing direction (backswing end = furthest back,
end = furthest forward) instead of speed minima. Knee bend is the deepest bend within ±0.1 s of the backswing end.

**Full synthetic grid re-run with the new defaults** (`eval/out/synth_summary.md`; old one in `synth_summary_v1.md`).
Bias / robust SD, 9 nominal MotionBERT runs pooled, before → after:

| metric | before | after |
|---|---|---|
| peak hand speed (m/s) | −1.0 / 1.42 | −0.55 / 1.45 |
| forward swing time (s) | +0.053 / 0.099 | −0.024 / 0.050 |
| follow-through time (s) | −0.035 / 0.099 | +0.015 / 0.025 |
| elbow at backswing (°) | +26 / 21 | −6 / 13 |
| elbow at contact (°) | −7.8 / 17 | +6.0 / 22 |
| trunk rotation (°) | −8.4 / 10.1 | +6.9 / 10.6 |
| hip rotation (°) | −9.1 / 8.4 | −2.1 / 6.3 |
| knee bend at backswing end (°) | −13.3 / 9.1 | −1.1 / 11.1 |
| peak hip turn speed (°/s) | +55 / 97 | +48 / 39 |
| peak trunk turn speed (°/s) | +30 / 141 | +9 / 67 |
| contact side (m) | +0.07 / 0.10 | +0.10 / 0.15 |

Most biases shrank and the turn speeds are now usable (about ±14%). Elbow at contact and contact position got
slightly noisier. `src/motion3d/uncertainty.json` was rebuilt from this grid plus the re-run real clips.

**Racket head (new, experimental).** `src/motion3d/racket.py` tracks the blade by colour and motion near the
hand around each contact and lifts it to 3D at a self-calibrated distance from the wrist (`eval/racket/README.md`).
Forehands: about 14–15 m/s peak, 1.2–1.35 × hand speed; the blade is found in about 89% of frames from −5 to 0.
Shown only when the blade was found in at least 60% of the frames before contact. ±20%. Tuned on red rubber with a
front-on camera; it will need work for other set-ups. Adds about 1.5 min per clip (video decoding).

**Ball contact (new).** `eval/ball/` detected the ball and fitted its in/out path to find when it meets the
racket: 16 hand-checked strokes put it 1.6 ± 0.4 frames (about 25 ms) **before** peak hand speed, never after;
46 detector-fitted strokes give −1.2 ± 0.7 frames. Per-stroke ball fits (±0.5 frame) do not beat a constant, so
"at contact" metrics (contact position, elbow angle, trunk lean) are now read at peak − 25 ms, interpolated
(`stroke.ball_contact_frame`). The synthetic ± for these metrics was measured just before this shift (1.5 frames;
the effect on the ± is small). The ball detector (no licence file) is not part of the app.

**Turn-round filter.** A swing candidate with more than 120° of hip turn is the player turning round (e.g. walking
off), and is dropped. This removed a fake "backhand" at the start of IMG_6730.

## Jitter: where it came from and what changed

Measured on IMG_6730 (cached pose, height 1.80 m), drill frames 240–2500, same code with the fixes switched off
("before", `work/jitter/run_old.py`) and on ("after", the default). Tools: `work/jitter/` (`jmetrics.py`,
`run.py`, `final_cmp.py`, `synth_j.py`).

**Source.** The 2D keypoints are fine inside the drill (median 1–3 px above 6 Hz) and MotionBERT's depth for its 17
joints is smooth (1–3 mm RMS above 6 Hz). The jitter came from the depth of the 12 joints MotionBERT does not have
(toes, heels, knuckles, ears): their depth is the per-frame RTMW3D offset to the parent joint, which flickers by
**30–80 mm RMS above 6 Hz**. With the depth weight of 3 the fit followed it, so feet slid and hands wobbled in depth;
the 12 Hz display filter let most of it through. No left/right swaps were found in this clip; short depth-order flips
were rare (0–2 per joint pair).

**Changes (defaults).**
1. `fit.smooth_child_depth`: those child depth offsets are median-filtered (5 frames) and low-passed at 4 Hz before the
   fit (`fit(child_depth_hz=4.0)`, 0 = old behaviour). The size of the offset is fixed by the bone length and the 2D
   keypoints anyway; the target only has to say in front / behind.
2. `kinematics.adaptive_lowpass` (used by `series`, `adaptive=True`): per joint, 12 Hz while the joint moves faster
   than 1.2 m/s, 3 Hz below 0.4 m/s, blended, widened by 0.12 s around fast movement. Swing peaks are untouched by
   construction (identical speed peaks and timing on the real clip).
3. `fit.smooth_2d_display` → `result.pose2d`: low-confidence points and isolated spikes are interpolated, then the same
   speed-adaptive filter in pixels (near-raw when fast). The fit still uses the raw keypoints.
4. Viewer (`web/src/util/interp.ts`, `Viewer3D.tsx`): the 3D skeleton is interpolated between analysed frames at the
   extrapolated media time. The default playback is 0.25×, where the video shows a new frame only every 4 screen
   refreshes and the skeleton used to step at 15 Hz.

| IMG_6730, display skeleton (`result.pose3d`) | before | after |
|---|---|---|
| RMS above 6 Hz, all joints (mm) | 16.4 | 8.1 |
| … feet / legs / core / head (mm) | 27.9 / 6.3 / 4.6 / 5.3 | 9.7 / 4.9 / 4.1 / 3.7 |
| … playing hand / free hand (mm) | 17.3 / 18.1 | 12.6 / 7.8 (part of this is the real swing) |
| planted-foot slide (m/s RMS) | 1.20 | 0.29 |
| bone-direction flicker (° RMS 2nd diff.) | 7.35 | 3.84 |
| hand speed flicker when still (m/s per frame) | 0.44 | 0.10 |
| 2D overlay above 6 Hz, median / RMS (px) | 1.57 / 4.14 | 1.01 / 3.43 |
| reprojection median (px) | 6.5 | 5.6 |
| strokes found | 25 | 25 (same contacts ±1 frame) |
| peak hand speed, 22 drill strokes | — | −0.96 % mean, max 4.1 % on one stroke |

The raw fit output (before the display filter) went from 19.9 to 5.5 mm RMS above 6 Hz and the planted-foot slide
from 4.3 to 0.39 m/s.

**Synthetic camera grid** (9 MotionBERT placements, `work/jitter/synth_j.py`; truth = the old IMG_6730 result, which
itself contains the old child-joint jitter, so it slightly favours the old fit). Median error / mean abs error:

| | before | after (child depth 4 Hz + adaptive) |
|---|---|---|
| strokes matched / detected (207 true) | 207 / 251 | 207 / 214 (37 fewer false strokes) |
| MPJPE world / root-relative (m) | 0.188 / 0.138 | 0.178 / 0.127 |
| peak hand speed (m/s) | +0.06 / 1.42 | −0.24 / 1.48 |
| forward swing time (s) | −0.017 / 0.071 | −0.034 / 0.079 |
| backswing time (s) | −0.067 / 0.242 | +0.017 / 0.202 |
| elbow at contact (°) | +4.5 / 15.5 | +4.6 / 16.5 |
| trunk rotation (°) | +8.4 / 11.5 | +8.8 / 12.1 |
| hip rotation (°) | −1.8 / 6.4 | −1.4 / 6.6 |
| peak hip turn speed (°/s) | +12 / 68 | +8 / 65 |
| contact height (m) | +0.013 / 0.096 | +0.011 / 0.076 |
| contact side (m) | +0.059 / 0.103 | +0.057 / 0.087 |

Stroke metrics are within noise of before (some a little better, some a little worse); false strokes and position
error dropped. The adaptive filter alone leaves peak hand speed, acceleration and contact frames unchanged (one
backswing start moved 2 frames); its largest effect is
peak hip turn speed (real clip −5 °/s mean, −18 °/s max; grid bias +11 → +8 °/s); angles move < 1°, positions < 5 mm.

**Tried, not adopted.** Depth weight 1 (with the child smoothing): reprojection 5.4 → 4.5 px on the grid, slightly
smoother, stroke metrics mixed (hip turn speed bias +11 → +20 °/s); left for the body-scale work. Depth weight 0: 1.3 px
reprojection but more jitter and +5 % (up to +14 %) peak hand speed. Higher cut-offs for the hand's depth offset (6, 8 Hz)
did not reduce the single-stroke 4 % peak change and added jitter. Stronger adaptive thresholds (0.6 / 2.0 m/s) smooth
more but lower peak hip turn speed by ~20 °/s on the real clip. Foot locking: on this drill the feet really shuffle
(median 0.7 m/s at 2 Hz), so there was little planted time to lock.
