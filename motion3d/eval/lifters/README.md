# Alternative 3D lifters vs the MotionBERT default

Question: does another temporal 2D→3D lifter, or a test-time average, give better 3D and stroke metrics than the
current default (`depth_source="motionbert"`: MotionBERT `FT_MB_release_MB_ft_h36m`)?

**Short answer: no clear winner. We keep the default.** The MotionBERT ensemble (`mb_ens`) is slightly better on
almost every number, but the gains are 1–3 % and cost 35 % more fit time. The average with RTMW3D depth
(`mb_rtm_avg`) looks best on the synthetic positions, but that comes from how the synthetic test models RTMW3D
depth (see caveat 1), and on the real clip it halves the trunk and pelvis rotation.

## What was tried

All candidates are new `depth_source` values for `fit.fit`. The default is unchanged. They map to checkpoints in
`fit.DEPTH_SOURCES` and `lifter.VARIANTS`:

| depth_source | what it is |
|---|---|
| `motionbert` (default) | MotionBERT pretrained, then fine-tuned on Human3.6M (`checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin`) |
| `mb_pretrain` | MotionBERT pretrained only: 2D→3D on AMASS + H36M with synthetic 2D noise and masking, no H36M fine-tune. More varied motion, so in theory more robust for fast or unusual moves |
| `mb_lite` | MB-lite (dim 256), fine-tuned on H36M with non-root-relative output. This is the model the authors' own in-the-wild demo (`infer_wild.py`) uses |
| `mb_ens` | test-time average of the `motionbert` and `mb_pretrain` relative depth (two forward passes, each with flip averaging) |
| `mb_rtm_avg` | test-time average of the `motionbert` relative depth (in metres) and the RTMW3D per-joint relative depth (option (c) in the brief) |

Input handling is the same for every variant: 50 Hz resampling, 243-frame windows with half overlap, image-normalised
coordinates and flip averaging. The fit settings are also the default ones.

**Downloaded:** both files come from the authors' Hugging Face repo `walterzhu/MotionBERT` (revision 370a9196).
That repo's LICENSE file is Apache-2.0, the same as the default checkpoint already in use.
- https://huggingface.co/walterzhu/MotionBERT/resolve/main/checkpoint/pretrain/MB_release/latest_epoch.bin (169,958,969 bytes)
- https://huggingface.co/walterzhu/MotionBERT/resolve/main/checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin (64,099,897 bytes)

Both load with `strict=True` into the vendored DSTformer. (The training data, H36M and AMASS, have their own
research licences. That applies to the default model too.)

**Not tried:**
- MotionAGFormer (TaatiTeam/MotionAGFormer). The code is Apache-2.0, but the weights are only on Google Drive. They
  are not on Hugging Face or in GitHub releases (the repo has 0 releases), so they are outside the
  allowed-source rule.
- MotionBERT `MB_train_h36m` (trained from scratch on H36M, no pretraining). It would be less suited to wild motion
  than the default, so it was left out.

## How to reproduce (from `motion3d/eval`)

```
python synth.py nominal --srcs motionbert,mb_pretrain,mb_lite,mb_rtm_avg,mb_ens --out lifters/synth   # ~20 s/run, 45 runs, ~15 min
python lifters/compare.py synth                 # -> eval/out/lifters/compare_synth.md/.json
python lifters/compare.py real 6730 1.80        # fits cached in eval/out/lifters/real/, -> compare_real_6730.md/.json
```

`synth.py` gained `nominal` (the 9 nominal cameras), `--srcs` and `--out`. `--only <substring>` still picks a subset.
The `motionbert` rerun reproduces `eval/out/synth_summary.md` exactly (root-relative 13.8 cm, depth 15.2 cm).

## Synthetic nominal grid (9 cameras: azimuth 0/45/90° × 3/4.5/6 m; means, cm)

| source | MPJPE world | MPJPE root-rel | depth RMSE | hand root-rel | root-rel az0/45/90 | depth az0/45/90 | strokes match/gt/est | fit s |
|---|---|---|---|---|---|---|---|---|
| **motionbert** | 18.8 | 13.8 | 15.2 | 16.7 | 12.2 / 12.6 / 16.6 | 12.3 / 13.6 / 19.8 | 207/207/251 | 17 |
| mb_pretrain | 18.8 | 13.7 | 15.2 | 16.9 | 10.8 / 12.5 / 17.6 | 10.7 / 13.5 / 21.4 | 207/207/**223** | 16 |
| mb_lite | 19.5 | 14.1 | 15.7 | 15.6 | 12.5 / 13.3 / 16.4 | 12.8 / 14.8 / 19.5 | 207/207/243 | 19 |
| mb_ens | 18.7 | 13.6 | 14.8 | 16.7 | 11.9 / 11.9 / 17.0 | 11.0 / 12.8 / 20.7 | 207/207/237 | 23 |
| mb_rtm_avg | **16.3** | **11.8** | **10.9** | **12.6** | 11.4 / 10.1 / 13.9 | 10.6 / 8.5 / 13.5 | 207/207/253 | 21 |

For reference, RTMW3D depth alone scores 13.2 cm root-relative and 10.4 cm depth on this grid (`synth_summary.md`).

Stroke metrics: bias / robust SD of est − truth, from 207 matched strokes pooled over the 9 runs. Speed,
acceleration, path and angular velocities are relative.

| metric | truth SD | motionbert | mb_pretrain | mb_lite | mb_ens | mb_rtm_avg |
|---|---|---|---|---|---|---|
| peak_hand_speed | 1.5 m/s | +1% / 13% | +2% / 13% | −0% / 13% | +2% / 13% | +2% / 11% |
| peak_hand_accel | 25 | +25% / 30% | +19% / 29% | +22% / 24% | +21% / 28% | +29% / 26% |
| forward_path_length | 0.26 m | +12% / 31% | −2% / 26% | +8% / 29% | +3% / 29% | +14% / 21% |
| contact_height (m) | 0.10 | 0.027 / 0.111 | 0.004 / 0.093 | 0.057 / 0.124 | −0.001 / 0.105 | 0.052 / 0.128 |
| contact_in_front (m) | 0.047 | 0.031 / 0.128 | −0.062 / 0.115 | 0.028 / 0.130 | −0.021 / 0.119 | 0.044 / 0.085 |
| elbow_angle_contact (°) | 6.9 | 3.6 / 19.8 | −12.1 / 22.4 | 10.3 / 22.8 | −2.8 / 21.2 | 2.9 / 15.7 |
| elbow_angle_backswing (°) | 5.2 | −6.0 / 13.1 | −3.6 / 16.1 | −5.5 / 11.4 | −5.1 / 13.0 | −4.4 / 13.2 |
| trunk_rotation (°) | 8.5 | 6.9 / 10.6 | −0.2 / 11.1 | 4.1 / 14.2 | 4.1 / 11.3 | 4.2 / 11.0 |
| pelvis_rotation (°) | 7.7 | −2.1 / 6.3 | 0.2 / 10.9 | −4.5 / 6.6 | −0.4 / 6.8 | 1.7 / 15.0 |
| x_factor_max (°) | 6.8 | 3.9 / 8.9 | 2.7 / 8.5 | 3.9 / 8.7 | 2.3 / 8.2 | **14.3** / 11.0 |
| peak_pelvis_angvel | 42 °/s | +5% / 16% | +34% / 35% | −6% / 21% | +17% / 23% | **+100%** / 57% |
| peak_trunk_angvel | 66 °/s | +3% / 18% | +1% / 30% | −4% / 33% | +2% / 23% | **+52%** / 38% |
| knee_flexion_backswing (°) | 4.8 | −1.1 / 11.1 | −4.6 / 10.2 | 1.4 / 15.8 | −2.7 / 10.9 | 1.9 / 7.3 |
| trunk_lean_contact (°) | 3.8 | 9.2 / 5.8 | 5.3 / 4.8 | 3.3 / 5.5 | 7.6 / 5.0 | 6.7 / 6.2 |

The timing metrics (phase durations, t_*_peak) differ between sources by about one or two video frames at most. A robust SD of 24.8 or 49.6 ms is 1.4826 × one or two 60 fps frames.
The full 23-metric table is in `eval/out/lifters/compare_synth.md`.

Robust SD compared with motionbert's, across the 23 metrics (lower / higher / mean ratio):

| source | lower | higher | mean ratio |
|---|---|---|---|
| mb_ens | 13 | 10 | 1.04 |
| mb_lite | 9 | 11 | 1.07 |
| mb_pretrain | 10 | 11 | 1.13 |
| mb_rtm_avg | 12 | 8 | 1.13 |

## Real clip 6730: forehand stroke-to-stroke spread (24 FH, height 1.80 m)

Fits are in `eval/out/lifters/real/`. `work/6730/result.json` was not touched. Values are median / robust SD.

| metric | motionbert | mb_pretrain | mb_lite | mb_ens | mb_rtm_avg | rtmw3d |
|---|---|---|---|---|---|---|
| strokes (FH) | 26 (24) | 26 (24) | 26 (24) | 25 (23) | 25 (24) | 26 (25) |
| root-rel diff vs motionbert (cm) | 0 | 5.5 | 5.7 | 3.8 | 9.5 | 16.9 |
| peak_hand_speed (m/s) | 11.6 / 1.02 | 11.9 / 1.02 | 11.1 / 1.02 | 11.9 / 0.94 | 12.1 / 1.13 | 12.5 / 1.41 |
| elbow_angle_contact (°) | 133 / 5.4 | 116 / 7.9 | 144 / 6.2 | 125 / 4.1 | 113 / 6.9 | 85 / 10.7 |
| trunk_rotation (°) | 39.1 / 8.0 | 31.1 / 6.6 | 44.7 / 5.1 | 34.3 / 7.4 | **17.9** / 3.3 | 4.9 / 2.8 |
| pelvis_rotation (°) | 39.1 / 7.3 | 35.4 / 5.0 | 38.1 / 5.3 | 37.8 / 4.1 | **21.4** / 3.2 | 3.6 / 1.5 |
| x_factor_max (°) | 15.5 / 7.0 | 13.3 / 6.8 | 14.7 / 9.4 | 13.0 / 5.9 | 9.1 / 4.1 | 9.3 / 5.0 |
| peak_pelvis_angvel (°/s) | 311 / 35 | 334 / 39 | 237 / 31 | 323 / 33 | 230 / **112** | 159 / 163 |
| peak_trunk_angvel (°/s) | 519 / 65 | 457 / 69 | 434 / 43 | 488 / 62 | 410 / 102 | 150 / 55 |
| knee_flexion_min_backswing (°) | 81.6 / 4.9 | 73.0 / 6.1 | 83.6 / 4.4 | 76.5 / 5.1 | 61.0 / 5.3 | 56.3 / 11.3 |
| contact_in_front (m) | 0.32 / 0.03 | 0.26 / 0.06 | 0.36 / 0.06 | 0.28 / 0.05 | 0.26 / 0.02 | 0.20 / 0.01 |
| trunk_lean_contact (°) | 13.3 / 6.1 | 12.4 / 4.9 | 16.5 / 5.5 | 11.1 / 5.2 | 9.8 / 4.5 | 10.8 / 3.0 |

All rows are in `eval/out/lifters/compare_real_6730.md`.

## Reading the numbers

- **mb_pretrain** (the "wilder" pretrained model) is not better overall. It ties on positions: better at
  az 0/45, worse at az 90. It shifts the elbow angle by −12° (synthetic) and −17° (real) and overestimates pelvis
  angular velocity by 34 %. One plus: it finds far fewer false extra strokes on the synthetic grid (16 versus 44
  for the default).
- **mb_lite** is slightly worse on positions and has wider trunk and knee errors. Its only win is a lower hand error.
  Not useful here.
- **mb_ens** is the most consistent small gain. Root-relative error is 13.6 cm versus 13.8, depth 14.8 versus 15.2,
  and the false extra strokes drop from 44 to 30. It has a lower robust SD on 13 of 23 metrics, but the mean ratio
  is 1.04, so it is not better on average. Pelvis angular velocity bias rises from +5 % to +17 %. On the real clip
  it is a little more repeatable: hand speed SD 0.94 versus 1.02 m/s, elbow 4.1° versus 5.4°, pelvis rotation
  4.1° versus 7.3°. All of these are within noise for 24 strokes. Cost: one extra 170 MB checkpoint and +35 % fit time.
- **mb_rtm_avg** wins clearly on synthetic joint positions (−2 cm root-relative, −4.3 cm depth, −4 cm hand). But it
  gives x-factor +14°, pelvis angular velocity +100 % and trunk angular velocity +52 %, because the per-frame
  RTMW3D depth jitter turns into rotation speed. On the real clip it pulls trunk and pelvis rotation from about
  39° down to 18–21°, towards RTMW3D's near-flat 4–5°. Pelvis angular velocity robust SD triples. **Do not use.**

## Caveats (why the synthetic test can't settle this alone)

1. **The synthetic RTMW3D depth is optimistic.** `common.make_track` sets it to the true depth plus white noise
   (7 cm) and a slow 3 cm bias, with no flattening. On real video, RTMW3D depth is strongly compressed (real-clip
   trunk rotation 5° versus 39°). Any blend that includes RTMW3D therefore looks better on the synthetic grid than
   it can be in reality. `mb_rtm_avg` falls into exactly this trap.
2. **The ground truth comes from the default model.** The synthetic motion is `work/6730/result.json`, which the
   MotionBERT-ft pipeline produced. The default lifter therefore sees motion in "its own" style, and the
   comparison is likely tilted in its favour by an unknown amount.
3. **Model dependence is itself a large uncertainty.** On the real clip, the three MotionBERT checkpoints disagree
   on stroke medians by more than their stroke-to-stroke SD:
   - elbow angle at contact: 116–144°
   - trunk rotation: 31–45°
   - knee flexion: 73–84°
   - pelvis angular velocity: 237–334 °/s

   The synthetic test predicts the direction of these shifts (pretrain −12°, lite +10° on elbow angle), so they are
   real model biases, not noise. Absolute joint angles from one lifter should be read with roughly ±10° of model
   uncertainty, on top of ACCURACY.md.
4. Each configuration uses one noise seed, 9 cameras and 207 matched strokes. Differences under about 0.3 cm in
   MPJPE, or under about 10 % in robust SD, should be treated as ties.

## Recommendation

- **Keep `motionbert` as the default.** No alternative beats it clearly on both the synthetic grid and the real
  clip, and the main candidates trade a small position gain for a larger bias in rotation speed.
- `mb_ens` is the one worth keeping available. It never does much worse, and the false extra strokes drop. Switch to
  it only if a second real clip (6731) confirms the repeatability gain, and only if +35 % fit time is acceptable.
- Never blend in raw RTMW3D depth. If RTMW3D depth is ever reused, it would need temporal smoothing and a
  scale/flattening correction first, and it would need to be checked on real clips, not this synthetic test.
- A cheap use of the existing variants: run `mb_pretrain` next to the default and report the difference between
  them as a model-uncertainty band on joint angles.
- Next candidate worth the effort: a lifter trained on more varied or faster motion, with weights on Hugging Face or
  GitHub releases. MotionAGFormer and similar models would qualify once their authors publish weights there.
