# Table, ball, 3D trajectory, spin and bounce: research and build plan (2027-01-02)

Set-up: one phone on a tripod, side-on, roughly at table height, 60–120 fps (sometimes 240), RTX 3070 Laptop 8 GB.
Nothing was downloaded. Sources were papers, project pages and READMEs. Licences marked (?) were not checked in a LICENSE file.

## 0. The constraint that decides everything: camera height

`eval/table/README.md` already showed the key fact. In our clips the phone is 6–8 cm above the table top, so the top is edge-on. A 4-corner or homography calibration needs about 6° of elevation, for example a camera height of at least 1.2 m at 3.5 m.

The same geometry limits the ball. A bounce at depth d, moved by Δ across the table, moves in the image by about `f·h·Δ/d²` px, where h is the camera height above the table top. With f = 1580, d = 4 m and Δ = 0.3 m:

| h above the top | image shift for 30 cm across the table | Across-table landing position |
|---|---|---|
| 0.07 m (current clips) | ≈ 2 px | not measurable from the bounce |
| 0.5 m | ≈ 15 px | ±10 cm |
| 1.0 m | ≈ 30 px | ±5 cm |

Along-table (X) and vertical (Z) motion lie in the image plane in a side-on view, so they are well observed at any height. **Recommendation: raise the phone to 1.2–1.6 m, side-on, 3–4 m from the side line.** The skeleton still works from there. The table becomes a quad, placement maps get a usable across-table axis, and the 4-corner calibration in `tablecal.py` starts working. Keep the low side-view path (vanishing points + net) as a fallback.

## 1. Table detection, calibration and the table frame

| Rank | Approach | Repo / licence | Notes |
|---|---|---|---|
| 1 | **Our `tablecal.py`**: classical quad detection + Zhang focal + IPPE PnP; side view: vanishing points + net | ours | Already validated: f ±1 %, up ±0.1°, height ±2 cm when elevation ≥ 6° (synthetic). Needs a median background with the player masked out. No downloads. |
| 2 | 13-keypoint table detector (4 corners, side midpoints, net points) + RANSAC calibration | [KieDani/UpliftingTableTennis](https://github.com/KieDani/UpliftingTableTennis), **GPL-3.0** | 2.7–5.8 px keypoint reprojection error on broadcast footage (high, oblique cameras). About 19 fps on a V100. GPL makes it fine for personal or research use only. Not trained for edge-on views. |
| 3 | Table segmentation: U-Net++ with a RegNetY encoder (~2 M params, 0.92 mIoU), then edge lines, corners, PnP and a focal-length refinement | TT3D ([project page](https://cogsys-tuebingen.github.io/tt3d)); no code found | The authors report that SAM and Depth-Anything confuse the table's side surfaces. Calibration fails under occlusion and at low elevation. We can reproduce the idea with a small segmentation net trained on our own labelled frames. |

**Table frame (do this now; no new models).** Origin at the table centre on the top surface. X along the table toward the far end, Y across it, Z up. With the calibration from `tablecal` (K, R, t plus the floor), transform the fitted skeleton by the rigid table→camera transform, and rescale with the table's metric scale. This also addresses the 0.80× depth problem from `eval/table`: the scale now comes from the table, not from body proportions. Report for the player: distance from the end line, lateral offset from the centre line, contact height above the table, and contact point relative to the table.

## 2. 2D ball detection and tracking

Benchmark on the BlurBall TT dataset (26 amateur and pro recordings), from [arXiv 2509.18387](https://arxiv.org/html/2509.18387v2):

| Model | F1 | Params | FPS (their GPU) | Code / licence |
|---|---|---|---|---|
| **BlurBall** (HRNet + SE, blur-aware) | **96.5** | 1.5 M | 79 | Project page [cogsys-tuebingen.github.io/blurball](https://cogsys-tuebingen.github.io/blurball); the dataset is public; a code licence was not found |
| WASB (1-step) | 96.0 | 1.5 M | 42–95 | [nttcom/WASB-SBDT](https://github.com/nttcom/WASB-SBDT), MIT (?) |
| TrackNetV3 | 95.9 | 17.8 M | 77 | [qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3), MIT (?); badminton weights |
| TrackNetV2 | 91.6 | 11.3 M | 85 | MIT variants exist |
| Segformer++ B0/B2 | – | – | 18 on V100 | UpliftingTT, GPL-3.0; BlurBall-pretrained. Already wrapped in `backend/src/ttcoach/ball/uplifting_adapter.py` at about 1.8 frames/s on the 3070. Too slow for 120–240 fps clips. |
| TTNet / OpenTTGames | – | – | real-time | Official code not released; unofficial MIT re-implementations exist; the dataset is CC BY-NC-SA |

**What suits amateur phone video:** at 120–240 fps with a static tripod, the ball is a small, moving, bright or orange blob against a mostly static background. A **classical detector** should reach most of the learned models' recall here, because the ball moves through clean, static background.

- Model the background with a running median.
- Build a motion mask by thresholding |frame − background| together with a 3-frame difference.
- Filter by colour (HSV white or orange) and by shape (area consistent with a 40 mm ball at the calibrated depth, circularity, or elongation along the blur direction).
- Reject blobs inside the player's box unless they continue a trajectory.
- Link candidates with a **trajectory-first tracker**: RANSAC parabola fits over windows of 5–9 frames in image space. Keep a candidate only if it fits a ballistic arc. Bridge gaps of up to about 10 frames by prediction.

The blur streak is a feature, not noise. Its length divided by the exposure time gives image speed, and its centre is the ball position (the BlurBall insight). Expect 90–95 % recall during rallies, and fewer false positives than per-frame CNNs once the trajectory gate is applied. If it falls short, WASB (MIT, 1.5 M params, runs on the 3070 at ≥ 100 fps) is the upgrade path. Fine-tune it on our own clips, auto-labelled by the classical detector.

## 3. 3D trajectory and spin from one camera

**Physics model** (TT3D, [arXiv 2504.10035](https://arxiv.org/html/2504.10035v1)):

`a = g − k_d |v| v + k_m (ω × v)`, with k_d ≈ 0.5ρC_dA/m (C_d ≈ 0.4–0.5) and k_m from C_L(S), where S = rω/|v|.

Bounce: Coulomb friction with rolling/sliding switching (e ≈ 0.85–0.9, μ ≈ 0.25–0.3). Fit each flight segment's initial state [p₀, v₀, ω] by least squares (scipy `least_squares` is enough; TT3D uses IPOPT) on the 2D reprojection error. Anchor the fit on the bounce (ball centre = table plane + r). TT3D reports 8.9 cm MAE for side views and 14.5 cm for oblique views at **25 fps**, where the bounce time alone is uncertain by about 40 ms. At our 120 fps that uncertainty drops to about 8 ms.

**Observability in a side-on view:**

- **Topspin / backspin** bends the arc vertically, in the image plane. At 10 m/s with C_L ≈ 0.2–0.3, the Magnus acceleration is 5–8 m/s², so over a 0.3 s flight the arc departs from a drag-only arc by 20–40 cm. That is about 100 px, against roughly 1–2 px of noise. Topspin/backspin sign: > 95 %. Spin magnitude class (no spin / light / medium / heavy): feasible, about ±30 %.
- The bounce adds a second cue. Topspin kicks forward and low; backspin checks up. This is the most reliable cue in the whole list.
- **Sidespin** curves the ball in depth, and depth is weakly observed. It is only usable with an elevated camera, plus apparent ball size (16 px diameter at 4 m, so ±1 px means ±6 % depth).
- Learned alternative: the UpliftingTT back end (GPL-3.0) gets 89.5–97 % topspin/backspin accuracy on broadcast footage. It was trained on synthetic data at 20–60 fps with high cameras, and no rpm error is reported. A useful cross-check, but not a dependency.

**Realistic accuracy by frame rate** (estimated from the numbers above; not yet measured on our clips):

| fps | 3D position (side-on, elevated) | Speed | Spin |
|---|---|---|---|
| 60 | 10–15 cm | ±10 % | sign ~90 %; class is coarse |
| 120 | 5–10 cm | ±5 % | sign > 95 %; 3–4 classes |
| 240 | 3–8 cm | ±3 % | + magnitude ±25 %; logo (see below) |

**Spin from the logo or seam:** sampling needs fps > 2× the spin in rps. Amateur loops spin at 40–100 rps, so 240 fps is borderline. The ball is about 16 px across, so the logo is a few pixels, and motion blur at phone exposure times usually wipes it out. Even an event camera gives 10.7 ± 17.3 rps error ([Gossard CVPRW'24](https://arxiv.org/abs/2404.09870)). SpinDOE ([project page](https://cogsys-tuebingen.github.io/spindoe)) needs a dotted ball and 350 fps. **Not realistic for our set-up; skip it.** A "drawn-line practice ball" could be an optional gimmick for 240 fps slow serves.

## 4. Bounces, landing map and hit timing

- **Bounce** = a kink in the 2D track where vertical velocity flips sign, at a row consistent with the table top. Refine it by intersecting the pre- and post-bounce arc fits (sub-frame). The 3D landing point comes from the fitted trajectory. X is good at any camera height; Y needs h ≥ 0.5 m (§0). Check the side of the net and the in/out rule to classify each ball.
- **Hit timing from audio (strongly recommended).** ffmpeg is already installed (`C:\ffmpeg\bin`).
  - Extract mono 48 kHz audio.
  - Detect onsets with a spectral flux of about 1 ms resolution on a 2–8 kHz band, using numpy and scipy only.
  - Racket contacts (duller, lower-frequency content) and table bounces (sharp, brighter clicks) separate by spectral centroid. Classify by alignment: an onset near a visual bounce kink is a bounce; one near the wrist-speed peak is a hit.
  - Precision is about 1 ms, against 4–16 ms per video frame.
  - Phone audio-video offset is usually 0–50 ms and constant per file. Estimate it per clip by matching audio bounce onsets to visual bounce times (median residual), then apply it to the hits.
  - This replaces the current "peak − 25 ms" contact heuristic with a measurement.
  - It also gives tempo and reaction time: from the opponent's contact (audio) to the player's first movement (pose), and to our contact.

## 5. Build plan (stages 1–5 need no new downloads)

1. **Table frame + scale (1–2 days).** Use `tablecal` when elevation ≥ 6°, otherwise the side-view vanishing points. Express the skeleton and racket in the table frame, rescale by table metrics, and add a "raise your phone" hint when the table is edge-on.
2. **Audio events (1 day).** `motion3d/src/motion3d/audio.py` gives onsets, a hit/bounce classifier and the A/V offset. Evaluate on our clips by listening and by checking against wrist-speed peaks.
3. **Classical ball detector + ballistic tracker (2–3 days).** Background and motion masks, blob filtering, RANSAC arcs, blur-streak centre and speed. Evaluate against about 300 hand-clicked frames (and against the existing uplifting adapter as a reference).
4. **Physics fit (2–3 days).** Drag + Magnus + bounce model, fitted per segment with `least_squares`, anchored on bounces (plus audio hit times as segment boundaries). Outputs: incoming and outgoing speed, arc height over the net, spin sign and class, landing point. Validate on synthetic trajectories rendered through our calibrated camera (same approach as `eval/synth`), at 60, 120 and 240 fps.
5. **Placement map and rally stats (1–2 days).** Bounce heat map on the table, in/out/net, rally segmentation (audio + ball), and reaction time.
6. **Optional (needs downloads):** WASB (MIT) fine-tuned on our auto-labels if the classical recall is below 90 %. UpliftingTT (GPL-3.0) only as an offline spin cross-check.

## Sources

[UpliftingTableTennis](https://github.com/KieDani/UpliftingTableTennis) · [Uplifting TT paper](https://arxiv.org/html/2511.20250) · [TT3D](https://arxiv.org/html/2504.10035v1) · [BlurBall](https://arxiv.org/html/2509.18387v2) · [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) · [TrackNetV3](https://github.com/qaz812345/TrackNetV3) · [SpinDOE](https://arxiv.org/abs/2303.03879) · [Event-camera spin](https://arxiv.org/abs/2404.09870)
