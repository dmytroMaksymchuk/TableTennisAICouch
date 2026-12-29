# Camera calibration from the table-tennis table (experiment, Dec 2026)

Question: can the table in the video (2.74 × 1.525 m top, 0.76 m high, net 15.25 cm) calibrate the
camera (focal length, up vector / floor plane, metric scale), and does that change the stroke metrics?

Short answer:
- **In our two clips the table top is edge-on.** The phone stood about 6–8 cm above the table top, so the top is a
  2–20 px sliver and its far edge cannot be seen, because the glossy top reflects the wall at that grazing angle.
  The 4-corner method (homography / Zhang / PnP) cannot work for this set-up. It works well when the camera is at
  least ~6° above the table plane (synthetic test below).
- A side-view method that uses vanishing points of the apron, the net and vertical lines gives
  **up vector ±0.2°**, **camera height above the floor ±2 cm**, and a **focal length 1577–1581 px
  (62.5–62.7° FOV)**, 4.6–4.9 % longer than the 65° default.
- **Focal length and up vector barely change the stroke metrics.** All changes are under 1 % for speeds, under
  1° for angles and under 2 cm for positions. The one exception is trunk lean (+0.4–0.9°).
- **The surprise is scale.** On the calibrated floor, the player's planted feet are at **0.80× the depth the fit
  puts them at** (4.3 m vs 5.3 m, both clips, IQR 0.77–0.82). Two independent checks on the calibrated floor
  disagree with the fit in the same direction, but by less than 25 %:
  - standing height measured on the calibrated floor: 1.73 / 1.67 m (entered: 1.80 m);
  - hand height at contact measured almost directly: 1.18–1.20 m (the fit says 1.34–1.42 m).

  So the absolute distances and speeds from the fit are probably **10–25 % too large** on these clips. Simple
  fixes (rescale, or a feet-on-floor loss) do not resolve it cleanly; see §5.

## 1. Method (`tablecal.py`)

| Step | How |
|---|---|
| Clean frame | Per-pixel median of 80 frames with the player's pose box masked out (`median_background`) |
| Table-top quad (camera above the table) | Blue/green top + adjacent white lines → convex hull → 4-side `approxPolyDP` → line fits per side → corners. Rejected if edge-on (< 25 px thick) or cut by the image border (`detect_table_quad`) |
| Manual fallback | `calib_from_corners(px4, w, h)` takes 4 clicked corners. Side view: `side_from_clicks(...)` + the net top as 2 clicks |
| 4 corners → camera | Focal from one homography (Zhang, square pixels, centred principal point; 2 equations in 1/f²) → pose by IPPE/LM PnP → floor = top − 0.76 m. Conditioning: Monte Carlo over corner noise. `calib_pnp_focal_search` does a 1-D focal search over the PnP error for any 3D–2D set (e.g. with net-post tops) |
| Side view (our clips; `detect_table_side`, `calib_side_view`) | Per image column: apron top (= near top edge) and apron bottom → robust lines (Theil–Sen + trimming, rms 0.35–1.3 px) → **VP_x** (table long axis). LSD verticals (wall bars, legs, pipes; ~65 inliers) → **VP_z** → up vector (roll, pitch). Horizon = line through VP_x ⟂ (VP_z − c). Net top (LSD) ∩ horizon → **VP_y** → f² = −(VP_x − c)·(VP_y − c). Metric scale: the net top is 0.1525 m above the top at X = 1.37 m (one linear equation for the corner depth). Uncertainty: 200 Monte-Carlo draws (bootstrapped columns, net ±1 px, resampled verticals) |
| Cross-check with no table (`focal_from_room`) | The two dominant horizontal VPs of the room (rungs, wall/floor joints), assumed orthogonal (rectangular room). Bootstrap |

Integration (`src/motion3d/fit.py`; all optional, defaults unchanged, tests pass):
`fit(..., up_cam=None, floor_plane_cam=None, w_floor=0.0)`, `world_frame(..., up=None, floor_d=None)`.
- `up_cam` replaces the feet-based floor direction.
- `floor_plane_cam=(n, d)` (camera metres, n · X + d = 0) also fixes the floor height.
- `w_floor > 0` adds a loss that keeps the lowest foot point of every frame 3 cm above that floor (σ 2 cm).
- New test: `tests/test_world_frame_up.py`.

## 2. Synthetic check of the 4-corner path (`synth_table.py`)

Render of the table, camera 3.5 m from the near side, aimed at the table centre, f = 1507 px. Corner noise
Monte Carlo (200 draws) uses the true corners:

| camera height | elevation | top thickness | detector | detected-corner f error | MC f error, 1 px (median / p90) | MC f error, 3 px (p90; no-solution share) |
|---|---|---|---|---|---|---|
| 0.85 m (≈ our clips) | 1.2° | 11 px | **not found** (edge-on) | – | 1.2 % / 11 % | 73 %; 25 % |
| 1.0 m | 3.2° | 30 px | found but corners off by 51 px | −8.8 % | 0.7 % / 1.7 % | 14 % |
| 1.2 m | 5.9° | 54 px | corners ≤ 2.1 px | +1.3 % | 0.5 % / 1.2 % | 4.3 % |
| 1.5 m | 9.8° | 89 px | ≤ 1.0 px | +0.4 % | 0.4 % / 1.1 % | 3.7 % |
| 2.0–2.5 m | 16–22° | 140–185 px | ≤ 2.1 px | −0.04 / −1.1 % | 0.5–0.6 % / 1.2 % | 3.9 % |

Up vector from detected corners: ≤ 0.11° error. Camera height: ≤ 2 cm. **Rule:** the 4-corner calibration needs
the phone ≳ 6° above the table plane, for example ≥ 1.2 m high at 3.5 m from the table. Lower than that, focal
length is ill-conditioned even with perfect clicks. I did not add a table to `eval/synth.py`: its camera aims at
the pelvis, and this render-level test already covers the calibration. The fit side is covered below on real data.

## 3. Real clips: calibration (`run.py` → `out/results_<clip>.json`, `out/overlay_<clip>.jpg`, `out/run_log.txt`)

| | 6730 | 6731 |
|---|---|---|
| top quad | none (edge-on) | none (edge-on; the floor mat was a false quad before the border check) |
| f, table only (VP_x × net) | 1514 ± 76 px (p5–p95 1406–1643) | 1494 ± 543 (only 37 px of net visible → unusable) |
| f, room (rectangular-room assumption) | 1599 ± 16 (p5–p95 1579–1687) | 1577 ± 11 (bootstrap tail to 2610 when the clusters swap) |
| f, combined (inverse variance, room sd floored at 40 px) | **1581 ± 35 px = 62.5° HFOV (×1.049)** | **1577 ± 40 px = 62.7° (×1.046)** |
| f, 4 hand clicks + net (fallback path) | 1657 ± 78 | – |
| camera pitch / roll (table + verticals) | −0.28° / −0.13° (sd 0.22°) | −0.19° / +0.06° (sd 0.27°) |
| camera height above floor | 0.817 ± 0.019 m | 0.837 ± 0.023 m |
| table axis vs horizon (consistency) | 0.00° | 0.62° |
| apron height (by-product) | 8.3 cm | 8.1 cm |
| default 65° focal | 1507 px | 1507 px |

The two clips are the same phone and mode (the metadata says iPhone 14 Pro main camera, 24 mm equivalent) and
give the same focal within 0.3 %. That is plausible for the 1080p crop with stabilisation, but the metadata
alone does not pin it down. **Table and room are mutually consistent:** room VP2 is 0.8–2.6° from the table's
VP_x, so the table is parallel to the back wall, and the net's VP matches the rungs' VP.

Internal check that failed (honest): the **table legs**. With the net-based scale, the implied table height
above the leg-foot contact is 0.64–0.71 m instead of 0.76 m, assuming a leg inset of 0–0.3 m. So the
net-height scale of the table position is ~7–15 % too small. The net top line is only ~120 px above the top and
may be picking the post or tape top. This hardly affects the camera height (0.76 m + a 6 cm offset), so it does
not affect the floor-depth checks below. It does mean the table's absolute position (t) is good to ~±10 %.

## 4. Real clips: effect on the fit and the metrics (24 / 53 matched forehands, mean shift vs `base`)

`base` = defaults (f = 1507, feet-blend floor, height 1.80). Fits are cached in `out/fits/` (git-ignored).
`work/6730/result.json` is untouched.

| variant | 6730 | 6731 |
|---|---|---|
| feet-based up vs table up (`base`) | **4.2°** (pitch −2.5°, roll −3.7°) | **1.4°** (pitch +1.2°, roll +0.5°) |
| `f_cal`: peak hand speed / trunk rot / elbow@contact / contact h | +0.07 m/s (+0.6 %) / +0.2° / −0.2° / 0.00 m | +0.09 m/s (+0.8 %) / +0.1° / −0.3° / 0.00 m |
| `up_cal` (f = 1507 + table up): same four | 0.00 / +0.1° / 0.0° / −0.00 m; trunk lean +0.9°, contact-in-front −2 cm | 0.00 / −0.1° / 0.0° / −0.01 m; trunk lean +0.4° |
| `f_up_cal` (both) | +0.07 m/s / +0.3° / −0.2° / −0.00 m | +0.09 / +0.0° / −0.3° / −0.01 m |
| **scale check** `f_up_cal`: floor-ray depth / fit depth of planted feet (foot points 3 cm up; 0 cm) | **0.80** (IQR 0.77–0.82; 0.83) | **0.80** (IQR 0.78–0.82; 0.83) |
| camera height above the fit's own floor (with table up) vs table | 1.06 vs 0.82 m | 1.12 vs 0.84 m |
| standing height on the calibrated floor (straight-knee frames; nose + 12 cm, heel 4 cm) | 1.73 m (IQR 1.70–1.75, n = 41) | 1.67 m (1.61–1.68, n = 256) |
| contact height, direct (camera geometry, ±0.5 m hand depth) | **1.20 m** (1.15–1.24) | **1.18 m** (1.13–1.22) |
| contact height, fit `base` | 1.34 m | 1.42 m |
| `table_scale` (height prior × 0.80 = 1.44 m → fit depth = floor depth; floor plane from the table) | hand speed 11.08 → 8.89 m/s (−20 %), contact h −0.30 m (→ 1.01), forward path −20 %, angles < 0.7° | 12.12 → 9.84 (−19 %), contact h −0.35 m (→ 1.05), path −19 %, angles < 0.9° |
| `floor_loss_h180` (`w_floor = 1`, height 1.80) | depth ratio unchanged (0.81), reproj 6.5 → 7.6 px, knee flexion +5°, elbow −3.7° | 0.80, reproj 6.3 → 7.4 px, knee +9°, elbow −5° |
| `floor_loss_h170` (height 1.70) | ratio 0.86, speed −5 %, reproj 7.8 px | ratio 0.86, speed −5 %, reproj 7.6 px |

`f_floor_cal` (calibrated floor plane with the unscaled fit) moves the contact height by −0.25/−0.30 m. That
fit's scale and the floor's scale disagree, so do not use it.

Reading:
1. **Focal length:** irrelevant for the metrics (< 1 %), as the earlier ±15 % sensitivity study predicted.
2. **Up vector:** the feet-based floor is 1.4–4.2° off. Fixing it changes trunk lean by ~1° and nothing else
   measurably. The world frame becomes correct (useful for "height above table", ball/racket studies, and the
   3D view), but the stroke metrics barely move.
3. **Scale:** a 1.80 m skeleton fitted to these 2D keypoints sits at 5.3 m, but the feet on the calibrated floor
   are at 4.3 m.
   - The fitted body is larger than the person: its nose is 1.78 m above the heel, and its fitted hip width is
     0.30 m against a 0.21 m prior.
   - Shrinking the prior until the depths agree (1.44 m) undershoots: contact 1.01–1.05 m against 1.18–1.20 m
     measured directly.
   - The floor loss alone cannot move the body, because the stature-chain prior (σ = 1 % of height) dominates.
     It bends the legs instead, and the reprojection error rises by about 1.1 px.

   So the fit's depth placement has a systematic error of **roughly 10–25 %** on these side-on clips.
   Absolute speeds and positions inherit part of it; angles do not.

## 5. Recommendation

- **Do not integrate the 4-corner table calibration as an automatic step** for the current recording advice (phone
  at about table height, side-on). The top is edge-on and the detector correctly returns nothing. If we want it,
  the recording tip has to change to "phone ≥ ~1.2 m high and a little above the table". With that, the synthetic
  test says ±1–2 % focal and ±0.1° up from an automatic detection.
- **Integrate up-from-verticals (cheap, robust):** VP_z from LSD vertical segments gives roll and pitch to ±0.2–0.3°
  in an indoor scene, with no table needed. Pass it as `fit(up_cam=...)` when ≥ ~30 vertical segments agree, and
  fall back to the feet otherwise. Expected metric effect is small (trunk lean ~1°), but the world frame becomes
  right.
- **Focal length:** keep the 65° default. The calibrated value is +4.6–4.9 % (62.6°) and moves the metrics < 1 %.
  If anything, store a per-phone constant (calibrate once per phone and video mode).
- **Scale: add the floor-depth check as a diagnostic, not a correction.** Report the floor-depth / fit-depth ratio
  and warn when it is off by > 10 %. Before any automatic scale correction:
  - investigate why the fitted skeleton sits too far: keypoint-based segment lengths vs the anthropometric
    fractions, hip width, depth flattening;
  - try the floor loss with a weaker stature-chain prior (σ 5 % instead of 1 %), so the floor can actually set
    the distance;
  - validate on a clip with a known subject height and a marked floor distance.
- Next cheap real calibration if needed: tape 4 floor marks a known distance apart (e.g. 2 × 1 m) in view. Unlike
  the table top, these are not edge-on from a low camera when placed nearer the phone.

## Reproduce

```powershell
cd motion3d
.venv\Scripts\python.exe eval\table\synth_table.py      # ~10 s
.venv\Scripts\python.exe eval\table\run.py              # ~10 min the first time (16 fits on GPU), then cached
```

Files: `tablecal.py` (library), `run.py` (real clips), `synth_table.py` (synthetic), and `out/`:
- `bg_*.png`: median background
- `overlay_*.jpg`: projected table, net, floor footprint and 0.5 m floor grid
- `side_*.png`: detected edges
- `leg_*.png`: leg-foot crops for the leg check
- `results_*.json`, `run_log.txt`, `synth_table.json`, `synth_render_*.png`
