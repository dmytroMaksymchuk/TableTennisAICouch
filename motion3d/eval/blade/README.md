# Blade orientation (racket face angle) — `src/motion3d/blade.py`

Experimental. Gives the racket face normal per frame around each stroke, and at ball contact: face angle
(open / neutral / closed, ±15° bins) with an uncertainty, plus which rubber hits (red / black).

## API

```python
from motion3d import blade
res = blade.blade_orientation(video_path, racket_track, fit_result, strokes, fps, hand, pose=track)
```
- `racket_track`: `racket.RacketResult` from `track_racket` (or `None`: the forearm is used as the handle axis)
- `fit_result`: `fit.Fit3D`, or a dict / npz with `joints_cam`, `R_world`, `origin_cam`, `focal_px`/`focal`
- `strokes`: pipeline stroke dicts (`id`, `type`, `frames.contact`, `ball_contact_frame`)
- `pose`: `PoseTrack` (whole-body `kp2d`, `score`); required
- options: `fc` (shared `racket2d.FrameCache`), `keep_frames` (debug + `measurements` for re-runs), `measurements`

Returns
```
{"red_scene_fraction", "r_scale", "n_scale_frames", "exposure_frac",
 "hitting_face": {"forehand": "red", ...},            # majority over strokes with a usable estimate
 "per_stroke": {id: {"contact_frame", "quality": "good"|"low"|"none", "hitting_face": "red"|"black"|None,
                     "face_angle_deg", "face_angle_unc_deg", "face_class", "class_prob": {closed, neutral, open},
                     "n_good_frames", "n_good_near_contact",
                     "series": {"frames", "normal_cam", "normal_world", "face_angle_deg", "face_angle_unc_deg",
                                "good", "visible_face"}}}}
```
Face angle = elevation of the hitting-face normal in the world frame (world y = up): < 0 closed (face turned down),
> 0 open. `normal_*` is the hitting-face normal. Show amateurs `face_class` only when `quality == "good"`.

Cost: it runs its own `racket2d.detect(..., contours=True)` pass over the stroke windows (~2 min for 25 strokes
of 1080p on this laptop, same decode as the racket stage). Integration should share the racket stage's detections:
pass `contours=True` in `track_racket` and hand the per-frame results over instead of decoding twice.

## Method
1. Blob outline from racket2d (new `contours=True` flag; default outputs unchanged), convex hull, `cv2.fitEllipse`.
2. The blade is ~a circle (r = 7.7 cm): |cos θ| = b / r_px with r_px = r·f/Z (Z from the 3D racket head or wrist;
   scale self-calibrated per video on slow, well-filled blobs: 1.02 on demo6730). Using r_px instead of the
   measured a makes it robust to blur along the major axis; b is corrected for blur along the minor axis with a
   per-video exposure fraction (smear = e·image speed; e = 0.09 on demo6730).
3. Two mirror normals fit the same ellipse. **Geometry cannot separate them**: they differ only in whether the
   near end of the disc is the top or bottom end of the minor axis (equivalently: whether the blade centre is
   nearer or farther than the hand). I verified that every image-plane consistency test (handle through the
   hand, implied handle length) gives identical values for both. Two cues break it:
   - **rim cue** (`rim_score`): the blade edge (wood / edge tape, 1-3 px) is visible on the near end of the minor
     axis. Profiles along the minor axis measure the width of the "neither rubber nor background" band at both ends.
   - forearm prior: the implied handle should continue elbow → hand (weak; the wrist is often laid back).
   A 2-state Viterbi over the window adds continuity of the normal.
4. Colour gives which rubber faces the camera; the hitting rubber is the one whose normal points along the
   horizontal hand velocity at contact (horizontal only: topspin swings go mostly up while the face points down).
5. Quality per frame: major diameter ≥ 30 px, not streaked, fill > 0.6, smear half-length < 0.35 r_px, blob size
   0.5-1.8 r_px. Red blobs are ignored entirely when the static scene is red (`red_scene_fraction > 0.02`, e.g. a
   red hall floor). Uncertainty: Monte Carlo over b, r_px, axis direction, plus the mirror spread when the tilt
   choice is weakly supported, plus a 5° floor. Contact value: weighted linear fit over good frames in
   [ball_contact-6, +3] (no extrapolation beyond ±2 frames of the data).

## Results

### demo6730 (amateur, FH drill, front-on camera, 60 fps, red FH rubber)
- 23/25 strokes give an estimate (22 good, 1 low; stroke 1 and 6 none), hitting face red on all
  (correct: FH = red, visible).
- Contact face angle: median -33°, IQR -36..-29°; 22 closed, 1 neutral. Plausible for a FH topspin drill;
  very repetitive as the drill is.
- Blind eye labels (`label_sheet.py`, 32 random crops at ball-contact -5..0 frames, no overlays; I labelled them by
  eye from the raw crops: the visible rim on the top edge → face turned down):
  10 crops "cannot tell" (heavy blur / no blade); of 22 labelled, 22/22 agree (19/19 on frames marked good).
  **This is a weak test**: every confident label is "closed", so it checks the open/closed sign and the rim
  detector, not the ±15° bin boundaries; my eye uses the same rim cue as the algorithm; and frames I could not
  judge were the blurred ones, where the algorithm is also least reliable.
- Rim detector spot check (`rim_probe.py`): correct side on 8/8 sharp red-face frames at the end of the
  backswing (rim 3-7 px wider on the near end, consistency ≥ 0.5). On black-face follow-through frames the rim is
  ~1 px: side correct on 3/4 but below the use thresholds (score < 1.5 px or consistency < 0.5), one wrong
  (also below threshold). So the rim cue works for the red face near this camera and is weak on the black face.
- Ablation (`ablate_rim.py`): forearm+rim 22 closed / 1 neutral, rim only 22/1, forearm only 21/2 (median -29°).
  On this video both cues agree; an earlier version with the forearm cue alone and a 3D-velocity hitting-face rule
  flipped ~40% of strokes to "open", so the numbers are fragile to the cue weighting on other footage.
- Degrees: the per-stroke spread (IQR 7°) is within the reported uncertainty (~6°), but there is no ground truth
  for the absolute angle; expect ±10-15° absolute error (scale calibration, circle approximation, hand occlusion,
  camera pitch from the fit) — report the class, not degrees.

### Fan Zhendong job (20270101T232722-82f30c, broadcast-like, 60 fps, red floor)
- `red_scene_fraction` = 0.235 → red blobs ignored; black blobs are motion streaks or arm/floor; **all 24
  strokes "none"**. Before the scene check the output was confident nonsense (ellipses fitted to the arm and floor;
  `fan_sheet_*.jpg` still draws those rejected ellipses in orange, without normals), so the gate matters. The blade here is a few px wide and fully streaked near contact.

## Failure modes
- Motion blur at 60 fps: at contact the blade is streaked; the estimate comes from frames 2-6 before contact and is
  a linear extrapolation. Fast wrist rotation right at contact is not captured. 120-240 fps fixes most of this.
- Tilt (open/closed) sign rests on the rim cue; if the rim is not visible (black edge on dark background, blur,
  low resolution, face-on views where b ≈ a) it falls back to the forearm prior, which is weak.
- Red backgrounds / red clothing: red rubber is ignored when the static scene is red; a red shirt moving with the
  arm is not detected by the scene check.
- Blade partially occluded by the hand or out of frame: ellipse biased (fill check catches gross cases).
- Tracker picks a wrong blob (face, shirt) occasionally; the size gate 0.5-1.8 r_px catches most.
- Only one-handed shakehand geometry considered; penhold / backhand untested (demo is FH only).

## Scripts
- `run.py <job> <fit.npz> <tag> [--fresh]`: run, write `out/<tag>_blade.json`, `<tag>_frames.json`, contact
  sheets `<tag>_sheet_*.jpg` (ellipse green = good / orange = low; cyan = chosen normal, yellow = mirror solution,
  magenta = handle axis). Freezes the strokes in `out/<tag>_strokes.json` (jobs get re-analysed).
  `fit.npz` from `eval/racket/refit.py` (camera-frame joints are not stored in result.json).
- `label_sheet.py <job> <tag> [n] [seed]` + `labels_<tag>.json` + `compare.py <tag>`: blind labelling and agreement.
- `rim_probe.py <job> <frames> <out.jpg>`: rim score on chosen frames with zoomed crops.
- `ablate_rim.py <job> <fit.npz> <tag>`: cue ablation from cached measurements.
