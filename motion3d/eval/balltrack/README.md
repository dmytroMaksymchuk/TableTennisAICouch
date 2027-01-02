# Classical ball tracker (`motion3d.ball`)

This tracker uses no learned weights and downloads nothing. It needs only OpenCV, NumPy and an `ffmpeg` binary
for fast decoding (it falls back to `cv2.VideoCapture` when there is none). It builds on the
detector near the hand in `eval/ball/classical.py`.

## API

```python
from motion3d.ball import track_ball, to_json
from motion3d.pose import PoseTrack

res = track_ball("data/jobs/demo6730/video.mp4", PoseTrack.load("data/jobs/demo6730/pose.npz"),
                 fps=None, hand="right")          # hand: right | left | auto; pose may be None
json.dump(to_json(res), f)
```

`res` contains:

| key | content |
|---|---|
| `frames` | `x`, `y` (full-res px, NaN = no ball), `conf` 0..1, `segment` (-1 = none), `detected` (False = filled in inside a segment) |
| `segments` | `id`, `start`, `end`, `n_det`, `rms_px`, `conf`, `primary` (ball of the expected size, not a far-away table), parabola `coef_x`, `coef_y` around `t_ref` (highest power first), `v_start`, `v_end` px/frame, `streak_px`, `diam_px` |
| `events` | `type` is `hit` (`by` = `player` when at the racket hand while it swings, otherwise `other`), `bounce`, `deflect` or `lost` (`reason` = `exit` / `occluded` / `gone`). Each event also has `frame` (float), `x`, `y`, `segment_in`, `segment_out`, `hand_dist_px` and `conf` |
| `flights` | one per segment, as input for `motion3d.ball3d.fit_flight`: `frames`, `uv` (detections only), `start` / `end` (`{type, frame, uv, conf, by / reason, hand_uv}` or None), `starts_at_hit`, `ends_at_bounce`, `bounce_uv`, `bounce_frame` |
| `meta` | `fps`, `width`, `height`, `k` (detect downscale), `d0_px` (expected ball diameter), `hand`, `n_frames`, `seconds`, `fps_proc` |

## Method

1. **Decode** the video with an ffmpeg yuv420p pipe in a reader thread, into preallocated buffers (about 350 fps
   at 1080p). Detection runs at about 540 rows (k = round(H/540)): luma is resized with INTER_AREA, and chroma
   is used at its native half resolution.
2. **Background**: median of 9 frames taken every 0.3 s. It is approximated by a median of three medians of
   three, using cv2 min/max, which takes about 1 ms. A chroma-magnitude background is built the same way.
3. **Foreground**: (brighter than the background by more than 18, OR orange) AND motion (absdiff to the
   previous and next frame greater than 14), minus the **body mask**, AND a white top-hat of about the ball's
   size (this keeps only compact blobs).
   - Body mask from the pose keypoints: filled hull of torso and legs, head disc, thick line for the free arm,
     tight line and disc for the racket arm and hand.
   - Its thickness scales with each frame's person size. Someone who fills the frame height is masked
     completely.
4. **Candidates**: connected components in a size window around d0, where d0 = person height × 0.04/1.75.
   Each is refined at full resolution in a crop with intensity-weighted moments, which give the centre,
   diameter, streak length and angle (motion blur = speed cue). Blobs more colourful than the background
   are rejected (skin, shirts; orange balls are kept). The score combines contrast, size fit and fill.
5. **Tracker**:
   - Triplet seeds are grown with a local quadratic predictor whose gate depends on speed, gravity and gap
     length. Gaps up to 0.1 s are bridged.
   - Tracks are split recursively at the best two-parabola break (prefix-sum SSE) and fitted with a
     vectorised RANSAC/MSAC parabola.
   - Physics gates on the image acceleration and a minimum speed (0.7 m/s) apply.
   - Tracks that ride on the player are rejected: those that stay near the racket hand, move with it, stay
     on the racket arm line, or stay inside the body silhouette.
   - Accepted segments are extended along their own parabola over candidates that no other segment owns.
6. **Events**: neighbouring segments (gap ≤ G + 0.05 s) are linked.
   - Player `hit`: the contact is within 7·d0 of the racket hand while the hand is swinging.
   - `bounce`: vertical velocity flips from down to up and the x direction is kept.
   - Other `hit`: x reversal.
   - One-sided hits: a segment that starts or ends at the swinging hand.
   - `lost`: exit, occluded or gone.

## Results (final parameters, this machine, under heavy load from other jobs)

| clip | frames | time | speed | notes |
|---|---|---|---|---|
| dima `demo6730` 1920×1080 @60 | 2711 (45 s) | 15.5 s | 175 fps | hits at 21/25 pipeline strokes (±0.1 s), 21 player hits, **all 21 at a stroke** |
| Fan Zhendong multiball `20270101T232722-82f30c` 1200×1080 @60 | 3567 | 38 s | 94 fps | hits at 22/24 strokes. Many balls in view (multiball, other tables) make the tracker slow |
| OpenTTGames `20270101T225243-04d3e7` 920×1080 @120 | 3600 | 9.5 s | 380 fps | see below |

The detection stage runs at about 230 fps at 1080p with 3 worker threads. A 60 s 1080p60 clip takes about
20–25 s for a single-ball scene.

**OpenTTGames, against the annotated ball positions** (`eval_ottg.py`; 779 annotated frames, 330 of them with
the ball inside the cropped job video; a hit is within 10 px):

| min conf | recall | precision | F1 | median err | p90 err |
|---|---|---|---|---|---|
| 0.0 | **0.824** | 0.773 | 0.798 | 2.3 px | 4.1 px |
| 0.3 | 0.703 | **0.899** | 0.789 | 2.2 px | 3.8 px |
| 0.5 | 0.470 | 0.951 | 0.629 | 2.1 px | 2.8 px |

The candidate detector alone finds the ball in 285 of the 330 visible frames (0.86). Bounces: 10 of the 14
annotated bounces were found within ±4 frames, with 13 predicted.

**Hand-checked samples** (`sample_check.py`, 30 random tracked frames with conf ≥ 0.3):

- dima: about 25/30 are the ball. The false positives are the warm-up (a person very close to the camera in a
  green shirt, a hand at the ball basket).
- Fan Zhendong: roughly half are the player's ball. Most of the rest are real balls too (multiball feeder,
  background tables, balls rolling on the floor). The clip is frame-blended 30→60 fps, so there are ghost
  double balls.

## Failure modes

- A white ball against a white shirt or banner has no contrast, so it is missed (most OpenTTGames misses are
  at the white TT-LIGA banner).
- The ball right at the racket is masked, on purpose, so contact frames are filled in, not detected.
- People walking close to the camera with poor pose, and hair or sleeve edges, cause short false tracks.
- Frame-blended video produces double or ghost balls.
- Outgoing flights after the player's hit are often short or missing in the dima view: the ball flies away
  from the camera over the table. Most player hits therefore come from the incoming segment ending at the hand
  (see `flights[].end`).
- Many simultaneous balls (multiball) slow the tracker: about 15–25 s of tracking on the Fan Zhendong clip.

## Reproduce

```
.venv\Scripts\python.exe -W ignore eval/balltrack/run.py [dima fzd ottg]   # -> out/<clip>.json, out/<clip>_cands.pkl
.venv\Scripts\python.exe eval/balltrack/eval_ottg.py                       # P/R vs OpenTTGames markup
.venv\Scripts\python.exe eval/balltrack/eval_hits.py                       # hits vs pipeline strokes
.venv\Scripts\python.exe eval/balltrack/sample_check.py dima 30 0.3        # -> out/vis/sample_dima.jpg
.venv\Scripts\python.exe -W ignore eval/balltrack/reassemble.py            # re-run the tracker on cached candidates
.venv\Scripts\python.exe -W ignore eval/balltrack/sweep.py                 # tracker parameter sweep
.venv\Scripts\python.exe -m pytest tests/test_ball_tracker.py
```

Other tools: `vis_tracks.py` (tracks and events on one frame), `grid.py` (frame grid with ground truth),
`debug_frame.py` (mask and candidates of one frame).
