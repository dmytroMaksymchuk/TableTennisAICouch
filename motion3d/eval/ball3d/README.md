# 3D ball flights (`motion3d.ball3d`)

This folder evaluates two fits, both physics fits (gravity + drag + Magnus) of the 2D ball track from
`motion3d.ball`:

- `analyse_flights`: flights to and from the filmed player's racket, anchored at the racket head from the 3D
  skeleton. This is the original path, used for end-on views such as demo6730.
- **Whole-rally flights** (round 6, workstream A): `rally_pieces` → `fit_piece` → `rally_flights` →
  `attach_rally_to_strokes`. They cover both players' shots in a side-on view (OpenTTGames). `analyse_flights`
  calls them by itself when the camera looks across the table (`is_side_on`). It fills in only the in / out
  speeds of strokes that the racket-anchored fits missed, and only in windows of ±0.6 s around the strokes.

## Whole-rally method

1. **Chaining (`rally_pieces`)**
   - Keep ball-like tracker segments: speed ≥ 1.5 m/s, image fall 0.2–7 × gravity, size 0.55–1.6 × d0,
     rms ≤ 3 px. The image scale comes from the ball diameter d0.
   - Keep one segment at a time, the longest and most confident first.
   - Label each junction between neighbouring segments:
     - **join**: one parabola through both fits within 2 px, or a cubic within 1.8 px. Drag bends fast
       flights away from a parabola.
     - **bounce**: same direction along x, and the vertical motion turns from down to up.
     - **hit**: x reverses within 0.3 s.
     - otherwise **free**.
   - The junction time and pixel are where the two curves meet, to sub-frame precision.
2. **Fit (`fit_piece`)**, one piece between two events.
   - Parameters: 6 state values plus **one spin value** (top + / back − in rev/s, about the horizontal axis
     across the flight). Side spin cannot be seen from the side.
   - Anchors and constraints:
     - A seen **bounce** gives a 3D point: its pixel ray meets the plane z = R_ball, with sd from the grazing
       angle.
     - The **net**: a path that crosses x = 1.37 passes over the net, between the posts.
     - `lands_on`: a shot whose bounce was not seen must land on the half it flies to.
     - **Ball size** gives depth: Z = k·f·40 mm/diameter. k is calibrated per video on the bounce-anchored
       pieces (k = 0.964 on test_2).
     - Chaining (pass 3): a piece with no bounce of its own that continues a bounce-anchored piece of the same
       flight is pinned to that piece's end (±5 cm).
   - Points more than 6 px off the fitted path (the ball on the racket or hand) are dropped, if they are
     ≤ 20 % of the points, and the fit is run once more.
   - The integrator is a batched fixed-step RK4 (`_rk_batch`): the finite-difference Jacobian is one call.
   - Spin class: |spin / sd| > 2 gives topspin / backspin; anything else is "unclear".
3. **Outputs**
   - pieces: speed at the start / end, spin, rms, 3D path.
   - bounce spots on the table: seen ones, plus predicted ones. A predicted spot is reported only when the fit
     honours its landing rule.
   - shots: hitter left / right, speed out / in.
4. **`attach_rally_to_strokes`**
   - "in": the piece flying towards the player that ends ≤ 0.25 s before contact. Its end speed is used, with
     `frames_before_contact`. When the ball was lost after its bounce, that speed is the one before the bounce.
   - "out": the first piece flying away. Its start speed and spin are used.
   - `bounce_frame`: the last bounce on the player's half. It feeds ready_before_bounce.

## OpenTTGames test_2 (120 fps, side-on club match). Round-6 targets A1–A5, set before building

Setup:
- The ball is tracked on the **full 1920×1080 frame** with no pose: `ottg_track.py`, 3600 frames, 77 s under
  load.
- Table calibration: 4 corners I tapped on frame 120 (`CORNERS` in `ottg_rally.py`). Focal 1415 ± 9 px,
  reprojection 0.41 px, camera 1.68 m above the floor, 3.3 m from the near edge.
- Markup: `events_markup.json`, `ball_markup.json`. The markup covers only windows around events (779 frames).

| target | criterion | measured | pass |
|---|---|---|---|
| A1 | ≥ 60 % of player-to-player flights fitted, rms ≤ 3 px | **95 %** of the 21 marked shots (net crossings) have a fitted piece over the crossing frame; **79 %** of the 42 shots the builder found are fitted in every piece | ✅ |
| A2 | ≥ 80 % of fitted bounces within ±3 frames of a marked bounce and on the table (±10 cm) | **87.5 %** (21/24 fitted bounces inside the markup windows); median timing error 0.4 frames; 21 of the 28 marked bounces found | ✅ |
| A3 | ≥ 90 % of speeds 3–30 m/s, no flight speeding up > 10 % | **98.5 %** in 3–30 m/s (1 piece at 2.4 m/s); **1** piece speeds up > 10 % | ✅ / ⚠️ |
| A4 | spin decided on ≥ 50 % of fitted flights; drives → topspin in ≥ 80 % of the decided ones | decided on **83 %**; drives (off a hit, rising, ≥ 8 m/s): 21 of 21 topspin (**100 %**) | ✅ |
| A5 | in / out ball speed reaches the job's strokes | the job has 23 strokes: **17 with ball_speed_in** (16 with bounce_frame, so ready_before_bounce) and **16 with ball_speed_out**. The `analyse_flights` pipeline path on the same track attaches 33/33 identical values | ✅ |

Notes on the numbers:
- **A2**:
  - Two of the three misses are real bounces that the markup does not have. I checked them by eye: frames 738
    and 2415 (`out/ottg/check_unmarked_bounces.jpg`); the ball sits on its shadow right after a marked net
    crossing. Counting those, 23/24.
  - The third miss: the fit put the rally's first bounce at 104.8, marked at 109. Part of the track there is
    not the ball.
  - Of the 24, 11 bounces were seen (10 correct) and 13 predicted by the landing rule (11 correct).
  - At the marked bounce frame, the fitted spot projected into the image is a median 12 px from the annotated
    ball, about 0.5 frame of ball travel.
- **A3**: the piece that speeds up (4.9 → 5.4 m/s, start frame 2844) is the falling half of a high ball. It
  speeds up physically: gravity outweighs drag at 5 m/s. The piece below 3 m/s (2.4 m/s, frame 2334) is a slow
  ball near the right player.
- **A4**:
  - The fits find almost only topspin: 54 topspin, 2 backspin, 10 unclear. The median topspin is 35 rev/s
    (p10–p90: 25–55).
  - There is no spin ground truth on this footage. Instead, `synth_ottg.py` checks for bias with the same
    camera: backspin −40, 0, +40 and +80 rev/s at 1.2 px noise.
    - Bounce-anchored: 48/48 classes right; 0 rev/s always "unclear"; speed error 0.5 % median.
    - Bounce not seen: without the size cue, speed error 15 % median (27 % p90) and the spot off by 0.5 m.
      With the size cue: 1.5 % (3.5 % p90), spot off by 5 cm median (13 cm p90), all classes right.
  - So the size cue is what makes the unseen-bounce shots usable.
- **Speeds**:
  - Median flight speed 10.5 m/s. Shot speed off the racket: median 11.4 m/s for the left player, 10.5 m/s
    for the right.
  - By piece type: hit→bounce 10.4, bounce→hit 7.8, hit→hit (the bounce on the right half was lost against
    the white banner) 15.0 m/s.
- **2D**: the rally pieces against the ball markup, full frame, a hit within 10 px: precision **0.946**, recall
  0.613. The raw tracker has 0.96 recall but 0.46 precision (no body mask on the full frame); the chaining keeps
  only the ball in play.

## A5: how the job got its ball fields

The job `data/jobs/20270101T225243-04d3e7` is test_2 cropped to x ≥ 1000, with the same frame numbers. The
crop does not show the left half of the table, so the pipeline had no table calibration and never ran the
ball. `ottg_job_ball.py` copies the full-frame rally results into its strokes with `attach_rally_to_strokes`:
ball in / out with spin, source "rally", `frames_before_contact`, and the metrics `ball_speed_in`,
`ball_speed_out` and `ready_before_bounce`. It also writes `result.ball.landings`: the bounce spots on the
table, kind in / out. It rewrites result.json and .gz (the original is kept as `result.pre_r6a.json`).
A future full-frame job with a table calibration gets the same fields from the pipeline itself
(`analyse_flights` → rally fill-in).

Six strokes get nothing: 1158, 2018, 2287, 3006 and 3144 are serves or balls outside a tracked rally, and 494
has only "out".

## Cost

- The whole clip (76 pieces): 54–66 s under heavy machine load; a single bounce-anchored fit takes about 0.2 s
  CPU.
- Inside `analyse_flights`, only pieces within ±0.6 s of the strokes are fitted. On this clip that is nearly
  all of them: 39 s in the last run. Earlier runs took 130–290 s while other jobs loaded the machine.
- The rally path runs only when `is_side_on(cal)`, so demo6730 (end-on) gains nothing and loses nothing.

## Reproduce

```
.venv\Scripts\python.exe -W ignore eval/ball3d/ottg_track.py      # full-frame 2D track  -> out/ottg/track_full.json
.venv\Scripts\python.exe -W ignore eval/ball3d/ottg_rally.py      # rally flights + A1-A4 -> out/ottg/rally_flights.json, report.json
.venv\Scripts\python.exe -W ignore eval/ball3d/ottg_job_ball.py   # A5: job strokes + pipeline-path check
.venv\Scripts\python.exe -W ignore eval/ball3d/synth_ottg.py 12   # synthetic spin / speed / spot check -> out/synth_ottg.json
.venv\Scripts\python.exe -m pytest tests/test_ball3d_rally.py tests/test_ball3d.py
```

## Limits

- Side spin is not observable from the side, and top / backspin is not observable end-on. The spin
  magnitude is rough: K_M comes from an assumed lift coefficient. The sign is the robust part.
- When the ball is lost after its bounce on the right half (the white TT-LIGA banner), the incoming speed is
  the one before the bounce, not at the racket (`frames_before_contact` tells you which).
- Serves and tosses are not modelled; a serve is fitted as the pieces the tracker found.
- A short piece right off the racket whose neighbour has no bounce anchor can get a wrong depth. The one
  known case is stroke 2742, out 22.6 m/s, probably too fast.
- There are still junk pieces among the fits. Slow balls below 2 m/s are dropped, and predicted landings off
  their half are not reported.
