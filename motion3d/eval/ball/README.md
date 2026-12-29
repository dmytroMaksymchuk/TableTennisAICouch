# Ball-based contact timing (eval/ball)

Goal: find the real ball–racket contact for each stroke and measure how far our contact estimate
(`frames.contact` = frame of peak hand speed) is from it. Clips: `data/jobs/demo6730` (26 strokes)
and `eval/work/6731` (52 strokes), 60 fps, 1080p, side view.

## Files

| file | what | env |
|---|---|---|
| `run_uplifting.py` | KieDani/UpliftingTableTennis ball detector (SegFormer++ b2, 3-frame input), run only on ±15 frames around each contact. Same loading as `backend/src/ttcoach/ball/uplifting_runner.py` (read only, not imported) | `..\.venv-cv` (CUDA) |
| `classical.py` | detector with no learned weights: bright, low-saturation blob that differs from both neighbouring frames, area 100–2500 px, near the hand, linked into a track | either env (cv2 + numpy) |
| `contact.py` | `contact_from_ball(...)`: the contact fit (below) and `clean_track` | numpy only |
| `analyse.py` | per-stroke fit, statistics, histogram, 3x3 frame grids in `out/strips/` | `..\.venv-cv` (it has matplotlib; motion3d's venv does not) |
| `tune.py`, `labels.json` | small parameter sweep against the hand-labelled contact times | |
| `out/` | `<clip>_ball.npz` / `<clip>_classical.npz` tracks, `contacts_*.json`, `offset_hist_*.png`, `strips/<clip>_sNN.jpg` | |

Reproduce: `..\.venv-cv\Scripts\python.exe -I eval/ball/run_uplifting.py --job data/jobs/demo6730 --out eval/ball/out/6730_ball.npz`
(and the same for 6731), `.venv\Scripts\python.exe eval/ball/classical.py`, then
`..\.venv-cv\Scripts\python.exe -I eval/ball/analyse.py ball` (or `classical`).

**Licence:** the UpliftingTableTennis repository and weights have no licence file. Use them for
personal or research work only. Do not ship or redistribute them until the authors give a licence.
`classical.py` uses no third-party weights.

## Method (`contact.py`)

Near contact, the ball's 2D path is two nearly straight pieces: in (slow, ~15 px/frame) and out
(fast, 100–170 px/frame). They meet at the racket. For each candidate knot time `tk` (0.1-frame
steps from c−9 to c+3, where c = peak-hand-speed frame), the fit uses all detections in [c−15, c+4]
and fits a continuous two-piece model. The outgoing piece may warp projectively (`x = p + v2·s/(1+w·s)`
with one `w` shared by x and y; the ball flies towards or away from the camera). The loss is truncated
least squares (residuals capped at 50 px, refitted on inliers only). Detections within 1.1 frames of
the knot never count: there the ball is on or behind the racket, and the detector sits on the
racket or hand. The `tk` with the least capped cost is kept. A final sub-frame refinement moves the
knot continuously between the last incoming and the first outgoing inlier.
Confidence is the product of five terms: velocity change |v2−v1| (≥ 80 px/frame → 1), ≥ 4 inliers on each side,
timing precision rms/|dv| (≤ 0.2 frame → 1), knot within 150 px of the hand keypoint, and knot not at the edge of the search window.
`clean_track` drops static false positives: the same 4 px cell in ≥ 10 frames. The detector always
returns a position, even when the ball is hidden.

## Results

| | strokes with conf ≥ 0.5 | offset = ball contact − peak frame (frames @ 60 fps) |
|---|---|---|
| Uplifting detector + fit | 46 / 78 (6730: 22/26, 6731: 24/52) | mean **−1.21**, SD 0.67, median −1.14 (6730 −1.45 ± 0.56, 6731 −0.99 ± 0.70) |
| classical detector + fit | 37 / 78 | mean −1.45, SD 0.89 |
| visual check (frame grids, 16 strokes) | 16 | mean **−1.62**, SD **0.43**, range −2.6 … −0.9 |

Histogram: `out/offset_hist_ball.png`. The offset does not depend on peak hand speed (r = −0.04
over 6.6–14.6 m/s). Of the 13 visually labelled strokes the fit accepted, the fit minus the visual
time is +0.32 ± 0.52 frames (MAE 0.47). So the fit is about as noisy as the stroke-to-stroke spread
it tries to measure. The two detectors disagree with SD 1.3 frames on the 24 strokes where both are
confident.

Visual check (19 cases in `out/strips/`): in 16 real strokes the ball touches the racket 0.9–2.6
frames before the peak frame, never after. Three cases are not a normal contact, and the fit
handles all three right:

- 6731 s13 is a miss: the ball passes the racket and goes on. There is no turn, so conf is 0.
- 6730 s7 is a hand movement with no ball. Conf is 0.11.
- 6731 s35 is the ball dropping off the racket to the floor. There is no fit.

Where the fit fails:

- The incoming or outgoing ball crosses the white/pink shirt, and the detector loses it or jumps to
  the free hand. This is worse in 6731, where the ball is often hidden from frame c−1 until it is
  far to the right. That is why 6731 reads about 0.5 frame later than the visual check.
- No fit at all for 8 strokes. 6730 s1 and s2 are warm-up swings with the hand out of frame.
  6731 s18 is a real hit the detector lost. 6731 s2, s24, s25 and s42 were not inspected.

## Proposal

1. **Use a constant correction now.** Set `contact_t = peak_subframe − 1.5` frames (−25 ms at
   60 fps), keep it as a float, and interpolate the at-contact metrics (height, in front, elbow
   angle…) at `contact_t`. The true spread around the constant is about 0.45 frame (7 ms): the
   visual SD is 0.43, and the fit's 0.67 SD minus its own 0.5 noise gives the same. A per-stroke
   ball fit is no more accurate than that today, so the constant is good enough when no ball is
   detected, and in practice also when one is.
2. **Use the ball for decisions, not for timing.**

   ```python
   contact_from_ball(ball_xy, ball_ok, hand_xy, c_est, fps) -> dict | None
   ```

   - inputs: `ball_xy [n,2]` px, `ball_ok [n]`, `hand_xy [n,2]` (pose2d of `r/l_hand_mid`)
   - output: `{t, conf, sigma_t, dv_px, hand_dist, …}`

   Mark a stroke `ball_contact: "hit" | "miss" | "unknown"`. A miss is a ball track that passes the
   racket with no turn. Drop strokes with no ball near the hand. Replace `contact_t` with the ball
   time only when `conf ≥ 0.9`, `sigma_t ≤ 0.15` and it lies within 1 frame of `peak − 1.5`.
3. **Runtime.** Strokes run at about 35–40 per minute, so the detector sees about 800–1100 frames
   per minute of video.
   - Uplifting: about 1.3–1.5 frames/s on the shared RTX 3070, so **9–14 min per minute of video**.
     Full video without windows: about 40 min. It needs the separate CUDA env, about 1.4 GB of VRAM
     at batch 4 (observed increase), and has the licence caveat above. Make it opt-in.
   - Classical: CPU, **about 2.7 min per minute of video**, almost all of it 1080p decoding. It is
     licence-free but less reliable.
