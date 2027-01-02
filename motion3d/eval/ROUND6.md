# Round 6: targets set before building (2027-01-02)

Each workstream has pass/fail criteria written down before any code. A result counts only if it is measured
the stated way; numbers go in the workstream's README and the final report, pass or fail.

## A. Ball speed, spin and placement on real footage (OpenTTGames test_2, 120 fps side-on, ball + bounce markup)
- A1: >= 60 % of the player-to-player flights in the rallies get a 3D fit with rms <= 3 px.
- A2: fitted bounce spots vs the markup bounce frames: >= 80 % of fitted bounces within +-3 frames of a marked
  bounce, and their spot inside the table (+-10 cm).
- A3: speeds physically sane: >= 90 % of fitted flight speeds 3-30 m/s; speed drop over a flight consistent
  with drag (no flight speeding up by > 10 %).
- A4: spin decided (not "unclear") on >= 50 % of the fitted flights; on flights after a loop/drive (ball rising
  off the racket, fast) topspin in >= 80 % of the decided ones.
- A5: incoming/outgoing ball speed reaches the stroke records of the OpenTTGames job.

## B. Match analysis (rallies, who hit, placement, reaction time)
- B1: rally segmentation on OpenTTGames test_2 against rallies derived from the event markup
  (and a hand-checked list): rally start/end within 0.5 s for >= 90 % of rallies, no merged rallies.
- B2: every rally gets a shot list (time, hitter: player/opponent, side FH/BH for the filmed player);
  filmed-player hits agree with the pipeline strokes (>= 90 %).
- B3: reaction time defined and measured: opponent contact -> first clear movement of the filmed player
  (pelvis/racket-hand onset). Repeatability: stroke-to-stroke SD reported; values in 150-450 ms range for
  >= 80 % of measured shots (else explain).
- B4: placement: where the filmed player's shots bounce on the opponent's half (from ball3d/tracker) shown as
  zones (3 x 3), >= 50 % of the player's shots placed on OpenTTGames.
- B5: result fields documented in SCHEMA.md; the pipeline never fails because of it.

## C. Speed (end-to-end)
- C1: demo6730 (45 s, 1080p60) full pipeline <= 60 s wall (now 129 s: fit 23, racket 42, ball 60).
- C2: same metrics: every per-stroke metric within 2 % (or its uncertainty) of the current result; stroke
  count identical; ball flights count within +-1.
- C3: all tests pass.

## D. Coaching that is honest and pro-referenced
- D1: every tip names the metric, the player's value +- uncertainty, and the pro range it compares to; a tip
  is only given when the gap is larger than 1.5x the combined uncertainty.
- D2: pro reference ranges rebuilt from all pro jobs we have (Fan cropped + full, Ma Long, OpenTTGames
  players) with n strokes per metric shown; metrics with < 10 pro strokes are marked "thin".
- D3: on demo6730 at most 3 tips, each with a one-line reason and a drill; no tip contradicts another.
- D4: tests for the tip rules (no tip when the uncertainty is larger than the gap).

## E. Hidden far arm (NLF-S, approved for download by the owner 2027-01-02)
- E1: masked-joint test: on demo6730 and Fan (cropped), hide the 2D of the visible arm's elbow/wrist/hand in 20 %
  of frames (blocks of 10-30 frames), refit; 3D error of those joints vs the unmasked fit must drop >= 20 %
  compared with today's method.
- E2: no regression on the unmasked fit: reprojection <= +0.5 px, occluded-joint jitter <= today (16.9 mm demo,
  17.5 mm Fan), hand speed within 3 %.
- E3: runtime added <= 15 s for demo6730 on this laptop (RTX GPU).

## Match footage found on the laptop (owner's own): C:\TableTennis\TTVideos
IMG_5886.MOV (10.5 min), IMG_5887.MOV (16.4 min), IMG_5888.MOV (11.9 min), rob.mp4 (11.9 min), game1.mp4 (7.5 min):
league matches, 1280x720 at 29.97 fps, camera diagonally behind one end. my_tt.mp4: 48 s, 1080p30.
At 30 fps ball speed/spin will be coarse; these are for rallies, shot lists, placement and reaction time (B).

### Note on the E2 jitter baseline (checked 2027-01-02)
The 16.9 / 17.5 mm figures came from the o30_c3 sweep run. Re-running the committed code of 4569191, f8f5b45 and HEAD
on the same pose gives identical numbers to each other (demo 17.5, Fan 26.0 occluded-joint jitter), so nothing regressed
since; the sweep run predates the hands/wrists 0.1x smoothing weight, which keeps peak hand speed honest (Fan 13.2 -> 13.5
m/s) at the cost of more jitter on occluded hand points. E2 is judged against the reproducible baseline.
