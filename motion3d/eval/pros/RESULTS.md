# Top-player references: what was built and how far to trust it

Date: 2027-01-01. Data: the TT4D 10-clip sample, OpenTTGames `test_2.mp4` and the Commons training clip, all in
`data/pros/` (git-ignored; licences in `data/pros/LICENCES.md`, all non-commercial).

## Files

| File | What it is |
|---|---|
| `eval/pros/tt4d_load.py` | Restricted loader for the TT4D pickles. It scans the pickle's globals without unpickling, then unpickles with an allow-list: 4 numpy names, and `ttg.types.tt4d.TT4D` mapped to an inert stub that only stores the state dict. Anything else raises. |
| `eval/pros/tt4d_profile.py` | TT4D → our joints → our metrics → `references/profiles/pro_tt4d.json`. Per-stroke detail goes to `eval/pros/out/tt4d_strokes.json`. Run it with `python -I`. |
| `eval/pros/build_national_profile.py` | `elite_template_draft.json` → `references/profiles/lit_national.json` |
| `eval/pros/plot_ghost.py` | Stick-figure check of a job's mean forehand against the pro ghost → `eval/pros/out/ghost_forehand.png` |
| `references/profiles/pro_tt4d.json` | **"Pro players in broadcast matches (TT4D sample, 3D from video)"**: id `pro:tt4d`, kind `profile`, forehand stats and the 3D ghost |
| `references/profiles/lit_national.json` | **"Published: national-level players (lab studies)"**: id `lit:national`, kind `literature`, numbers only, with a citation on every number |
| `src/motion3d/references.py` | `load_clip_ref` also reads per-metric `range`/`source`/`note`, a top-level `kind`/`licence`/`note`; `all_refs` adds every JSON in `references/profiles/`. `Reference.public()` carries `licence` and `note` when set. |
| `tests/test_pro_profiles.py` | Checks: profiles load with sources; ghost convention; range loading; the TT4D loader refuses a pickle that calls `os.system` |

Both profiles appear in `/api/references`. The compare panel and the coaching targets use them like any other
reference. `pro:tt4d` also drives the 3D ghost.

## 1. TT4D (pro broadcast rallies)

**What is in the files.** Each clip holds:
- `_skeletons`: players × T × 21 × 3, MOTIVE-21 joint order (SMPL-derived), in a table world frame (X along the table, Z up, floor at Z = 0). `_processed_skeletons` differs only in joint 0.
- `ball_3d`;
- `hit_indices`: ball-trajectory extrema. The first and last hits are at the clip edges.
- camera pose;
- `fps`: 25 fps for 6 clips, 30 fps for 2, 50 fps for 2.

There are 7 singles and 3 doubles clips, with no player names. Player 0 (the −X end) is always the near player, seen from behind by the broadcast camera.

**Mapping.**
- Joints: 6/7/8 = left shoulder/elbow/wrist and 10/11/12 = right. 13-16 = left hip/knee/ankle/toe and 17-20 = right.
  - The wrist indices come from TT4D's own code.
  - The toe direction confirms left and right on every frame (100%, and 88.5% for one far player).
- Frame: +y up and +z the player's average chest direction over the clip, as in SCHEMA.md. The floor is set from the toes. The skeletons sit about 0.21 m below the TT4D floor.
- Synthesised, not measured: nose, ears, finger knuckles (wrist + 8.5 cm along the forearm), heel and big toe.
- Body height from bones: 1.70-1.76 m. SMPL gives everyone nearly the same proportions.
- Processing: resampled to 60 Hz, then our own `kinematics.series` and `strokes.stroke_metrics`. Ball contact is set at the TT4D hit frame (peak = hit + 25 ms, our convention).

**Who hit, which hand, forehand or backhand.** The skeletons and the ball disagree by 0.3-1.5 m at hits, mostly along the camera ray (monocular depth). Every ball-to-body test therefore drops the component along the ray:
- Hitter: the player on the ball's side whose wrist is nearest the ball in the image plane.
- Racket hand: three weak votes per player, summed:
  - which wrist is nearer the ball in the image;
  - which wrist is faster at the hits;
  - which side the ball is on.
  - Ties go to right. Result: 18 right, 8 left, which is more left-handers than real players have, so some are probably wrong.
- Type: the ball's side of the hips, after moving the ball along the ray to the racket wrist's depth.
  - ≥ 0.20 m on the racket side = forehand; on the other side = backhand; in between, `strokes.classify`.
  - It agrees with `classify` on 54 of 61 strokes.

**Stroke counts.**
- 62 candidate hits, 61 used (1 unknown). Hits need 0.5 s before and 0.35 s after inside the clip.
- **54 forehands** (26 near player, 28 far player) and **6 backhands**.
- Only forehands are published (minimum 8). The 6 backhands are in the detail file.
- The ghost averages 50 forehands (those with the full −0.7…+0.5 s window).

**Published forehand metrics** (mean ± SD, n = 54; `pro_tt4d.json` also has the median, the 10-90 % range, and near/far splits). The last column is the user's averages, from the forehand summary in `data/jobs/demo6730/result.json` (24 forehands, 1.80 m entered):

| metric | TT4D pros | you (demo6730) | comment |
|---|---|---|---|
| shoulder rotation, forward swing | 22 ± 19° (median 19) | 38 ± 11° | you turn more; pros in rallies use short, compact swings |
| hip rotation, forward swing | 13 ± 13° (median 9) | 36 ± 10° | same |
| max shoulder-hip separation | 17 ± 10° | 18 ± 9° | same; literature (national level) 20 ± 12° |
| contact height | 1.01 ± 0.17 m | 1.32 ± 0.13 m | you meet the ball ~30 cm higher |
| contact height / body height | 0.58 ± 0.10 | (not in this older result) | elite cross-court topspin ~0.6: matches |
| contact above hips | 0.31 ± 0.16 m | – | |
| contact in front of hips | 0.43 ± 0.22 m | 0.33 ± 0.06 m | similar |
| contact to the side | 0.41 ± 0.23 m | 0.73 ± 0.07 m | you reach much further to the side |
| stance width | 0.79 ± 0.22 m (2.0 × shoulder width) | – | pros stand wide |
| trunk lean at contact | 23 ± 11° | 14 ± 6° | pros lean further forward |
| free-arm lift | 46 ± 17° | – | |
| finish height / body height | 0.71 ± 0.15 | – | elite ~0.9 with the racket; ours is the hand |
| finish vs shoulder | +0.04 ± 0.20 m | – | |

**Computed, not published** (these are in `computed_not_published` and `stats_not_published`). Against lab motion capture they are off by more than players differ from each other, so a coaching tip built on them would reflect the 3D model, not the player:

| metric | TT4D | you | lab (national level) |
|---|---|---|---|
| elbow angle at contact | 93 ± 20° | 131 ± 10° | 121 ± 15° (Xia 2020) |
| elbow angle, end of backswing | 92 ± 23° | 132 ± 8° | 124 ± 15° |
| knee bend, end of backswing | 77 ± 22° | 78 ± 5° | 45 ± 11° (He 2020) |
| forward swing time | 0.31 ± 0.21 s | 0.36 ± 0.08 s | 0.11 ± 0.01 s |
| backswing time | 0.36 ± 0.19 s | 0.40 ± 0.24 s | 0.39 ± 0.06 s |

- The elbow comes out ~30° more bent than in lab studies, and the knee ~30° more bent.
- Our own pipeline reads your knee at 78° too. ACCURACY.md puts our knee bias at ≤ 13°, so either both video models over-bend knees or your drill stance really is deep. This is not settled.
- Phase times: the per-frame SMPL hand is damped. Median hand speed at "contact" is 4 m/s, where a real pro is 10+ m/s, so the phase events smear.

**Unavailable** (listed in `unavailable`): peak hand/racket speed, acceleration, rotation speeds and everything derived from them.

**Kinetic-chain timing is not resolvable.**
- Median hip peak is −92 ms and median shoulder peak −83 ms before contact. The median lag is +17 ms, one 60 Hz frame (hips first).
- But only 52 % of strokes have hips first, and 17 % have both peaks in the same frame (SD of the lag: 98 ms).
- The 50 fps clips give only 4 forehands.
- The order is not published.

**Ghost.**
- Format: `motion.forehand` is 73 × 25 × 3 (−0.7…+0.5 s at 60 Hz). The pelvis is at the origin at contact, floor at y = 0, scaled to 1.75 m and mirrored to right-handed. This is the same format `compare.py` serves for clip references.
- Processing: each stroke is time-warped so its start, backswing end, contact and finish line up (median knots −0.68 / −0.26 / 0 / +0.12 s). It is also rotated so the hips face +z at contact, then the strokes are averaged.
- What it shows: a compact swing in which the hand travels ~0.3 m, with a shoulder turn of −16° at the backswing end. The pros also stand ~0.25 m lower than you, because of their crouch and the SMPL knee bias.
- Limits: averaging 50 strokes from many players, together with the damped SMPL arm, makes it a smooth "typical" motion rather than one crisp stroke. See `eval/pros/out/ghost_forehand.png`.

**Limits, in order of importance.**
1. The arm is the weakest part. 4DHumans estimates each frame separately, from broadcast video at 25-50 fps. The paper itself says hand and wrist are unreliable. Here: hand speeds are ~4 m/s, and the wrist is 0.3-1.5 m from the 3D ball at hits.
2. View:
   - the near player is seen from behind, so depth is along the player's forward axis;
   - the far player is small (~100 px).
   - Near and far players differ by up to 20° on some metrics (see `stats_near_player` / `stats_far_player`).
3. Stroke mix: rallies mix loops, counters, blocks, flicks and pushes. That is not the same as a forehand drill. The forehand share (54 of 61) is suspicious: backhands may be under-detected, or the 10 clips may be forehand-heavy.
4. Sample size: 10 clips, 26 player tracks, 54 forehands. The full set (57 GB) would give thousands, but it needs approval to download.
5. Licence: CC BY-NC-SA 4.0. The profile and ghost are derived data, so they are non-commercial and share-alike. The licence is stored in the file and served in `/api/references`.

## 2. Published national-level profile

`lit:national` adds these metrics beyond the existing `lit:elite` / `lit:subelite` profiles:
- Forehand: forward swing time, follow-through time, contact height (racket centre), elbow angle at the end of the backswing, shoulder-hip separation (at backswing end, a lower bound).
- Backhand: forward swing time, elbow at backswing end, shoulder-hip separation.
- It also repeats the overlapping metrics (peak racket speed, hand acceleration, backswing time, elbow at contact, knee bend), so it stands alone.

Each number keeps its citation, level, URL and conversion note. The template's spread between studies becomes the `range`. Left out, with reasons in `left_out`:
- forehand pelvis rotation: a whole-stroke range, not the forward swing;
- forehand forward path: the racket path, not the hand;
- the female-junior rotation speeds: the backhand ones have SDs larger than, or about half, the mean.

Result: 10 forehand and 7 backhand metrics.

## 3. Our pipeline on the two videos

**OpenTTGames `test_2.mp4`** (30 s, 1920×1080, 120 fps, fixed side-on camera; TT-Liga.pro league match, amateur/semi-pro level, not world class). Job `work/ott/job`; `work/ott/check.jpg` shows tracked frames.
- **120 fps works.** Pose runs at ~14 frames/s on the shared GPU: 460 s end to end for 3600 frames. Valid fraction 1.0, reprojection error 4.3 px.
- **Who is tracked:** the player on the right (red shirt), all 30 s. He is picked as the tallest person in frame 0; the umpire and the left player are ignored. The only weak moment is when he bends to pick up the ball (~15 s).
- **Strokes:** 23 detected.
  - The ball events (net crossings and bounces) imply ~16 hits by this player. 14-15 of those were found within ±0.1 s, including both serves (typed "unknown").
  - ~8 detections are swings or movements between rallies (9.6, 15.4, 16.8, 17.4, 23.7, 24.9, 27.6, 29.2 s).
  - Hand speeds on rally forehands are 7-13 m/s. Racket speed was found on 5 strokes, mostly ~12.5 m/s.
- **Usable?** Yes, as a 120 fps side-on test clip. It is not a top-player reference.
- **Suggestions** for the speed/coach owners:
  - drop swings outside ball-in-play windows when ball events exist;
  - let the user pick which person to track in two-player footage.

**Commons training clip** (40 s, 854×480, 24 fps, handheld, zooming camera with cuts). Job `work/fzd/job`; see `work/fzd/check.jpg`.
- The skeleton tracks the close-up player (blue STIGA shirt) in the first ~24 s:
  - the upper body fits well;
  - the legs are often out of frame, which gives knee "bends" of 150-164°.
- After the cut to the wide shot (~24 s) it follows a different, small player. At ~32 s it loses him, and at 36 s it locks onto a third person seen from behind.
- Auto handedness says **left**. In the close-ups the tracked player does hold the racket in his left hand, so he is probably **not** Fan Zhendong (who is right-handed). The clip lists four players and does not say who is who.
- 18 "forehands" were found, all with 24 fps speed warnings.
- **Usable?** Only as a qualitative look at the upper body. Not as a reference: 24 fps, a moving camera (which breaks the fixed world frame), cropped legs and identity switches at cuts.

## 4. What is still open / asked of others

- **coach** (`strokes.py`): `canonical_stroke` does not rotate your strokes to a common facing. The pro ghost is put hips-facing-+z at contact, and your mean stroke uses your clip's average chest direction. On demo6730 the two headings agree within 4°, but a per-stroke "hips face +z at contact" in `canonical_stroke` would make the ghost overlay exact.
- **ux/coach** (`ComparePanel.tsx`, `web/src/types.ts`):
  - `Reference.kind` can now be `"profile"`; the panel shows such profiles as "Clip with 3D motion", which is fine for `pro:tt4d`;
  - optional `licence`/`note` could be shown under the selector (SCHEMA.md updated).
- More pro data: the full TT4D set (57 GB) or a per-file subset would lift the counts to thousands, backhands included. That needs the user's approval.

## Round 6 (D): pro reference ranges measured by this app, tip rule

Built by `eval/pros/build_pro_ranges.py` (code: `src/motion3d/coaching_pro.py`) →
`references/profiles/pro_video.json` (`pro:video`) and `references/profiles/club_openttgames.json` (`club:openttgames`).

- **Used (pro):** Fan Zhendong cropped (`20270101T232722-82f30c`, 24 FH, 60 fps) + Ma Long (`20270101T233549-f5601d`,
  15 FH, 50 fps) = **39 forehands, 0 backhands**. Range = 10th-90th percentile, players weighted equally;
  `u_ref` = our uncertainty at the median / sqrt(2). All 45 forehand metrics have n ≥ 38 except peak racket speed (n = 32); none thin. Peak racket
  speed counts only strokes with the blade found. Backhand: no pro strokes, so every backhand metric is thin and backhand tips fall back to the
  built-in published targets (same 1.5× rule).
- **Not used:** Fan full frame (`20270102T102550-360e6d`): same strokes (no double count) and worse (9 of the
  forehands typed backhand, 8 unknown, pelvis 2540 deg/s). Pro warm-up (`20270101T223626-e2bdde`): 24 fps handheld
  zooming camera with cuts, keypoint score 0.59, identity switches, probably not Fan (left-handed).
- **Club (separate, never pooled):** OpenTTGames test_2 right player, 23 FH. Its weight metrics read mirrored
  against the pros (weight on the rear leg at the backswing 0.68-0.80 vs pros 0.24-0.43); worth a check by the
  kinematics owner (player faces the other way in that view).
- **Built-in targets the pros violate** (pooled median beyond u_ref, or one pro's median beyond our single-video
  error): elbow at contact 115-145° (Fan 155°), knee bend at backswing 40-67° (both ~84°), shoulder peak timing
  −120…−25 ms (Ma Long +20 ms), hip speed 250-500 deg/s (Fan 724), trunk speed 420-700 deg/s (Fan 855), contact in
  front ≥ 15 cm (Fan 0 cm), contact height 52-70 % (Fan 45 %), weight at finish ≥ 60 % (Fan 50 %). Pro ranges
  replace them whenever the profile loads.
- **Tip rule:** tip only when gap > 1.5 × sqrt(u² + u_ref²); ≤ 3 tips; no two on one theme or a listed conflict.
- **demo6730 (25 forehands):** one tip: forward swing time 0.38 ± 0.06 s vs pros 0.07-0.28 s, 1.55× the combined
  uncertainty (a narrow pass). Acceleration time (166 ms vs 39-143) is only 0.5× and stays in `watch`.
