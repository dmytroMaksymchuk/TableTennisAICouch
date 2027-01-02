# Racket pose + match analysis: research report (2027-01-02)

Scope: single phone on a tripod (side-on or behind, 60-240 fps), amateurs, RTX 3070 Laptop 8 GB.
Current code: `src/motion3d/racket2d.py` (red/dark rubber colour + motion blobs near the wrist, Viterbi track),
`src/motion3d/racket.py` (lift the head centre onto the camera ray at distance L from the 3D wrist, near/far root by
Viterbi, gap fill by forearm extension, head speed). No blade orientation yet; no match/rally layer yet.

---------------------------------------------------------------------------------------------------------
## A. Racket pose (blade angle, face normal, head speed)

### Options, ranked for our setup

| # | Approach | What it gives | Plausible accuracy (one camera) | Cost |
|---|---|---|---|---|
| 1 | **Blade mask + ellipse fit** on the existing colour/motion blob (cv2.fitEllipse on the largest contour, or on the edge of the mask) | In-image blade axis; tilt of the face out of the image plane from the minor/major axis ratio `cos(theta)=b/a` (blade is ~15x15.5 cm, almost a circle), up to a 2-fold sign ambiguity | Roll/tilt ±10-20° when the blade is sharp and ≥ 30 px across; unusable under heavy motion blur (blur stretches the ellipse along the motion direction — fit the mask edge perpendicular to the motion direction, or trust mainly the low-speed frames: end of backswing and end of follow-through; contact angle is then interpolated / taken from the hand prior) | Low: builds on racket2d masks |
| 2 | **Rubber colour side (red vs black)** | Which face points to the camera → resolves the sign ambiguity of #1 and gives FH/BH face at contact | Very robust when the colour is visible (>90% frames where blade is seen); already half done (`red_map`, `dark_map`) | Very low |
| 3 | **Racket keypoints (RacketVision 5-point: top, bottom, handle, left, right)** with RTMPose fine-tuned | Handle→top axis (reliable) + left/right width (less reliable); PnP with a known blade template → full 6DoF up to flip | RacketVision reports PCK@0.2 81.8% for table tennis on broadcast; top/bottom/handle >92%, left/right 65-80% → axis direction good, face normal noisier (±15-25°) | Medium: need labelled frames (≈1-2k from our own videos) + train; RTMPose fits 8 GB |
| 4 | **Hand/wrist 3D + forearm/grip model** (we already have wrist, elbow, 21 hand keypoints from whole-body) | Blade axis ≈ extension of the index-finger/MCP line (shakehand grip); face normal ≈ palm normal rotated by a per-player grip offset | Forearm pronation/supination from hand keypoints is the weak link (hand keypoints at 60 fps blur badly); ±20-30° raw, better with a per-player calibration clip | Low, use as a prior/fallback in gaps |
| 5 | **Learned 6DoF object pose** (FoundationPose / MegaPose-style, CAD model of a blade) | Full pose | Works for textured rigid objects; a blurred, near-planar, symmetric, fast racket at 60 fps is close to worst case. Not worth it now | High |
| 6 | **Physics back-out from ball** (outgoing vs incoming ball velocity + spin → racket face normal & speed at impact, as in TT4D "racket pose & velocity at impact") | Face normal and racket velocity at contact only | Depends on 3D ball quality; good for "face angle at contact" statistics over many shots | Medium; needs 3D ball (see res-ball) |

**Recommendation:** fuse #1 + #2 + #4 in a small per-frame estimator: ellipse gives |tilt| and in-plane axis, colour gives
the sign, hand/forearm gives a prior and fills gaps, temporal smoothing (same Viterbi/low-pass as the head track).
Report only coarse classes to amateurs — "face open / neutral / closed" at contact (±15° bins) plus racket angle
trend over the swing — never a raw degree number unless quality is high. Add #3 (keypoint model) once we have ~1-2k
labelled frames from our own footage; use #6 as a cross-check once 3D ball exists.

**Head speed:** what we have (head = wrist + L·dir, world frame) is the right structure. Plausible error ±10-15% peak
speed at 120+ fps, ±25% at 60 fps (blur, one or two frames straddle contact). Prefer reporting wrist→head angular
velocity and "speed rank vs your own median" rather than absolute km/h. 240 fps slow-mo makes racket colour and
ellipse much more usable — recommend it in the capture guide.

What is *not* feasible from one phone: reliable absolute face angle to ±5°, racket rotation about its own handle axis
during the ~1.5 ms contact, grip changes.

Sources
- TT4D (racket pose & velocity at impact from monocular broadcast): https://arxiv.org/abs/2605.01234 (paper CC BY 4.0; no code licence stated)
- RacketVision (5-keypoint racket pose, TT/tennis/badminton; PCK figures): https://arxiv.org/html/2511.17045v3 (dataset/code licence not stated — check before use)
- TT3D (3D ball + player pose from monocular match video): https://arxiv.org/html/2504.10035v1
- Uplifting Table Tennis (3D ball + spin from 2D ball + 13 table keypoints, transformer trained on MuJoCo synthetic data; top/back-spin acc 89.5-97.1%): https://arxiv.org/html/2511.20250v1, code https://kiedani.github.io/WACV2026/ (licence not stated)

---------------------------------------------------------------------------------------------------------
## B. Match analysis for amateurs

### B1. Dead-time removal, rally segmentation, serve detection (highest value, most robust)
- **Rally = ball in play.** Cheapest robust signal chain: (a) **audio onsets** — ball-table and ball-racket clicks are
  sharp 1-2 ms transients; an onset detector (spectral flux in 2-8 kHz) + inter-onset interval 0.3-1.5 s gives
  rally candidates; (b) **ball detections** (TrackNet/WASB-style, res-ball) confirm; (c) **pose**: both players in ready
  stance vs walking/bending (ball pickup = hip flexion + walking away from the table). Rally ends after >2 s without
  onsets/ball; trim with 1 s pre-roll. Expect >95% rally recall on quiet club footage; multi-table halls need audio
  gating by video (ball near our table).
- **Serve detection:** first stroke of a rally; ball toss (ball rises above the hand with the free hand open) + server
  stands still before it. Pose rule + ball vertical motion is enough; server identity → who serves, score tracking
  (every 2 points) as a consistency check.
- Audio bounce literature: Gossard et al., ms-level bounce detection, surface + spin classification from sound:
  https://arxiv.org/html/2409.11760v2 . Padel audio+video hit detection: https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Decorte_Multi-Modal_Hit_Detection_and_Positional_Analysis_in_Padel_Competitions_CVPRW_2024_paper.pdf

### B2. Event spotting datasets and models
| Resource | Content | Licence | Use |
|---|---|---|---|
| OpenTTGames (OSAI) + TTNet | side-on 120 fps games, ball positions, bounce/net events, segmentation masks | CC BY-NC-SA 4.0 (as stated by the extended dataset paper) — non-commercial | Train/validate bounce + net spotting; very close to our side-on view. TTNet: https://arxiv.org/pdf/2004.09927 |
| Extended OpenTTGames (DTU, 2025) | adds shot type, posture, point outcome | CC BY-NC-SA 4.0 | Shot-type and point-outcome labels: https://arxiv.org/html/2512.19327v1 |
| P2ANet (Baidu) | 2,721 broadcast videos, 272 h, dense stroke labels | research use; verify | Stroke-type spotting pretraining; broadcast view differs from tripod: https://arxiv.org/abs/2207.12730 |
| TTStroke-21 (MediaEval) | 129 self-recorded videos, 21 stroke classes | restrictive (MediaEval agreement) | Amateur-like stroke classification benchmark: https://arxiv.org/pdf/2109.14306 |
| T-DEED | precise event spotting, SOTA on FineDiving/FineGym/Tennis | GPL-3.0 (copyleft!) | Architecture reference; retrain on OpenTTGames events: https://github.com/arturxe2/T-DEED |
| E2E-Spot (Hong et al., "Spotting Temporally Precise, Fine-Grained Events") | RegNet-Y + GRU per-frame spotting | check repo licence | Simpler baseline, fits 8 GB |
| LATTE-MV | anticipating TT hits from monocular video | see paper | Opponent-hit prediction: https://arxiv.org/pdf/2503.20936 |
| EventAnchor | semi-auto annotation of racket-sport events | — | Annotation tool idea: https://arxiv.org/pdf/2101.04954 |

For our use: we already have stroke segmentation from wrist peaks; the missing events are **bounce (with table
position), net, ball out, and point end**. Bounce = ball vertical-velocity sign change near table plane (needs ball +
table calibration, see table-calib) confirmed by an audio click. This rule-based path is enough before any learned
spotter; a learned spotter (E2E-Spot style) is stage 3.

### B3. Tactical analytics — what the literature uses
- **Three-phase model** (serve+3rd ball, receive+4th ball, stalemate/rally) with scoring rate and usage rate per phase:
  https://jhk.termedia.pl/Interactive-Three-Phase-Structure-for-Table-Tennis-Performance-Analysis-Application,158679,0,2.html ,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10690506/ , ABS-ball era diagnostic indices https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12411885/
- **Attack rules / placement**: attacks landing near the end line score well, out over the end line poorly:
  https://bmcsportsscimedrehabil.biomedcentral.com/articles/10.1186/s13102-022-00396-3
- **Serve/receive importance**, server advantage largest up to the 3rd stroke: https://pmc.ncbi.nlm.nih.gov/articles/PMC10452007
- **Stroke sequences**: opponent's 3rd-stroke technique associated with point outcome in receive rallies (single-player preprint):
  https://www.researchsquare.com/article/rs-10719122/v1
- **Reaction / anticipation**: no TT study measuring first-movement onset vs opponent contact from video; templates exist
  in tennis (video reaction time, often <120 ms, sometimes negative = anticipation): https://scitepress.org/publishedPapers/2023/121849/pdf/index.html
  and badminton (response onset relative to opponent contact, ~21k situations):
  https://eprints.leedsbeckett.ac.uk/id/eprint/5169/1/QuantifyingtheRoleofAnticipationinBadmintonPV-ALDER.pdf
  → We can define **"first-move latency" = time from opponent racket-ball contact (audio click + opponent wrist peak) to
  our player's CoM/foot velocity onset** (we already fit 3D body). Side-on tripod sees both players; behind view sees
  the opponent too. Report median per rally phase; negative values = anticipation.

### B4. What commercial tools show amateurs (store listings, unverified)
- SwingVision (tennis): auto-cut rallies, shot placement map, speed, in/out line calls, per-shot video clips.
  https://apps.apple.com/us/app/swingvision-tennis-pickleball/id989461317
- PingPi (TT): placement maps, 3D motion insights, highlight clips. https://apps.apple.com/us/app/id6768219425
- Patemo (TT, Android, on-device): automatic rally finding. https://play.google.com/store/apps/details?id=com.patemo.app
- Stupa Analytics (TT, pro-oriented): strong/weak placement zones, patterns, consistency. https://apps.apple.com/app/id1480094754
- Betterplay.ai (TT): video analysis per minute. PlaySight/Hudl: multi-camera installations, tagging + clips (team/coach tier).
Pattern: the features amateurs actually use are **auto-trimmed video, rally list with clips, placement map, serve/receive
stats, and a short "what to work on"**. Detailed biomech numbers are secondary.

### B5. Metrics: robustness from one camera
Robust (build first): rally cut/dead-time removal; rally length & count; who serves; stroke count per player; FH/BH
ratio (from pose + rubber colour); first-move latency; rally-ending stroke of each player (last stroke before point end);
serve duration/ritual time.
Medium (need ball + table calibration): bounce position → placement map (9 zones: short/half-long/long × FH/middle/BH),
3rd-ball attack rate & success, serve length (short/long), receive type, error type (net / long / wide) inferred from last
bounce. Side-on gives depth well but left/right poorly; behind view the opposite — pick zones the view supports.
Hard/unreliable: spin type & rate (only coarse top vs back from trajectory, as in Uplifting TT), absolute ball speed
±20%, who won the point without score input (ask user to tap or infer from error type), decision-making "quality".
Decision-making proxy that is honest: per situation (incoming zone × incoming type), what the player did and the win
rate, vs their own alternatives — descriptive, not judgemental.

---------------------------------------------------------------------------------------------------------
## Staged build plan
1. **Week 1 — Rally cutter**: audio onset detector + pose-state (ready vs walking) + ball presence → rally list,
   trimmed "rallies only" video, serve detection, per-rally stroke count. Eval: hand-label rally start/end on 3 videos.
2. **Week 1-2 — Blade angle v1**: ellipse fit on existing masks + rubber side + hand prior → open/neutral/closed at
   contact, face side (FH/BH). Eval: 50 frames hand-annotated with a protractor overlay; target ±15° bins ≥ 75%.
3. **Week 2-3 — Bounce & placement**: with table calibration + ball track, bounce = vz sign change near table plane +
   audio click; placement map, serve length, error type. Validate on OpenTTGames (non-commercial use only).
4. **Week 3 — Match stats page**: rally list with clips, 3-phase scoring/usage (needs point winner: one-tap UI or
   inferred), placement heatmap, first-move latency. Minimal text, one chart per question.
5. **Week 4+ — Learned upgrades**: fine-tune RTMPose racket keypoints (RacketVision scheme) on ~1-2k own frames;
   E2E-Spot/T-DEED-style event spotter (mind GPL-3.0 for T-DEED); 3D ball + coarse spin (Uplifting TT approach) and
   racket face at impact from ball physics as a cross-check.
