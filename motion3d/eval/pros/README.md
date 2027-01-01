# Pro / elite reference sources: what exists, licences, what to download

Research date: 2027-01-01. Nothing in this folder was downloaded. Every dataset claim below comes from the dataset's own page or paper, linked in the text. "Not stated" means the page did not say. **Downloads need the user's approval.**

Why this exists: the current pro reference (`work/xuxin`, a broadcast clip) is too noisy. We want (a) footage or 3D motion of top players that we may legally analyse locally, and (b) a numbers-only elite template from the literature.

## TL;DR recommendation

| # | Source | What we would get | Licence | Download |
|---|---|---|---|---|
| 1 | **Literature template** (`elite_template_draft.json`, this folder) | Elite/advanced numbers for 14 forehand and 9 backhand metrics, each with its citation | Numbers quoted from papers, with citation | Nothing to download |
| 2 | **TT4D** (Berkeley, 2026): 3D reconstructions of 146 h of **professional broadcast** rallies. Per-player SMPL meshes/skeletons in a world frame, ball 3D, **hit times** | Thousands of pro strokes. Averaging them gives a mean pro stroke shape, timing and rotation range. Too coarse for hand speed (about 25-30 fps, per-frame 4DHumans) | Repo: **CC BY-NC-SA 4.0**, "except where otherwise noted". No separate data licence is stated. The paper is CC BY 4.0. SMPL body model: MPI licence (registration) | Start with the **5 MB sample** `tt4d_pickles_small.zip` (10 clips). Full set: `tt4d_pickles.zip`, **57 GB**. Both links are in https://github.com/Nimsi123/tt4d (hosted under people.eecs.berkeley.edu/~nimsi/tt4d/) |
| 3 | **OpenTTGames** (OSAI): 120 fps, 1920×1080, fixed **side-of-table** camera, whole games | Real 120 fps side-on footage to test our pipeline on. Ball and events are labelled; forehand/backhand and technique labels come from Extended OpenTTGames | **CC BY-NC-SA 4.0** | One short test video first: `test_2.mp4` = **225 MB** (or `test_3` = 488 MB). Paths are relative to https://lab.osai.ai/ : `datasets/openttgames/data/test_N.mp4` plus the `test_N.zip` markup (~1 MB). All 7 test videos ≈ 6.0 GB; the 5 training games ≈ 29.4 GB |

Honest caveats:
- **No released, licensed dataset gives clean, high-frame-rate, whole-body 3D motion of world-class players.**
- Two datasets would, but they are announced and **not yet released**:
  - **PETTS-55K**: 38 elite/pro players, 12-15 cameras at 200 Hz, triangulated 3D pose. Will be CC BY-NC 4.0.
  - **JTTA**: 53 pros from the All-Japan Championships.
  - Check both again later (links below).
- OpenTTGames' player level is **not stated**. Watch one test clip before investing in it.
- The only CC-licensed footage of a current world-class player found is a 40 s, 480p, 24 fps Fan Zhendong training clip on Wikimedia Commons (below). It is too low-fps for speeds, but usable for a qualitative look.

**Most practical path to a clean "top player" motion reference:**
1. **Now:** use the literature template for the numbers.
2. Download the TT4D sample (5 MB) and check:
   - whether the near-side player's skeletons are good enough to average;
   - the fps;
   - whether forehand and backhand can be told apart (from the side of the hand relative to the body at the labelled hits).
3. If that works, pull a subset of TT4D rather than the full 57 GB, if the server allows per-file access. Otherwise ask before the 57 GB download.
4. **Best quality overall:** film a strong local player (coach, league player) with the user's own 60-240 fps camera, side-on.
   - We own that footage, it matches our pipeline's view, and no licence is involved.
   - Then turn it into a clip reference (`references.py` already supports that).

## 1. Datasets and footage checked

### Usable now (downloadable, licence permits local research analysis)

**TT4D** (3D gameplay reconstructed from monocular broadcast video)
- Links: [arXiv 2605.01234](https://arxiv.org/abs/2605.01234), [project page](https://nimsi123.github.io/tt4d/), [code](https://github.com/Nimsi123/tt4d).
- Source: 45,946 broadcast games from 2021-2024, giving 211,534 points and 146 h. The videos are listed in `video_links.txt` (3,581 YouTube videos); they are not redistributed.
- Per clip: a pickled `TT4D` object named `<video_id>_<start>_<end>_<score>_tt4d_processed.pkl`. It holds:
  - camera calibration;
  - 3D ball and spin class;
  - hit points, taken from extrema of the ball trajectory (racket-hit F1 0.83);
  - player tracks from **4DHumans (SMPL)**, aligned to the world frame via the table homography.
- Frame rate: the pipeline requires source video of at least 25 fps. Reconstructions are shown and resampled at 30 Hz.
- Pose accuracy: not evaluated. The paper notes that hand and wrist articulation are unreliable.
- Labels: no forehand/backhand label. Player names are OCR'd from the scoreboard, but it is not stated whether they ship.
- View: broadcast "general view" from behind one end. The near player is seen from behind, not in our side-on view; the far player is small.
- Licence: the repo is CC BY-NC-SA 4.0 "except where otherwise noted". The data licence is not stated separately, and the paper says the data will be published on acceptance. Treat it as non-commercial research use with attribution, and re-check the README before using it.
- Sizes: sample 5 MB, full set 57 GB.
- **Suitability:** good for a *mean pro motion* and timing from many strokes. It already has 3D, so it skips our 2D→3D step. Poor for speeds and for wrist/elbow detail.

**OpenTTGames** ([lab.osai.ai](https://lab.osai.ai/); TTNet paper [arXiv 2004.09927](https://arxiv.org/abs/2004.09927))
- Footage: 5 training games (10-25 min each) and 7 short test clips, full HD at 120 fps, industrial camera.
- Camera: fixed, "from a single, fixed side of the table" (per the [Extended OpenTTGames paper](https://arxiv.org/html/2512.19327v2)). Both players are visible when near the table; one stroke is noted with the player nearly out of frame.
- Players: 26 player entries (22 right-handed, 4 left-handed). **Player level is not stated.**
- Labels:
  - original: ball position, bounce/net events, and person/table/scoreboard masks;
  - Extended OpenTTGames ([github.com/moamal01/table_tennis_data](https://github.com/moamal01/table_tennis_data)) adds forehand/backhand, stroke technique (loop, push, block, …), body lean and feet, under the same licence.
- Licence: **CC BY-NC-SA 4.0**, "as is".
- Sizes:
  - training videos game_1 to game_5: 5.6, 10.8, 4.6, 3.9 and 4.5 GB;
  - test videos test_1 to test_7: 1.1, 0.225, 0.488, 2.3, 0.720, 0.676 and 0.488 GB;
  - markup zips: 1-19 MB each.
- **Suitability:**
  - Best frame rate, and a side-on view that suits our pipeline.
  - Two players are in frame, so we must crop to one.
  - Unknown level, probably not world class.
  - Good for testing 120 fps side-view processing, and for checking the stroke classifier against the labels.

**Wikimedia Commons** ([Category:Videos of table tennis](https://commons.wikimedia.org/wiki/Category:Videos_of_table_tennis), 18 files)
- The only world-class footage: [`补档 20171101赛前训练.webm`](https://commons.wikimedia.org/wiki/File:%E8%A1%A5%E6%A1%A3_20171101%E8%B5%9B%E5%89%8D%E8%AE%AD%E7%BB%83.webm).
  - Content: pre-match training on 1 Nov 2017, with **Fan Zhendong**, Zhou Yu, Zhu Linfeng and Lai Jiaxin.
  - Format: 853×480, **24 fps**, 40.3 s, 13.6 MB. Camera angle unknown until watched.
  - Licence: **CC BY 2.5**, author 裴洛阳 (Pei Luoyang).
  - Direct file: https://upload.wikimedia.org/wikipedia/commons/c/c0/%E8%A1%A5%E6%A1%A3_20171101%E8%B5%9B%E5%89%8D%E8%AE%AD%E7%BB%83.webm
- The rest are unsuitable:
  - coaching demos by unknown players at 25 fps, 320-640 px (e.g. `Topspin Drive.ogv`, CC BY-SA 3.0);
  - historic newsreels;
  - a 2015 Slovenian women's league final (1080p, 24 min, 1.42 GB).
- The Commons full-text search API was "too busy" during this research, so a fuller search is still open.

**TTSwing** ([paper PMC11865293](https://pmc.ncbi.nlm.nih.gov/articles/PMC11865293/); data on [Dryad, doi:10.5061/dryad.0zpc8677f](https://datadryad.org/stash/dataset/doi:10.5061/dryad.0zpc8677f))
- Players: 93 "elite" Taiwanese players (PE majors or medal winners).
- Data: 9-axis IMU in the racket grip at 80 Hz, forehand swings, more than 90,000 strokes. It ships as one 44 MB CSV of **per-swing summary features** (mean, RMS, FFT …), not raw time series.
- Licence: not shown on the page. Dryad's general policy is CC0; verify before use. Download needs a Dryad login.
- **Suitability:** no body pose and no racket speed, so it is not useful for our metrics.

**Lyu 2025 MediaPipe forehands** ([figshare 28881086](https://figshare.com/articles/dataset/Table_Tennis_Forehand_Stroke_Mediapipe_Datasets/28881086); paper: Front Sports Act Living 7:1635581)
- Players: 34 provincial-level female players, aged 9-22.
- Data: MediaPipe 3D landmarks (xlsx, about 2.5-6 MB per player), stroke segments and ball speed.
- Licence: the figshare API returns **no licence** (null). One search snippet claimed CC BY 4.0; that is unverified.
- **Suitability:** sub-elite, single-camera MediaPipe, so no better than our own output.

### Restricted, not released, or unsuitable

| Dataset | Content | Licence / access | Verdict |
|---|---|---|---|
| **PETTS-55K** ([arXiv 2612.44575](https://arxiv.org/html/2612.44575)) | 38 elite/pro players; 6-15 cameras at 200 Hz, 1440×1080; triangulated 3D COCO-17 pose at 100-200 Hz; 6-DoF racket, 3D ball and spin; 55k shots, 654 games | "Will be released upon publication under CC BY-NC 4.0"; **no download yet** | Ideal if released (pro level, 3D, high rate, racket pose). **Check again.** |
| **JTTA dataset** ([arXiv 2603.25736](https://arxiv.org/html/2603.25736)) | All-Japan Championships broadcast footage (by JTTA permission); 53 pros; SMPL via 4D-Humans; 30 fps | "Processed data will be released upon publication"; no licence or URL | Watch for release; 30 fps only |
| **RallyTT** ([arXiv 2612.14158](https://arxiv.org/html/2612.14158), [site](https://wangqilin570.github.io/RallyTT-website/)) | Xsens IMU suits at 240 Hz; 8 "skilled players and coaches"; 17 labelled skills (9 FH, 8 BH); 1,513 sequences; FBX files with the racket | No licence and no download on the page | Not pro level; maybe later |
| **SMASH** humanoid ping-pong ([arXiv 2604.01158](https://arxiv.org/pdf/2604.01158)) | 20 h of mocap of one hired professional player (per IEEE Spectrum) | No release found | No |
| **TTStroke-21 / MediaEval Sport** ([2022 task](https://multimediaeval.github.io/editions/2022/tasks/sportsvideo), [paper](https://ar5iv.labs.arxiv.org/html/2301.13576)) | 120 fps, 1920×1080 GoPro, player-centred; students (level not stated); 20 stroke classes, 1,155 trimmed clips; faces blurred | MediaEval usage agreement: use for the task only, **destroy the data by 30 Jan 2023**, obscure faces | No: expired, restrictive, not elite |
| **P2ANet** ([arXiv 2207.12730](https://arxiv.org/html/2207.12730v2), [repo](https://github.com/Fred1991/P2ANET)) | 2,721 ITTF/Olympic broadcast clips, 272 h, 720p/1080p at **25 fps**, rear broadcast view; stroke labels including forehand/backhand | Repo says MIT (code); no data licence; videos are broadcaster-owned; Baidu Pan with a key sent by email on request; repo marked "archived, deprecated" | No: 25 fps rear view, unclear rights |
| **SPIN** ([arXiv 1912.06640](https://ar5iv.labs.arxiv.org/html/1912.06640)) | Stereo 150 fps, 1024×1280; 53 h; PersonLab 2D pose (15 joints); pro and amateur players | "We offer the dataset…", but no URL or licence | Not obtainable |
| **RacketVision** ([arXiv 2511.17045](https://arxiv.org/html/2511.17045v3)) | 50 pro table-tennis broadcast games (YouTube); ball and 5-point racket keypoints; no player pose | No data licence or URL | No |
| **Uplifting Table Tennis / TTHQ** ([arXiv 2511.20250](https://arxiv.org/html/2511.20250)) | 2D/3D ball trajectories and spin from YouTube; no player kinematics | Not found | No (ball only) |
| **AthletePose3D, SportsPose, AMASS/CMU/MoVi** | General sports and mocap datasets | Various | No table-tennis content found |
| **Kaggle** | No table-tennis pose or stroke dataset found | n/a | n/a |
| **ITTF/WTT YouTube, coaching videos** | Pro footage | Standard YouTube licence; downloading breaks YouTube's terms | Not recommended without permission from the rights holder |

## 2. Literature kinematics: what exists for a template

Most of this was already collected in `references/literature.yaml` and `references/LITERATURE.md`.

**Spot-check.** This pass re-read these tables against the papers, and the numbers in the YAML match:
- Xia et al. 2020, Tables 2-3;
- Bańkosz & Winiarski 2018, Table 2;
- Bańkosz et al. 2020 IJERPH, Tables 1-2.

**New source: Zhang & Shi 2008** (ISBS; [link](https://ojs.ub.uni-konstanz.de/cpa/article/view/2218))
- Subjects: 2 Chinese elite players, filmed at 500 fps.
- Stroke: a forehand *attack against a loop*, not a topspin.
- Total stroke time: 0.774 s and 0.887 s.
- Phase shares: backswing ("drawing") 62.9% and 71.2%; forward swing to impact 14.9% and 10.5%; follow-through 22.2% and 18.3%.
- Bat: about 2.88 m of total path; 11.73 m/s at impact for player 1.

**Time series (angle vs normalised time)**
- He 2021/2023, Zhu 2023 and Li 2025 (backhand) publish curves only as figures or SPM plots, with no tabulated numbers.
- Wang 2018 reports only curve repeatability (CMC).
- **No numeric time-normalised curve for elite players was found.** A motion template has to come from video or 3D data (TT4D, or local filming).

**Peak angular velocities**
- Bańkosz & Winiarski 2018 (120 Hz, female elite juniors, forehand heavy topspin):
  - peak pelvis rotation velocity: 392 ± 133 °/s;
  - peak trunk rotation velocity: 579 ± 154 °/s.
- Xia 2020 (100 Hz, advanced men), values at impact:
  - forehand shoulder internal rotation: 1097 ± 238 °/s;
  - backhand wrist/racket extension: 1253 ± 380 °/s.

**Peak timing**
- Racket:
  - time to peak or to contact: 0.11 s (Xia) and 0.12-0.15 s (Bańkosz 2018);
  - the racket reaches 25% of impact speed 94 ± 20 ms before impact (Iino).
- Joints: **no table-tennis numbers exist for joint-peak timing relative to contact (pelvis, trunk, elbow).** So `t_*_peak` cannot be templated from the literature.
- The tennis value sometimes quoted (pelvis peak about -75 ms; Landlinger 2010, JSSM 9:643) is from a different sport and was not used.

**Racket speeds**
- Adult men, resultant speed of the racket tip or a racket marker: 17-20 m/s (Iino, Xia).
- Racket centre, or speed at the contact instant: 13.7-15 m/s (Malagoli, Mao, Bańkosz).
- Our blade-centre tracker should be compared with the second group.

## 3. The draft template (`elite_template_draft.json`)

Structure:
- top level: `forehand` and `backhand`, each keyed by METRIC_INFO metric;
- per metric: a `primary` entry, `alternatives`, and `band_of_means` where the studies spread a lot;
- each entry: mean, sd (or range or values), n, unit, level and level label, source, URL, method and a note.

Primary values:

| Metric | Forehand | Backhand |
|---|---|---|
| peak_racket_speed (m/s) | 18.62 ± 1.51 (Xia, n=18); band of means 13.7-19.6 | 17.04 ± 1.37 (Xia); band 13.0-17.9 |
| peak_hand_accel (m/s²) | 210.7 ± 15.8 (IMU, Bańkosz 2020 men) | 194.8 ± 19.3 |
| backswing_time (s) | 0.39 ± 0.06 (He 2021, China NL-I) | — |
| forward_swing_time (s) | 0.11 ± 0.01 (Xia) | 0.13 ± 0.02 (Xia) |
| follow_through_time (s) | 0.2 (Bańkosz 2020, rounded) | — |
| forward_path_length (m) | 1.36 ± 0.31: racket path, so an upper bound (Mao) | — |
| contact_height (m) | 1.08 ± 0.05: racket centre (Malagoli) | — |
| elbow_angle_contact (°) | 120.9 ± 14.7 (Xia) | 124.6 ± 9.4 (Xia) |
| elbow_angle_backswing (°) | 124.3 ± 15.1 (Xia) | 96.8 ± 5.7 (Xia) |
| x_factor_max (°) | ≥ 19.9 ± 11.8: separation at backswing end (Xia) | ≥ 17.8 ± 6.6 |
| pelvis_rotation (°) | ≤ 76.0 ± 5.6: whole-stroke range (He 2023) | — |
| peak_pelvis_angvel (°/s) | 392 ± 133 (female elite juniors) | 90 ± 60 |
| peak_trunk_angvel (°/s) | 579 ± 154 | 145 ± 71 |
| knee_flexion_backswing (°) | 45.4 ± 10.9 (He 2020); band of means 30-64 | 74.1 ± 11.3 (IMU) |

No published value was found for:
- `peak_hand_speed` (optical);
- `trunk_rotation`;
- `t_pelvis_peak`, `t_trunk_peak`, `t_elbow_peak`;
- `knee_flexion_min_backswing`;
- `com_shift_forward_swing`, `com_drop`;
- `trunk_lean_contact`;
- `contact_in_front`, `contact_side`;
- most backhand timing metrics.

Caveats to carry into the app:
- "Elite/advanced" here means national team or national level I-II, not world top-10.
- Several values come from female juniors or from IMU suits; each entry is flagged.
- Studies contradict each other on whether better players bend the knee more.
- Compare against bands, not point values.
