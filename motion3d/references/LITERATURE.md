# Table tennis stroke biomechanics: literature reference values

Companion to `literature.yaml` (61 entries). This file says where each number comes from and how far it can be trusted as a norm for a single-camera 3D pipeline.

Compiled 2026-12-29. Every value in the YAML was read from the full text or abstract of the cited source. Some sources were reachable only through PubMed abstracts; those are marked below. No number was estimated, interpolated or copied from a secondary summary without saying so.

## How to use these numbers

1. **They are not one population.** Studies differ in skill level, sex, age, ball condition (vs topspin or backspin, robot or coach), shot direction (cross-court or down-the-line), effort (maximal or match-like) and, above all, **measurement method**. Treat each entry as "a plausible range for players like these, measured like this". It is not a universal norm.
2. **Racket speed is not hand speed.** Optical studies track a racket marker, either the tip or the centroid of the racket centre. The tip moves faster than the centre, and both move much faster than the wrist. The IMU studies (Noraxon myoMOTION) report a *hand*-segment velocity or acceleration from a body model, and their absolute values do not match the optical racket speeds:
   - Bańkosz 2025 hand velocity is about 5-8 m/s.
   - Optical racket speed is 13-19 m/s.
   - A pose-based pipeline with no racket model measures **wrist** speed. Compare it only with wrist or hand data, or apply a validated wrist-to-racket model.
3. **"At impact" is not "peak".** Xia 2020 reports angular velocities *at peak racket velocity*, which it uses as a proxy for impact. Proximal segments (pelvis, trunk) have already passed their peak by then, so their impact values (about 150 deg/s for the trunk) are much lower than their peaks (about 500-580 deg/s, Bańkosz 2018).
4. **Sign conventions.** Many papers report flexion or abduction as negative numbers (Cardan or OpenSim conventions). In the YAML, `mean` is a positive magnitude wherever the anatomical meaning is clear, and the original sign is quoted in `notes`.
5. **Level labels** are mapped into the enum as follows. The authors' own wording is kept in `level_label`.
   - `elite`: national team, national ranking top-10, "National Level I", or "elite".
   - `advanced`: groups the authors call advanced or national-level collegiate. Some of these are Level I and II mixed, for example Xia 2020.
   - `sub_elite`: "intermediate", "medium" or "Level II" groups compared against an elite group in the same study.
   - `amateur`: only Wang 2018.
   - No study measured true beginners with mocap and reported numbers.

## Quantity names used (`quantity` field)

| quantity | meaning |
|---|---|
| `racket_speed_at_impact` | resultant speed of a racket marker at ball contact (m/s) |
| `racket_speed_peak` | peak resultant racket speed; used as a proxy for impact (m/s) |
| `racket_hand_speed_peak_forward_swing` | IMU-derived racket-hand speed, peak in forward swing (m/s) |
| `hand_linear_speed_peak` | IMU body-model hand speed, peak (m/s) |
| `racket_speed_curve_max_slope` | maximum slope of the racket speed-time curve (m/s²) |
| `hand_acceleration_max`, `hand_acceleration_at_contact` | IMU hand acceleration (m/s²) |
| `time_racket_reaches_25pct_impact_speed_rel_impact` | time at which the racket reaches 25% of its impact speed, relative to impact (ms, negative = before) |
| `forward_swing_duration` | backswing end (most backward racket position) to contact or peak racket speed (ms) |
| `backswing_duration` | ready or neutral position to backswing end (ms) |
| `*_angular_velocity_peak` | peak joint or segment angular velocity during the stroke (deg/s) |
| `*_angular_velocity_at_impact` | angular velocity at impact or peak racket speed (deg/s) |
| `knee_flexion_backswing_end`, `knee_flexion_backswing_start` | knee flexion angle at that event (deg) |
| `elbow_flexion_at_impact`, `shoulder_abduction_at_impact` | joint angle at impact (deg) |
| `trunk_rotation_backswing_end` | trunk rotation away from the ball at backswing end (deg) |
| `thorax_pelvis_rotation_at_impact` | thorax relative to pelvis, the closest available X-factor-type measure (deg) |
| `pelvis_axial_rotation_range` | pelvis axial rotation range of motion over the stroke (deg) |
| `lateral_ground_reaction_impulse_rear_foot` | lateral GRF impulse, normalised (N·%phase/kg) |
| `max_plantar_force_dominant_foot_backswing` | insole plantar force (body weights) |
| `max_total_plantar_pressure_left_foot_backswing` | insole pressure (N/cm²) |

## Sources

### Iino & Kojima 2008/2009: forehand topspin, advanced vs intermediate
- **Citation:** Iino Y, Kojima T. Kinematics of table tennis topspin forehands: effects of performance level and ball spin. *J Sports Sci* 2009;27(12):1311-21, doi:10.1080/02640410903264458. Numbers come from the identical ISBS 2008 conference abstract (Seoul, p.694, Table 1), which is open access. The 2009 journal paper is paywalled and its abstract gives no numbers.
- **Sample and method:** 9 advanced and 8 intermediate male collegiate players, hitting forehands against light and heavy backspin. 5 high-speed cameras at 200 fps.
- **Racket speed:** 19.4-19.6 m/s for advanced and 17.9-18.4 m/s for intermediate players. The difference was **not significant**.
- **What separated the groups was acceleration.** The maximum slope of the speed curve was 278-283 vs 178-185 m/s². Advanced players also reached 25% of impact speed later: about 95 ms vs 115 ms before impact. Advanced players had a larger contribution from **lower-trunk axial rotation**.
- **Related papers by the same group** (abstracts read, no extractable numbers):
  - Iino & Kojima 2011, *Sports Biomech* 10:361, doi:10.1080/14763141.2011.629304. Advanced players applied a larger shoulder internal-rotation torque and transferred energy from trunk to upper arm at a higher rate.
  - Iino & Kojima 2016, *Sports Biomech* 15:180, doi:10.1080/14763141.2016.1159722. In the topspin backhand, 65% (vs topspin) and 77% (vs backspin) of the racket arm's mechanical energy in the forward swing came from transfer from the trunk.
  - Iino & Kojima 2016, *J Sports Sci* 34:721, doi:10.1080/02640414.2015.1069377. Higher ball frequency lowered backhand racket speed, through restricted pelvis and upper-trunk rotation.
  - Iino 2018, *J Sports Sci* 36:834, doi:10.1080/02640414.2017.1344777. Peak pelvis axial rotation velocity and the work of the playing-side hip axial-rotation torque correlated with horizontal racket velocity at impact (n=18 advanced).
  - Iino et al. 2017, *Hum Mov Sci* 56:98. Advanced players stabilise the vertical racket-face angle at impact better.
- **Caveat:** these are 200 fps video DLT measurements, not marker mocap, and the sample is collegiate Japanese men.

### Xia et al. 2020: grip comparison, forehand and backhand (richest upper-limb dataset)
- **Citation:** *J Sports Sci Med* 19:637-644, PMC7675628.
- **Sample and method:** 27 advanced males at Chinese national level I-II (18 shakehand, 9 penhold). 10-camera Vicon at **100 Hz**.
- **Values reported:** racket peak speed, time from stroke initiation to peak racket speed, and joint angles at initiation and at peak racket speed. Angular velocities are given **at** peak racket speed.
- **Forehand (shakehand):** peak racket speed 18.6-18.8 m/s and forward swing about 110 ms. Shoulder internal-rotation velocity at impact was about 1100 deg/s and shoulder flexion about 800 deg/s. The elbow angle stayed nearly constant at about 56-59°.
- **Backhand (shakehand):** peak racket speed 17.0-17.9 m/s and forward swing about 130 ms. The elbow extended from about 83° to 55°, with an extension velocity of about 560 deg/s at impact. Wrist ("racket") extension was about 1250 deg/s.
- **Caveats:**
  - Peak racket velocity is used as the time of impact.
  - 100 Hz limits timing resolution to 10 ms and smooths peaks.
  - Grip strongly affects backhand values. Penhold backhands are about 2.5 m/s slower.

### Bańkosz & Winiarski 2018: angular velocity vs racket velocity
- **Citation:** *J Sports Sci Med* 17:330-338, PMC5950751.
- **Sample and method:** 10 elite **female juniors**, Polish top-16, aged 16 ± 2.5. BTS Smart-E at 120 Hz, racket-tip marker, acoustic contact sensor.
- **Racket speed at contact:** forehand 13.0-14.6 m/s and backhand 11.6-13.0 m/s, depending on ball spin.
- **Peak angular velocities (heavy forehand):** pelvis about 390 deg/s and trunk (shoulder girdle) about 580 deg/s. Shoulder internal rotation was about 460 deg/s, with a huge SD.
- **Correlations:** forehand racket speed correlated with shoulder internal rotation and adduction velocity. For heavy topspin it also correlated with hip extension and ankle flexion.
- **Caveats:**
  - Female juniors are slower than adult men, so do not use these values as male norms.
  - At 120 Hz arm peaks are likely underestimated.
  - Some table entries appear duplicated in the source.
  - tVRmax (0.14-0.16 s) is reported without a stated start event, so it was not used as a duration.

### Bańkosz & Winiarski 2018, *Motor Control* 22:314 (doi:10.1123/mc.2017-0057)
- 10 high-level female players. Abstract only.
- More powerful topspins came with significantly larger ranges of motion: trunk, pelvis and shoulder rotation, shoulder and elbow flexion and rotation, and knee flexion and rotation.
- The authors describe the pattern as proximal-to-distal with a stretch-shortening character.
- No numbers were extracted.

### Bańkosz et al. 2020 (IJERPH 17:5742), 2020 (Appl Bionics Biomech 2020:8413948), 2020 (JSSM 19:138), 2025 (JSSM 24:311), 2026 (Appl Sci 16:5345): IMU studies
- **Method:** Noraxon myoMOTION IMUs, up to 100 Hz per sensor, plus a piezo contact sensor on the racket. Polish national-team players, n = 6-14.
- **Values reported:**
  - Hand acceleration: max 211 m/s² (men) and 165 m/s² (women) in the forehand; about 149 m/s² at contact.
  - Phase durations: backswing about 500 ms, hitting about 100 ms, follow-through about 200 ms. Values are rounded to 0.1 s.
  - Knee and elbow angles at events.
  - Elite vs sub-elite racket-hand speed: 15.8 vs 13.7 m/s, p ≤ 0.001 (2026).
  - Plantar pressure: elite players load the non-playing foot more.
- **Caveats:**
  - IMU joint angles come from a proprietary body model and are not directly comparable with optical or OpenSim angles. SDs for shoulder and elbow are often very large: elbow 30.6 ± 81.6° in one table.
  - In the 2026 paper, "racket velocity" is IMU-derived.
  - The 2025 hand speeds (about 5-8 m/s, medians) are from strokes inside a 3-stroke combination and are much lower than all other speed data.
  - Durations depend on robot frequency.

### Malagoli Lanzoni et al. 2021, *Appl Sci* 11:5178 (and 2018, *J Sports Sci* 36:2637)
- **Sample and method:** 10 national-level Italian men. 8-camera BTS at 500 Hz. The racket **centre** was tracked.
- **Result:** maximum racket speed was 13.9 m/s, both cross-court and long-line. The lower value partly reflects measuring the centre rather than the tip.
- **2018 paper (n=7, abstract only):** the right knee and the elbow were more flexed at maximum racket velocity in long-line shots.

### Mao et al. 2023, *Appl Sci* 13:8119
- **Sample and method:** 8 national level-1 men. Qualisys at 200 Hz plus force plates.
- **Racket speed at impact:** 13.7 m/s against topspin and 14.8 m/s against backspin. Against backspin the vertical component was 11.7 m/s vs 7.6 m/s.
- **Knee flexion** was greater against backspin. This came from SPM tests, so no discrete mean ± SD is available.

### He et al. 2020 (JSSM 19:522), 2021 (PeerJ 9:e10841), 2021 (PeerJ 9:e12481), 2023 (Front Bioeng Biotechnol 11:1185177); Zhu et al. 2023 (Healthcare 11:1216); He et al. 2022 systematic review (Bioengineering 9:336)
- **Group and method:** Ningbo University, using Vicon at 100-200 Hz and, in the later papers, OpenSim.
- **Lower-limb angles and phase durations:**
  - Elite (Level I) players had a shorter backswing than Level II: 390 vs 450 ms (He 2021).
  - In the 2023 paper, pelvis axial-rotation ROM was about 76° cross-court vs 53° long-line, and lumbar rotation ROM was about 20°.
- **Conflict on knee flexion by skill level** (all forehand topspin, all from the same group):
  - He 2021 (n = 5 + 5): elite players had **less** knee flexion at backswing end, 41° vs 59°, and less hip flexion, 48° vs 66°.
  - Zhu 2023 (n = 10 + 10, OpenSim): NL1 players had **more** knee flexion, 30° vs 21°, and more hip flexion, 63° vs 48°.
  - Qian et al. 2016 (*Acta Bioeng Biomech* 18:149, abstract only, n = 13 + 13, vs topspin): superior players had larger hip flexion at backward-end and larger ankle and hip angular change rates in the forward swing.
  - Absolute knee angles also differ between studies by about 15-30° because of model and sign conventions.
  - **Conclusion:** do not hard-code an "elite players flex more" rule from these sources. At most, use the robust qualitative finding: elite players' lower-limb patterns are more repeatable and drive pelvis rotation.
- **Plantar force, one-step vs chasse footwork (He 2021b):** the dominant foot reached 1.27-1.41 BW in the backswing and 0.8-1.1 BW in the forward phase.
- **Caveats:**
  - Small groups (n = 5 per group in He 2021).
  - Several tables contain apparent transcription errors, which are noted in the YAML.
  - The "forward phase" often runs to the end of the follow-through, not to contact.

### Wang et al. 2018, *J Hum Kinet* 64:25
- **Sample and method:** 10 elite vs 10 amateur players, **backhand** loop against backspin (the title omits "backhand"). Vicon at 200 Hz.
- **Elite vs amateur at backswing start:**
  - Knee flexion was much greater in elite players: 40° vs 20°.
  - Hip flexion was 35° vs 26°.
  - Joint-angle curves were more repeatable in elite players: CMC > 0.9 vs 0.5-0.75.
  - Elite players showed lower lower-limb EMG amplitude.
- **Caveats:** no demographics were reported, and the rate-of-change table is garbled.

### Xing et al. 2022, *IJERPH* 19:5146: backhand topspin
- **Sample and method:** 8 female national level-I players. Qualisys at 200 Hz.
- **At impact:**
  - Elbow flexion about 75°, from about 103° at backswing end.
  - Elbow extension velocity about 515-626 deg/s.
  - Thorax-pelvis rotation 11-14° (the X-factor proxy).

### Chen, Hsueh & Tsai 2012, ISBS Melbourne pp.260-263: GRF in the forehand drive
- **Sample and method:** 8 elite Taiwanese men, force plates.
- **Rear (right) foot, forward swing through follow-through:**
  - Lateral impulse first, lasting about 60% of the phase and about 105 N·%FFP/kg. This drives trunk rotation.
  - A small medial impulse followed, about 17 N·%FFP/kg.
  - A-P GRF showed braking (about 45% of the phase) then propulsion, so the body decelerates and then accelerates.
- **Caveat:** the units are unusual (impulse normalised by body mass and % of phase), so use only the pattern and timing shares.
- This is the only quantified weight-transfer source found. No paper reported centre-of-mass lateral displacement in cm.

### Others read but not tabulated
- **Zhang, Halkon, Chou & Qu 2016**, *Int J Perf Anal Sport* 16:305, doi:10.1080/24748668.2016.11868888. Expert vs novice forehands. A secondary snippet says expert racket resultant velocity in the forward swing and follow-through was "up to a factor of two" higher. The full text was not accessible, so it is not in the YAML.
- **Kong & Yam 2022**, *BMC Sports Sci Med Rehabil* 14:143. University-team controls (n = 9) had shoulder abduction/adduction ROM of 32 (15)° in forehand and 24 (16)° in backhand topspin drives (IMU).
- **Lyu et al. 2025**, *Front Sports Act Living* 7:1635581. A MediaPipe single-camera framework, 34 female provincial players aged 9-22. Ball speed correlated with shoulder, elbow and wrist linear movement (r_ws 0.50-0.70) and with upper-arm, shoulder-line and hip-line rotation (r_ws 0.51-0.71). It gives no accuracy validation against mocap.
- **Li et al. 2025**, *Front Bioeng Biotechnol* 13:1722210. Backhand loop, n = 15 elite. SPM-only; no discrete values.

## Known gaps

- **Proximal-to-distal timing in ms** (time of peak pelvis, trunk, shoulder, elbow and wrist velocity relative to contact): no table tennis paper with numeric values was found. Several papers state that the sequence exists (Bańkosz & Winiarski 2018 *Motor Control*; Iino & Kojima 2016), and Iino's t0.25 is the only timing anchor. A blog claim of "torso 30-50 ms after hips" (topspin11.com) is unverified and was excluded.
- **X-factor (pelvis-trunk separation) at backswing end for the forehand:** not reported numerically. The proxies are lumbar rotation ROM of about 20° (He 2023) and backhand thorax-pelvis angle (Xing 2022).
- **Beginners:** no numeric mocap data. The amateur group in Wang 2018 is the closest.
- **Forehand drive (flat, non-loop):** almost no data apart from Chen 2012 GRF and Kong & Yam 2022 ROM.
- **Wrist (not racket) linear speed from optical mocap:** not reported anywhere found. This matters because a pose-only pipeline measures the wrist.
- **Women and adult men are mixed** across sources, and female juniors (Bańkosz 2018) are about 4-5 m/s slower than adult men.

## Accuracy of monocular / video-based 3D pose (to set tolerance on comparisons)

| Method | Benchmark / validation | Reported error | Source |
|---|---|---|---|
| RTMW3D-l / RTMW3D-x (rtmlib "RTMPose3D" whole-body) | H3WB test set (Human3.6M + 133 whole-body keypoints) | MPJPE 0.056 (l), 0.057 (x), at 384×288 input. The table gives no unit; H3WB's own baselines are in mm, pelvis-aligned, so this is about 56 mm. Baselines in the same table: Jointformer 0.088, Large SimpleBaseline 0.112, CanonPose 0.117. | Jiang T, Xie X, Li Y (2024). RTMW: Real-Time Multi-Person 2D and 3D Whole-body Pose Estimation. arXiv:2407.08634, Table 2 |
| MotionBERT (2D→3D lifter, T=243 frames) | Human3.6M protocol 1 | MPJPE 39.2 mm (scratch) and 37.5 mm (finetuned) with detected 2D (Stacked Hourglass); 17.8 / 16.9 mm with ground-truth 2D. 3DPW mesh: MPJPE 76.9 mm, PA-MPJPE 47.2 mm (finetuned). | Zhu W et al. (2023). MotionBERT: A Unified Perspective on Learning Human Motion Representations. ICCV 2023, arXiv:2210.06551, Tables 1 and 3 |
| OpenCap (2 iPhones, multi-view) | vs marker mocap, 10 adults; walking, squat, sit-to-stand, drop jump | Joint-angle MAE 4.5° overall (per activity 4.1-5.1°, per DOF 1.7-10.3°); translation 12.3 mm; GRF MAE 6.2% BW | Uhlrich SD et al. (2023). OpenCap: Human movement dynamics from smartphone videos. PLoS Comput Biol 19(10):e1011462, doi:10.1371/journal.pcbi.1011462 |
| Pose2Sim (multi-view + OpenSim) | vs markers, 1 participant; walking, running, cycling | Mean joint-angle error 3.0°, 4.1° and 4.0°; ROM error 2.3-4.3°; systematic 15° hip offset in running | Pagnon D, Domalain M, Reveret L (2022). Pose2Sim … Part 2: Accuracy. Sensors 22(7):2712, doi:10.3390/s22072712 |
| AlphaPose HALPE26 and MediaPipe BlazePose, **single broadcast-like camera, racket sport** | vs Qualisys, 6 badminton players, 210 shots each | Joint-angle MAE **17.0°-36.3°**; BlazePose's depth axis made classification worse | Tan JQJ et al. (2026). Markerless pose estimation in badminton: limited kinematic accuracy… PLoS One 21(12):e0362967, doi:10.1371/journal.pone.0362967 |
| Monocular 3D lifters (MotionAGFormer, MotionBERT, MMPose lifting, NVIDIA BodyTrack) | vs IMU + OpenSim; 13 daily activities (VIDIMU) | Best model (MotionAGFormer): RMSE 9.27 ± 4.80°, MAE 7.86 ± 4.18°, r = 0.86 | Medrano-Paredes M et al. (2025). arXiv:2510.02264 |

**Implications for this app:**
- **Benchmark MPJPE overstates field accuracy.** Benchmark figures of about 40-60 mm are measured in-distribution, with a known camera, slow motions and no racket occlusion.
- **Fast racket-sport strokes from one camera** give joint-angle errors in the tens of degrees (badminton: 17-36° MAE).
- **Multi-camera systems** reach 3-5°, but that does not transfer to monocular capture.
- **What this means for comparisons against the norms:**
  - Treat angle comparisons as coarse bands, for example "knee clearly bent / not bent", with tolerance of at least 15-20°.
  - Prefer timing variables, such as phase durations and the order of segment-rotation peaks, and relative within-player changes over absolute angles.
  - Angular velocities of the forearm and wrist (more than 1000 deg/s, with the peak lasting less than 20 ms) cannot be resolved at 30-60 fps. At 60 fps the frame interval is 16.7 ms, and the forward swing is only about 6-7 frames long (about 110 ms).
  - Racket speed cannot be inferred from wrist keypoints without a racket model. Wrist speed is only a fraction of racket-tip speed, because the racket adds a lever arm plus wrist rotation, and no table tennis paper quantifies the ratio.
- **RTMW3D's H3WB score is not independent:** H3WB is listed among its training datasets, and the paper does not say whether the test split was excluded.
