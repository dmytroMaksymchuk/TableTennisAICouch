# motion3d data contract

This is the contract between the Python engine/API (`src/motion3d`) and the web app (`web/`).
All lengths are metres, times seconds, angles degrees, unless a field says otherwise.

## World frame

Right-handed, metres, origin on the floor under the subject's average pelvis position.

- `+y` is up (normal of the floor plane, fitted from the feet).
- `+z` is the subject's average chest direction (the hip and shoulder lines are perpendicular to it). In a sideways forehand stance this is NOT towards the table.
- `+x` completes the right-handed frame (`x = y × z`), i.e. the subject's left.

## HTTP API (FastAPI, default http://127.0.0.1:8765)

| Method | Path | Body / query | Returns |
|---|---|---|---|
| POST | `/api/jobs` | multipart: `file` (video), `height_m` (float, optional, default 1.75), `handedness` (`auto`\|`right`\|`left`), `label` (str, optional) | `Job` |
| GET | `/api/jobs` | | `Job[]`, newest first |
| GET | `/api/jobs/{id}` | | `Job` |
| DELETE | `/api/jobs/{id}` | | `{ok: true}` |
| GET | `/api/jobs/{id}/result` | | `Result` (404 until done) |
| GET | `/api/jobs/{id}/video` | | H.264 mp4 at the source frame rate (supports Range) |
| GET | `/api/jobs/{id}/thumbs/{frame}.jpg` | | JPEG of video frame `frame` cropped around the player (2D keypoint box + 15 %, at least 3:4), 240 px tall; the pipeline pre-makes every stroke's `start`, `backswing_end`, `contact`, `end` and rounded `ball_contact_frame`; any other frame is made on first request (~1 s); all cached in `<job>/thumbs/` |
| GET | `/api/references` | | `Reference[]` |
| POST | `/api/jobs/{id}/reference` | json `{label: str}` | `Reference` (turns a finished job into a reference profile) |
| DELETE | `/api/references/{id}` | | `{ok: true}` (only `kind: "clip"` ones) |
| GET | `/api/jobs/{id}/compare` | query `ref` = reference id | `Comparison` |

```ts
type Job = {
  id: string; label: string; created: string;            // ISO time
  status: "queued" | "running" | "done" | "error";
  stage: string;                                          // human readable, e.g. "2D+depth pose 412/2711"
  progress: number;                                       // 0..1
  error?: string;
  height_m: number; handedness: "auto" | "right" | "left";
  step?: 0 | 1 | 2 | 3 | 4;        // 0 Upload/waiting, 1 Prepare video, 2 Find your body, 3 Build 3D skeleton, 4 Measure strokes
  eta_s?: number | null;           // rough seconds left (elapsed x remaining / done fraction); null early on
  error_code?: "no_person" | "no_strokes" | "decode" | "other" | null;
                                   // on status "error": why it failed. "no_strokes" is set on a *done* job whose
                                   // result has no swings (the result is still there)
  timings?: Record<string, number>; // done jobs: wall seconds per stage (same as Result.timings)
};
```

Responses are gzip-compressed when the client accepts it (`result` is served from a pre-compressed
`result.json.gz`, ~3.5x smaller); video and images are never compressed (byte ranges).

## Result (`/api/jobs/{id}/result`)

`Result.timings?: Record<string, number>`: wall seconds per pipeline stage (`video`, `pose`, `fit`, `strokes`,
`racket`, `measure`, `total`); `pose` is ~0 when the 2D pose was cached. `<job>/timings.json` has the same plus
`write`. Not shown in the UI.

```ts
type Result = {
  version: 1;
  job_id: string;
  video: { fps: number; width: number; height: number; n_frames: number; duration_s: number };
  subject: { height_m: number; handedness: "right" | "left"; handedness_source: "auto" | "user" };
  camera: { focal_px: number; focal_source: "default" | "user" | "calibrated"; pitch_deg: number };
  skeleton: {
    joints: string[];            // J names, e.g. "nose","l_shoulder",...,"r_hand_mid" (see below)
    bones: [number, number][];   // index pairs into joints, for drawing
    bone_lengths_m: Record<string, number>;  // fitted, constant per video, e.g. "r_forearm": 0.262
  };
  frames: {
    t: number[];                 // F timestamps (s)
    valid: boolean[];            // F, false where the subject was not found or tracking was unreliable
  };
  pose3d: number[][][];          // F x J x 3, world frame, metres, 3 decimals; invalid frames repeat the last valid pose
  pose2d: number[][][];          // F x J x 3, [u_px, v_px, score 0..1] in source video pixels
  series: Record<string, number[]>;            // F values each, null for invalid frames (JSON null)
  series_meta: Record<string, { label: string; unit: string; group: "speed" | "accel" | "angle" | "angvel" | "position" }>;
  strokes: Stroke[];
  summary: Summary;
  quality: Quality;
};

type Stroke = {
  id: number;                    // 1-based
  type: "forehand" | "backhand" | "unknown";
  type_confidence: number;       // 0..1
  frames: { start: number; backswing_end: number; contact: number; end: number };  // frame indices; "contact" = peak hand speed
  ball_contact_frame: number;    // fractional frame where the ball meets the racket (peak - 25 ms); "at contact" metrics use it
  quality?: number;              // 0..1 how much to trust this stroke's numbers (strokes.stroke_quality): playing-arm keypoint
                                 // confidence, tracked share, racket seen, clip-cut / partial swing, FH/BH label confidence,
                                 // unusual swing vs the player's other strokes of the type. Absent in older results.
  quality_notes?: string[];      // plain reasons for a lowered quality, e.g. "cut by the start or end of the clip"
  metrics: Record<string, Metric>;
};

type Metric = {
  label: string;                 // "Peak hand speed"
  value: number; unit: string;
  uncertainty: number | null;    // ± estimate in the same unit (from the accuracy study), null if unknown
  help: string;                  // one sentence: what this measures
};

type Summary = {
  n_strokes: number;
  by_type: Record<string, { n: number; metrics: Record<string, { mean: number; sd: number; cv: number; unit: string; label: string }> }>;
};

type Quality = {
  mean_keypoint_score: number;   // 0..1
  valid_fraction: number;        // 0..1
  reprojection_px: number;       // median 2D reprojection error of the 3D fit
  bone_length_cv: number;        // median variation of fitted bone lengths over time (0 = rigid), e.g. 0.015
  warnings: string[];            // plain sentences
};
```

### Table, ball and racket (all optional)

The web app draws each of these only when present.

```ts
type ResultExtras = {
  scene?: { table?: {              // `scene` is {} when no table was found
    origin: [number, number, number];  // a corner of the table top: x_axis and z_axis lead from it over the surface; y = 0.76
    x_axis: [number, number, number];  // unit vector along the long side
    z_axis: [number, number, number];  // unit vector across the table, away from the camera
    size: [number, number, number];    // [2.74, 1.525, 0.76] length, width, height
    net_height: number;                // 0.1525
    foot_offset_m: [number, number, number];  // horizontal shift applied so planted feet sit where the calibrated floor says
    method: string; camera_height_m: number; source?: string;
  } };
  ball3d?: { t: number; p: [number, number, number] }[];   // sorted by t (video seconds); gaps where unseen
  racket?: {                       // present when the racket was tracked (plus tracked, head_offset_m)
    blade?: ({ frame: number; center: [number, number, number]; normal: [number, number, number] } | null)[];
      // one entry per video frame; null except sharp frames near strokes (experimental, eval/blade/README.md).
      // center = blade centre, normal = unit normal of the hitting face, both world frame (y up)
    hitting_face?: { [strokeType: string]: "red" | "black" };  // rubber that hits, majority per stroke type
  };
};
```

Each stroke also gets the metric `racket_face_angle` (degrees, experimental; < 0 closed, > 0 open; null unless the blade
was seen sharply just before contact) and the fields `face_class` ("closed" | "neutral" | "open" | null, ±15° bins) and
`hitting_face` ("red" | "black" | null).

With a table, each stroke also gets the metrics `distance_behind_table` (m, hips behind the nearer end line at
contact, + = behind) and `position_across_table` (m, from the side nearest the camera).

Audio (absent or empty without a soundtrack): `Result.rallies?: {start, end, n_hits, first_click, last_click}[]`
(seconds, video clock); per stroke `contact_source?: "sound" | "arm"` and `contact_confidence?` (0..1, with
"sound"). `ball_contact_frame` comes from the ball click where one was found. The web app shows rallies against
dead time in Replay and marks sound-timed contacts.

When no table is found: `GET /api/jobs/{id}/background.jpg` is a still frame with the player removed, in video
pixel size, and `POST /api/jobs/{id}/table` with json `{corners: [[x, y] x 4]}` saves them and re-queues the job.
Video pixels, going round the table top: the two corners at the player's end (the 1.525 m edge), then the far
point on the side of the second, then on the side of the first (far corners, or where the side lines meet the net
when the far half is hidden). The app opens this screen at `#/jobs/{id}/table`.

### Joints (J = 25)

`nose, l_ear, r_ear, l_shoulder, r_shoulder, l_elbow, r_elbow, l_wrist, r_wrist, l_hip, r_hip, l_knee, r_knee,
l_ankle, r_ankle, l_bigtoe, l_heel, r_bigtoe, r_heel, l_hand_index, l_hand_mid, l_hand_pinky, r_hand_index, r_hand_mid, r_hand_pinky`
(`*_hand_*` are the index, middle and little finger knuckles, MCP joints).

### Series keys (all optional; the app should draw what is present, grouped by `series_meta.group`)

`hand_speed` (m/s, playing hand middle knuckle), `hand_accel` (m/s², magnitude), `wrist_speed`, `elbow_speed`,
`pelvis_angvel` and `trunk_angvel` (deg/s about the vertical axis), `x_factor` (deg, shoulder line vs hip line about vertical),
`elbow_angle` (deg, playing arm, 180 = straight), `shoulder_abduction` (deg), `knee_angle_l`, `knee_angle_r` (deg, 180 = straight),
`com_x`, `com_y`, `com_z` (m, centre of mass estimate), `com_speed` (m/s),
`racket_speed` (m/s, experimental: racket head from colour tracking of the blade, only inside stroke windows, NaN elsewhere).

## Reference (`/api/references`)

```ts
type Reference = {
  id: string;                    // "lit:elite", "lit:subelite", "lit:national", "pro:tt4d", "pro:video", "club:openttgames", "clip:<job_id>"
  label: string;                 // "Published: elite players (lab mocap)"
  kind: "literature" | "clip" | "profile";   // profile = built-in JSON from references/profiles/ (e.g. TT4D pros)
  source: string;                // citation(s) or the clip label
  n_strokes: Record<string, number>;   // per stroke type, 0 for literature
  has_motion: boolean;           // true if it carries 3D motion (clips, pro:tt4d), false for numbers-only literature
  licence?: string;              // built-in profiles: data licence (TT4D: CC BY-NC-SA 4.0)
  note?: string;                 // built-in profiles: how to read the numbers
};
```

## Comparison (`/api/jobs/{id}/compare?ref=...`)

```ts
type Comparison = {
  ref: Reference;
  strokes: {
    id: number;                  // stroke id in the job
    rows: CompareRow[];
  }[];
  by_type: Record<string, CompareRow[]>;     // job's per-type means vs reference
  tips: Tip[];                   // sorted by priority, high first (flat view of `coach`)
  coach?: Coaching;              // prioritised coaching, see below
  ghost?: Record<string, {       // per stroke type, only if ref.has_motion
    joints: string[];
    t_rel: number[];             // seconds relative to contact, e.g. -0.6..0.4
    pose3d: number[][][];        // T x J x 3 mean motion, world frame, pelvis at origin at contact, same facing
  }>;
  you_mean?: Record<string, { t_rel: number[]; pose3d: number[][][] }>;  // same shape, the job's own mean stroke per type
};

type CompareRow = {
  metric: string; label: string; unit: string;
  you: number; you_unc: number | null;
  ref_mean: number; ref_sd: number | null; ref_range: [number, number] | null;
  z: number | null;               // (you - ref_mean)/ref_sd when sd known
  verdict: "below" | "within" | "above" | "unclear";   // "unclear" when the gap is smaller than the measurement uncertainty
  source: string;                 // citation or clip label for the reference number
};

type Tip = {
  id: string;                     // rule id, e.g. "fh_low_trunk_rotation"
  stroke_type: string;            // "forehand" | "backhand" | "all"
  priority: "high" | "medium" | "low";
  title: string;                  // "Turn your shoulders more in the backswing"
  message: string;                // what to change, 1-2 sentences
  reason: string;                 // why: the biomechanics behind it, 1-3 sentences
  evidence: string;               // "Your shoulder-hip separation: 18° ± 8° (ref 35° ± 9°, elite, Iino 2009)"
  confidence: "high" | "medium" | "low";  // how sure we are given measurement error
  stroke_ids: number[];           // strokes where it applies
  drill?: string;                 // optional practice suggestion
  cue?: string;                   // short feel cue, e.g. "Chest turns first; the racket arrives last."
  good?: string;                  // what good looks like, with the target
};

// Coaching (src/motion3d/coaching.py, pro ranges in coaching_pro.py). Targets, later wins: built-in (published
// values or coach heuristics, each marked) < a literature reference's stats < the pro ranges ("pro:video":
// Fan Zhendong + Ma Long measured by this app, 10th-90th percentile, players weighted equally; only metrics
// with >= 10 pro strokes) < a clip reference made from a job (built-in profiles rank with literature). Changed in round 6 (ROUND6 D1-D3):
// ratio = gap / combined uncertainty, combined = sqrt(ours² + the reference's u_ref²) (u_ref = 0 for published
// numbers); a tip only when ratio > 1.5 (`watch` when 0.5-1.5); 1.5-2× -> low (medium if >= 80 % of strokes),
// > 2× -> medium, high for measured / pro targets in >= 70 % of strokes; heuristic / proxy capped at medium.
// At most 3 tips (focus + also together), no two on the same theme or a known conflicting pair. When a stroke
// type has pro ranges, every tip is against one (consistency findings then go to `watch`).
type Coaching = {
  version: 1;
  ref_id: string | null;
  tip_rule?: string;             // the rule above, in one sentence (round 6)
  pro_ref?: {                    // which pro data the tips use (round 6); null without references/profiles/pro_video.json
    id: string; label: string; players: string[]; thin_n: number;   // thin_n = 10
    excluded: { job: string; why: string }[];                        // pro jobs not used, and why
    by_type: Record<string, { n_strokes: number; thin: boolean;      // thin: fewer than thin_n strokes of this type
      metrics: Record<string, { lo: number; hi: number; median: number; n: number; thin: boolean; u_ref: number;
                                per_player: Record<string, { median: number; n: number }> }> }>;
  } | null;
  headline: string;              // one paragraph: main thing to work on, then, already good
  main_type: string | null;      // stroke type with most strokes
  by_type: Record<string, CoachType>;   // forehand / backhand with >= 3 strokes
  caveats: string[];
  blocked?: string;   // why no advice is given: quality "Poor" (keypoints < 0.6, tracked < 80 %, reproj > 15 px, bone CV > 0.15) or fps < 30; focus/also/strengths are then empty
};
type CoachType = {
  n: number; headline: string;
  style: { label: "drive" | "topspin" | "loop" | "unknown"; swing_up_angle?: number; text: string };
  speed: { racket_speed: number; unc: number; level: string; text: string } | null;   // racket speed in context
  focus: CoachItem[];            // top 2-3 things to work on, one per body area, confidence >= medium when possible
  also: CoachItem[];             // further findings (lower priority or confidence)
  watch: CoachItem[];            // gaps smaller than our measurement error: shown, not coached on
  strengths: CoachItem[];        // already good (inside the target band)
  strokes: { best: { id: number; why: string } | null; worst: { id: number; why: string } | null;
             notes: { id: number; score: number; speed: number | null; speed_key: string; good: string[]; issues: string[] }[] };
};
type CoachItem = {
  id: string;                    // e.g. "chain_shoulders_late", "weight_stays_back", "good_elbow_angle_contact"
  area: string; area_label: string;   // rotation | balance | legs | arm | contact | follow_through | free_arm | recovery | consistency
  stroke_type: string;
  title: string;                 // what to do
  saw: string;                   // what we saw, with numbers ± error and which strokes
  why?: string;                  // mechanism
  fix?: string; drill?: string; cue?: string; good?: string;
  confidence: "high" | "medium" | "low" | "watch"; confidence_note?: string;
  evidence_level: "measured" | "heuristic" | "proxy" | "reference" | "pro";   // "pro" added in round 6
  sources: string[];
  reason?: string;               // one-line reason (round 6)
  theme?: string; direction?: string;   // what the tip changes and which way (contradiction guard)
  tip?: {                        // round 6 tip card: only on focus / also items from a target check
    metric: string; label: string; unit: string; stroke_type: string;
    you: number; you_unc: number; combined_unc: number;   // median of your strokes, ± ours, ± combined with the reference
    ref_lo: number | null; ref_hi: number | null; ref_kind: string; ref_n: number | null; ref_thin: boolean; ref_source: string;
    gap: number; ratio: number;  // gap outside the range and gap / combined_unc (> 1.5 for every tip)
    text: string;                // "Forward swing time: you 0.38 s ± 0.06 s (median of 25) vs pros 0.07 s to 0.28 s (...)"
    reason: string; drill: string;
  };
  metrics: { metric: string; label: string; unit: string; you: number; you_unc: number | null; display: string;
             display_unc: string | null; target_lo: number | null; target_hi: number | null; target_text: string | null;
             target_kind: string | null; target_source: string | null; target_note: string | null; share_outside: number | null;
             target_n?: number | null; target_thin?: boolean | null; target_unc?: number | null }[];   // round 6: pro strokes behind the target, its ±
  stroke_ids?: number[]; score?: number; priority?: "high" | "medium" | "low";
};
```

### Web app notes (additive, optional fields)

- `Stroke.ball_contact_frame` is used for the "Contact" snapshot and the t = 0 of the per-stroke chart; the app falls back to `frames.contact` when it is missing.
- `Result.racket?: { tracked: boolean; head_offset_m?: number }` is read if present (not required).
- Ball (all optional, experimental): `Result.ball?: {flights: {start_frame, end_frame, kind: "in"|"out"|"other", speed_start,
  speed_end, spin_class: "topspin"|"backspin"|"unclear", anchors, positions_table}[], landings: {x, y, frame, kind}[],
  tracked_fraction}` (table frame metres: x along 0..2.74 from the near end, y across 0..1.525 from the camera side);
  per stroke `ball?: {in?: {speed, spin}, out?: {speed, spin}}` and metrics `ball_speed_in` / `ball_speed_out` (m/s, value may
  be null). The app reads `stroke.ball` first and falls back to the metrics; spin is shown only when not "unclear".
- 3D ball: samples of `ball3d` more than 0.07 s apart are treated as different flights (no line or interpolation across);
  the replay draws the samples of the current flight from the last 0.3 s as a fading trail and a white ball at the
  interpolated position (held 30 ms after the last sample, then hidden).
- Report: the incoming-ball-speed strip shows only when >= 3 strokes have one.
- Match screen (`#/jobs/{id}/match`): active time = union of `rallies` (overlaps merged), dead = duration minus active; a
  stroke belongs to a rally when its rounded `ball_contact_frame` (else `frames.contact`) time is inside `[start, end]`.
  The top-down table shows `ball.landings` (coloured by `kind`) when there are any, else, with `scene.table`, where the
  player stood at each contact: x = -`distance_behind_table`, y = `position_across_table` (so `position_across_table` is
  taken as measured from the camera-side edge, the same origin as landings' y); points more than 3 m behind the end line,
  past the net, or 1.2 m beside the table are dropped as misdetections. Without landings or a table the diagram is hidden.
- The upload screen maps `Job.stage` to steps by keyword: "Converting video" → prepare, "Finding the body…" → pose, "Fitting 3D skeleton" → 3D, "Measuring motion" / "Tracking the racket…" → measure. Keep these words (or add a `step` index) when renaming stages.

## Stroke metrics for coaching (added 2027-01-01)

Keys in `Stroke.metrics` used by the coaching engine (definitions in `strokes.METRIC_INFO`; their ± in
`uncertainty.json` are guesses, marked as such, until the accuracy study covers them):
`chain_lag_pelvis_trunk` (ms, shoulder peak minus hip peak), `trunk_pelvis_speed_ratio`, `t_wrist_peak` (ms),
`accel_time_25` (ms, hand from 25 % of contact speed to ball contact), `swing_up_angle` (deg, hand path above
horizontal at ball contact), `contact_above_waist` (m), `contact_height_ratio` (of body height),
`finish_above_shoulder` (m), `finish_height_ratio`, `elbow_angle_finish` (deg), `finish_across` (m),
`weight_rear_backswing`, `weight_finish` (0 = centre of mass over the playing-side ankle, 1 = over the other),
`weight_transfer` (finish minus backswing, share of stance), `stance_width` (m), `stance_width_ratio` (of shoulder
width), `ready_knee_flexion` (deg), `free_arm_elevation` (deg), `free_hand_speed` (m/s), `recovery_time` (s).
