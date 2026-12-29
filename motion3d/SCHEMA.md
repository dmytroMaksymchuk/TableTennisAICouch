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
};
```

## Result (`/api/jobs/{id}/result`)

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
  id: string;                    // "lit:elite", "lit:amateur", "clip:<job_id>", "self:<job_id>"
  label: string;                 // "Published: elite players (lab mocap)"
  kind: "literature" | "clip";
  source: string;                // citation(s) or the clip label
  n_strokes: Record<string, number>;   // per stroke type, 0 for literature
  has_motion: boolean;           // true if it carries 3D motion (clips), false for numbers-only literature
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
  tips: Tip[];                   // sorted by priority, high first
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
};
```
