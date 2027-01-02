// Mirror of motion3d/SCHEMA.md. Keep in sync with the backend contract.

export type JobStatus = "queued" | "running" | "done" | "error";
export type Handedness = "auto" | "right" | "left";

export type Job = {
  id: string;
  label: string;
  created: string;
  status: JobStatus;
  stage: string;
  progress: number;
  error?: string;
  height_m: number;
  handedness: Handedness;
  /** 0 Upload/waiting, 1 Prepare video, 2 Find your body, 3 Build 3D skeleton, 4 Measure strokes */
  step?: 0 | 1 | 2 | 3 | 4;
  /** rough seconds left; null early on */
  eta_s?: number | null;
  /** why a job failed; "no_strokes" is set on a done job whose result has no swings */
  error_code?: "no_person" | "no_strokes" | "decode" | "other" | null;
  /** done jobs: wall seconds per pipeline stage */
  timings?: Record<string, number>;
};

export type SeriesGroup = "speed" | "accel" | "angle" | "angvel" | "position";
export type StrokeType = "forehand" | "backhand" | "unknown";

export type Metric = {
  label: string;
  value: number | null;
  unit: string;
  uncertainty: number | null;
  help: string;
};

export type Stroke = {
  id: number;
  type: StrokeType;
  type_confidence: number;
  frames: { start: number; backswing_end: number; contact: number; end: number };
  /** fractional frame where the ball meets the racket (peak - 25 ms); optional for older results */
  ball_contact_frame?: number;
  /** what timed the contact: the ball click in the soundtrack, or the arm's motion; absent without audio */
  contact_source?: "sound" | "arm";
  /** 0..1, for contact_source "sound" */
  contact_confidence?: number;
  /** 0..1 how trustworthy this stroke's numbers are (tracking, racket seen, typical swing); optional for older results */
  quality?: number;
  quality_notes?: string[];
  metrics: Record<string, Metric>;
  /** ball flights into / out of this stroke's racket contact (experimental); absent without ball tracking */
  ball?: { in?: StrokeBallSide; out?: StrokeBallSide };
};

export type Spin = "topspin" | "backspin" | "unclear";
export type StrokeBallSide = { speed: number; spin?: Spin; anchors?: string[] };

/** Fitted ball flights and table bounces (SCHEMA.md "Ball"); table frame metres: x along 0..2.74 from the near end,
 * y across 0..1.525. */
export type BallFlight = {
  start_frame: number; end_frame: number; kind: "in" | "out" | "other";
  speed_start: number; speed_end: number; spin_class: Spin; anchors?: string[]; positions_table?: number[][];
};
export type BallLanding = { x: number; y: number; frame: number; kind: string };
export type BallData = { flights: BallFlight[]; landings: BallLanding[]; tracked_fraction?: number };

export type SummaryMetric = { mean: number; sd: number; cv: number; unit: string; label: string };

export type Summary = {
  n_strokes: number;
  by_type: Record<string, { n: number; metrics: Record<string, SummaryMetric> }>;
};

export type Quality = {
  mean_keypoint_score: number;
  valid_fraction: number;
  reprojection_px: number;
  bone_length_cv: number;
  warnings: string[];
};

export type Vec3 = number[]; // [x, y, z]
export type Pose = Vec3[]; // J x 3

/** Table found by the pipeline (SCHEMA.md "Table"): `origin` = near-left top corner (world metres, floor y = 0),
 * `x_axis` = long side, `z_axis` = across, away from the camera, `size` = [length, width, height]. */
export type TableScene = {
  origin: number[]; x_axis: number[]; z_axis: number[];
  size?: number[]; net_height?: number; foot_offset_m?: number[]; method?: string; camera_height_m?: number; source?: string;
};
export type Rally = { start: number; end: number; n_hits: number; first_click?: number; last_click?: number };
export type Blade = { center: number[]; normal: number[] };

export type Result = {
  version: 1;
  job_id: string;
  video: { fps: number; width: number; height: number; n_frames: number; duration_s: number };
  subject: { height_m: number; handedness: "right" | "left"; handedness_source: "auto" | "user" };
  racket?: { tracked: boolean; head_offset_m?: number; blade?: (Blade | null)[] };
  /** optional scene geometry in the world frame (SCHEMA.md "Scene, ball and racket") */
  scene?: { table?: TableScene | null };
  /** optional 3D ball positions, sorted by time */
  ball3d?: { t: number; p: number[] }[];
  /** optional ball flights, bounces and tracking share (experimental) */
  ball?: BallData;
  /** wall seconds per pipeline stage (not shown in the UI) */
  timings?: Record<string, number>;
  camera: { focal_px: number; focal_source: "default" | "user" | "calibrated"; pitch_deg: number };
  skeleton: {
    joints: string[];
    bones: [number, number][];
    bone_lengths_m: Record<string, number>;
  };
  frames: { t: number[]; valid: boolean[] };
  pose3d: Pose[];
  pose2d: Pose[];
  series: Record<string, (number | null)[]>;
  series_meta: Record<string, { label: string; unit: string; group: SeriesGroup }>;
  /** rallies found from the ball clicks, seconds on the video clock; empty or absent without audio */
  rallies?: Rally[];
  strokes: Stroke[];
  summary: Summary;
  quality: Quality;
};

export type Reference = {
  id: string;
  label: string;
  kind: "literature" | "clip" | "profile";
  source: string;
  n_strokes: Record<string, number>;
  has_motion: boolean;
  licence?: string;
  note?: string;
};

export type Verdict = "below" | "within" | "above" | "unclear";

export type CompareRow = {
  metric: string;
  label: string;
  unit: string;
  you: number;
  you_unc: number | null;
  ref_mean: number;
  ref_sd: number | null;
  ref_range: [number, number] | null;
  z: number | null;
  verdict: Verdict;
  source: string;
};

export type Tip = {
  id: string;
  stroke_type: string;
  priority: "high" | "medium" | "low";
  title: string;
  message: string;
  reason: string;
  evidence: string;
  confidence: "high" | "medium" | "low";
  stroke_ids: number[];
  drill?: string;
  cue?: string;
  good?: string;
};

export type MeanMotion = { t_rel: number[]; pose3d: Pose[] };

export type Comparison = {
  ref: Reference;
  strokes: { id: number; rows: CompareRow[] }[];
  by_type: Record<string, CompareRow[]>;
  tips: Tip[];
  /** prioritised coaching (coaching.py); absent in older servers */
  coach?: Coaching;
  ghost?: Record<string, MeanMotion & { joints: string[] }>;
  you_mean?: Record<string, MeanMotion>;
};

export const JOINTS_25 = [
  "nose", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
  "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_bigtoe", "l_heel", "r_bigtoe", "r_heel",
  "l_hand_index", "l_hand_mid", "l_hand_pinky", "r_hand_index", "r_hand_mid", "r_hand_pinky",
] as const;

// ---- coaching (SCHEMA.md "Coaching")
export type CoachConfidence = "high" | "medium" | "low";
export type CoachMetric = {
  metric: string; label: string; unit: string;
  you: number; you_unc: number | null; display: string; display_unc: string | null;
  target_lo: number | null; target_hi: number | null; target_text: string | null;
  target_kind: "measured" | "heuristic" | "proxy" | "reference" | null;
  target_source: string | null; target_note: string | null;
  share_outside: number | null;
};
export type CoachItem = {
  id: string; area: string; area_label: string; stroke_type: string;
  title: string; saw: string;
  why?: string; fix?: string; drill?: string; cue?: string; good?: string;
  confidence: CoachConfidence | "watch"; confidence_note?: string;
  evidence_level: "measured" | "heuristic" | "proxy" | "reference";
  sources: string[]; metrics: CoachMetric[];
  stroke_ids?: number[]; score?: number; priority?: "high" | "medium" | "low";
};
export type CoachStrokeNote = { id: number; score: number; speed: number | null; speed_key: string; good: string[]; issues: string[] };
export type CoachType = {
  n: number;
  headline: string;
  style: { label: "drive" | "topspin" | "loop" | "unknown"; swing_up_angle?: number; text: string };
  speed: { racket_speed: number; unc: number; level: string; text: string } | null;
  focus: CoachItem[];      // top 2-3 things to work on
  also: CoachItem[];       // further findings, lower priority or confidence
  watch: CoachItem[];      // gaps within measurement error: not coached on
  strengths: CoachItem[];  // already good
  strokes: { best: { id: number; why: string } | null; worst: { id: number; why: string } | null; notes: CoachStrokeNote[] };
};
export type Coaching = {
  version: 1;
  ref_id: string | null;
  headline: string;
  blocked?: string; // set when measurement quality is too low to coach (no focus items or praise)
  main_type: string | null;
  by_type: Record<string, CoachType>;
  caveats: string[];
};
