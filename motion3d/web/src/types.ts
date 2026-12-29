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
  metrics: Record<string, Metric>;
};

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

export type Result = {
  version: 1;
  job_id: string;
  video: { fps: number; width: number; height: number; n_frames: number; duration_s: number };
  subject: { height_m: number; handedness: "right" | "left"; handedness_source: "auto" | "user" };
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
  strokes: Stroke[];
  summary: Summary;
  quality: Quality;
};

export type Reference = {
  id: string;
  label: string;
  kind: "literature" | "clip";
  source: string;
  n_strokes: Record<string, number>;
  has_motion: boolean;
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
};

export type MeanMotion = { t_rel: number[]; pose3d: Pose[] };

export type Comparison = {
  ref: Reference;
  strokes: { id: number; rows: CompareRow[] }[];
  by_type: Record<string, CompareRow[]>;
  tips: Tip[];
  ghost?: Record<string, MeanMotion & { joints: string[] }>;
  you_mean?: Record<string, MeanMotion>;
};

export const JOINTS_25 = [
  "nose", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
  "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_bigtoe", "l_heel", "r_bigtoe", "r_heel",
  "l_hand_index", "l_hand_mid", "l_hand_pinky", "r_hand_index", "r_hand_mid", "r_hand_pinky",
] as const;
