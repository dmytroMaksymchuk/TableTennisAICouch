// How a coaching item is shown without paragraphs: a short name, the body parts to tint and the phase to jump to.
import type { CoachItem } from "../types";

export type Part =
  | "torso" | "head" | "upper_l" | "upper_r" | "fore_l" | "fore_r" | "hand_l" | "hand_r"
  | "thigh_l" | "thigh_r" | "shin_l" | "shin_r" | "foot_l" | "foot_r";

export type PhaseKey = "start" | "backswing" | "contact" | "finish";

const SHORT: Record<string, string> = {
  chain_shoulders_late: "Turn shoulders first",
  chain_hips_weak: "Drive the hips",
  chain_trunk_weak: "Turn the chest",
  accel_late: "Accelerate earlier",
  weight_stays_back: "Shift weight forward",
  stance_too_wide: "Narrow your stance",
  stance_too_narrow: "Widen your stance",
  legs_straight: "Bend your knees",
  contact_late: "Hit further forward",
  elbow_straight: "Bend the elbow",
  elbow_cramped: "Open the elbow",
  path_flat: "Brush upwards",
  finish_low: "Finish higher",
  finish_arm_straight: "Fold the arm",
  free_arm_idle: "Use your free arm",
  slow_recovery: "Recover faster",
  speed_consistency: "Same speed every time",
  contact_consistency: "Same contact spot",
  good_elbow_angle_contact: "Elbow angle",
  good_elbow_angle_finish: "Compact finish",
  good_finish_height_ratio: "Finish height",
  good_free_arm_elevation: "Free arm",
  good_knee_flexion_backswing: "Low stance",
  good_ready_knee_flexion: "Ready position",
  good_stance_width_ratio: "Stance width",
  good_peak_pelvis_angvel: "Hip speed",
  good_peak_trunk_angvel: "Shoulder speed",
  good_recovery_time: "Quick recovery",
  good_t_pelvis_peak: "Hip timing",
  good_t_trunk_peak: "Shoulder timing",
  good_contact_in_front: "Contact point",
  good_weight_transfer: "Weight shift",
  good_swing_up_angle: "Swing path",
};

const METRIC_SHORT: Record<string, string> = {
  t_trunk_peak: "Shoulder timing",
  t_pelvis_peak: "Hip timing",
  chain_lag_pelvis_trunk: "Hips to shoulders",
  trunk_pelvis_speed_ratio: "Chest / hip speed",
  weight_transfer: "Weight shift",
  weight_rear_backswing: "Weight at back",
  weight_finish: "Weight at finish",
  stance_width_ratio: "Stance width",
  knee_flexion_backswing: "Knee bend",
  contact_in_front: "In front",
  elbow_angle_contact: "Elbow",
  elbow_angle_finish: "Finish elbow",
  swing_up_angle: "Swing path",
  finish_height_ratio: "Finish height",
  free_arm_elevation: "Free arm",
  recovery_time: "Recovery",
  accel_time_25: "Acceleration",
  peak_pelvis_angvel: "Hip speed",
  peak_trunk_angvel: "Shoulder speed",
};

export const shortTitle = (it: Pick<CoachItem, "id" | "title">) => SHORT[it.id] ?? it.title;
export const shortMetric = (key: string, label: string) => METRIC_SHORT[key] ?? label;

/** Body parts to tint for one coaching area. */
export function partsFor(area: string | null | undefined, hand: "right" | "left"): Part[] {
  const p = hand === "left" ? "l" : "r";
  const o = p === "l" ? "r" : "l";
  const arm = [`upper_${p}`, `fore_${p}`, `hand_${p}`] as Part[];
  switch (area) {
    case "rotation": return ["torso"];
    case "legs": return ["thigh_l", "thigh_r", "shin_l", "shin_r"];
    case "balance": return ["thigh_l", "thigh_r", "foot_l", "foot_r"];
    case "arm": return arm;
    case "contact": return [`fore_${p}`, `hand_${p}`] as Part[];
    case "follow_through": return arm;
    case "free_arm": return [`upper_${o}`, `fore_${o}`, `hand_${o}`] as Part[];
    case "recovery": return ["shin_l", "shin_r", "foot_l", "foot_r"];
    default: return [];
  }
}

export function phaseFor(area: string | null | undefined): PhaseKey {
  switch (area) {
    case "legs": return "backswing";
    case "balance": case "follow_through": case "free_arm": case "recovery": return "finish";
    default: return "contact";
  }
}

export const fmtUnit = (unit: string) => (unit === "deg" ? "°" : unit === "deg/s" ? "°/s" : unit);
