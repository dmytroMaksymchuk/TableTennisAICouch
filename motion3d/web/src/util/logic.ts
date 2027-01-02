// Pure helpers (no DOM). Covered by vitest.
import type { Result, SeriesGroup, Stroke } from "../types";

/** Map a media time (s) to a frame index. Uses the per-frame timestamps when
 * present (nearest neighbour, binary search), otherwise round(t * fps). Clamped. */
export function timeToFrame(t: number, fps: number, nFrames: number, times?: number[]): number {
  if (nFrames <= 0) return 0;
  if (!Number.isFinite(t) || t <= 0) return 0;
  if (times && times.length === nFrames && nFrames > 1) {
    let lo = 0;
    let hi = nFrames - 1;
    if (t >= times[hi]) return hi;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (times[mid] <= t) lo = mid;
      else hi = mid;
    }
    return t - times[lo] <= times[hi] - t ? lo : hi;
  }
  // Small epsilon so that t = k/fps exactly (or slightly below due to float noise) lands on k.
  const f = Math.floor(t * fps + 0.5 + 1e-6);
  return Math.min(nFrames - 1, Math.max(0, f));
}

/** Frame index → time (s), preferring the timestamps array. */
export function frameToTime(f: number, fps: number, times?: number[]): number {
  if (times && f >= 0 && f < times.length) return times[f];
  return f / fps;
}

/** Stroke whose [start, end] contains frame f, or null. */
export function strokeAtFrame(strokes: Stroke[], f: number): Stroke | null {
  for (const s of strokes) if (f >= s.frames.start && f <= s.frames.end) return s;
  return null;
}

/** The stroke containing f, else the closest preceding one, else null. */
export function strokeAtOrBefore(strokes: Stroke[], f: number): Stroke | null {
  let best: Stroke | null = null;
  for (const s of strokes) {
    if (s.frames.start <= f && (!best || s.frames.start > best.frames.start)) best = s;
  }
  return best;
}

export const GROUP_ORDER: SeriesGroup[] = ["speed", "accel", "angvel", "angle", "position"];

export const GROUP_TITLES: Record<SeriesGroup, string> = {
  speed: "Speed",
  accel: "Acceleration",
  angvel: "Angular velocity",
  angle: "Joint angles",
  position: "Position",
};

/** Group series keys present in both `series` and `series_meta` by their group, in a stable order. */
export function groupSeries(
  series: Result["series"],
  meta: Result["series_meta"],
): { group: SeriesGroup; keys: string[] }[] {
  const byGroup = new Map<SeriesGroup, string[]>();
  for (const key of Object.keys(series)) {
    const m = meta[key];
    if (!m) continue;
    const list = byGroup.get(m.group) ?? [];
    list.push(key);
    byGroup.set(m.group, list);
  }
  const known = GROUP_ORDER.filter((g) => byGroup.has(g));
  const unknown = [...byGroup.keys()].filter((g) => !GROUP_ORDER.includes(g));
  return [...known, ...unknown].map((group) => ({ group, keys: byGroup.get(group)! }));
}

/** Index of the playing hand's middle knuckle (falls back to the wrist). */
export function playingHandIndex(joints: string[], handedness: "right" | "left"): number {
  const p = handedness === "left" ? "l" : "r";
  const i = joints.indexOf(`${p}_hand_mid`);
  return i >= 0 ? i : joints.indexOf(`${p}_wrist`);
}

/** Frame range [from, to] (inclusive) for the hand trail at frame f: last `seconds`, clipped to the current stroke. */
export function trailRange(f: number, fps: number, strokes: Stroke[], seconds = 0.5): [number, number] {
  const n = Math.max(1, Math.round(seconds * fps));
  let from = f - n;
  const s = strokeAtFrame(strokes, f);
  if (s) from = Math.max(from, s.frames.start);
  return [Math.max(0, from), f];
}

/** Format value ± uncertainty with unit. */
export function fmtMetric(value: number | null | undefined, unit: string, unc: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "–";
  const digits = decimalsFor(value, unit);
  const v = value.toFixed(digits);
  const u = unc == null ? "" : ` ± ${unc.toFixed(digits)}`;
  const sep = unit === "°" || unit === "%" || unit === "" ? "" : " ";
  return `${v}${u}${sep}${unit}`;
}

export function decimalsFor(value: number, unit: string): number {
  const a = Math.abs(value);
  if (unit === "s") return 2;
  if (unit === "ms" || unit === "%") return 0;
  if (unit === "°" || unit === "deg" || unit === "deg/s" || unit === "°/s") return 0;
  if (a >= 100) return 0;
  if (a >= 10) return 1;
  return 2;
}

/** Linear interpolation of poses between frames for a fractional index. */
export function lerpPose(a: number[][], b: number[][], w: number): number[][] {
  return a.map((p, j) => [
    p[0] + (b[j][0] - p[0]) * w,
    p[1] + (b[j][1] - p[1]) * w,
    p[2] + (b[j][2] - p[2]) * w,
  ]);
}

/** Pose at a relative time from a mean-motion array (clamped, interpolated). */
export function poseAtRel(tRel: number[], poses: number[][][], t: number): number[][] {
  if (poses.length === 0) return [];
  if (t <= tRel[0]) return poses[0];
  const last = tRel.length - 1;
  if (t >= tRel[last]) return poses[last];
  let i = 0;
  while (i < last - 1 && tRel[i + 1] < t) i++;
  const w = (t - tRel[i]) / (tRel[i + 1] - tRel[i] || 1);
  return lerpPose(poses[i], poses[i + 1], w);
}

export function mean(xs: number[]): number {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN;
}

export function sd(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
}
