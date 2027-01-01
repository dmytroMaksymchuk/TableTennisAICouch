// Pure "what matters" logic for the summary-first results page. No DOM; covered by vitest.
// Everything here describes the player's own data and respects the measurement uncertainty:
// a difference smaller than the ± of the metric is reported as "within measurement noise".
import type { Job, Metric, Result, Stroke } from "../types";
import { frameToTime, mean, sd } from "./logic";

export type Kind = "good" | "info" | "watch";

export type Finding = {
  id: string;
  kind: Kind;
  title: string;
  detail: string;
  strokeIds?: number[];
};

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/** The stroke type with the most strokes (ignoring "unknown" unless it is all there is). */
export function mainType(result: Result): string | null {
  const counts = new Map<string, number>();
  for (const s of result.strokes) counts.set(s.type, (counts.get(s.type) ?? 0) + 1);
  const known = [...counts.entries()].filter(([t]) => t !== "unknown").sort((a, b) => b[1] - a[1]);
  if (known.length) return known[0][0];
  return counts.size ? "unknown" : null;
}

export function strokesOfType(result: Result, type: string | null): Stroke[] {
  return type ? result.strokes.filter((s) => s.type === type) : result.strokes;
}

/** Values of one metric over strokes (finite only), paired with stroke ids. */
export function metricValues(strokes: Stroke[], key: string): { id: number; v: number; unc: number | null }[] {
  const out: { id: number; v: number; unc: number | null }[] = [];
  for (const s of strokes) {
    const m = s.metrics[key];
    if (m && num(m.value)) out.push({ id: s.id, v: m.value, unc: num(m.uncertainty) ? m.uncertainty : null });
  }
  return out;
}

export type SpeedStat = {
  key: string;
  label: string;
  unit: string;
  mean: number;
  sd: number;
  n: number;
  /** typical per-stroke measurement uncertainty (±), null if unknown */
  unc: number | null;
  experimental: boolean;
};

/** Racket speed when the racket was tracked in most strokes (experimental), else hand speed. */
export function speedStats(_result: Result, strokes: Stroke[]): SpeedStat[] {
  const out: SpeedStat[] = [];
  for (const key of ["peak_racket_speed", "peak_hand_speed"]) {
    const vals = metricValues(strokes, key);
    if (vals.length < Math.max(1, Math.ceil(strokes.length * 0.5))) continue;
    const label = strokes.find((s) => s.metrics[key])?.metrics[key].label ?? key;
    const uncs = vals.map((x) => x.unc).filter(num);
    out.push({
      key,
      label: key === "peak_racket_speed" ? "Racket speed" : "Hand speed",
      unit: strokes.find((s) => s.metrics[key])?.metrics[key].unit ?? "m/s",
      mean: mean(vals.map((x) => x.v)),
      sd: sd(vals.map((x) => x.v)),
      n: vals.length,
      unc: uncs.length ? mean(uncs) : null,
      experimental: key === "peak_racket_speed" || /experimental/i.test(label),
    });
  }
  return out;
}

/** Primary speed metric key for ranking strokes. */
export function speedKey(result: Result, strokes = result.strokes): string | null {
  return speedStats(result, strokes)[0]?.key ?? null;
}

export function countsByType(result: Result): { type: string; n: number }[] {
  const m = new Map<string, number>();
  for (const s of result.strokes) m.set(s.type, (m.get(s.type) ?? 0) + 1);
  return [...m.entries()].map(([type, n]) => ({ type, n })).sort((a, b) => (a.type === "unknown" ? 1 : b.type === "unknown" ? -1 : b.n - a.n));
}

export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

export function fmtNum(v: number, unit: string): string {
  const a = Math.abs(v);
  const d = unit === "°" || unit === "deg" || unit === "deg/s" || unit === "ms" ? 0 : a >= 100 ? 0 : a >= 10 ? 1 : 2;
  const u = unit === "deg" ? "°" : unit;
  const sep = u === "°" || u === "%" || u === "" ? "" : " ";
  return `${v.toFixed(d)}${sep}${u}`;
}

// Technique metrics worth talking about in the summary, in priority order.
const TECHNIQUE = [
  "contact_in_front", "contact_height", "trunk_rotation", "pelvis_rotation", "x_factor_max",
  "elbow_angle_contact", "forward_swing_time", "com_shift_forward_swing", "knee_flexion_backswing", "contact_side",
];

/** 2-4 short, honest observations about the session, most useful first. */
export function keyFindings(result: Result): Finding[] {
  const type = mainType(result);
  const strokes = strokesOfType(result, type);
  const out: Finding[] = [];
  if (!strokes.length) return out;
  const typeWord = type && type !== "unknown" ? type : "stroke";
  const sk = speedKey(result, strokes);
  const stat = speedStats(result, strokes)[0];

  // 1. speed spread: fastest vs slowest, outliers
  if (sk && stat && stat.n >= 3) {
    const vals = metricValues(strokes, sk).sort((a, b) => b.v - a.v);
    const fast = vals[0], slow = vals[vals.length - 1];
    const outlier = slow.v < stat.mean - 2 * stat.sd;
    out.push({
      id: "spread",
      kind: "info",
      title: `Fastest ${typeWord}: #${fast.id} at ${fmtNum(fast.v, stat.unit)}; slowest #${slow.id} at ${fmtNum(slow.v, stat.unit)}`,
      detail: outlier
        ? `#${slow.id} is far below your other ${typeWord}s — probably a half swing, a block or a mis-detection. Watch #${fast.id} and #${slow.id} side by side to see what changed.`
        : `Watch #${fast.id} and #${slow.id} one after the other: the differences in body turn and contact point are usually easier to see than to measure.`,
      strokeIds: [fast.id, slow.id],
    });
  }

  // 2. consistency of speed vs measurement noise
  if (stat && stat.n >= 4 && stat.mean > 0) {
    const cv = stat.sd / stat.mean;
    const noiseCv = stat.unc != null ? stat.unc / stat.mean : null;
    const real = noiseCv == null || cv > noiseCv * 1.3;
    out.push({
      id: "consistency",
      kind: cv < 0.1 ? "good" : real && cv > 0.15 ? "watch" : "info",
      title: `${stat.label} varies ±${Math.round(cv * 100)}% from stroke to stroke`,
      detail:
        noiseCv == null
          ? "Lower is more repeatable; under 10% is very consistent."
          : real
            ? `Measurement noise alone would explain about ±${Math.round(noiseCv * 100)}%, so most of this is real variation in your swing. Repeatable speed is the basis of control.`
            : `That is about the size of our measurement noise (±${Math.round(noiseCv * 100)}%), so your speed is as consistent as we can measure.`,
    });
  }

  // 3. most / least repeatable technique metric (sd relative to the measurement ±)
  if (strokes.length >= 4) {
    const rated = TECHNIQUE.map((k) => {
      const v = metricValues(strokes, k);
      if (v.length < 4) return null;
      const uncs = v.map((x) => x.unc).filter(num);
      if (!uncs.length) return null;
      const s = sd(v.map((x) => x.v));
      const u = mean(uncs);
      const m = strokes.find((x) => x.metrics[k])!.metrics[k];
      return { k, label: m.label, unit: m.unit, sd: s, unc: u, ratio: s / u, mean: mean(v.map((x) => x.v)) };
    }).filter((x): x is NonNullable<typeof x> => !!x);
    if (rated.length >= 2) {
      const sorted = [...rated].sort((a, b) => b.ratio - a.ratio);
      const worst = sorted[0];
      const best = sorted[sorted.length - 1];
      if (worst.ratio > 1.2) {
        out.push({
          id: "least-repeatable",
          kind: "watch",
          title: `Least repeatable: ${lc(worst.label)} (${fmtNum(worst.mean, worst.unit)}, changes by ±${fmtNum(worst.sd, worst.unit)})`,
          detail: `That spread is ${worst.ratio.toFixed(1)}× our measurement error, so it is a real difference between your strokes, not noise.`,
        });
      }
      if (best.ratio <= 1 && best.k !== worst.k) {
        out.push({
          id: "most-repeatable",
          kind: "good",
          title: `Steady: ${lc(best.label)} stays within measurement error (${fmtNum(best.mean, best.unit)})`,
          detail: "We cannot see any stroke-to-stroke difference beyond the ± of the measurement.",
        });
      }
    }
  }

  // 4. session trend (first vs last third)
  if (sk && stat && strokes.length >= 9) {
    const ordered = [...strokes].sort((a, b) => a.frames.contact - b.frames.contact);
    const third = Math.floor(ordered.length / 3);
    const a = metricValues(ordered.slice(0, third), sk).map((x) => x.v);
    const b = metricValues(ordered.slice(-third), sk).map((x) => x.v);
    if (a.length >= 3 && b.length >= 3) {
      const d = mean(b) - mean(a);
      const se = Math.sqrt(sd(a) ** 2 / a.length + sd(b) ** 2 / b.length);
      if (Math.abs(d) > 2 * se && Math.abs(d) / stat.mean > 0.05) {
        out.push({
          id: "trend",
          kind: d < 0 ? "watch" : "good",
          title: `${stat.label} ${d < 0 ? "dropped" : "rose"} ${Math.round((Math.abs(d) / mean(a)) * 100)}% from the first to the last third of the clip`,
          detail: d < 0 ? "Could be fatigue or losing focus — worth checking whether your body turn got smaller late in the set." : "You warmed up into it: the later strokes were faster.",
        });
      }
    }
  }

  // 5. kinetic chain order (hips → shoulders → elbow), only beyond the measurement error
  const chain = ["t_pelvis_peak", "t_trunk_peak", "t_elbow_peak"].map((k) => {
    const v = metricValues(strokes, k);
    const uncs = v.map((x) => x.unc).filter(num);
    return v.length >= 3 ? { k, m: mean(v.map((x) => x.v)), unc: uncs.length ? mean(uncs) : 30 } : null;
  });
  if (chain[0] && chain[1]) {
    const [p, t] = chain as { k: string; m: number; unc: number }[];
    const gap = t.m - p.m;
    const e = chain[2];
    const times = `Hips peak ${msStr(p.m)}, shoulders ${msStr(t.m)}${e ? `, elbow ${msStr(e.m)}` : ""} (relative to contact).`;
    if (gap > Math.max(p.unc, t.unc) * 0.8 && t.m > -25) {
      // order is right, but the shoulders peak too late (target: 25-120 ms before contact)
      out.push({ id: "chain", kind: "watch", title: "Hips start on time, shoulders late", detail: `${times} The order is right, but your shoulders are still speeding up when the hand is already at full speed; they should peak before contact. See "What to work on".` });
    } else if (gap > Math.max(p.unc, t.unc) * 0.8) {
      out.push({ id: "chain", kind: "good", title: "Your hips lead the shoulders", detail: `${times} Turning from the hips first, then the shoulders, is how speed builds up through the body.` });
    } else if (gap < -Math.max(p.unc, t.unc) * 0.8) {
      out.push({ id: "chain", kind: "watch", title: "Your shoulders turn before your hips", detail: `${times} Usually the hips start the turn and the shoulders follow; an arm-and-shoulder-first swing wastes leg and hip power.` });
    } else {
      out.push({ id: "chain", kind: "info", title: "Hips and shoulders peak at about the same time", detail: `${times} The gap is smaller than our timing error (about ±${Math.round(Math.max(p.unc, t.unc))} ms), so we cannot tell the order.` });
    }
  }

  const order: Record<string, number> = { spread: 1, consistency: 2, chain: 3, "least-repeatable": 4, trend: 5, "most-repeatable": 6 };
  return out.sort((a, b) => (order[a.id] ?? 9) - (order[b.id] ?? 9));
}

const lc = (s: string) => s.charAt(0).toLowerCase() + s.slice(1);
const msStr = (ms: number) => `${ms >= 0 ? "+" : "−"}${Math.abs(Math.round(ms))} ms`;

// ---- per-stroke helpers ----

export type Phase = { key: "start" | "backswing" | "contact" | "finish"; label: string; frame: number };

/** Key phase frames of a stroke (ball contact when known, else peak hand speed). */
export function phaseFrames(s: Stroke, nFrames: number): Phase[] {
  const bc = s.ball_contact_frame;
  const contact = num(bc) ? Math.round(bc) : s.frames.contact;
  const c = (f: number) => Math.min(nFrames - 1, Math.max(0, f));
  return [
    { key: "start", label: "Ready", frame: c(s.frames.start) },
    { key: "backswing", label: "Backswing end", frame: c(s.frames.backswing_end) },
    { key: "contact", label: "Contact", frame: c(contact) },
    { key: "finish", label: "Finish", frame: c(s.frames.end) },
  ];
}

/** Playback window for the slow-motion loop of one stroke (seconds), padded a little. */
export function strokeLoopWindow(s: Stroke, fps: number, times: number[], duration: number, pad = 0.15): [number, number] {
  const a = frameToTime(s.frames.start, fps, times) - pad;
  const b = frameToTime(s.frames.end, fps, times) + pad;
  return [Math.max(0, a), Math.min(duration, b)];
}

export const METRIC_GROUPS: { title: string; keys: string[] }[] = [
  { title: "Speed", keys: ["peak_racket_speed", "peak_hand_speed", "peak_hand_accel"] },
  { title: "Contact point", keys: ["contact_in_front", "contact_height", "contact_side", "elbow_angle_contact"] },
  { title: "Body turn", keys: ["trunk_rotation", "pelvis_rotation", "x_factor_max", "peak_trunk_angvel", "peak_pelvis_angvel"] },
  { title: "Timing", keys: ["backswing_time", "forward_swing_time", "follow_through_time", "t_pelvis_peak", "t_trunk_peak", "t_elbow_peak"] },
  { title: "Legs & balance", keys: ["knee_flexion_backswing", "knee_flexion_min_backswing", "com_shift_forward_swing", "com_drop", "trunk_lean_contact"] },
  { title: "Arm & path", keys: ["elbow_angle_backswing", "forward_path_length"] },
];

/** Metrics shown first for the selected stroke. */
export const FOCUS_METRICS = ["peak_racket_speed", "peak_hand_speed", "contact_in_front", "contact_height", "trunk_rotation", "x_factor_max", "elbow_angle_contact", "com_shift_forward_swing"];

/** Group a stroke's metrics; unknown keys go to "Other". Skips null values and helper metrics. */
export function groupMetrics(metrics: Record<string, Metric>): { title: string; items: [string, Metric][] }[] {
  const used = new Set<string>();
  const groups = METRIC_GROUPS.map((g) => {
    const items = g.keys.filter((k) => metrics[k] && num(metrics[k].value)).map((k) => { used.add(k); return [k, metrics[k]] as [string, Metric]; });
    return { title: g.title, items };
  });
  const other = Object.entries(metrics).filter(([k, m]) => !used.has(k) && num(m.value) && k !== "racket_detected_fraction");
  if (other.length) groups.push({ title: "Other", items: other });
  return groups.filter((g) => g.items.length);
}

export type Delta = { avg: number; diff: number; sig: "above" | "below" | "same" };

/** This stroke vs the mean of the same-type strokes; "same" when within the metric's ±. */
export function deltaVsAvg(stroke: Stroke, peers: Stroke[], key: string): Delta | null {
  const m = stroke.metrics[key];
  if (!m || !num(m.value)) return null;
  const vals = metricValues(peers, key).map((x) => x.v);
  if (vals.length < 3) return null;
  const avg = mean(vals);
  const diff = m.value - avg;
  const tol = num(m.uncertainty) ? m.uncertainty : Math.abs(avg) * 0.05;
  return { avg, diff, sig: Math.abs(diff) <= tol ? "same" : diff > 0 ? "above" : "below" };
}

/** Rank of a stroke by a metric among peers, 1 = highest. */
export function rankOf(stroke: Stroke, peers: Stroke[], key: string): { rank: number; of: number } | null {
  const vals = metricValues(peers, key).sort((a, b) => b.v - a.v);
  const i = vals.findIndex((x) => x.id === stroke.id);
  return i < 0 ? null : { rank: i + 1, of: vals.length };
}

// ---- processing progress ----

export const STAGES = [
  { key: "upload", label: "Upload" },
  { key: "prepare", label: "Prepare video" },
  { key: "pose", label: "Find your body" },
  { key: "fit", label: "Build 3D skeleton" },
  { key: "measure", label: "Measure strokes" },
] as const;

/** Index into STAGES for a job (upload is done once the job exists). STAGES.length when done. */
export function stageIndex(job: Pick<Job, "status" | "stage" | "progress">): number {
  if (job.status === "done") return STAGES.length;
  const s = job.stage.toLowerCase();
  if (/measur|metric|racket|strok/.test(s)) return 4;
  if (/fit|3d|lift/.test(s)) return 3;
  if (/body|pose|frame|detect/.test(s)) return 2;
  if (job.progress >= 0.92) return 4;
  if (job.progress >= 0.66) return 3;
  if (job.progress >= 0.03) return 2;
  return 1;
}

/** Seconds left from (time ms, progress) samples, using the recent rate. Null until it is meaningful. */
export function etaSeconds(samples: { t: number; p: number }[]): number | null {
  if (samples.length < 2) return null;
  const last = samples[samples.length - 1];
  // use samples from the last 30 s (or the first one) for the rate
  let first = samples[0];
  for (const s of samples) if (last.t - s.t <= 30000) { first = s; break; }
  const dt = (last.t - first.t) / 1000;
  const dp = last.p - first.p;
  if (dt < 3 || dp <= 0.002) return null;
  return Math.max(0, ((1 - last.p) / dp) * dt);
}

export function fmtDuration(s: number): string {
  if (s < 60) return `${Math.max(5, Math.round(s / 5) * 5)} s`;
  const m = Math.round(s / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** Turn backend error strings into something a player can act on. */
export function friendlyError(raw: string | undefined): { title: string; hint: string | null } {
  const e = (raw || "").toLowerCase();
  if (/no person|not found in|no subject|nobody/.test(e)) return { title: "We could not find you in the video.", hint: "Film with the whole body in view (feet included), good light, and one player close to the camera." };
  if (/no stroke|0 strokes/.test(e)) return { title: "No swings were detected.", hint: "Make sure the clip shows you hitting (not just rallying footwork), side-on or at 45°." };
  if (/ffmpeg|decode|codec|invalid data|moov/.test(e)) return { title: "The video file could not be read.", hint: "Try exporting it again as MP4 (H.264) or record a new clip with the phone's normal camera app." };
  if (/cuda|out of memory|oom/.test(e)) return { title: "The analysis ran out of memory.", hint: "Try a shorter clip (under 60 s) or a lower resolution (1080p)." };
  if (/network|failed to fetch/.test(e)) return { title: "The server could not be reached.", hint: "Check that the motion3d server is running and that your phone is on the same Wi-Fi." };
  if (/too large|413/.test(e)) return { title: "The file is too large.", hint: "Trim the clip to the part where you play (30–60 s is plenty)." };
  return { title: raw || "Processing failed.", hint: null };
}
