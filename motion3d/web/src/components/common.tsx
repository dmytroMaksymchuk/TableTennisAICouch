// Small pieces shared by the report and replay screens.
import { useMemo } from "react";
import type { CoachItem, CoachType, Comparison, Result, Stroke } from "../types";
import { gaugeState } from "../util/gauge";
import { alignGhost, type Ghost, type RefMotion } from "../util/ghost";
import { shortMetric } from "../util/tips";
import { Gauge } from "./Gauge";

export function coachType(cmp: Comparison | null): { type: string; d: CoachType } | null {
  const co = cmp?.coach;
  const type = co?.main_type;
  return co && type && co.by_type[type] ? { type, d: co.by_type[type] } : null;
}

/** The reference stroke placed on this stroke: pelvis and hip line matched at ball contact. */
export function useGhost(result: Result, motion: RefMotion | null, stroke: Stroke | null): Ghost | null {
  return useMemo(() => {
    if (!motion || !stroke) return null;
    const pose = result.pose3d[Math.round(stroke.ball_contact_frame ?? stroke.frames.contact)];
    return pose ? alignGhost(result.skeleton.joints, pose, motion.joints, motion, result.subject.handedness === "left") : null;
  }, [result, motion, stroke]);
}

const SHARES = new Set(["weight_transfer", "weight_rear_backswing", "weight_finish", "contact_height_ratio", "finish_height_ratio"]);
const RATIOS = new Set(["stance_width_ratio", "trunk_pelvis_speed_ratio"]);

/** Gauge for one metric of a coaching item; uses the stroke's own value when it has one, else the median. */
export function MetricGauge({ item, index, stroke, big, label }: { item: CoachItem; index: number; stroke?: Stroke | null; big?: boolean; label?: string }) {
  const m = item.metrics[index];
  if (!m) return null;
  const own = stroke?.metrics[m.metric];
  const value = stroke ? own?.value ?? null : m.you;
  const unc = stroke ? own?.uncertainty ?? m.you_unc : m.you_unc;
  const k = SHARES.has(m.metric) ? 100 : 1;
  const x = (v: number | null) => (v == null ? null : v * k);
  const unit = SHARES.has(m.metric) ? "%" : RATIOS.has(m.metric) ? "×" : m.unit;
  return (
    <Gauge big={big} label={label ?? shortMetric(m.metric, m.label)} value={x(value)} unc={x(unc)} unit={unit}
      lo={x(m.target_lo)} hi={x(m.target_hi)} targetText={m.target_text ? `target ${m.target_text}` : undefined} />
  );
}

/** Per-stroke verdict on the item's first metric. */
export function strokeState(item: CoachItem | undefined, s: Stroke) {
  const m = item?.metrics[0];
  if (!m) return "none";
  const own = s.metrics[m.metric];
  return gaugeState(own?.value, own?.uncertainty ?? m.you_unc, m.target_lo, m.target_hi);
}

/** The stroke to show for a tip: a well-tracked one where the problem is visible and typical. */
export function exampleStroke(result: Result, item: CoachItem | undefined, type: string | null): Stroke | null {
  const pool = result.strokes.filter((s) => !type || s.type === type);
  const flagged = pool.filter((s) => item?.stroke_ids?.includes(s.id));
  let c = flagged.length ? flagged : pool.length ? pool : result.strokes;
  const good = c.filter((s) => (s.quality ?? 1) >= 0.8);
  if (good.length) c = good;
  const key = item?.metrics[0]?.metric;
  if (key) {
    const withV = c.filter((s) => s.metrics[key]?.value != null).sort((a, b) => a.metrics[key].value! - b.metrics[key].value!);
    if (withV.length) return withV[Math.floor(withV.length / 2)];
  }
  return c[Math.floor(c.length / 2)] ?? null;
}

/** Side-on camera position, drawn: shown instead of verdicts when the measurement is too poor. */
export function Refilm({ reason }: { reason?: string }) {
  return (
    <div className="refilm" title={reason}>
      <h2>Re-film</h2>
      <svg viewBox="0 0 220 130" role="img" aria-label="Put the phone side-on, about 3 metres from the player, 1.2 metres high, whole body in view">
        <rect x="104" y="18" width="92" height="48" rx="3" fill="#1d5c8f" />
        <line x1="150" y1="14" x2="150" y2="70" stroke="#fff" strokeWidth="2" />
        <circle cx="76" cy="42" r="11" fill="#d9dee4" />
        <path d="M76 114 L48 55 M76 114 L104 55" stroke="#5ec8ff" strokeDasharray="4 4" fill="none" />
        <rect x="66" y="108" width="20" height="13" rx="2" fill="#5ec8ff" />
        <text x="96" y="100">3 m</text>
      </svg>
      <div className="refilm-tags"><span>side-on</span><span>whole body</span><span>60+ fps</span></div>
    </div>
  );
}
