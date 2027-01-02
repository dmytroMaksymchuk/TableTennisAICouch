// Ball and match helpers: pure, covered by vitest.
import type { Rally, Result, Spin, Stroke, StrokeBallSide } from "../types";
import { frameToTime } from "./logic";

export type BallPoint = { t: number; p: number[] };

/** Two samples further apart than this belong to different flights (no line or interpolation across). */
export const BALL_GAP_S = 0.07;

/** Index of the last point with t <= time, or -1. `pts` sorted by t. */
function lastAtOrBefore(pts: BallPoint[], time: number): number {
  let lo = 0, hi = pts.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].t <= time) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

/** Ball position at `time`: interpolated between the two samples around it when they are in one flight;
 * the last sample when it is at most `hold` s old; otherwise null. */
export function ballAt(pts: BallPoint[] | undefined, time: number, hold = 0.03): number[] | null {
  if (!pts?.length) return null;
  const i = lastAtOrBefore(pts, time);
  if (i < 0) return null;
  const a = pts[i], b = pts[i + 1];
  if (b && b.t - a.t <= BALL_GAP_S && b.t > a.t) {
    const w = (time - a.t) / (b.t - a.t);
    return a.p.map((v, k) => v + (b.p[k] - v) * w);
  }
  return time - a.t <= hold ? a.p.slice() : null;
}

/** The trail behind the ball: samples of the current flight within `window` s before `time`, ending at the
 * interpolated position when there is one. Empty when no sample is that recent. */
export function ballTrail(pts: BallPoint[] | undefined, time: number, window = 0.3): number[][] {
  if (!pts?.length) return [];
  const i = lastAtOrBefore(pts, time);
  if (i < 0 || time - pts[i].t > window) return [];
  const out: number[][] = [];
  let k = i;
  while (k >= 0 && time - pts[k].t <= window && (k === i || pts[k + 1].t - pts[k].t <= BALL_GAP_S)) k--;
  for (let j = k + 1; j <= i; j++) out.push(pts[j].p);
  const now = ballAt(pts, time);
  if (now && pts[i].t < time) out.push(now);
  return out;
}

/** The ball coming into and going out of a stroke: `stroke.ball`, else the ball_speed_in / _out metrics. */
export function strokeBall(s: Stroke): { in?: StrokeBallSide; out?: StrokeBallSide } {
  const side = (key: "in" | "out"): StrokeBallSide | undefined => {
    const b = s.ball?.[key];
    if (b && Number.isFinite(b.speed)) return b;
    const v = s.metrics[`ball_speed_${key}`]?.value;
    return v != null && Number.isFinite(v) ? { speed: v } : undefined;
  };
  const r: { in?: StrokeBallSide; out?: StrokeBallSide } = {};
  const i = side("in"), o = side("out");
  if (i) r.in = i;
  if (o) r.out = o;
  return r;
}

/** Spin worth showing: topspin or backspin (not "unclear" or missing). */
export const shownSpin = (s?: Spin): "topspin" | "backspin" | null => (s === "topspin" || s === "backspin" ? s : null);

/** Incoming ball speeds of the strokes that have one. */
export function ballSpeedsIn(strokes: Stroke[]): { id: number; v: number }[] {
  return strokes.flatMap((s) => { const b = strokeBall(s).in; return b ? [{ id: s.id, v: b.speed }] : []; });
}

export function median(xs: number[]): number | null {
  if (!xs.length) return null;
  const a = [...xs].sort((x, y) => x - y), m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

// ---- match page

export type RallySpan = Rally & { strokes: number[] };
export type MatchTime = { rallies: RallySpan[]; active: number; dead: number; duration: number };

/** Rallies with the player's strokes (by ball-contact time) and total active vs dead time. */
export function matchTime(result: Result): MatchTime {
  const duration = result.video.duration_s || result.frames.t[result.frames.t.length - 1] || 0;
  const rs = [...(result.rallies ?? [])].filter((r) => r.end > r.start).sort((a, b) => a.start - b.start);
  const tOf = (s: Stroke) => frameToTime(Math.round(s.ball_contact_frame ?? s.frames.contact), result.video.fps, result.frames.t);
  const rallies = rs.map((r) => ({ ...r, strokes: result.strokes.filter((s) => { const t = tOf(s); return t >= r.start && t <= r.end; }).map((s) => s.id) }));
  // merge overlaps so active time is not counted twice
  let active = 0, until = -Infinity;
  for (const r of rs) {
    const a = Math.max(r.start, until, 0), b = Math.min(r.end, duration || r.end);
    if (b > a) active += b - a;
    until = Math.max(until, r.end);
  }
  return { rallies, active, dead: Math.max(0, duration - active), duration };
}

export type TableDot = { x: number; y: number; kind: string; id?: number };
export type TableDots = { mode: "landings" | "player" | "none"; dots: TableDot[] };

/** Dots for the top-down table (table frame: x along from the near end, y across from the camera side):
 * ball landings when there are any, else where the player stood at each contact (needs a table). */
export function tableDots(result: Result): TableDots {
  const land = (result.ball?.landings ?? []).filter((l) => Number.isFinite(l.x) && Number.isFinite(l.y));
  if (land.length) return { mode: "landings", dots: land.map((l) => ({ x: l.x, y: l.y, kind: l.kind || "other" })) };
  if (!result.scene?.table) return { mode: "none", dots: [] };
  const dots: TableDot[] = [];
  for (const s of result.strokes) {
    const d = s.metrics.distance_behind_table?.value, a = s.metrics.position_across_table?.value;
    if (d == null || a == null || !Number.isFinite(d) || !Number.isFinite(a)) continue;
    const x = -d, y = a;
    // far outside the drawing: a wrong detection, not a place to stand
    if (x < -PLAYER_RANGE.back || x > 1.37 || y < -PLAYER_RANGE.side || y > 1.525 + PLAYER_RANGE.side) continue;
    dots.push({ x, y, kind: s.type, id: s.id });
  }
  return { mode: dots.length ? "player" : "none", dots };
}

/** How far behind the end line / beside the table the top-down drawing reaches (m). */
export const PLAYER_RANGE = { back: 3, side: 1.2 };

/** Extent of the top-down drawing (table frame metres): the table plus a margin, reaching back and to the
 * sides only as far as the dots need (at most PLAYER_RANGE). */
export function tableView(d: TableDots): { x0: number; x1: number; y0: number; y1: number } {
  const L = 2.74, W = 1.525, m = 0.35;
  const xs = d.dots.map((p) => p.x), ys = d.dots.map((p) => p.y);
  const lo = (v: number[], base: number) => Math.min(base, ...v.map((x) => x - 0.45));
  const hi = (v: number[], base: number) => Math.max(base, ...v.map((x) => x + 0.45));
  return {
    x0: Math.max(-PLAYER_RANGE.back, lo(xs, d.mode === "player" ? -1 : -m)),
    x1: Math.min(L + PLAYER_RANGE.back, hi(xs, L + m)),
    y0: Math.max(-PLAYER_RANGE.side, lo(ys, -m)),
    y1: Math.min(W + PLAYER_RANGE.side, hi(ys, W + m)),
  };
}

export function fmtDuration(s: number): string {
  if (!Number.isFinite(s) || s < 0) return "–";
  if (s < 60) return `${Math.round(s)}s`;
  const m = Math.floor(s / 60), r = Math.round(s - m * 60);
  return r === 60 ? `${m + 1}:00` : `${m}:${String(r).padStart(2, "0")}`;
}
