// Range-gauge logic: a value (with measurement error) against a target range, which may be one-sided.
export type GaugeState = "good" | "fix" | "unsure" | "none";

/** "unsure" when the measurement error reaches across a target edge (we cannot tell which side we are on). */
export function gaugeState(v: number | null | undefined, unc: number | null | undefined, lo: number | null, hi: number | null): GaugeState {
  if (v == null || !Number.isFinite(v) || (lo == null && hi == null)) return "none";
  const u = unc ?? 0;
  if ((lo != null && Math.abs(v - lo) < u) || (hi != null && Math.abs(v - hi) < u)) return "unsure";
  return (lo == null || v >= lo) && (hi == null || v <= hi) ? "good" : "fix";
}

/** Axis range that holds the value with its error and the target edges, with some padding. */
export function gaugeDomain(v: number | null | undefined, unc: number | null | undefined, lo: number | null, hi: number | null): [number, number] {
  const pts: number[] = [];
  if (v != null && Number.isFinite(v)) pts.push(v - (unc ?? 0), v + (unc ?? 0));
  if (lo != null) pts.push(lo);
  if (hi != null) pts.push(hi);
  if (!pts.length) return [0, 1];
  let a = Math.min(...pts), b = Math.max(...pts);
  const span = b - a || Math.abs(b) || 1;
  a -= span * 0.25;
  b += span * 0.25;
  return [a, b];
}
