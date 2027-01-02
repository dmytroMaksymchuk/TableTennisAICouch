// Rallies (found from the ball clicks) against dead time. Pure, covered by vitest.
import type { Rally } from "../types";

/** Where to jump when `t` is in dead time: the next rally's start, or the first one after the last.
 * Null when `t` is inside a rally or there are no rallies. */
export function skipTarget(t: number, rallies: Rally[]): number | null {
  if (!rallies.length || rallies.some((r) => t >= r.start - 0.05 && t < r.end)) return null;
  return (rallies.find((r) => r.start > t) ?? rallies[0]).start;
}
