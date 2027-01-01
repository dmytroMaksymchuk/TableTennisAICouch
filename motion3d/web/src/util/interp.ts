// Render-time interpolation of the skeleton between analysed frames (pure, covered by vitest).
// The analysis has one pose per video frame; in slow motion (0.25x: a new video frame only every
// 4 screen refreshes) or on 120 Hz screens, drawing the nearest frame makes the 3D skeleton step.
// These helpers give a pose at any fractional frame position instead.

/** Media time (s) -> fractional frame position in [0, nFrames - 1], using per-frame timestamps when present. */
export function timeToFramePos(t: number, fps: number, nFrames: number, times?: number[]): number {
  if (nFrames <= 1 || !Number.isFinite(t) || t <= 0) return 0;
  if (times && times.length === nFrames) {
    if (t >= times[nFrames - 1]) return nFrames - 1;
    let lo = 0;
    let hi = nFrames - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (times[mid] <= t) lo = mid;
      else hi = mid;
    }
    const span = times[hi] - times[lo];
    const w = span > 0 ? (t - times[lo]) / span : 0;
    return lo + Math.min(1, Math.max(0, w));
  }
  return Math.min(nFrames - 1, Math.max(0, t * fps));
}

/** Linear blend of two poses (J x 3), written into `out` when given. */
export function lerpPose(a: number[][], b: number[][], w: number, out?: number[][]): number[][] {
  const res = out && out.length === a.length ? out : a.map((p) => p.slice());
  for (let i = 0; i < a.length; i++) {
    const pa = a[i], pb = b[i] ?? pa, r = res[i];
    for (let k = 0; k < pa.length; k++) r[k] = pa[k] + w * ((pb[k] ?? pa[k]) - pa[k]);
  }
  return res;
}

/** Pose at a fractional frame position: blends the two neighbouring frames when both were tracked,
 * otherwise the nearest frame (never blends across an untracked frame, where the pose can jump). */
export function poseAt(poses: number[][][], valid: boolean[] | undefined, fpos: number, out?: number[][]): number[][] | undefined {
  const n = poses.length;
  if (!n) return undefined;
  const f0 = Math.min(n - 1, Math.max(0, Math.floor(fpos)));
  const f1 = Math.min(n - 1, f0 + 1);
  const w = fpos - f0;
  const ok = (f: number) => !valid || valid[f] !== false;
  if (f1 === f0 || w < 1e-3 || !ok(f0) || !ok(f1)) return poses[w < 0.5 || f1 === f0 ? f0 : f1];
  if (w > 1 - 1e-3) return poses[f1];
  return lerpPose(poses[f0], poses[f1], w, out);
}

/** Media time to show between clock ticks: the last clock time advanced by wall time x rate while playing,
 * capped at `maxAhead` seconds (one video frame), so the skeleton moves smoothly between video frames. */
export function extrapolateTime(lastTime: number, lastWallMs: number, nowMs: number, rate: number, playing: boolean, maxAhead: number): number {
  if (!playing) return lastTime;
  const dt = Math.max(0, ((nowMs - lastWallMs) / 1000) * rate);
  return lastTime + Math.min(dt, maxAhead);
}
