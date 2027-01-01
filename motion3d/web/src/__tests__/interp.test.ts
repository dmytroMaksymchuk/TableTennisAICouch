import { describe, expect, it } from "vitest";
import { extrapolateTime, lerpPose, poseAt, timeToFramePos } from "../util/interp";

describe("timeToFramePos", () => {
  const times = [0, 0.1, 0.2, 0.3];
  it("is fractional between timestamps and clamped", () => {
    expect(timeToFramePos(0.15, 10, 4, times)).toBeCloseTo(1.5);
    expect(timeToFramePos(0.2, 10, 4, times)).toBeCloseTo(2);
    expect(timeToFramePos(-1, 10, 4, times)).toBe(0);
    expect(timeToFramePos(9, 10, 4, times)).toBe(3);
    expect(timeToFramePos(0.25, 10, 4)).toBeCloseTo(2.5);
  });
});

describe("poseAt", () => {
  const poses = [[[0, 0, 0]], [[1, 2, 3]], [[2, 4, 6]]];
  it("blends neighbouring frames", () => {
    expect(poseAt(poses, undefined, 0.5)![0]).toEqual([0.5, 1, 1.5]);
    expect(poseAt(poses, [true, true, true], 1.25)![0]).toEqual([1.25, 2.5, 3.75]);
  });
  it("returns exact frames at integer positions and never blends across an untracked frame", () => {
    expect(poseAt(poses, undefined, 1)).toBe(poses[1]);
    expect(poseAt(poses, [true, false, true], 0.3)).toBe(poses[0]);
    expect(poseAt(poses, [true, false, true], 0.7)).toBe(poses[1]);
  });
  it("reuses the output buffer", () => {
    const out = [[9, 9, 9]];
    const r = lerpPose(poses[0], poses[2], 0.5, out);
    expect(r).toBe(out);
    expect(out[0]).toEqual([1, 2, 3]);
  });
});

describe("extrapolateTime", () => {
  it("advances with wall time x rate while playing, at most one frame", () => {
    expect(extrapolateTime(1, 0, 40, 0.25, true, 1 / 60)).toBeCloseTo(1.01);
    expect(extrapolateTime(1, 0, 1000, 0.25, true, 1 / 60)).toBeCloseTo(1 + 1 / 60);
    expect(extrapolateTime(1, 0, 40, 1, false, 1 / 60)).toBe(1);
  });
});
