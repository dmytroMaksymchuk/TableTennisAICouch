import { describe, expect, it } from "vitest";
import type { Stroke } from "../types";
import {
  fmtMetric, frameToTime, groupSeries, playingHandIndex, poseAtRel, strokeAtFrame, strokeAtOrBefore, timeToFrame, trailRange,
} from "../util/logic";
import { parseHash } from "../util/router";
import { plotDomain, remapBones } from "../components/ComparePanel";

const mk = (id: number, start: number, end: number, type: Stroke["type"] = "forehand"): Stroke => ({
  id, type, type_confidence: 0.9, frames: { start, backswing_end: start + 5, contact: start + 8, end }, metrics: {},
});

describe("timeToFrame", () => {
  it("maps exact frame times to their index at 60 fps", () => {
    for (let f = 0; f < 600; f += 37) expect(timeToFrame(f / 60, 60, 600)).toBe(f);
  });
  it("rounds to the nearest frame and clamps", () => {
    expect(timeToFrame(0.0249, 60, 600)).toBe(1);
    expect(timeToFrame(0.0251, 60, 600)).toBe(2);
    expect(timeToFrame(-1, 60, 600)).toBe(0);
    expect(timeToFrame(100, 60, 600)).toBe(599);
    expect(timeToFrame(NaN, 60, 600)).toBe(0);
  });
  it("uses timestamps when given (variable frame rate)", () => {
    const t = [0, 0.01, 0.05, 0.06, 0.2];
    expect(timeToFrame(0.029, 30, 5, t)).toBe(1);
    expect(timeToFrame(0.031, 30, 5, t)).toBe(2);
    expect(timeToFrame(0.15, 30, 5, t)).toBe(4);
    expect(timeToFrame(5, 30, 5, t)).toBe(4);
  });
  it("round-trips with frameToTime", () => {
    const t = Array.from({ length: 240 }, (_, i) => i / 120);
    for (let f = 0; f < 240; f += 13) expect(timeToFrame(frameToTime(f, 120, t), 120, 240, t)).toBe(f);
    expect(frameToTime(30, 60)).toBe(0.5);
  });
});

describe("stroke lookup", () => {
  const strokes = [mk(1, 10, 40), mk(2, 60, 90, "backhand"), mk(3, 120, 150)];
  it("finds the stroke containing a frame (inclusive bounds)", () => {
    expect(strokeAtFrame(strokes, 10)?.id).toBe(1);
    expect(strokeAtFrame(strokes, 40)?.id).toBe(1);
    expect(strokeAtFrame(strokes, 75)?.id).toBe(2);
    expect(strokeAtFrame(strokes, 50)).toBeNull();
    expect(strokeAtFrame([], 5)).toBeNull();
  });
  it("finds the stroke at or before a frame", () => {
    expect(strokeAtOrBefore(strokes, 5)).toBeNull();
    expect(strokeAtOrBefore(strokes, 50)?.id).toBe(1);
    expect(strokeAtOrBefore(strokes, 200)?.id).toBe(3);
  });
  it("clips the hand trail to the current stroke", () => {
    expect(trailRange(70, 60, strokes, 0.5)).toEqual([60, 70]);
    expect(trailRange(100, 60, strokes, 0.5)).toEqual([70, 100]);
    expect(trailRange(10, 60, [], 0.5)).toEqual([0, 10]);
  });
});

describe("groupSeries", () => {
  it("groups by series_meta.group in a stable order and skips series without meta", () => {
    const series = { knee: [1], hand_speed: [1], trunk_angvel: [1], orphan: [1], wrist_speed: [1], hand_accel: [1] };
    const meta = {
      knee: { label: "k", unit: "deg", group: "angle" as const },
      hand_speed: { label: "h", unit: "m/s", group: "speed" as const },
      wrist_speed: { label: "w", unit: "m/s", group: "speed" as const },
      trunk_angvel: { label: "t", unit: "deg/s", group: "angvel" as const },
      hand_accel: { label: "a", unit: "m/s²", group: "accel" as const },
    };
    const g = groupSeries(series, meta);
    expect(g.map((x) => x.group)).toEqual(["speed", "accel", "angvel", "angle"]);
    expect(g[0].keys).toEqual(["hand_speed", "wrist_speed"]);
    expect(g.flatMap((x) => x.keys)).not.toContain("orphan");
  });
});

describe("misc helpers", () => {
  it("formats value ± uncertainty", () => {
    expect(fmtMetric(9.234, "m/s", 0.7)).toBe("9.23 ± 0.70 m/s");
    expect(fmtMetric(37.6, "°", 8)).toBe("38 ± 8°");
    expect(fmtMetric(0.1234, "s", null)).toBe("0.12 s");
  });
  it("finds the playing hand", () => {
    const j = ["l_wrist", "r_wrist", "l_hand_mid", "r_hand_mid"];
    expect(playingHandIndex(j, "right")).toBe(3);
    expect(playingHandIndex(j, "left")).toBe(2);
    expect(playingHandIndex(["r_wrist"], "right")).toBe(0);
  });
  it("interpolates mean-motion poses", () => {
    const p = poseAtRel([-1, 0, 1], [[[0, 0, 0]], [[2, 2, 2]], [[4, 4, 4]]], -0.5);
    expect(p[0]).toEqual([1, 1, 1]);
    expect(poseAtRel([-1, 0, 1], [[[0, 0, 0]], [[2, 2, 2]], [[4, 4, 4]]], 5)[0]).toEqual([4, 4, 4]);
  });
  it("parses hash routes", () => {
    expect(parseHash("#/")).toEqual({ name: "home" });
    expect(parseHash("#/jobs/abc%201")).toEqual({ name: "job", id: "abc 1", tab: undefined });
    expect(parseHash("#/jobs/x/compare")).toEqual({ name: "job", id: "x", tab: "compare" });
  });
  it("remaps bones by joint name", () => {
    expect(remapBones(["a", "b", "c"], [[0, 1], [1, 2]], ["c", "b"])).toEqual([[1, 0]]);
  });
  it("dot-plot domain contains you, error bar and reference band", () => {
    const [lo, hi] = plotDomain({ metric: "m", label: "", unit: "", you: 5, you_unc: 1, ref_mean: 10, ref_sd: 2, ref_range: null, z: -2.5, verdict: "below", source: "" });
    expect(lo).toBeLessThan(4);
    expect(hi).toBeGreaterThan(12);
  });
});
