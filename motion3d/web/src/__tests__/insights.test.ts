import { describe, expect, it } from "vitest";
import type { Metric, Result, Stroke } from "../types";
import { makeResult } from "../mock/generate";
import {
  countsByType, deltaVsAvg, etaSeconds, fmtDuration, friendlyError, groupMetrics, keyFindings, mainType, phaseFrames,
  rankOf, speedKey, speedStats, stageIndex, strokeLoopWindow,
} from "../util/insights";

const m = (value: number | null, unit = "m/s", uncertainty: number | null = 1, label = "x"): Metric => ({ label, value, unit, uncertainty, help: "" });

function mk(id: number, type: Stroke["type"], metrics: Record<string, Metric>, start = id * 100): Stroke {
  return { id, type, type_confidence: 0.9, frames: { start, backswing_end: start + 20, contact: start + 40, end: start + 60 }, metrics };
}

function res(strokes: Stroke[]): Result {
  const base = makeResult("t");
  return { ...base, strokes };
}

describe("mainType / counts", () => {
  it("prefers the most common known type over unknown", () => {
    const r = res([mk(1, "unknown", {}), mk(2, "unknown", {}), mk(3, "backhand", {}), mk(4, "forehand", {}), mk(5, "forehand", {})]);
    expect(mainType(r)).toBe("forehand");
    expect(countsByType(r).map((c) => c.type)).toEqual(["forehand", "backhand", "unknown"]);
  });
  it("falls back to unknown, and null without strokes", () => {
    expect(mainType(res([mk(1, "unknown", {})]))).toBe("unknown");
    expect(mainType(res([]))).toBeNull();
  });
});

describe("speedStats", () => {
  it("uses racket speed first when present in most strokes, marked experimental", () => {
    const s = [1, 2, 3, 4].map((i) => mk(i, "forehand", { peak_racket_speed: m(10 + i, "m/s", 2.5), peak_hand_speed: m(8 + i, "m/s", 1) }));
    const st = speedStats(res(s), s);
    expect(st.map((x) => x.key)).toEqual(["peak_racket_speed", "peak_hand_speed"]);
    expect(st[0].experimental).toBe(true);
    expect(st[0].mean).toBeCloseTo(12.5);
    expect(st[0].unc).toBeCloseTo(2.5);
    expect(speedKey(res(s))).toBe("peak_racket_speed");
  });
  it("skips racket speed when it is missing (null) in most strokes", () => {
    const s = [1, 2, 3, 4].map((i) => mk(i, "forehand", { peak_racket_speed: m(i === 1 ? 12 : null), peak_hand_speed: m(9) }));
    expect(speedStats(res(s), s).map((x) => x.key)).toEqual(["peak_hand_speed"]);
  });
});

describe("keyFindings", () => {
  it("names fastest and slowest, and flags a far outlier", () => {
    const speeds = [11, 11.5, 12, 11.8, 12.2, 11.6, 3];
    const s = speeds.map((v, i) => mk(i + 1, "forehand", { peak_hand_speed: m(v, "m/s", 0.5) }));
    const f = keyFindings(res(s));
    const spread = f.find((x) => x.id === "spread")!;
    expect(spread.strokeIds).toEqual([5, 7]);
    expect(spread.detail).toMatch(/far below/);
  });
  it("calls speed consistent when the spread is within measurement noise", () => {
    const s = [10, 10.2, 9.9, 10.1, 10].map((v, i) => mk(i + 1, "forehand", { peak_hand_speed: m(v, "m/s", 1) }));
    const c = keyFindings(res(s)).find((x) => x.id === "consistency")!;
    expect(c.kind).toBe("good");
    expect(c.detail).toMatch(/as consistent as we can measure/);
  });
  it("reports real variation beyond noise as something to watch", () => {
    const s = [6, 14, 8, 12, 10, 15].map((v, i) => mk(i + 1, "forehand", { peak_hand_speed: m(v, "m/s", 0.5) }));
    const c = keyFindings(res(s)).find((x) => x.id === "consistency")!;
    expect(c.kind).toBe("watch");
    expect(c.detail).toMatch(/real variation/);
  });
  it("reads the hip → shoulder order only beyond the timing error", () => {
    const lead = [1, 2, 3, 4].map((i) => mk(i, "forehand", { t_pelvis_peak: m(-120, "ms", 30), t_trunk_peak: m(-50, "ms", 30) }));
    expect(keyFindings(res(lead)).find((x) => x.id === "chain")!.kind).toBe("good");
    const lateShoulders = [1, 2, 3, 4].map((i) => mk(i, "forehand", { t_pelvis_peak: m(-80, "ms", 30), t_trunk_peak: m(10, "ms", 30) }));
    const ls = keyFindings(res(lateShoulders)).find((x) => x.id === "chain")!;
    expect(ls.kind).toBe("watch");
    expect(ls.title).toMatch(/shoulders late/);
    const late = [1, 2, 3, 4].map((i) => mk(i, "forehand", { t_pelvis_peak: m(-10, "ms", 30), t_trunk_peak: m(-80, "ms", 30) }));
    expect(keyFindings(res(late)).find((x) => x.id === "chain")!.kind).toBe("watch");
    const tie = [1, 2, 3, 4].map((i) => mk(i, "forehand", { t_pelvis_peak: m(-40, "ms", 30), t_trunk_peak: m(-30, "ms", 30) }));
    expect(keyFindings(res(tie)).find((x) => x.id === "chain")!.detail).toMatch(/cannot tell/);
  });
  it("detects a drop in speed over the session", () => {
    const speeds = [14, 14.2, 13.9, 14.1, 12, 12.1, 10, 10.2, 9.9];
    const s = speeds.map((v, i) => mk(i + 1, "forehand", { peak_hand_speed: m(v, "m/s", 0.5) }));
    const t = keyFindings(res(s)).find((x) => x.id === "trend")!;
    expect(t.kind).toBe("watch");
    expect(t.title).toMatch(/dropped/);
  });
  it("returns nothing for an empty result and works on the mock", () => {
    expect(keyFindings(res([]))).toEqual([]);
    expect(keyFindings(makeResult("m")).length).toBeGreaterThan(0);
  });
});

describe("per-stroke helpers", () => {
  it("phase frames use the ball contact frame when present", () => {
    const s = { ...mk(1, "forehand", {}, 100), ball_contact_frame: 138.6 };
    expect(phaseFrames(s, 1000).map((p) => p.frame)).toEqual([100, 120, 139, 160]);
    expect(phaseFrames(mk(1, "forehand", {}, 100), 1000)[2].frame).toBe(140);
    expect(phaseFrames(mk(1, "forehand", {}, 100), 150)[3].frame).toBe(149);
  });
  it("loop window pads and clamps", () => {
    const w = strokeLoopWindow(mk(1, "forehand", {}, 0), 100, [], 0.5, 0.15);
    expect(w[0]).toBe(0);
    expect(w[1]).toBe(0.5);
    const w2 = strokeLoopWindow(mk(1, "forehand", {}, 100), 100, [], 10, 0.1);
    expect(w2[0]).toBeCloseTo(0.9);
    expect(w2[1]).toBeCloseTo(1.7);
  });
  it("delta vs average respects the uncertainty", () => {
    const peers = [10, 10, 10, 14].map((v, i) => mk(i + 1, "forehand", { peak_hand_speed: m(v, "m/s", 1) }));
    expect(deltaVsAvg(peers[0], peers, "peak_hand_speed")!.sig).toBe("same"); // 10 vs 11 avg, ±1
    expect(deltaVsAvg(peers[3], peers, "peak_hand_speed")!.sig).toBe("above");
    expect(deltaVsAvg(peers[0], peers.slice(0, 2), "peak_hand_speed")).toBeNull();
    expect(rankOf(peers[3], peers, "peak_hand_speed")).toEqual({ rank: 1, of: 4 });
  });
  it("groups metrics and drops nulls and helper metrics", () => {
    const g = groupMetrics({ peak_hand_speed: m(10), contact_height: m(1.2, "m"), racket_detected_fraction: m(0.9, ""), weird_one: m(3, ""), peak_racket_speed: m(null) });
    expect(g.map((x) => x.title)).toEqual(["Speed", "Contact point", "Other"]);
    expect(g[0].items.map(([k]) => k)).toEqual(["peak_hand_speed"]);
  });
});

describe("processing progress", () => {
  it("maps backend stage strings to steps", () => {
    expect(stageIndex({ status: "queued", stage: "Waiting", progress: 0 })).toBe(1);
    expect(stageIndex({ status: "running", stage: "Converting video", progress: 0.01 })).toBe(1);
    expect(stageIndex({ status: "running", stage: "Finding the body: frame 12/2711", progress: 0.1 })).toBe(2);
    expect(stageIndex({ status: "running", stage: "Fitting 3D skeleton", progress: 0.7 })).toBe(3);
    expect(stageIndex({ status: "running", stage: "Tracking the racket: swing 3/24", progress: 0.95 })).toBe(4);
    expect(stageIndex({ status: "done", stage: "Done", progress: 1 })).toBe(5);
  });
  it("estimates time left from the recent rate", () => {
    expect(etaSeconds([{ t: 0, p: 0 }])).toBeNull();
    expect(etaSeconds([{ t: 0, p: 0.1 }, { t: 1000, p: 0.2 }])).toBeNull(); // too short
    expect(etaSeconds([{ t: 0, p: 0.2 }, { t: 10000, p: 0.3 }])).toBeCloseTo(70);
    expect(fmtDuration(70)).toBe("1 min");
    expect(fmtDuration(12)).toBe("10 s");
  });
  it("turns errors into actionable messages", () => {
    expect(friendlyError("ValueError: No person found in 82% of frames").hint).toMatch(/whole body/);
    expect(friendlyError("Upload failed (network error)").title).toMatch(/server/);
    expect(friendlyError("weird").title).toBe("weird");
  });
});
