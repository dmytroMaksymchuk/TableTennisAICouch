import { describe, expect, it } from "vitest";
import { makeComparison, makeResult, MOCK_REFERENCES, verdictOf } from "../mock/generate";
import { JOINTS_25 } from "../types";

const result = makeResult("t1");

describe("mock Result matches the contract shape", () => {
  it("has consistent dimensions", () => {
    const F = result.video.n_frames;
    const J = result.skeleton.joints.length;
    expect(result.version).toBe(1);
    expect(J).toBe(25);
    expect(result.skeleton.joints).toEqual([...JOINTS_25]);
    expect(F).toBe(600);
    expect(result.frames.t).toHaveLength(F);
    expect(result.frames.valid).toHaveLength(F);
    expect(result.pose3d).toHaveLength(F);
    expect(result.pose2d).toHaveLength(F);
    for (const f of [0, 123, 599]) {
      expect(result.pose3d[f]).toHaveLength(J);
      expect(result.pose3d[f][0]).toHaveLength(3);
      expect(result.pose2d[f][0]).toHaveLength(3);
    }
    for (const [a, b] of result.skeleton.bones) {
      expect(a).toBeGreaterThanOrEqual(0); expect(a).toBeLessThan(J);
      expect(b).toBeGreaterThanOrEqual(0); expect(b).toBeLessThan(J);
    }
  });
  it("series have F values, null on invalid frames, and meta for each", () => {
    const inv = result.frames.valid.findIndex((v) => !v);
    expect(inv).toBeGreaterThan(0);
    for (const [k, xs] of Object.entries(result.series)) {
      expect(xs).toHaveLength(result.video.n_frames);
      expect(result.series_meta[k]).toBeDefined();
      expect(["speed", "accel", "angle", "angvel", "position"]).toContain(result.series_meta[k].group);
      expect(xs[inv]).toBeNull();
    }
  });
  it("is physically plausible", () => {
    const feetY = result.pose3d[0][result.skeleton.joints.indexOf("l_ankle")][1];
    expect(feetY).toBeGreaterThan(0);
    expect(feetY).toBeLessThan(0.15);
    const noseY = result.pose3d[0][0][1];
    expect(noseY).toBeGreaterThan(1.4);
    expect(noseY).toBeLessThan(1.8);
    const peak = Math.max(...(result.series.hand_speed.filter((x) => x != null) as number[]));
    expect(peak).toBeGreaterThan(4);
    expect(peak).toBeLessThan(20);
    const u = result.pose2d[0].map((p) => p[0]);
    expect(Math.min(...u)).toBeGreaterThan(0);
    expect(Math.max(...u)).toBeLessThan(result.video.width);
  });
  it("strokes are ordered with start <= backswing_end <= contact <= end", () => {
    expect(result.strokes.length).toBeGreaterThan(3);
    for (const s of result.strokes) {
      const f = s.frames;
      expect(f.start).toBeLessThanOrEqual(f.backswing_end);
      expect(f.backswing_end).toBeLessThanOrEqual(f.contact);
      expect(f.contact).toBeLessThanOrEqual(f.end);
      expect(f.end).toBeLessThan(result.video.n_frames);
      for (const m of Object.values(s.metrics)) {
        expect(typeof m.value).toBe("number");
        expect(m.uncertainty === null || typeof m.uncertainty === "number").toBe(true);
        expect(m.help.length).toBeGreaterThan(10);
      }
    }
    const n = Object.values(result.summary.by_type).reduce((a, b) => a + b.n, 0);
    expect(n).toBe(result.summary.n_strokes);
  });
});

describe("mock Comparison", () => {
  it("literature reference has rows and tips but no ghost", () => {
    const c = makeComparison(result, "lit:elite");
    expect(c.ref.id).toBe("lit:elite");
    expect(Object.keys(c.by_type).length).toBeGreaterThan(0);
    expect(c.tips.length).toBeGreaterThan(0);
    expect(c.ghost).toBeUndefined();
    const order = { high: 0, medium: 1, low: 2 };
    for (let i = 1; i < c.tips.length; i++) expect(order[c.tips[i].priority]).toBeGreaterThanOrEqual(order[c.tips[i - 1].priority]);
  });
  it("clip reference carries ghost + you_mean aligned at contact", () => {
    const ref = MOCK_REFERENCES.find((r) => r.has_motion)!;
    const c = makeComparison(result, ref.id);
    expect(c.ghost?.forehand).toBeDefined();
    expect(c.you_mean?.forehand).toBeDefined();
    const g = c.ghost!.forehand;
    expect(g.pose3d).toHaveLength(g.t_rel.length);
    expect(g.t_rel[0]).toBeLessThan(0);
    expect(g.t_rel[g.t_rel.length - 1]).toBeGreaterThan(0);
    const i0 = g.t_rel.findIndex((t) => Math.abs(t) < 1e-9);
    const hips = [g.joints.indexOf("l_hip"), g.joints.indexOf("r_hip")];
    const px = (g.pose3d[i0][hips[0]][0] + g.pose3d[i0][hips[1]][0]) / 2;
    expect(Math.abs(px)).toBeLessThan(0.02);
  });
  it("verdict is unclear when the gap is inside the uncertainty", () => {
    expect(verdictOf(10, 1, { mean: 10.5, sd: 0.2 }).verdict).toBe("unclear");
    expect(verdictOf(8, 0.5, { mean: 10, sd: 1 }).verdict).toBe("below");
    expect(verdictOf(10.4, 0.1, { mean: 10, sd: 1 }).verdict).toBe("within");
    expect(verdictOf(0.08, 0.01, { mean: 0.03, sd: null, range: [0.01, 0.06] }).verdict).toBe("above");
  });
});
