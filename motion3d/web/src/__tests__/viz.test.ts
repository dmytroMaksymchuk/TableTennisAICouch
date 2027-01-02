import { describe, expect, it } from "vitest";
import { gaugeDomain, gaugeState } from "../util/gauge";
import { alignGhost } from "../util/ghost";
import { parseHash } from "../util/router";
import { partsFor, phaseFor, shortTitle } from "../util/tips";
import { toVideoPx } from "../components/TableTap";
import { skipTarget } from "../util/rallies";

describe("gaugeState", () => {
  it("is good inside and fix outside, with one-sided ranges", () => {
    expect(gaugeState(130, 5, 115, 145)).toBe("good");
    expect(gaugeState(160, 5, 115, 145)).toBe("fix");
    expect(gaugeState(20, 2, 30, null)).toBe("fix");
    expect(gaugeState(-80, 10, null, -25)).toBe("good");
  });
  it("is unsure when the error reaches across an edge, none without data", () => {
    expect(gaugeState(148, 9, 115, 145)).toBe("unsure");
    expect(gaugeState(140, 9, 115, 145)).toBe("unsure");
    expect(gaugeState(null, 9, 115, 145)).toBe("none");
    expect(gaugeState(1, null, null, null)).toBe("none");
  });
  it("keeps value, error and target in view", () => {
    const [a, b] = gaugeDomain(10, 2, 30, null);
    expect(a).toBeLessThan(8);
    expect(b).toBeGreaterThan(30);
  });
});

describe("alignGhost", () => {
  const joints = ["l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_shoulder", "r_shoulder"];
  const pose = [[0.1, 1, 0], [-0.1, 1, 0], [0.1, 0.5, 0], [-0.1, 0.5, 0], [0.1, 0, 0], [-0.1, 0, 0], [0.2, 1.5, 0], [-0.2, 1.5, 0]];
  // the player: same body, turned 90 degrees and moved
  const user = pose.map(([x, y, z]) => [2 - z, y, 3 + x]);
  it("puts the reference pelvis and hip line on the player's at contact", () => {
    const g = alignGhost(joints, user, joints, { t_rel: [-0.1, 0, 0.1], pose3d: [pose, pose, pose] });
    g.pose3d[1].forEach((p, i) => p.forEach((v, k) => expect(v).toBeCloseTo(user[i][k], 5)));
  });
  it("mirrors left and right for a left-handed player", () => {
    const lop = pose.map((p, i) => (i === 7 ? [-0.5, 1.5, 0] : p)); // right shoulder further out
    const g = alignGhost(joints, pose, joints, { t_rel: [0], pose3d: [lop] }, true);
    expect(g.pose3d[0][6][0] / g.pose3d[0][7][0]).toBeCloseTo(-2.5, 5); // the long side moved from right to left
  });
});

describe("tips and routes", () => {
  it("maps areas to body parts and phases", () => {
    expect(partsFor("rotation", "right")).toEqual(["torso"]);
    expect(partsFor("arm", "left")).toContain("fore_l");
    expect(partsFor(null, "right")).toEqual([]);
    expect(phaseFor("legs")).toBe("backswing");
    expect(shortTitle({ id: "weight_stays_back", title: "long" })).toBe("Shift weight forward");
    expect(shortTitle({ id: "new_rule", title: "Fallback" })).toBe("Fallback");
  });
  it("reads replay query parameters", () => {
    expect(parseHash("#/jobs/a/replay?s=7&tip=legs")).toEqual({ name: "job", id: "a", tab: "replay", query: { s: "7", tip: "legs" } });
    expect(parseHash("#/jobs/a")).toEqual({ name: "job", id: "a" });
  });
});

describe("table corner taps", () => {
  it("maps a tap on the shown image to video pixels, clamped", () => {
    expect(toVideoPx(100, 50, 400, 200, 1920, 1080)).toEqual([480, 270]);
    expect(toVideoPx(-5, 500, 400, 200, 1920, 1080)).toEqual([0, 1080]);
  });
});

describe("skipTarget", () => {
  const rallies = [{ start: 7, end: 12, n_hits: 6 }, { start: 14, end: 38, n_hits: 27 }];
  it("stays inside a rally and jumps over dead time", () => {
    expect(skipTarget(8, rallies)).toBeNull();
    expect(skipTarget(2, rallies)).toBe(7);
    expect(skipTarget(12.5, rallies)).toBe(14);
    expect(skipTarget(40, rallies)).toBe(7);
    expect(skipTarget(3, [])).toBeNull();
  });
});
