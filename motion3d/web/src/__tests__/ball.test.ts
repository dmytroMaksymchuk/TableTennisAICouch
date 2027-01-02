import { describe, expect, it } from "vitest";
import type { Result, Stroke } from "../types";
import { ballAt, ballSpeedsIn, ballTrail, fmtDuration, matchTime, median, shownSpin, strokeBall, tableDots, tableView } from "../util/ball";

const pts = [
  { t: 1.0, p: [0, 1, 0] },
  { t: 1.02, p: [0.2, 1, 0] },
  { t: 1.04, p: [0.4, 1, 0] },
  // gap: a new flight
  { t: 2.0, p: [5, 1, 0] },
  { t: 2.02, p: [5.2, 1, 0] },
];

describe("ballAt", () => {
  it("interpolates inside a flight", () => {
    expect(ballAt(pts, 1.01)![0]).toBeCloseTo(0.1);
    expect(ballAt(pts, 1.04)![0]).toBeCloseTo(0.4);
  });
  it("does not bridge gaps between flights and is empty far from any sample", () => {
    expect(ballAt(pts, 1.5)).toBeNull();
    expect(ballAt(pts, 0.5)).toBeNull();
    expect(ballAt(pts, 1.06)![0]).toBeCloseTo(0.4); // held briefly after the last sample
    expect(ballAt(undefined, 1)).toBeNull();
  });
});

describe("ballTrail", () => {
  it("keeps only the recent part of the current flight, ending at the ball", () => {
    const tr = ballTrail(pts, 1.03);
    expect(tr.map((p) => p[0])).toEqual([0, 0.2, expect.closeTo(0.3)]);
    expect(ballTrail(pts, 2.01).map((p) => p[0])).toEqual([5, expect.closeTo(5.1)]);
  });
  it("drops points older than the window and is empty when nothing is near", () => {
    expect(ballTrail(pts, 1.25, 0.22).map((p) => p[0])).toEqual([0.4]);
    expect(ballTrail(pts, 1.6)).toEqual([]);
    expect(ballTrail([], 1)).toEqual([]);
  });
});

const metric = (value: number | null) => ({ label: "", value, unit: "m/s", uncertainty: null, help: "" });
const stroke = (id: number, extra: Partial<Stroke> = {}): Stroke => ({
  id, type: "forehand", type_confidence: 1, frames: { start: id * 10 - 5, backswing_end: id * 10 - 2, contact: id * 10, end: id * 10 + 5 }, metrics: {}, ...extra,
});

describe("strokeBall", () => {
  it("reads stroke.ball, else the metrics, else nothing", () => {
    expect(strokeBall(stroke(1, { ball: { in: { speed: 8.4, spin: "topspin" } } })).in).toEqual({ speed: 8.4, spin: "topspin" });
    expect(strokeBall(stroke(2, { metrics: { ball_speed_out: metric(12) } }))).toEqual({ out: { speed: 12 } });
    expect(strokeBall(stroke(3, { metrics: { ball_speed_in: metric(null) } }))).toEqual({});
  });
  it("shows spin only when it is known", () => {
    expect(shownSpin("backspin")).toBe("backspin");
    expect(shownSpin("unclear")).toBeNull();
    expect(shownSpin(undefined)).toBeNull();
  });
  it("collects incoming speeds and their median", () => {
    const ss = [stroke(1, { ball: { in: { speed: 8 } } }), stroke(2), stroke(3, { metrics: { ball_speed_in: metric(10) } })];
    expect(ballSpeedsIn(ss)).toEqual([{ id: 1, v: 8 }, { id: 3, v: 10 }]);
    expect(median([3, 1, 2])).toBe(2);
    expect(median([1, 2, 3, 4])).toBe(2.5);
    expect(median([])).toBeNull();
  });
});

const result = (extra: Partial<Result>): Result => ({
  version: 1, job_id: "x",
  video: { fps: 10, width: 1, height: 1, n_frames: 1000, duration_s: 100 },
  subject: { height_m: 1.75, handedness: "right", handedness_source: "auto" },
  camera: { focal_px: 1, focal_source: "default", pitch_deg: 0 },
  skeleton: { joints: [], bones: [], bone_lengths_m: {} },
  frames: { t: [], valid: [] }, pose3d: [], pose2d: [], series: {}, series_meta: {},
  strokes: [], summary: { n_strokes: 0, by_type: {} },
  quality: { mean_keypoint_score: 1, valid_fraction: 1, reprojection_px: 1, bone_length_cv: 0, warnings: [] },
  ...extra,
});

describe("matchTime", () => {
  it("splits active and dead time and puts strokes in rallies", () => {
    const r = result({
      rallies: [{ start: 50, end: 70, n_hits: 4 }, { start: 10, end: 30, n_hits: 6 }, { start: 25, end: 35, n_hits: 2 }],
      strokes: [stroke(15, { ball_contact_frame: 149.6 }), stroke(20), stroke(60), stroke(90)],
    });
    const m = matchTime(r);
    expect(m.active).toBeCloseTo(45); // 10..35 (overlap merged) + 50..70
    expect(m.dead).toBeCloseTo(55);
    expect(m.rallies.map((x) => x.start)).toEqual([10, 25, 50]);
    expect(m.rallies[0].strokes).toEqual([15, 20]);
    expect(m.rallies[2].strokes).toEqual([60]);
  });
  it("is all dead time without rallies", () => {
    const m = matchTime(result({}));
    expect(m).toMatchObject({ rallies: [], active: 0, dead: 100, duration: 100 });
  });
});

describe("tableDots", () => {
  const table = { origin: [0, 0.76, 0], x_axis: [1, 0, 0], z_axis: [0, 0, 1] };
  it("prefers ball landings", () => {
    const d = tableDots(result({ ball: { flights: [], landings: [{ x: 2, y: 0.5, frame: 3, kind: "out" }] }, scene: { table } }));
    expect(d).toEqual({ mode: "landings", dots: [{ x: 2, y: 0.5, kind: "out" }] });
  });
  it("falls back to where the player stood, skipping far outliers", () => {
    const pos = (d: number, a: number) => ({ distance_behind_table: metric(d), position_across_table: metric(a) });
    const r = result({ scene: { table }, strokes: [stroke(1, { metrics: pos(0.8, 1.2) }), stroke(2, { metrics: pos(-4, 1) }), stroke(3)] });
    expect(tableDots(r)).toEqual({ mode: "player", dots: [{ x: -0.8, y: 1.2, kind: "forehand", id: 1 }] });
  });
  it("is empty without a table or landings", () => {
    expect(tableDots(result({ ball: { flights: [], landings: [] } }))).toEqual({ mode: "none", dots: [] });
  });
  it("sizes the view to the dots", () => {
    const v = tableView({ mode: "player", dots: [{ x: -1.5, y: 2.0, kind: "forehand" }] });
    expect(v.x0).toBeCloseTo(-1.95);
    expect(v.y1).toBeCloseTo(2.45);
    expect(v.x1).toBeCloseTo(3.09);
    expect(tableView({ mode: "none", dots: [] })).toMatchObject({ x0: -0.35, y0: -0.35 });
  });
});

describe("fmtDuration", () => {
  it("formats seconds and minutes", () => {
    expect(fmtDuration(29.4)).toBe("29s");
    expect(fmtDuration(75)).toBe("1:15");
    expect(fmtDuration(119.7)).toBe("2:00");
    expect(fmtDuration(NaN)).toBe("–");
  });
});
