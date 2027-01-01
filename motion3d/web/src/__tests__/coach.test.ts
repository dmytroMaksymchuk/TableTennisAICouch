import { describe, expect, it } from "vitest";
import { defaultRefId } from "../components/coach/TopTips";
import type { Reference } from "../types";

const ref = (id: string, kind: "literature" | "clip"): Reference => ({ id, label: id, kind, source: "", n_strokes: {}, has_motion: kind === "clip" });

describe("defaultRefId", () => {
  it("prefers the published elite profile", () => {
    expect(defaultRefId([ref("clip:a", "clip"), ref("lit:subelite", "literature"), ref("lit:elite", "literature")], "x")).toBe("lit:elite");
  });
  it("never picks the job itself", () => {
    expect(defaultRefId([ref("clip:x", "clip"), ref("clip:y", "clip")], "x")).toBe("clip:y");
    expect(defaultRefId([ref("clip:x", "clip")], "x")).toBe("");
  });
});
