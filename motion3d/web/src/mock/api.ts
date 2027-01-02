// In-memory mock of the HTTP API (enabled with ?mock=1 or VITE_MOCK=1).
import type { Comparison, Handedness, Job, Reference, Result } from "../types";
import { MOCK_REFERENCES, makeComparison, makeResult } from "./generate";

const now = Date.now();
const jobs: Job[] = [
  { id: "mock-demo", label: "Forehand / backhand practice (mock)", created: new Date(now - 3600e3).toISOString(), status: "done", stage: "Done", progress: 1, height_m: 1.75, handedness: "auto" },
  { id: "mock-running", label: "Serve practice (mock, processing)", created: new Date(now - 60e3).toISOString(), status: "running", stage: "Finding the body: frame 120/600", progress: 0.2, height_m: 1.8, handedness: "right" },
  { id: "mock-error", label: "Too dark (mock)", created: new Date(now - 86400e3).toISOString(), status: "error", stage: "pose", progress: 0.35, error: "No person found in 82% of frames. Film with more light and the whole body in view.", height_m: 1.7, handedness: "auto" },
];
const refs: Reference[] = [...MOCK_REFERENCES];
const results = new Map<string, Result>();
let counter = 1;

const delay = <T>(v: T, ms = 120) => new Promise<T>((r) => setTimeout(() => r(structuredClone(v)), ms));

function tick() {
  for (const j of jobs) {
    if (j.status === "queued") { j.status = "running"; j.stage = "Converting video"; }
    else if (j.status === "running") {
      j.progress = Math.min(1, j.progress + 0.01);
      j.stage = j.progress < 0.66 ? `Finding the body: frame ${Math.round(j.progress * 600)}/600` : j.progress < 0.92 ? "Fitting 3D skeleton" : "Measuring motion";
      if (j.progress >= 1) { j.status = "done"; j.stage = "done"; }
    }
  }
}
if (typeof window !== "undefined") setInterval(tick, 500);

function resultFor(id: string): Result {
  let r = results.get(id);
  if (!r) {
    const job = jobs.find((j) => j.id === id);
    r = makeResult(id, { height: job?.height_m });
    results.set(id, r);
  }
  return r;
}

export const mockApi = {
  listJobs: () => delay([...jobs].sort((a, b) => b.created.localeCompare(a.created))),
  getJob: (id: string) => {
    const j = jobs.find((x) => x.id === id);
    return j ? delay(j) : Promise.reject(new Error("Job not found"));
  },
  createJob: (file: File, opts: { height_m: number; handedness: Handedness; label: string }, onProgress?: (p: number) => void) => {
    const job: Job = {
      id: `mock-${counter++}`, label: opts.label || file.name, created: new Date().toISOString(),
      status: "queued", stage: "queued", progress: 0, height_m: opts.height_m, handedness: opts.handedness,
    };
    jobs.push(job);
    onProgress?.(1);
    return delay(job, 300);
  },
  deleteJob: (id: string) => {
    const i = jobs.findIndex((j) => j.id === id);
    if (i >= 0) jobs.splice(i, 1);
    return delay({ ok: true as const });
  },
  getResult: (id: string) => {
    const j = jobs.find((x) => x.id === id);
    if (!j || j.status !== "done") return Promise.reject(new Error("Result not ready (404)"));
    return delay(resultFor(id), 250);
  },
  videoUrl: (_id: string): string | null => null,
  backgroundUrl: (_id: string): string | null => null,
  setTable: (_id: string, _corners: number[][]) => delay({ ok: true as const }),
  listReferences: () => delay(refs),
  makeReference: (id: string, label: string) => {
    const r: Reference = { id: `clip:${id}`, label, kind: "clip", source: `Clip: ${label}`, n_strokes: { forehand: 5, backhand: 2 }, has_motion: true };
    refs.push(r);
    return delay(r);
  },
  deleteReference: (id: string) => {
    const i = refs.findIndex((r) => r.id === id);
    if (i >= 0) refs.splice(i, 1);
    return delay({ ok: true as const });
  },
  compare: (id: string, ref: string): Promise<Comparison> => delay(makeComparison(resultFor(id), ref), 200),
};
