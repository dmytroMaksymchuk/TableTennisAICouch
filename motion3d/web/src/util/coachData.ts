// Fetches used by the report and replay screens: coaching (default published reference) and ghost motion.
import { useEffect, useState } from "react";
import { api } from "../api";
import type { Comparison, Reference } from "../types";

/** Default reference for coaching: the published elite profile if present, else any literature profile,
 * else the first one that is not this job itself. */
export function defaultRefId(refs: Reference[], jobId: string): string {
  const usable = refs.filter((r) => r.id !== `clip:${jobId}` && r.id !== `self:${jobId}`);
  return (usable.find((r) => r.id === "lit:elite") ?? usable.find((r) => r.kind === "literature") ?? usable[0])?.id ?? "";
}

/** References with 3D motion, professional profile first. */
export function motionRefs(refs: Reference[], jobId: string): Reference[] {
  return refs
    .filter((r) => r.has_motion && r.id !== `clip:${jobId}` && r.id !== `self:${jobId}`)
    .sort((a, b) => Number(b.id === "pro:tt4d") - Number(a.id === "pro:tt4d"));
}

export function useRefs(version = 0): Reference[] | null {
  const [refs, setRefs] = useState<Reference[] | null>(null);
  useEffect(() => {
    let alive = true;
    api.listReferences().then((r) => alive && setRefs(r)).catch(() => alive && setRefs([]));
    return () => { alive = false; };
  }, [version]);
  return refs;
}

export function useComparison(jobId: string, refId: string | null): { cmp: Comparison | null; error: string | null } {
  const [state, setState] = useState<{ key: string; cmp: Comparison | null; error: string | null }>({ key: "", cmp: null, error: null });
  useEffect(() => {
    if (!refId) return;
    let alive = true;
    api.compare(jobId, refId)
      .then((cmp) => alive && setState({ key: refId, cmp, error: null }))
      .catch((e) => alive && setState({ key: refId, cmp: null, error: (e as Error).message }));
    return () => { alive = false; };
  }, [jobId, refId]);
  return state.key === refId ? state : { cmp: null, error: null };
}
