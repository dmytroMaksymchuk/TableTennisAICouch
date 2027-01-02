import type { Comparison, Handedness, Job, Reference, Result } from "./types";
import { mockApi } from "./mock/api";

export const MOCK =
  (typeof location !== "undefined" && new URLSearchParams(location.search).get("mock") === "1") ||
  import.meta.env.VITE_MOCK === "1";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* not json */ }
    throw new Error(detail);
  }
  return r.json() as Promise<T>;
}

const enc = encodeURIComponent;

const realApi = {
  listJobs: () => req<Job[]>("/api/jobs"),
  getJob: (id: string) => req<Job>(`/api/jobs/${enc(id)}`),
  createJob: (file: File, opts: { height_m: number; handedness: Handedness; label: string }, onProgress?: (p: number) => void) =>
    new Promise<Job>((resolve, reject) => {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("height_m", String(opts.height_m));
      fd.append("handedness", opts.handedness);
      if (opts.label) fd.append("label", opts.label);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/jobs");
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress?.(e.loaded / e.total); };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText));
        else {
          let msg = `${xhr.status} ${xhr.statusText}`;
          try { const b = JSON.parse(xhr.responseText); if (b?.detail) msg = String(b.detail); } catch { /* */ }
          reject(new Error(msg));
        }
      };
      xhr.onerror = () => reject(new Error("Upload failed (network error)"));
      xhr.send(fd);
    }),
  deleteJob: (id: string) => req<{ ok: true }>(`/api/jobs/${enc(id)}`, { method: "DELETE" }),
  backgroundUrl: (id: string): string | null => `/api/jobs/${enc(id)}/background.jpg`,
  setTable: (id: string, corners: number[][]) =>
    req<{ ok: true }>(`/api/jobs/${enc(id)}/table`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ corners }),
    }),
  getResult: (id: string) => req<Result>(`/api/jobs/${enc(id)}/result`),
  videoUrl: (id: string): string | null => `/api/jobs/${enc(id)}/video`,
  listReferences: () => req<Reference[]>("/api/references"),
  makeReference: (id: string, label: string) =>
    req<Reference>(`/api/jobs/${enc(id)}/reference`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label }),
    }),
  deleteReference: (id: string) => req<{ ok: true }>(`/api/references/${enc(id)}`, { method: "DELETE" }),
  compare: (id: string, ref: string) => req<Comparison>(`/api/jobs/${enc(id)}/compare?ref=${enc(ref)}`),
};

export const api: typeof realApi = MOCK ? mockApi : realApi;
