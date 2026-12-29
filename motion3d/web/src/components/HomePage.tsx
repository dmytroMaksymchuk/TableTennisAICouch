import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Handedness, Job } from "../types";
import { jobHref } from "../util/router";

export function HomePage() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setJobs(await api.listJobs());
      setListError(null);
    } catch (e) {
      setListError((e as Error).message);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  // Poll each running/queued job every second.
  const active = (jobs ?? []).filter((j) => j.status === "running" || j.status === "queued").map((j) => j.id).join(",");
  useEffect(() => {
    if (!active) return;
    const ids = active.split(",");
    const t = setInterval(async () => {
      const updated = await Promise.all(ids.map((id) => api.getJob(id).catch(() => null)));
      setJobs((prev) => prev && prev.map((j) => updated.find((u) => u && u.id === j.id) ?? j));
    }, 1000);
    return () => clearInterval(t);
  }, [active]);

  return (
    <div className="home">
      <section className="home-main">
        <UploadCard onCreated={(job) => setJobs((prev) => [job, ...(prev ?? [])])} />
        <JobList jobs={jobs} error={listError} onDelete={async (id) => {
          if (!confirm("Delete this analysis and its video? This cannot be undone.")) return;
          await api.deleteJob(id).catch((e) => alert((e as Error).message));
          void refresh();
        }} />
      </section>
      <aside className="home-side">
        <RecordingGuide />
      </aside>
    </div>
  );
}

function UploadCard({ onCreated }: { onCreated: (j: Job) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [height, setHeight] = useState("1.75");
  const [hand, setHand] = useState<Handedness>("auto");
  const [label, setLabel] = useState("");
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const pickRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);

  const h = parseFloat(height.replace(",", "."));
  const heightOk = Number.isFinite(h) && h >= 1.0 && h <= 2.3;

  const choose = (f: File | undefined | null) => {
    setError(null);
    if (!f) return;
    if (!f.type.startsWith("video/") && !/\.(mp4|mov|m4v|webm|avi|mkv)$/i.test(f.name)) {
      setError("That does not look like a video file.");
      return;
    }
    setFile(f);
  };

  const submit = async () => {
    if (!file || !heightOk) return;
    setBusy(0);
    setError(null);
    try {
      const job = await api.createJob(file, { height_m: h, handedness: hand, label: label.trim() }, (p) => setBusy(p));
      onCreated(job);
      setFile(null);
      setLabel("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="card upload">
      <h1>Analyse a video</h1>
      <p className="muted">One phone video of you playing. The app estimates your 3D motion, swing speeds, stroke phases and gives coaching tips.</p>
      <div
        className={`dropzone${drag ? " drag" : ""}${file ? " has-file" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files?.[0]); }}
        onClick={() => pickRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") pickRef.current?.click(); }}
      >
        {file ? (
          <>
            <div className="dz-title">{file.name}</div>
            <div className="muted">{(file.size / 1e6).toFixed(1)} MB · tap to choose another</div>
          </>
        ) : (
          <>
            <div className="dz-icon" aria-hidden>▶</div>
            <div className="dz-title">Drop a video here or tap to choose</div>
            <div className="muted">mp4 / mov, landscape, 60 fps or more</div>
          </>
        )}
      </div>
      <input ref={pickRef} type="file" accept="video/*" hidden onChange={(e) => choose(e.target.files?.[0])} />
      <input ref={camRef} type="file" accept="video/*" capture="environment" hidden onChange={(e) => choose(e.target.files?.[0])} />
      <div className="row gap wrap">
        <button className="btn ghost big" onClick={() => pickRef.current?.click()}>Choose video</button>
        <button className="btn ghost big" onClick={() => camRef.current?.click()}>Record with camera</button>
      </div>

      <div className="form-grid">
        <label>
          <span>Your height (m)</span>
          <input type="number" inputMode="decimal" step="0.01" min="1" max="2.3" value={height} onChange={(e) => setHeight(e.target.value)} aria-invalid={!heightOk} />
          {!heightOk && <small className="err">Enter a height between 1.00 and 2.30 m</small>}
        </label>
        <label>
          <span>Playing hand</span>
          <div className="seg" role="radiogroup">
            {(["auto", "right", "left"] as Handedness[]).map((v) => (
              <button key={v} type="button" role="radio" aria-checked={hand === v} className={hand === v ? "on" : ""} onClick={() => setHand(v)}>
                {v === "auto" ? "Auto" : v === "right" ? "Right" : "Left"}
              </button>
            ))}
          </div>
        </label>
        <label className="span2">
          <span>Label (optional)</span>
          <input type="text" placeholder="e.g. Forehand topspin, club night" value={label} onChange={(e) => setLabel(e.target.value)} maxLength={120} />
        </label>
      </div>
      {error && <div className="alert">{error}</div>}
      <button className="btn primary big full" disabled={!file || !heightOk || busy !== null} onClick={submit}>
        {busy !== null ? `Uploading… ${Math.round(busy * 100)}%` : "Upload and analyse"}
      </button>
    </div>
  );
}

function statusChip(j: Job) {
  const cls = { done: "chip-ok", running: "chip-info", queued: "chip-muted", error: "chip-bad" }[j.status];
  return <span className={`chip ${cls}`}>{j.status}</span>;
}

function JobList({ jobs, error, onDelete }: { jobs: Job[] | null; error: string | null; onDelete: (id: string) => void }) {
  return (
    <div className="card">
      <h2>Your analyses</h2>
      {error && <div className="alert">Could not load jobs: {error}. Is the backend running on port 8765? (Add <code>?mock=1</code> to the URL to try the app with synthetic data.)</div>}
      {jobs === null && !error && <p className="muted">Loading…</p>}
      {jobs && jobs.length === 0 && <p className="muted">No videos yet. Upload one above.</p>}
      <ul className="joblist">
        {jobs?.map((j) => (
          <li key={j.id} className={`job job-${j.status}`}>
            <div className="job-main">
              <div className="job-title">
                {j.status === "done" ? <a href={jobHref(j.id)}>{j.label || j.id}</a> : <span>{j.label || j.id}</span>}
                {statusChip(j)}
              </div>
              <div className="muted small">
                {new Date(j.created).toLocaleString()} · {j.height_m.toFixed(2)} m · {j.handedness === "auto" ? "hand: auto" : `${j.handedness}-handed`}
              </div>
              {(j.status === "running" || j.status === "queued") && (
                <div className="progress" aria-label="progress">
                  <div className="progress-bar" style={{ width: `${Math.round(j.progress * 100)}%` }} />
                  <span className="progress-text">{j.stage} · {Math.round(j.progress * 100)}%</span>
                </div>
              )}
              {j.status === "error" && <div className="err small">{j.error || "Processing failed."}</div>}
            </div>
            <div className="job-actions">
              {j.status === "done" && <a className="btn primary" href={jobHref(j.id)}>Open</a>}
              <button className="btn ghost danger" onClick={() => onDelete(j.id)} aria-label={`Delete ${j.label}`}>Delete</button>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

function RecordingGuide() {
  return (
    <div className="card guide">
      <h2>How to film</h2>
      <ol>
        <li><b>Steady phone.</b> Tripod, or lean it on something; no hand-held panning.</li>
        <li><b>Landscape</b>, whole body in frame <b>including feet</b>, with a little room around you for the racket.</li>
        <li><b>60 fps or more.</b> 120/240 fps slow-motion is better for fast swings (less blur, more accurate speeds).</li>
        <li><b>Side-on or 45°</b> to the playing direction, about 3–5 m away, phone at hip–chest height.</li>
        <li><b>Good light</b>, ideally from the front; avoid a bright window behind you.</li>
        <li>One player in view. Wear clothes that contrast with the background.</li>
      </ol>
      <p className="muted small">The analysis uses a single camera. Depth (towards / away from the lens) is estimated, not measured, so every number is shown with its uncertainty.</p>
    </div>
  );
}
