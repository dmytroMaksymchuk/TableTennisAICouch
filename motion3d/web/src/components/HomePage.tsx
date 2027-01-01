import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Handedness, Job } from "../types";
import { etaSeconds, fmtDuration, friendlyError, stageIndex, STAGES } from "../util/insights";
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

  const hasJobs = !!jobs && jobs.length > 0;
  return (
    <div className="home">
      <section className="home-main">
        <UploadCard onCreated={(job) => setJobs((prev) => [job, ...(prev ?? [])])} compact={hasJobs} />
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

function UploadCard({ onCreated, compact }: { onCreated: (j: Job) => void; compact: boolean }) {
  const [file, setFile] = useState<File | null>(null);
  const [height, setHeight] = useState(() => localStorage.getItem("m3d.height_cm") ?? "175");
  const [hand, setHand] = useState<Handedness>(() => (localStorage.getItem("m3d.hand") as Handedness) || "auto");
  const [label, setLabel] = useState("");
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [meta, setMeta] = useState<{ w: number; h: number; dur: number } | null>(null);
  const pickRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);

  // accept cm (175) or m (1.75)
  const raw = parseFloat(height.replace(",", "."));
  const hm = Number.isFinite(raw) ? (raw > 3 ? raw / 100 : raw) : NaN;
  const heightOk = Number.isFinite(hm) && hm >= 1.0 && hm <= 2.3;

  const choose = (f: File | undefined | null) => {
    setError(null);
    setMeta(null);
    if (!f) return;
    if (!f.type.startsWith("video/") && !/\.(mp4|mov|m4v|webm|avi|mkv)$/i.test(f.name)) {
      setError("That does not look like a video file. Choose an .mp4 or .mov from your camera roll.");
      return;
    }
    setFile(f);
    if (!label) setLabel(f.name.replace(/\.[^.]+$/, ""));
    // read orientation and length in the browser for quick feedback
    const url = URL.createObjectURL(f);
    const v = document.createElement("video");
    v.preload = "metadata";
    v.muted = true;
    v.onloadedmetadata = () => { setMeta({ w: v.videoWidth, h: v.videoHeight, dur: v.duration }); URL.revokeObjectURL(url); };
    v.onerror = () => URL.revokeObjectURL(url);
    v.src = url;
  };

  const submit = async () => {
    if (!file || !heightOk) return;
    setBusy(0);
    setError(null);
    localStorage.setItem("m3d.height_cm", height);
    localStorage.setItem("m3d.hand", hand);
    try {
      const job = await api.createJob(file, { height_m: hm, handedness: hand, label: label.trim() }, (p) => setBusy(p));
      onCreated(job);
      setFile(null);
      setLabel("");
      setMeta(null);
    } catch (e) {
      const fe = friendlyError((e as Error).message);
      setError(fe.hint ? `${fe.title} ${fe.hint}` : fe.title);
    } finally {
      setBusy(null);
    }
  };

  const warnings: string[] = [];
  if (meta) {
    if (meta.h > meta.w) warnings.push("This video is portrait. Landscape shows your swing with more room; portrait works if your whole body and racket stay in frame.");
    if (meta.dur > 180) warnings.push(`It is ${Math.round(meta.dur / 60)} min long. Trim to the rally you want analysed (30–90 s) to get results faster.`);
    if (meta.dur > 0 && meta.dur < 4) warnings.push("Very short clip: a few strokes at least make the averages meaningful.");
  }

  return (
    <div className="card upload">
      <h1>{compact ? "Analyse another video" : "Analyse your strokes"}</h1>
      {!compact && <p className="muted">Film yourself playing with one phone. You get every stroke found automatically, a 3D replay in slow motion, your swing speed and consistency, and what to work on.</p>}
      <div
        className={`dropzone${drag ? " drag" : ""}${file ? " has-file" : ""}${compact && !file ? " compact" : ""}`}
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
            <div className="muted small">{(file.size / 1e6).toFixed(0)} MB{meta ? ` · ${meta.w}×${meta.h} · ${Math.round(meta.dur)} s` : ""} · tap to choose another</div>
          </>
        ) : (
          <>
            <div className="dz-icon" aria-hidden>▶</div>
            <div className="dz-title">Drop a video here or tap to choose</div>
            <div className="muted small">mp4 / mov · landscape · 60 fps or more</div>
          </>
        )}
      </div>
      {warnings.map((w) => <div key={w} className="note">{w}</div>)}
      <input ref={pickRef} type="file" accept="video/*" hidden onChange={(e) => choose(e.target.files?.[0])} />
      <input ref={camRef} type="file" accept="video/*" capture="environment" hidden onChange={(e) => choose(e.target.files?.[0])} />
      {!file && (
        <div className="row gap wrap">
          <button className="btn ghost" onClick={() => camRef.current?.click()}>Record with the phone camera</button>
        </div>
      )}

      {file && (
        <>
          <div className="form-grid">
            <label>
              <span>Your height (cm)</span>
              <input type="text" inputMode="decimal" value={height} onChange={(e) => setHeight(e.target.value)} aria-invalid={!heightOk} />
              {!heightOk ? <small className="err">Enter your height, e.g. 175</small> : <small className="muted">All distances and speeds are scaled from it.</small>}
            </label>
            <label>
              <span>Playing hand</span>
              <div className="seg" role="radiogroup">
                {(["auto", "right", "left"] as Handedness[]).map((v) => (
                  <button key={v} type="button" role="radio" aria-checked={hand === v} className={hand === v ? "on" : ""} onClick={() => setHand(v)}>
                    {v === "auto" ? "Detect" : v === "right" ? "Right" : "Left"}
                  </button>
                ))}
              </div>
            </label>
            <label className="span2">
              <span>Name (optional)</span>
              <input type="text" placeholder="e.g. Forehand topspin, club night" value={label} onChange={(e) => setLabel(e.target.value)} maxLength={120} />
            </label>
          </div>
          {error && <div className="alert">{error}</div>}
          <button className="btn primary big full" disabled={!heightOk || busy !== null} onClick={submit}>
            {busy !== null ? `Uploading… ${Math.round(busy * 100)}%` : "Upload and analyse"}
          </button>
          {busy !== null && <div className="progress"><div className="progress-bar" style={{ width: `${Math.round(busy * 100)}%` }} /></div>}
        </>
      )}
      {!file && error && <div className="alert">{error}</div>}
    </div>
  );
}

/** Stage stepper + progress + ETA for a queued/running/failed job. */
export function ProcessingCard({ job, compact = false }: { job: Job; compact?: boolean }) {
  const samples = useRef<{ t: number; p: number }[]>([]);
  const s = samples.current;
  if (job.status === "running" && (!s.length || s[s.length - 1].p !== job.progress)) {
    s.push({ t: Date.now(), p: job.progress });
    if (s.length > 120) s.shift();
  }
  const eta = job.status === "running" ? etaSeconds(s) : null;
  const idx = stageIndex(job);
  if (job.status === "error") {
    const fe = friendlyError(job.error);
    return (
      <div className={compact ? "proc compact" : "card proc"}>
        {!compact && <h2>{job.label}</h2>}
        <div className="alert">
          <b>{fe.title}</b>{fe.hint && <> {fe.hint}</>}
          {fe.hint && job.error && <details className="small muted"><summary>Technical detail</summary><code>{job.error}</code></details>}
        </div>
      </div>
    );
  }
  const detail = job.stage.match(/(\d+)\s*\/\s*(\d+)/);
  return (
    <div className={compact ? "proc compact" : "card proc"}>
      {!compact && <h2>{job.label}</h2>}
      {!compact && <p className="muted small">You can leave this page; the analysis keeps running on the computer. A 45 s clip takes about 3 minutes.</p>}
      <ol className="stepper" aria-label="Processing steps">
        {STAGES.map((st, i) => (
          <li key={st.key} className={i < idx ? "done" : i === idx ? "now" : ""}>
            <span className="st-dot">{i < idx ? "✓" : i + 1}</span>
            <span className="st-label">{st.label}</span>
          </li>
        ))}
      </ol>
      <div className="progress" aria-label="progress">
        <div className="progress-bar" style={{ width: `${Math.round(job.progress * 100)}%` }} />
        <span className="progress-text">
          {job.status === "queued" ? "Waiting for the previous video to finish" : `${job.stage.replace(/:.*$/, "")}${detail ? ` · ${detail[1]}/${detail[2]}` : ""}`} · {Math.round(job.progress * 100)}%
          {eta != null && ` · about ${fmtDuration(eta)} left`}
        </span>
      </div>
    </div>
  );
}

function JobList({ jobs, error, onDelete }: { jobs: Job[] | null; error: string | null; onDelete: (id: string) => void }) {
  return (
    <div className="card">
      <h2>Your videos</h2>
      {error && <div className="alert">Could not reach the analysis server ({error}). Is <code>motion3d-server</code> running? Add <code>?mock=1</code> to the address to try the app with synthetic data.</div>}
      {jobs === null && !error && <p className="muted">Loading…</p>}
      {jobs && jobs.length === 0 && <p className="muted">Nothing yet. Your analysed videos will appear here.</p>}
      <ul className="joblist">
        {jobs?.map((j) => (
          <li key={j.id} className={`job job-${j.status}`}>
            {j.status === "done" && <a className="job-link" href={jobHref(j.id)} aria-label={`Open ${j.label || j.id}`} />}
            <div className="job-main">
              <div className="job-title">
                <span>{j.label || j.id}</span>
                {j.status !== "done" && <span className={`chip ${{ running: "chip-info", queued: "chip-muted", error: "chip-bad", done: "chip-ok" }[j.status]}`}>{j.status === "running" ? "analysing" : j.status === "error" ? "failed" : j.status}</span>}
              </div>
              <div className="muted small">
                {new Date(j.created).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })} · {Math.round(j.height_m * 100)} cm · {j.handedness === "auto" ? "hand detected" : `${j.handedness}-handed`}
              </div>
              {(j.status === "running" || j.status === "queued" || j.status === "error") && <ProcessingCard job={j} compact />}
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
      <h2>How to film for good results</h2>
      <svg className="guide-fig" viewBox="0 0 300 130" role="img" aria-label="Phone on a tripod to the side of the player, about 3 to 5 metres away, at hip to chest height">
        <rect x="170" y="70" width="120" height="8" rx="2" fill="#1f3a4d" />
        <line x1="230" y1="78" x2="230" y2="118" stroke="#1f3a4d" strokeWidth="4" />
        <line x1="230" y1="40" x2="230" y2="78" stroke="#35546b" strokeWidth="1" strokeDasharray="3 3" />
        <circle cx="150" cy="30" r="8" fill="#f97316" />
        <line x1="150" y1="38" x2="150" y2="78" stroke="#f97316" strokeWidth="5" strokeLinecap="round" />
        <line x1="150" y1="50" x2="172" y2="62" stroke="#f97316" strokeWidth="4" strokeLinecap="round" />
        <line x1="150" y1="78" x2="140" y2="118" stroke="#f97316" strokeWidth="5" strokeLinecap="round" />
        <line x1="150" y1="78" x2="162" y2="118" stroke="#f97316" strokeWidth="5" strokeLinecap="round" />
        <rect x="26" y="52" width="14" height="24" rx="3" fill="#14b8a6" />
        <line x1="33" y1="76" x2="22" y2="120" stroke="#5b7083" strokeWidth="2" />
        <line x1="33" y1="76" x2="44" y2="120" stroke="#5b7083" strokeWidth="2" />
        <path d="M44 64 L128 40 M44 64 L128 122" stroke="#14b8a6" strokeWidth="1" strokeDasharray="4 3" opacity="0.6" />
        <line x1="40" y1="126" x2="140" y2="126" stroke="#8aa0b2" strokeWidth="1" />
        <text x="90" y="122" fill="#8aa0b2" fontSize="10" textAnchor="middle">3–5 m</text>
        <text x="33" y="46" fill="#8aa0b2" fontSize="9" textAnchor="middle">hip–chest</text>
      </svg>
      <ol>
        <li><b>Steady phone</b> on a tripod or leaned on something. No hand-held panning.</li>
        <li><b>Side-on or 45°</b> to the direction you play, 3–5 m away, phone at hip–chest height.</li>
        <li><b>Whole body in frame, feet included</b>, with room for the racket. Landscape.</li>
        <li><b>60 fps or more</b>; 120/240 fps slow-mo is even better for fast swings.</li>
        <li><b>Good light</b> from the front; no bright window behind you. One player in view.</li>
      </ol>
      <p className="muted small">One camera can't measure depth directly, so every number comes with its ± uncertainty.</p>
    </div>
  );
}
