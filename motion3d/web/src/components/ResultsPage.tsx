import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { Job, Result, Stroke } from "../types";
import { Clock } from "../util/clock";
import { frameToTime, strokeAtFrame, timeToFrame } from "../util/logic";
import { jobHref } from "../util/router";
import { Charts } from "./Charts";
import { ComparePanel } from "./ComparePanel";
import { QualityBox, StrokeDetail, StrokeTable, SummaryPanel } from "./Panels";
import { Timeline, Transport } from "./Timeline";
import { VideoPane } from "./VideoPane";
import { Viewer3D } from "./Viewer3D";

export function ResultsPage({ id, tab }: { id: string; tab?: string }) {
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stop = false;
    let timer = 0;
    const load = async () => {
      try {
        const j = await api.getJob(id);
        if (stop) return;
        setJob(j);
        if (j.status === "done") {
          const r = await api.getResult(id);
          if (!stop) setResult(r);
        } else if (j.status !== "error") {
          timer = window.setTimeout(load, 1000);
        }
      } catch (e) {
        if (!stop) setError((e as Error).message);
      }
    };
    void load();
    return () => { stop = true; clearTimeout(timer); };
  }, [id]);

  if (error) return <div className="page-msg card"><h2>Could not load this analysis</h2><p className="err">{error}</p><a className="btn" href="#/">Back</a></div>;
  if (!job) return <div className="page-msg muted">Loading…</div>;
  if (job.status === "error") return <div className="page-msg card"><h2>{job.label}</h2><p className="err">Processing failed: {job.error || "unknown error"}</p><a className="btn" href="#/">Back</a></div>;
  if (job.status !== "done") {
    return (
      <div className="page-msg card">
        <h2>{job.label}</h2>
        <p className="muted">Still processing: {job.stage}</p>
        <div className="progress"><div className="progress-bar" style={{ width: `${Math.round(job.progress * 100)}%` }} /><span className="progress-text">{Math.round(job.progress * 100)}%</span></div>
      </div>
    );
  }
  if (!result) return <div className="page-msg muted">Loading results…</div>;
  return <Results job={job} result={result} tab={tab === "compare" ? "compare" : "analysis"} />;
}

function Results({ job, result, tab }: { job: Job; result: Result; tab: "analysis" | "compare" }) {
  const clock = useMemo(() => new Clock(result.video.duration_s || result.frames.t[result.frames.t.length - 1] || 0), [result]);
  useEffect(() => () => clock.dispose(), [clock]);
  const [selected, setSelected] = useState<number | null>(result.strokes[0]?.id ?? null);
  const [loopOn, setLoopOn] = useState(false);
  const [refsVersion, setRefsVersion] = useState(0);
  const { fps } = result.video;
  const times = result.frames.t;
  const stroke = result.strokes.find((s) => s.id === selected) ?? null;

  const strokeWindow = useCallback((s: Stroke): [number, number] => [frameToTime(s.frames.start, fps, times), frameToTime(s.frames.end, fps, times)], [fps, times]);

  useEffect(() => { clock.setLoop(loopOn && stroke ? strokeWindow(stroke) : null); }, [clock, loopOn, stroke, strokeWindow]);

  const selectStroke = useCallback((s: Stroke) => {
    setSelected(s.id);
    clock.seek(strokeWindow(s)[0]);
  }, [clock, strokeWindow]);

  // follow the playhead: select the stroke under the cursor while playing (unless looping)
  useEffect(() => clock.subscribe(() => {
    if (!clock.playing || clock.loop) return;
    const s = strokeAtFrame(result.strokes, timeToFrame(clock.time, fps, result.video.n_frames, times));
    if (s) setSelected((cur) => (cur === s.id ? cur : s.id));
  }), [clock, result, fps, times]);

  // keyboard: space play/pause, , and . frame step, [ ] previous/next stroke
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
      const f = timeToFrame(clock.time, fps, result.video.n_frames, times);
      if (e.key === " " || e.key === "k") { e.preventDefault(); clock.toggle(); }
      else if (e.key === "," || e.key === ".") {
        e.preventDefault();
        clock.pause();
        const nf = Math.min(result.video.n_frames - 1, Math.max(0, f + (e.key === "," ? -1 : 1)));
        clock.seek(frameToTime(nf, fps, times));
      } else if (e.key === "[" || e.key === "]") {
        const i = result.strokes.findIndex((s) => s.id === selected);
        const n = result.strokes[Math.min(result.strokes.length - 1, Math.max(0, i + (e.key === "[" ? -1 : 1)))];
        if (n) selectStroke(n);
      }
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [clock, fps, times, result, selected, selectStroke]);

  const jump = (sid: number) => {
    const s = result.strokes.find((x) => x.id === sid);
    if (!s) return;
    selectStroke(s);
    document.querySelector(".player")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div className="results">
      <div className="results-head">
        <div>
          <a href="#/" className="small muted back">← all analyses</a>
          <h1>{job.label || job.id}</h1>
          <div className="muted small">
            {new Date(job.created).toLocaleString()} · {result.subject.height_m.toFixed(2)} m · {result.subject.handedness}-handed · {result.video.width}×{result.video.height} @ {fps.toFixed(0)} fps · {result.video.duration_s.toFixed(1)} s · {result.strokes.length} strokes
          </div>
        </div>
        <MakeReference jobId={job.id} defaultLabel={job.label} onMade={() => setRefsVersion((v) => v + 1)} />
      </div>

      <QualityBox q={result.quality} result={result} />

      <section className="player card">
        <div className="player-grid">
          <div className="player-video">
            <VideoPane result={result} clock={clock} src={api.videoUrl(job.id)} />
          </div>
          <div className="player-3d">
            <Viewer3D result={result} clock={clock} />
          </div>
        </div>
        <Transport result={result} clock={clock} loopOn={loopOn} setLoopOn={setLoopOn} />
        <Timeline result={result} clock={clock} selected={selected} onSelect={selectStroke} />
        <p className="small muted kbd-hint">Keys: <kbd>space</kbd> play/pause · <kbd>,</kbd> <kbd>.</kbd> frame step · <kbd>[</kbd> <kbd>]</kbd> previous/next stroke · drag the 3D view to orbit</p>
      </section>

      <nav className="tabs" role="tablist">
        <a role="tab" aria-selected={tab === "analysis"} className={tab === "analysis" ? "on" : ""} href={jobHref(job.id)}>Analysis</a>
        <a role="tab" aria-selected={tab === "compare"} className={tab === "compare" ? "on" : ""} href={jobHref(job.id, "compare")}>Compare &amp; tips</a>
      </nav>

      {tab === "analysis" ? (
        <div className="analysis-grid">
          <section className="card">
            <h2>Time series</h2>
            <p className="small muted">Click a chart to seek. The shaded band is the selected stroke; the dashed red line is its contact.</p>
            <Charts result={result} clock={clock} stroke={stroke} />
          </section>
          <section className="card">
            <h2>Strokes</h2>
            <StrokeTable strokes={result.strokes} selected={selected} onSelect={selectStroke} />
            <StrokeDetail stroke={stroke} fps={fps} />
          </section>
          <section className="card span-all">
            <h2>Summary by stroke type</h2>
            <SummaryPanel summary={result.summary} />
          </section>
        </div>
      ) : (
        <section className="card">
          <ComparePanel result={result} jobId={job.id} onJump={jump} refsVersion={refsVersion} />
        </section>
      )}
    </div>
  );
}

function MakeReference({ jobId, defaultLabel, onMade }: { jobId: string; defaultLabel: string; onMade: () => void }) {
  const [open, setOpen] = useState(false);
  const [label, setLabel] = useState(defaultLabel);
  const [state, setState] = useState<"idle" | "busy" | "done" | string>("idle");
  if (!open) {
    return <button className="btn ghost" onClick={() => setOpen(true)}>Use this video as a reference</button>;
  }
  const submit = async () => {
    setState("busy");
    try {
      await api.makeReference(jobId, label.trim() || defaultLabel);
      setState("done");
      onMade();
    } catch (e) {
      setState((e as Error).message);
    }
  };
  return (
    <div className="make-ref card-inner">
      <label>
        <span className="small muted">Reference name</span>
        <input type="text" value={label} onChange={(e) => setLabel(e.target.value)} maxLength={120} />
      </label>
      <div className="row gap">
        <button className="btn primary" disabled={state === "busy" || state === "done"} onClick={submit}>{state === "done" ? "Saved ✓" : state === "busy" ? "Saving…" : "Save reference"}</button>
        <button className="btn ghost" onClick={() => { setOpen(false); setState("idle"); }}>Close</button>
      </div>
      {state !== "idle" && state !== "busy" && state !== "done" && <div className="err small">{state}</div>}
      {state === "done" && <div className="small muted">Other videos can now be compared against it in “Compare &amp; tips”.</div>}
    </div>
  );
}
