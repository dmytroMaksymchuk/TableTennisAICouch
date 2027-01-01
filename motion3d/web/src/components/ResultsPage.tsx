import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { Job, Result, Stroke } from "../types";
import { Clock, useClock } from "../util/clock";
import { frameToTime, strokeAtFrame, timeToFrame } from "../util/logic";
import { mainType, phaseFrames, strokeLoopWindow } from "../util/insights";
import { jobHref } from "../util/router";
import { Charts } from "./Charts";
import { ComparePanel } from "./ComparePanel";
import { ProcessingCard } from "./HomePage";
import { QualityBadge, QualityBox, StrokeTable, SummaryPanel } from "./Panels";
import { StrokeFocus } from "./StrokeFocus";
import { StrokeStrip } from "./StrokeStrip";
import { SummaryHero } from "./SummaryHero";
import { Timeline } from "./Timeline";
import { VideoPane } from "./VideoPane";
import { Viewer3D } from "./Viewer3D";

export type Tab = "overview" | "compare" | "details";
export const tabOf = (t?: string): Tab => (t === "compare" ? "compare" : t === "details" ? "details" : "overview");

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

  if (error) return <div className="page-msg card"><h2>Could not load this analysis</h2><p className="err">{error}</p><a className="btn" href="#/">Back to your videos</a></div>;
  if (!job) return <div className="page-msg muted">Loading…</div>;
  if (job.status !== "done") return <div className="page-msg"><a href="#/" className="small muted back">← your videos</a><ProcessingCard job={job} /></div>;
  if (!result) return <div className="page-msg muted">Loading results…</div>;
  return <Results job={job} result={result} tab={tabOf(tab)} />;
}

const RATES = [0.1, 0.25, 0.5, 1];

function Results({ job, result, tab }: { job: Job; result: Result; tab: Tab }) {
  const duration = result.video.duration_s || result.frames.t[result.frames.t.length - 1] || 0;
  const clock = useMemo(() => new Clock(duration), [duration]);
  useEffect(() => () => clock.dispose(), [clock]);
  const { fps, n_frames } = result.video;
  const times = result.frames.t;
  const src = api.videoUrl(job.id);

  const first = useMemo(() => {
    const t = mainType(result);
    return result.strokes.find((s) => s.type === t) ?? result.strokes[0] ?? null;
  }, [result]);
  const [selected, setSelected] = useState<number | null>(first?.id ?? null);
  const [loopOn, setLoopOn] = useState(true);
  const [refsVersion, setRefsVersion] = useState(0);
  const [help, setHelp] = useState(false);
  const stroke = result.strokes.find((s) => s.id === selected) ?? null;

  // start in slow motion, paused on the contact frame of the first stroke
  useEffect(() => {
    clock.setRate(0.25);
    if (first) clock.seek(frameToTime(phaseFrames(first, n_frames)[2].frame, fps, times));
  }, [clock, first, fps, n_frames, times]);

  useEffect(() => {
    clock.setLoop(loopOn && stroke ? strokeLoopWindow(stroke, fps, times, duration) : null);
  }, [clock, loopOn, stroke, fps, times, duration]);

  const selectStroke = useCallback((s: Stroke, play = true) => {
    setSelected(s.id);
    const w = strokeLoopWindow(s, fps, times, duration);
    clock.setLoop(loopOn ? w : null);
    clock.seek(w[0]);
    if (play) clock.play();
  }, [clock, fps, times, duration, loopOn]);

  const step = useCallback((d: number) => {
    const i = result.strokes.findIndex((s) => s.id === selected);
    const n = result.strokes[Math.min(result.strokes.length - 1, Math.max(0, i + d))];
    if (n && n.id !== selected) selectStroke(n);
  }, [result, selected, selectStroke]);

  // follow the playhead when playing the whole clip
  useEffect(() => clock.subscribe(() => {
    if (!clock.playing || clock.loop) return;
    const s = strokeAtFrame(result.strokes, timeToFrame(clock.time, fps, n_frames, times));
    if (s) setSelected((cur) => (cur === s.id ? cur : s.id));
  }), [clock, result, fps, n_frames, times]);

  // keyboard shortcuts
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA")) return;
      const f = timeToFrame(clock.time, fps, n_frames, times);
      const frameStep = (d: number) => { clock.pause(); clock.seek(frameToTime(Math.min(n_frames - 1, Math.max(0, f + d)), fps, times)); };
      const k = e.key;
      if (k === " " || k === "k") { e.preventDefault(); clock.toggle(); }
      else if (k === "," || (k === "ArrowLeft" && !e.shiftKey)) { e.preventDefault(); frameStep(-1); }
      else if (k === "." || (k === "ArrowRight" && !e.shiftKey)) { e.preventDefault(); frameStep(1); }
      else if (k === "[" || k === "p" || (k === "ArrowLeft" && e.shiftKey)) { e.preventDefault(); step(-1); }
      else if (k === "]" || k === "n" || (k === "ArrowRight" && e.shiftKey)) { e.preventDefault(); step(1); }
      else if (k === "l") setLoopOn((v) => !v);
      else if (k === "s") { const i = RATES.indexOf(clock.rate); clock.setRate(RATES[(i + 1) % RATES.length]); }
      else if (k >= "1" && k <= "4" && stroke) { const p = phaseFrames(stroke, n_frames)[+k - 1]; clock.pause(); clock.seek(frameToTime(p.frame, fps, times)); }
      else if (k === "c" && stroke) { clock.pause(); clock.seek(frameToTime(phaseFrames(stroke, n_frames)[2].frame, fps, times)); }
      else if (k === "?") setHelp((h) => !h);
      else if (k === "Escape") setHelp(false);
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [clock, fps, n_frames, times, step, stroke]);

  const jump = (sid: number) => {
    const s = result.strokes.find((x) => x.id === sid);
    if (!s) return;
    if (tab === "compare") location.hash = jobHref(job.id);
    selectStroke(s);
    requestAnimationFrame(() => document.querySelector(".player")?.scrollIntoView({ behavior: "smooth", block: "start" }));
  };

  const badge = <QualityBadge q={result.quality} result={result} onMore={() => { location.hash = jobHref(job.id, "details"); }} />;

  return (
    <div className="results">
      <div className="results-head">
        <div className="rh-main">
          <a href="#/" className="small muted back">← your videos</a>
          <h1>{job.label || job.id}</h1>
          <div className="muted small">
            {new Date(job.created).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })} · {result.video.duration_s.toFixed(0)} s at {fps.toFixed(0)} fps · {result.subject.handedness}-handed{result.subject.handedness_source === "auto" ? " (detected)" : ""} · {result.subject.height_m.toFixed(2)} m
          </div>
        </div>
      </div>

      <nav className="tabs" role="tablist">
        <a role="tab" aria-selected={tab === "overview"} className={tab === "overview" ? "on" : ""} href={jobHref(job.id)}>Overview</a>
        <a role="tab" aria-selected={tab === "compare"} className={tab === "compare" ? "on" : ""} href={jobHref(job.id, "compare")}>Coach &amp; compare</a>
        <a role="tab" aria-selected={tab === "details"} className={tab === "details" ? "on" : ""} href={jobHref(job.id, "details")}>All data</a>
      </nav>

      {tab === "overview" && <SummaryHero result={result} onPick={jump} quality={badge} coachHref={jobHref(job.id, "compare")} jobId={job.id} />}
      {tab === "overview" && <StrokeStrip result={result} src={src} selected={selected} onSelect={(s) => selectStroke(s)} />}
      {tab !== "compare" && (
        <Player result={result} clock={clock} src={src} stroke={stroke} loopOn={loopOn} setLoopOn={setLoopOn} onStep={step} onHelp={() => setHelp(true)}
          onSelect={(s) => selectStroke(s, false)} selected={selected} />
      )}
      {tab === "overview" && stroke && <StrokeFocus result={result} clock={clock} stroke={stroke} src={src} onPrev={() => step(-1)} onNext={() => step(1)} />}

      {tab === "details" && <Details result={result} clock={clock} stroke={stroke} selected={selected} onSelect={(s) => selectStroke(s, false)} />}

      {tab === "compare" && (
        <>
          <section className="card">
            <div className="row gap wrap center spread">
              <div>
                <h2>Compare with a reference</h2>
                <p className="small muted">Published lab studies (numbers only) or any of your own videos (numbers + 3D motion): a better player, or yourself last month.</p>
              </div>
              <MakeReference jobId={job.id} defaultLabel={job.label} onMade={() => setRefsVersion((v) => v + 1)} />
            </div>
            <ComparePanel result={result} jobId={job.id} onJump={jump} refsVersion={refsVersion} />
          </section>
        </>
      )}

      {help && <ShortcutHelp onClose={() => setHelp(false)} />}
    </div>
  );
}

function Player({ result, clock, src, stroke, loopOn, setLoopOn, onStep, onHelp, onSelect, selected }: {
  result: Result; clock: Clock; src: string | null; stroke: Stroke | null; loopOn: boolean; setLoopOn: (b: boolean) => void;
  onStep: (d: number) => void; onHelp: () => void; onSelect: (s: Stroke) => void; selected: number | null;
}) {
  const [view, setView] = useState<"video" | "3d" | "both">("both");
  return (
    <section className="player card" aria-label="Player">
      <div className="view-toggle seg small-seg" role="radiogroup" aria-label="View">
        {(["video", "3d", "both"] as const).map((v) => (
          <button key={v} role="radio" aria-checked={view === v} className={view === v ? "on" : ""} onClick={() => setView(v)}>{v === "video" ? "Video" : v === "3d" ? "3D" : "Side by side"}</button>
        ))}
      </div>
      <div className={`player-grid view-${view}`}>
        <div className="player-video">
          <VideoPane result={result} clock={clock} src={src} />
        </div>
        <div className="player-3d">
          <Viewer3D result={result} clock={clock} />
        </div>
      </div>
      <Controls result={result} clock={clock} stroke={stroke} loopOn={loopOn} setLoopOn={setLoopOn} onStep={onStep} onHelp={onHelp} />
      <Timeline result={result} clock={clock} selected={selected} onSelect={onSelect} />
    </section>
  );
}

const fmtTime = (t: number) => {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
};

function Controls({ result, clock, stroke, loopOn, setLoopOn, onStep, onHelp }: {
  result: Result; clock: Clock; stroke: Stroke | null; loopOn: boolean; setLoopOn: (b: boolean) => void; onStep: (d: number) => void; onHelp: () => void;
}) {
  useClock(clock);
  const { fps, n_frames } = result.video;
  const times = result.frames.t;
  const f = timeToFrame(clock.time, fps, n_frames, times);
  const frameStep = (d: number) => { clock.pause(); clock.seek(frameToTime(Math.min(n_frames - 1, Math.max(0, f + d)), fps, times)); };
  let rel = "";
  if (stroke) {
    const tc = frameToTime(phaseFrames(stroke, n_frames)[2].frame, fps, times);
    const d = clock.time - tc;
    if (Math.abs(d) < 1.5) rel = Math.abs(d) < 0.5 / fps ? "at contact" : `${d > 0 ? "+" : "−"}${Math.abs(d).toFixed(2)} s from contact`;
  }
  return (
    <div className="transport">
      <div className="tgroup">
        <button className="btn icon" onClick={() => onStep(-1)} title="Previous stroke ([ or Shift+←)" aria-label="Previous stroke">⏮</button>
        <button className="btn icon" onClick={() => frameStep(-1)} title="Previous frame (← or ,)" aria-label="Previous frame">‹</button>
        <button className="btn icon primary play" onClick={() => clock.toggle()} title="Play / pause (space)" aria-label={clock.playing ? "Pause" : "Play"}>{clock.playing ? "❚❚" : "▶"}</button>
        <button className="btn icon" onClick={() => frameStep(1)} title="Next frame (→ or .)" aria-label="Next frame">›</button>
        <button className="btn icon" onClick={() => onStep(1)} title="Next stroke (] or Shift+→)" aria-label="Next stroke">⏭</button>
      </div>
      <div className="seg small-seg" role="radiogroup" aria-label="Playback speed" title="Playback speed (s)">
        {RATES.map((r) => (
          <button key={r} role="radio" aria-checked={clock.rate === r} className={clock.rate === r ? "on" : ""} onClick={() => clock.setRate(r)}>{r}×</button>
        ))}
      </div>
      <div className="seg small-seg" role="radiogroup" aria-label="What to play" title="Loop the selected stroke or play the whole clip (l)">
        <button role="radio" aria-checked={loopOn} className={loopOn ? "on" : ""} onClick={() => setLoopOn(true)}>Loop stroke</button>
        <button role="radio" aria-checked={!loopOn} className={!loopOn ? "on" : ""} onClick={() => setLoopOn(false)}>Whole clip</button>
      </div>
      <span className="timecode mono">{rel && <b className="rel">{rel}</b>} {fmtTime(clock.time)} · {f + 1}/{n_frames}</span>
      <button className="btn icon ghost kbd-btn" onClick={onHelp} title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts">⌨</button>
    </div>
  );
}

function Details({ result, clock, stroke, selected, onSelect }: { result: Result; clock: Clock; stroke: Stroke | null; selected: number | null; onSelect: (s: Stroke) => void }) {
  const [zoom, setZoom] = useState(true);
  const win: [number, number] | null = zoom && stroke
    ? strokeLoopWindow(stroke, result.video.fps, result.frames.t, result.video.duration_s, 0.4)
    : null;
  return (
    <div className="analysis-grid">
      <section className="card">
        <div className="row gap wrap center spread">
          <h2>Time series</h2>
          <div className="seg small-seg" role="radiogroup" aria-label="Chart range">
            <button role="radio" aria-checked={zoom} className={zoom ? "on" : ""} onClick={() => setZoom(true)} disabled={!stroke}>Selected stroke{stroke ? ` #${stroke.id}` : ""}</button>
            <button role="radio" aria-checked={!zoom} className={!zoom ? "on" : ""} onClick={() => setZoom(false)}>Whole clip</button>
          </div>
        </div>
        <p className="small muted">Click a chart to seek. Shaded band = selected stroke, dashed red line = its contact.</p>
        <Charts result={result} clock={clock} stroke={stroke} zoom={win} />
      </section>
      <div className="stack">
        <section className="card">
          <h2>Every stroke</h2>
          <StrokeTable strokes={result.strokes} selected={selected} onSelect={onSelect} />
        </section>
        <section className="card">
          <h2>Averages and consistency</h2>
          <SummaryPanel summary={result.summary} />
        </section>
      </div>
      <section className="span-all">
        <QualityBox q={result.quality} result={result} />
      </section>
    </div>
  );
}

function ShortcutHelp({ onClose }: { onClose: () => void }) {
  const rows: [string, string][] = [
    ["Space / K", "Play / pause"],
    ["← → or , .", "Previous / next frame"],
    ["[ ] or Shift+← →", "Previous / next stroke"],
    ["1 2 3 4", "Jump to ready / backswing end / contact / finish"],
    ["C", "Jump to contact"],
    ["S", "Cycle slow-motion speed"],
    ["L", "Loop stroke / whole clip"],
    ["?", "Show this help"],
  ];
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal card" role="dialog" aria-label="Keyboard shortcuts" onClick={(e) => e.stopPropagation()}>
        <div className="row spread center"><h2>Keyboard shortcuts</h2><button className="btn tiny ghost" onClick={onClose}>Close</button></div>
        <table className="tbl compact"><tbody>
          {rows.map(([k, v]) => <tr key={k}><td><kbd>{k}</kbd></td><td>{v}</td></tr>)}
        </tbody></table>
        <p className="small muted">Drag the 3D view to orbit, scroll to zoom. Click a chart to seek.</p>
      </div>
    </div>
  );
}

function MakeReference({ jobId, defaultLabel, onMade }: { jobId: string; defaultLabel: string; onMade: () => void }) {
  const [open, setOpen] = useState(false);
  const [label, setLabel] = useState(defaultLabel);
  const [state, setState] = useState<"idle" | "busy" | "done" | string>("idle");
  if (!open) {
    return <button className="btn ghost" onClick={() => setOpen(true)} title="Save this video's strokes so other videos can be compared against them">Save this video as a reference</button>;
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
      {state === "done" && <div className="small muted">Other videos can now be compared against it here.</div>}
    </div>
  );
}
