// Big 3D stage, video picture-in-picture, three gauges, a phase bar and one dot per stroke.
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { CoachItem, Comparison, Reference, Result, Stroke } from "../types";
import { Clock, useClock } from "../util/clock";
import type { RefMotion } from "../util/ghost";
import { mainType, phaseFrames, strokeLoopWindow } from "../util/insights";
import { frameToTime, strokeAtFrame, timeToFrame } from "../util/logic";
import { skipTarget } from "../util/rallies";
import { jobHref } from "../util/router";
import { phaseFor, shortTitle } from "../util/tips";
import { BallChips } from "./BallChips";
import { RallyBar } from "./RallyBar";
import { coachType, exampleStroke, MetricGauge, strokeState, useGhost } from "./common";
import { Scene3D } from "./Scene3D";
import type { ViewPreset } from "./stage3d";
import { VideoPane } from "./VideoPane";

const RATES = [0.1, 0.25, 0.5, 1];
const VIEWS: [ViewPreset, string][] = [["persp", "3D"], ["side", "Side"], ["front", "Front"], ["top", "Top"]];
const PHASE_SHORT = { start: "ready", backswing: "back", contact: "hit", finish: "finish" } as const;

export function Replay({ jobId, result, cmp, query, motion, ghostOptions, ghostId, setGhostId }: {
  jobId: string; result: Result; cmp: Comparison | null; query?: Record<string, string>;
  motion: RefMotion | null; ghostOptions: Reference[]; ghostId: string; setGhostId: (id: string) => void;
}) {
  const duration = result.video.duration_s || result.frames.t[result.frames.t.length - 1] || 0;
  const clock = useMemo(() => new Clock(duration), [duration]);
  useEffect(() => () => clock.dispose(), [clock]);
  const { fps, n_frames } = result.video;
  const times = result.frames.t;
  const ct = coachType(cmp);
  const type = ct?.type ?? mainType(result);
  const items: CoachItem[] = useMemo(() => (cmp?.coach?.blocked ? [] : ct?.d.focus ?? []), [cmp, ct?.d]);

  const [tipArea, setTipArea] = useState<string | null>(query?.tip ?? null);
  const item = items.find((i) => i.area === tipArea) ?? items[0];
  const area = tipArea ?? item?.area ?? null;

  const [selected, setSelected] = useState<number | null>(() => (query?.s ? Number(query.s) : null));
  const stroke = result.strokes.find((s) => s.id === selected) ?? exampleStroke(result, item, type);
  const ghost = useGhost(result, motion, stroke);
  const [view, setView] = useState<ViewPreset>("persp");
  const [trails, setTrails] = useState(true);
  const [pip, setPip] = useState(true);
  const src = api.videoUrl(jobId);

  // "whole" = playing through the clip instead of looping one stroke
  const rallies = result.rallies ?? [];
  const [whole, setWhole] = useState(false);
  const [skip, setSkip] = useState(false);

  const goPhase = useCallback((s: Stroke, key: string) => {
    const p = phaseFrames(s, n_frames).find((x) => x.key === key)!;
    clock.pause();
    clock.seek(frameToTime(p.frame, fps, times));
  }, [clock, fps, n_frames, times]);

  // loop the stroke, paused on the phase that shows the current tip
  useEffect(() => {
    if (!stroke || whole) return;
    clock.setLoop(strokeLoopWindow(stroke, fps, times, duration));
    goPhase(stroke, phaseFor(area));
  }, [clock, stroke?.id, area, whole, fps, times, duration, goPhase]);
  useEffect(() => {
    if (!whole) return;
    clock.setLoop(null);
    return clock.subscribe(() => {
      if (!clock.playing) return;
      const to = skip ? skipTarget(clock.time, result.rallies ?? []) : null;
      if (to != null) { clock.seek(to); return; }
      const s = strokeAtFrame(result.strokes, timeToFrame(clock.time, fps, n_frames, times));
      if (s) setSelected(s.id);
    });
  }, [clock, whole, skip, result, fps, n_frames, times]);

  const playClip = (t: number) => { setWhole(true); clock.setLoop(null); clock.setRate(1); clock.seek(t); clock.play(); };
  const toggleSkip = () => {
    if (skip) { setSkip(false); return; }
    setSkip(true);
    playClip(skipTarget(clock.time, rallies) ?? clock.time);
  };
  const pick = (id: number) => { setWhole(false); setSkip(false); clock.setRate(0.25); setSelected(id); };
  useEffect(() => { clock.setRate(0.25); }, [clock]);

  const step = useCallback((d: number) => {
    const i = result.strokes.findIndex((s) => s.id === stroke?.id);
    const n = result.strokes[Math.min(result.strokes.length - 1, Math.max(0, i + d))];
    if (n) { setWhole(false); setSkip(false); setSelected(n.id); }
  }, [result, stroke?.id]);

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(t?.tagName ?? "")) return;
      const f = timeToFrame(clock.time, fps, n_frames, times);
      const frame = (d: number) => { clock.pause(); clock.seek(frameToTime(Math.min(n_frames - 1, Math.max(0, f + d)), fps, times)); };
      const k = e.key;
      if (k === " " || k === "k") { e.preventDefault(); clock.toggle(); }
      else if (k === "," || (k === "ArrowLeft" && !e.shiftKey)) { e.preventDefault(); frame(-1); }
      else if (k === "." || (k === "ArrowRight" && !e.shiftKey)) { e.preventDefault(); frame(1); }
      else if (k === "[" || (k === "ArrowLeft" && e.shiftKey)) { e.preventDefault(); step(-1); }
      else if (k === "]" || (k === "ArrowRight" && e.shiftKey)) { e.preventDefault(); step(1); }
      else if (k >= "1" && k <= "4" && stroke) goPhase(stroke, phaseFrames(stroke, n_frames)[+k - 1].key);
      else if (k === "Escape") location.hash = jobHref(jobId);
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [clock, fps, n_frames, times, step, stroke, goPhase, jobId]);

  if (!stroke) return <div className="page-msg muted">No strokes found.</div>;
  const best = ct?.d.strokes.best?.id;

  return (
    <div className="replay">
      <section className="stage">
        <Scene3D result={result} clock={clock} stroke={stroke} view={view} area={area} ghost={ghost} trails={trails} />
        <div className="stage-top">
          {items.map((i) => (
            <button key={i.id} className={`btn-pill tip${i.area === area ? " on" : ""}`} onClick={() => setTipArea(i.area)} aria-pressed={i.area === area}>{shortTitle(i)}</button>
          ))}
          <BallChips stroke={stroke} />
        </div>
        <div className="stage-bottom">
          <div className="seg-pill" role="radiogroup" aria-label="Camera">
            {VIEWS.map(([v, l]) => <button key={v} role="radio" aria-checked={view === v} className={view === v ? "on" : ""} onClick={() => setView(v)}>{l}</button>)}
          </div>
          {ghostOptions.length > 0 && (
            <label className="ghost-pick" title="Ghost to compare with">
              <span className="sw ghost" />
              <select value={ghostId} onChange={(e) => setGhostId(e.target.value)} aria-label="Ghost">
                <option value="">Off</option>
                {ghostOptions.map((r) => <option key={r.id} value={r.id}>{r.id === "pro:tt4d" ? "Pro" : r.label}</option>)}
              </select>
            </label>
          )}
          <button className={`btn-pill${trails ? " on" : ""}`} aria-pressed={trails} onClick={() => setTrails((v) => !v)}>Trail</button>
          {src && <button className={`btn-pill${pip ? " on" : ""}`} aria-pressed={pip} onClick={() => setPip((v) => !v)}>Video</button>}
        </div>
      </section>

      <aside className="side">
        <div className={`pip${pip ? "" : " off"}`}>
          <VideoPane result={result} clock={clock} src={src} />
        </div>
        {item && (
          <div className="gauges">
            {item.metrics.filter((m) => m.target_lo != null || m.target_hi != null).slice(0, 3).map((m) => (
              <MetricGauge key={m.metric} item={item} index={item.metrics.indexOf(m)} stroke={stroke} big />
            ))}
          </div>
        )}
      </aside>

      <PhaseBar result={result} clock={clock} stroke={stroke} onPhase={(k) => { setWhole(false); setSkip(false); setSelected(stroke.id); goPhase(stroke, k); }} />

      <nav className="rail" aria-label="Strokes">
        <button className="btn-pill" onClick={() => step(-1)} aria-label="Previous stroke">‹</button>
        <div className="rail-dots">
          {result.strokes.map((s) => (
            <button key={s.id} className={`dot ${strokeState(item, s)}${s.id === stroke.id ? " on" : ""}${s.id === best ? " best" : ""}`}
              onClick={() => pick(s.id)} title={`Stroke ${s.id}${s.id === best ? " · best" : ""}`} aria-label={`Stroke ${s.id}`} aria-current={s.id === stroke.id} />
          ))}
        </div>
        <button className="btn-pill" onClick={() => step(1)} aria-label="Next stroke">›</button>
      </nav>

      {rallies.length > 0 && (
        <RallyBar clock={clock} rallies={rallies} duration={duration} skip={skip} whole={whole} onSeek={playClip} onSkip={toggleSkip} />
      )}
    </div>
  );
}

function PhaseBar({ result, clock, stroke, onPhase }: { result: Result; clock: Clock; stroke: Stroke; onPhase: (k: string) => void }) {
  useClock(clock);
  const { fps, n_frames, duration_s } = result.video;
  const times = result.frames.t;
  const [a, b] = strokeLoopWindow(stroke, fps, times, duration_s);
  const pct = (t: number) => Math.min(100, Math.max(0, ((t - a) / (b - a || 1)) * 100));
  const phases = phaseFrames(stroke, n_frames).map((p) => ({ ...p, t: frameToTime(p.frame, fps, times) }));
  return (
    <div className="phasebar">
      <button className="play" onClick={() => clock.toggle()} aria-label={clock.playing ? "Pause" : "Play"}>{clock.playing ? "❚❚" : "▶"}</button>
      <div className="scrubber">
        <input type="range" min={a} max={b} step={0.001} value={Math.min(b, Math.max(a, clock.time))} aria-label="Scrub through the stroke"
          onChange={(e) => { clock.pause(); clock.seek(Number(e.target.value)); }} />
        <div className="scrub-track"><span className="scrub-fill" style={{ width: `${pct(clock.time)}%` }} /></div>
        {phases.map((p) => (
          <button key={p.key} className={`mark m-${p.key}`} style={{ left: `${pct(p.t)}%` }} onClick={() => onPhase(p.key)}>
            <span>{PHASE_SHORT[p.key]}</span>
            {p.key === "contact" && stroke.contact_source === "sound" && <SoundMark confidence={stroke.contact_confidence} />}
          </button>
        ))}
        <span className="thumb" style={{ left: `${pct(clock.time)}%` }} />
      </div>
      <button className="btn-pill rate" onClick={() => clock.setRate(RATES[(RATES.indexOf(clock.rate) + 1) % RATES.length])} title="Playback speed">{clock.rate}×</button>
    </div>
  );
}

/** The contact time came from the ball click; faint when the click was a weak one. */
function SoundMark({ confidence = 1 }: { confidence?: number }) {
  return (
    <svg className="sound-mark" viewBox="0 0 14 10" role="img" aria-label="Contact timed from sound" style={{ opacity: confidence < 0.5 ? 0.45 : 1 }}>
      <title>Contact timed from sound</title>
      <path d="M1 4v2M4 2v6M7 0v10M10 2.5v5M13 4v2" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}
