import { useRef } from "react";
import type { Result, Stroke } from "../types";
import { useClock, type Clock } from "../util/clock";
import { frameToTime, timeToFrame } from "../util/logic";

export const TYPE_COLORS: Record<string, string> = { forehand: "#14b8a6", backhand: "#8b5cf6", unknown: "#94a3b8" };
export const typeColor = (t: string) => TYPE_COLORS[t] ?? TYPE_COLORS.unknown;

const fmtTime = (t: number) => {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
};

export function Transport({ result, clock, loopOn, setLoopOn }: { result: Result; clock: Clock; loopOn: boolean; setLoopOn: (b: boolean) => void }) {
  useClock(clock);
  const { fps, n_frames } = result.video;
  const f = timeToFrame(clock.time, fps, n_frames, result.frames.t);
  const step = (d: number) => {
    clock.pause();
    const nf = Math.min(n_frames - 1, Math.max(0, f + d));
    clock.seek(frameToTime(nf, fps, result.frames.t));
  };
  return (
    <div className="transport">
      <button className="btn icon" onClick={() => step(-1)} title="Previous frame (,)" aria-label="Previous frame">⏮</button>
      <button className="btn icon primary" onClick={() => clock.toggle()} title="Play / pause (space)" aria-label={clock.playing ? "Pause" : "Play"}>
        {clock.playing ? "❚❚" : "▶"}
      </button>
      <button className="btn icon" onClick={() => step(1)} title="Next frame (.)" aria-label="Next frame">⏭</button>
      <div className="seg small-seg" role="radiogroup" aria-label="Playback speed">
        {[0.25, 0.5, 1].map((r) => (
          <button key={r} role="radio" aria-checked={clock.rate === r} className={clock.rate === r ? "on" : ""} onClick={() => clock.setRate(r)}>
            {r}×
          </button>
        ))}
      </div>
      <label className="check small" title="Loop the selected stroke">
        <input type="checkbox" checked={loopOn} onChange={(e) => setLoopOn(e.target.checked)} /> loop stroke
      </label>
      <span className="timecode mono">
        {fmtTime(clock.time)} · frame {f + 1}/{n_frames}
      </span>
    </div>
  );
}

export function Timeline({ result, clock, selected, onSelect }: { result: Result; clock: Clock; selected: number | null; onSelect: (s: Stroke) => void }) {
  useClock(clock);
  const bar = useRef<HTMLDivElement>(null);
  const { fps, duration_s } = result.video;
  const T = duration_s || result.frames.t[result.frames.t.length - 1] || 1;
  const pct = (f: number) => `${(frameToTime(f, fps, result.frames.t) / T) * 100}%`;
  const seekAt = (clientX: number) => {
    const r = bar.current!.getBoundingClientRect();
    clock.seek(((clientX - r.left) / r.width) * T);
  };
  // invalid ranges
  const gaps: [number, number][] = [];
  result.frames.valid.forEach((v, i) => {
    if (!v) {
      const g = gaps[gaps.length - 1];
      if (g && g[1] === i - 1) g[1] = i; else gaps.push([i, i]);
    }
  });
  return (
    <div className="timeline">
      <div
        ref={bar}
        className="tl-bar"
        onPointerDown={(e) => {
          if ((e.target as HTMLElement).closest(".tl-stroke")) return;
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
          seekAt(e.clientX);
        }}
        onPointerMove={(e) => { if (e.buttons === 1 && (e.currentTarget as HTMLElement).hasPointerCapture(e.pointerId)) seekAt(e.clientX); }}
      >
        {gaps.map(([a, b]) => (
          <div key={a} className="tl-gap" style={{ left: pct(a), width: `calc(${pct(b + 1)} - ${pct(a)})` }} title="not tracked" />
        ))}
        {result.strokes.map((s) => (
          <button
            key={s.id}
            className={`tl-stroke${selected === s.id ? " sel" : ""}`}
            style={{ left: pct(s.frames.start), width: `calc(${pct(s.frames.end)} - ${pct(s.frames.start)})`, background: typeColor(s.type) }}
            onClick={() => onSelect(s)}
            title={`#${s.id} ${s.type}`}
          >
            <span className="tl-mark bs" style={{ left: `${((s.frames.backswing_end - s.frames.start) / Math.max(1, s.frames.end - s.frames.start)) * 100}%` }} />
            <span className="tl-mark ct" style={{ left: `${((s.frames.contact - s.frames.start) / Math.max(1, s.frames.end - s.frames.start)) * 100}%` }} />
            <span className="tl-label">{s.id}</span>
          </button>
        ))}
        <div className="tl-cursor" style={{ left: `${(clock.time / T) * 100}%` }} />
      </div>
      <div className="tl-legend small muted">
        {Object.entries(TYPE_COLORS).map(([k, c]) => (
          <span key={k}><i style={{ background: c }} />{k}</span>
        ))}
        <span><i className="mk bs" />backswing end</span>
        <span><i className="mk ct" />contact</span>
        <span><i className="mk gap" />not tracked</span>
      </div>
    </div>
  );
}
