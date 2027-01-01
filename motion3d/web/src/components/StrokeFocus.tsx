// The selected stroke: key phase snapshots (click to jump), its key numbers vs your average,
// the speed curve zoomed to the stroke, and every metric on demand.
import { useState } from "react";
import type { Result, Stroke } from "../types";
import { useClock, type Clock } from "../util/clock";
import { frameToTime, timeToFrame } from "../util/logic";
import { deltaVsAvg, FOCUS_METRICS, fmtNum, groupMetrics, phaseFrames, rankOf, speedKey, strokesOfType } from "../util/insights";
import { StrokeChart } from "./StrokeChart";
import { FrameThumb } from "./Thumbs";
import { typeColor } from "./Timeline";

export function StrokeFocus({ result, clock, stroke, src, onPrev, onNext }: { result: Result; clock: Clock; stroke: Stroke; src: string | null; onPrev: () => void; onNext: () => void }) {
  const [all, setAll] = useState(false);
  const peers = strokesOfType(result, stroke.type);
  const { fps, n_frames } = result.video;
  const phases = phaseFrames(stroke, n_frames);
  const sk = speedKey(result, peers);
  const rank = sk ? rankOf(stroke, peers, sk) : null;
  const sv = sk ? stroke.metrics[sk] : null;
  const keys = FOCUS_METRICS.filter((k) => stroke.metrics[k] && stroke.metrics[k].value != null && Number.isFinite(stroke.metrics[k].value as number)).slice(0, 6);
  const idx = result.strokes.findIndex((s) => s.id === stroke.id);

  return (
    <section className="focus card" aria-label={`Stroke ${stroke.id}`}>
      <div className="focus-head">
        <button className="btn icon" onClick={onPrev} disabled={idx <= 0} aria-label="Previous stroke" title="Previous stroke ([)">‹</button>
        <div className="focus-title">
          <h2>
            <span style={{ color: typeColor(stroke.type) }}>{stroke.type === "unknown" ? "Unclassified stroke" : cap(stroke.type)}</span> #{stroke.id}
            {stroke.type_confidence < 0.6 && <span className="chip chip-muted" title="The forehand/backhand label is unsure for this stroke">type unsure</span>}
          </h2>
          <div className="muted small">
            {sv && sv.value != null && <>{sv.label.replace(/^Peak /, "")} <b className="mono">{fmtNum(sv.value, sv.unit)}</b>{sv.uncertainty != null && <> ± {fmtNum(sv.uncertainty, sv.unit)}</>}</>}
            {rank && rank.of > 1 && <> · {rank.rank === 1 ? "fastest" : rank.rank === rank.of ? "slowest" : `${ordinal(rank.rank)} fastest`} of {rank.of}</>}
            {" · "}stroke {idx + 1} of {result.strokes.length}
          </div>
        </div>
        <button className="btn icon" onClick={onNext} disabled={idx >= result.strokes.length - 1} aria-label="Next stroke" title="Next stroke (])">›</button>
      </div>

      <div className="focus-body">
      <PhaseRow result={result} clock={clock} phases={phases} src={src} />

      {keys.length > 0 && (
        <div className="kmetrics">
          {keys.map((k) => {
            const m = stroke.metrics[k];
            const d = deltaVsAvg(stroke, peers, k);
            return (
              <div key={k} className="kmetric" title={m.help}>
                <div className="km-label">{m.label}{k === "peak_racket_speed" && <span className="tiny muted"> · exp.</span>}</div>
                <div className="km-value mono">{fmtNum(m.value!, m.unit)}{m.uncertainty != null && <span className="km-unc"> ±{fmtNum(m.uncertainty, m.unit)}</span>}</div>
                {d && (
                  <div className={`km-delta d-${d.sig}`}>
                    {d.sig === "same" ? "≈ your average" : `${d.diff > 0 ? "▲" : "▼"} ${fmtNum(Math.abs(d.diff), m.unit)} vs your avg`}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
      </div>

      <StrokeChart result={result} clock={clock} stroke={stroke} />

      <button className="btn ghost small-btn" onClick={() => setAll((a) => !a)} aria-expanded={all}>{all ? "Hide" : "Show"} all {Object.keys(stroke.metrics).length} measurements</button>
      {all && (
        <div className="allmetrics">
          <p className="small muted">
            Phases: backswing {((stroke.frames.backswing_end - stroke.frames.start) / fps).toFixed(2)} s · forward swing {((phases[2].frame - stroke.frames.backswing_end) / fps).toFixed(2)} s · follow-through {((stroke.frames.end - phases[2].frame) / fps).toFixed(2)} s.
            “± unknown” means we have no accuracy estimate yet.
          </p>
          {groupMetrics(stroke.metrics).map((g) => (
            <div key={g.title} className="mgroup">
              <h4>{g.title}</h4>
              <dl className="metric-list">
                {g.items.map(([k, m]) => {
                  const d = deltaVsAvg(stroke, peers, k);
                  return (
                    <div key={k} className="metric">
                      <dt>{m.label}</dt>
                      <dd>
                        <b className="mono">{fmtNum(m.value!, m.unit)}</b>
                        {m.uncertainty != null ? <span className="muted small"> ± {fmtNum(m.uncertainty, m.unit)}</span> : <span className="chip chip-muted tiny-chip">± unknown</span>}
                        {d && <span className={`km-delta d-${d.sig} inline`}> {d.sig === "same" ? "≈ avg" : `${d.diff > 0 ? "▲" : "▼"} avg ${fmtNum(d.avg, m.unit)}`}</span>}
                      </dd>
                      <p className="help">{m.help}</p>
                    </div>
                  );
                })}
              </dl>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function PhaseRow({ result, clock, phases, src }: { result: Result; clock: Clock; phases: ReturnType<typeof phaseFrames>; src: string | null }) {
  useClock(clock);
  const { fps, n_frames } = result.video;
  const times = result.frames.t;
  const f = timeToFrame(clock.time, fps, n_frames, times);
  const tc = frameToTime(phases[2].frame, fps, times);
  // the phase the playhead is at or just past
  let cur = -1;
  phases.forEach((p, i) => { if (f >= p.frame - 1) cur = i; });
  if (f > phases[3].frame + 2 || f < phases[0].frame - 2) cur = -1;
  return (
    <div className="phases-row" role="group" aria-label="Key moments">
      {phases.map((p, i) => {
        const t = frameToTime(p.frame, fps, times) - tc;
        return (
          <button key={p.key} className={`phase${cur === i ? " on" : ""} ph-${p.key}`} onClick={() => { clock.pause(); clock.seek(frameToTime(p.frame, fps, times)); }} title={`Jump to ${p.label.toLowerCase()} (${i + 1})`}>
            <FrameThumb result={result} src={src} frame={p.frame} alt={p.label} priority />
            <span className="phase-label"><kbd>{i + 1}</kbd> {p.label}</span>
            <span className="phase-t mono">{p.key === "contact" ? "0.00 s" : `${t > 0 ? "+" : "−"}${Math.abs(t).toFixed(2)} s`}</span>
          </button>
        );
      })}
    </div>
  );
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const ordinal = (n: number) => `${n}${n % 10 === 1 && n % 100 !== 11 ? "st" : n % 10 === 2 && n % 100 !== 12 ? "nd" : n % 10 === 3 && n % 100 !== 13 ? "rd" : "th"}`;
