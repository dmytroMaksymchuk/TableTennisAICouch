// One verdict, one picture, one cue.
import { useEffect, useMemo, useState } from "react";
import type { CoachItem, Comparison, Result, Stroke } from "../types";
import { Clock } from "../util/clock";
import type { RefMotion } from "../util/ghost";
import { mainType, speedKey, strokeLoopWindow } from "../util/insights";
import { jobHref } from "../util/router";
import { shortTitle } from "../util/tips";
import { coachType, exampleStroke, MetricGauge, Refilm, useGhost } from "./common";
import { BallSpeedCard } from "./BallChips";
import { Gauge } from "./Gauge";
import { Scene3D } from "./Scene3D";

const replayHref = (id: string, s?: number | null, tip?: string) => {
  const q = [s != null ? `s=${s}` : "", tip ? `tip=${tip}` : ""].filter(Boolean).join("&");
  return jobHref(id, "replay") + (q ? `?${q}` : "");
};

export function Report({ jobId, result, cmp, cmpError, motion }: { jobId: string; result: Result; cmp: Comparison | null; cmpError: string | null; motion: RefMotion | null }) {
  const ct = coachType(cmp);
  const blocked = cmp?.coach?.blocked;
  const focus = blocked ? undefined : ct?.d.focus[0];
  const next = blocked ? undefined : ct?.d.focus[1];
  const type = ct?.type ?? mainType(result);
  const stroke = useMemo(() => exampleStroke(result, focus, type), [result, focus, type]);
  const ghost = useGhost(result, motion, stroke);
  const [sheet, setSheet] = useState<CoachItem | null>(null);
  const loading = !cmp && !cmpError;

  if (!result.strokes.length) {
    return <div className="report"><section className="panel focus"><Refilm reason="No strokes were found in this video" /></section></div>;
  }

  return (
    <div className="report">
      <section className="panel focus">
        {blocked ? (
          <Refilm reason={blocked} />
        ) : focus ? (
          <>
            <span className="kicker">Your focus</span>
            <h1>{shortTitle(focus)}</h1>
            {focus.area === "rotation" && focus.id.startsWith("chain") && (
              <ol className="chain" aria-label="Order: hips, then shoulders, then arm">
                <li>hips</li><li className="on">shoulders</li><li>arm</li>
              </ol>
            )}
            <div className="focus-gauge">
              <MetricGauge item={focus} index={0} big />
            </div>
            <Count item={focus} strokes={result.strokes.filter((s) => s.type === type)} jobId={jobId} />
            <button className="info-btn" onClick={() => setSheet(focus)} aria-label="Why, and how to practise">i</button>
          </>
        ) : (
          <>
            <span className="kicker">Your focus</span>
            <h1>{loading ? "…" : cmpError ? "No coaching" : "Nothing stands out"}</h1>
          </>
        )}
      </section>

      <section className="panel clip">
        <LoopClip result={result} stroke={stroke} area={focus?.area ?? null} ghost={ghost} />
        <a className="btn-pill watch" href={replayHref(jobId, stroke?.id, focus?.area)}>▶ Watch</a>
        <div className="legend"><span className="sw you" />you{ghost && <><span className="sw ghost" />pro</>}</div>
      </section>

      <div className="chips">
      {!blocked && next && (
        <button className="panel chip-card next" onClick={() => setSheet(next)}>
          <span className="kicker">Next</span>
          <h3>{shortTitle(next)}</h3>
          <MetricGauge item={next} index={0} label="" />
        </button>
      )}
      {!blocked && ct && ct.d.strengths.length > 0 && (
        <section className="panel chip-card good">
          <span className="kicker">Good</span>
          <ul>
            {ct.d.strengths.slice(0, 3).map((s) => (
              <li key={s.id}><button onClick={() => setSheet(s)}>✓ {shortTitle(s)}</button></li>
            ))}
          </ul>
        </section>
      )}
      {!blocked && <SpeedCard cmp={cmp} />}
      <BallSpeedCard strokes={result.strokes} />
      </div>
      <StrokeBars jobId={jobId} result={result} best={ct?.d.strokes.best?.id} type={type} tip={focus?.area} />

      {sheet && <Sheet item={sheet} onClose={() => setSheet(null)} />}
    </div>
  );
}

function LoopClip({ result, stroke, area, ghost }: { result: Result; stroke: Stroke | null; area: string | null; ghost: ReturnType<typeof useGhost> }) {
  const clock = useMemo(() => new Clock(result.video.duration_s || result.frames.t[result.frames.t.length - 1] || 0), [result]);
  useEffect(() => () => clock.dispose(), [clock]);
  useEffect(() => {
    if (!stroke) return;
    const w = strokeLoopWindow(stroke, result.video.fps, result.frames.t, clock.duration, 0.1);
    clock.setRate(0.35);
    clock.setLoop(w);
    clock.seek(w[0]);
    clock.play();
    return () => clock.pause();
  }, [clock, result, stroke]);
  return (
    <div className="clip-stage" onClick={() => clock.toggle()} title="Tap to pause">
      <Scene3D result={result} clock={clock} stroke={stroke} area={area} ghost={ghost} label="Looping 3D view of one of your strokes" />
    </div>
  );
}

function Count({ item, strokes, jobId }: { item: CoachItem; strokes: Stroke[]; jobId: string }) {
  const ids = new Set(item.stroke_ids ?? []);
  const hit = strokes.filter((s) => ids.has(s.id)).length;
  if (!hit) return null;
  return (
    <div className="count" title={`Seen in ${hit} of ${strokes.length} strokes`}>
      <b>{hit}<i>/{strokes.length}</i></b>
      <div className="dots">
        {strokes.map((s) => (
          <a key={s.id} href={replayHref(jobId, s.id, item.area)} className={ids.has(s.id) ? "dot fix" : "dot good"} aria-label={`Stroke ${s.id}: ${ids.has(s.id) ? "needs work" : "good"}`} />
        ))}
      </div>
    </div>
  );
}

function SpeedCard({ cmp }: { cmp: Comparison | null }) {
  const ct = coachType(cmp);
  const sp = ct?.d.speed;
  const row = cmp && ct ? cmp.by_type[ct.type]?.find((r) => r.metric === "peak_racket_speed") : undefined;
  if (!sp) return null;
  const range: [number, number] | null = row ? (row.ref_sd != null ? [row.ref_mean - row.ref_sd, row.ref_mean + row.ref_sd] : row.ref_range) : null;
  return (
    <section className="panel chip-card speed">
      <span className="kicker">Racket speed</span>
      <Gauge big value={sp.racket_speed} unc={sp.unc} unit="m/s" lo={range ? range[0] : null} hi={null}
        targetText={range ? `pro ${range[0].toFixed(0)} to ${range[1].toFixed(0)} m/s` : undefined} />
      {range && <span className="g-foot">pro {range[0].toFixed(0)}+</span>}
    </section>
  );
}

function StrokeBars({ jobId, result, best, type, tip }: { jobId: string; result: Result; best?: number; type: string | null; tip?: string }) {
  const key = speedKey(result);
  const vals = result.strokes.map((s) => (key ? s.metrics[key]?.value ?? null : null));
  const max = Math.max(1e-6, ...vals.map((v) => v ?? 0));
  return (
    <section className="panel bars-card">
      <span className="kicker">{result.strokes.length} strokes · speed</span>
      <div className="bars">
        {result.strokes.map((s, i) => (
          <a key={s.id} href={replayHref(jobId, s.id, tip)} className={`bar${s.id === best ? " best" : ""}${type && s.type !== type ? " other" : ""}`}
            style={{ height: `${Math.max(8, ((vals[i] ?? 0) / max) * 100)}%` }}
            title={`Stroke ${s.id}${vals[i] != null ? ` · ${vals[i]!.toFixed(1)} m/s` : ""}${s.id === best ? " · best" : ""}`}
            aria-label={`Replay stroke ${s.id}`} />
        ))}
      </div>
    </section>
  );
}

/** Details behind the "i": the only place with sentences. */
export function Sheet({ item, onClose }: { item: CoachItem; onClose: () => void }) {
  useEffect(() => {
    const on = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [onClose]);
  const rows: [string, string | undefined][] = [
    ["Saw", item.saw], ["Why", item.why], ["Do", item.fix], ["Drill", item.drill], ["Feel", item.cue], ["Goal", item.good], ["Sure?", item.confidence_note],
  ];
  return (
    <div className="sheet-back" onClick={onClose}>
      <div className="sheet" role="dialog" aria-modal="true" aria-label={item.title} onClick={(e) => e.stopPropagation()}>
        <button className="btn-pill close" onClick={onClose} autoFocus aria-label="Close">✕</button>
        <h2>{shortTitle(item)}</h2>
        {item.metrics.map((m, i) => (m.target_lo != null || m.target_hi != null) && <MetricGauge key={m.metric} item={item} index={i} />)}
        <dl>
          {rows.filter(([, v]) => v).map(([k, v]) => (
            <div key={k}><dt>{k}</dt><dd>{v}</dd></div>
          ))}
        </dl>
        {item.sources.length > 0 && <p className="src">{item.sources.join("; ")}</p>}
      </div>
    </div>
  );
}
