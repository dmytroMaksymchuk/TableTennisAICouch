// Ball into / out of the racket: a glyph and a speed. Experimental, drawn only when present.
import type { Stroke, StrokeBallSide } from "../types";
import { ballSpeedsIn, median, shownSpin, strokeBall } from "../util/ball";

/** Ball arrow towards the racket ("in") or away from it ("out"). */
export function BallArrow({ side }: { side: "in" | "out" }) {
  return (
    <svg className={`ball-arrow b-${side}`} viewBox="0 0 30 16" aria-hidden>
      {side === "in" ? (
        <>
          <circle cx="4" cy="8" r="3" fill="currentColor" />
          <path d="M9 8h11M16 4l4 4-4 4" stroke="currentColor" strokeWidth="2" fill="none" strokeLinecap="round" strokeLinejoin="round" />
          <rect x="24" y="1" width="4" height="14" rx="2" fill="#d8404a" />
        </>
      ) : (
        <>
          <rect x="2" y="1" width="4" height="14" rx="2" fill="#d8404a" />
          <path d="M9 8h11M16 4l4 4-4 4" stroke="currentColor" strokeWidth="2" fill="none" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="26" cy="8" r="3" fill="currentColor" />
        </>
      )}
    </svg>
  );
}

/** Ball spin as a turning arrow: topspin turns forward (clockwise with the ball flying right), backspin back. */
export function SpinGlyph({ spin }: { spin: "topspin" | "backspin" }) {
  const top = spin === "topspin";
  return (
    <svg className="spin-glyph" viewBox="0 0 16 16" role="img" aria-label={spin}>
      <title>{spin}</title>
      <g transform={top ? undefined : "translate(16 0) scale(-1 1)"}>
        <path d="M8 2.5a5.5 5.5 0 1 1-5.2 3.7" stroke="currentColor" strokeWidth="1.8" fill="none" strokeLinecap="round" />
        <path d="M8 0l3 2.6L8 5z" fill="currentColor" />
      </g>
    </svg>
  );
}

function Chip({ side, b }: { side: "in" | "out"; b: StrokeBallSide }) {
  const spin = shownSpin(b.spin);
  const title = `Ball ${side === "in" ? "coming in" : "going out"} ${b.speed.toFixed(1)} m/s${spin ? ` · ${spin}` : ""} (experimental)`;
  return (
    <span className={`ball-chip b-${side}`} title={title} aria-label={title}>
      <BallArrow side={side} />
      <b>{b.speed.toFixed(1)}</b><i>m/s</i>
      {spin && <SpinGlyph spin={spin} />}
    </span>
  );
}

/** In / out chips for one stroke; nothing when the ball was not tracked. */
export function BallChips({ stroke }: { stroke: Stroke }) {
  const b = strokeBall(stroke);
  if (!b.in && !b.out) return null;
  return (
    <div className="ball-chips">
      {b.in && <Chip side="in" b={b.in} />}
      {b.out && <Chip side="out" b={b.out} />}
    </div>
  );
}

/** Report card: every incoming ball speed as a dot on one axis, median large. Needs 3+ strokes. */
export function BallSpeedCard({ strokes }: { strokes: Stroke[] }) {
  const vals = ballSpeedsIn(strokes);
  if (vals.length < 3) return null;
  const vs = vals.map((x) => x.v);
  const med = median(vs)!;
  const lo = Math.floor(Math.min(...vs) - 1), hi = Math.ceil(Math.max(...vs) + 1);
  const pct = (v: number) => ((v - lo) / (hi - lo || 1)) * 100;
  return (
    <section className="panel chip-card ball-card" title={`Incoming ball speed, ${vals.length} strokes (experimental)`}>
      <span className="kicker"><BallArrow side="in" /> Ball in <em className="exp">exp</em></span>
      <div className="g-head"><span className="g-value">{med.toFixed(1)}<i>m/s</i></span></div>
      <div className="strip" role="img" aria-label={`Incoming ball speeds: ${vs.map((v) => v.toFixed(1)).join(", ")} m/s`}>
        {vals.map((x) => <span key={x.id} className="sdot" style={{ left: `${pct(x.v)}%` }} title={`Stroke ${x.id} · ${x.v.toFixed(1)} m/s`} />)}
        <span className="smed" style={{ left: `${pct(med)}%` }} />
      </div>
      <div className="strip-axis"><span>{lo}</span><span>{hi}</span></div>
    </section>
  );
}
