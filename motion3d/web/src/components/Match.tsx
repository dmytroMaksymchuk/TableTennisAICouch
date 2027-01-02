// The whole session at a glance: play vs dead time, rallies, strokes per rally, and a top-down table.
import { useMemo } from "react";
import type { Result } from "../types";
import { fmtDuration, matchTime, tableDots, tableView, type TableDots } from "../util/ball";
import { frameToTime } from "../util/logic";
import { jobHref } from "../util/router";

const replay = (id: string, s?: number) => jobHref(id, "replay") + (s != null ? `?s=${s}` : "");
const TYPE_SHORT: Record<string, string> = { forehand: "FH", backhand: "BH", unknown: "?" };

export function Match({ jobId, result }: { jobId: string; result: Result }) {
  const mt = useMemo(() => matchTime(result), [result]);
  const dots = useMemo(() => tableDots(result), [result]);
  const hasRallies = mt.rallies.length > 0;
  const pct = (t: number) => `${Math.min(100, Math.max(0, (t / (mt.duration || 1)) * 100))}%`;
  const tOf = (f: number) => frameToTime(Math.round(f), result.video.fps, result.frames.t);
  const maxN = Math.max(1, ...mt.rallies.map((r) => r.strokes.length));

  return (
    <div className="match">
      <section className="panel m-time">
        <div className="m-nums">
          {hasRallies ? (
            <>
              <div className="m-num m-play"><b>{fmtDuration(mt.active)}</b><span>play</span></div>
              <div className="m-num m-dead"><b>{fmtDuration(mt.dead)}</b><span>dead</span></div>
              <div className="m-num"><b>{mt.rallies.length}</b><span>{mt.rallies.length === 1 ? "rally" : "rallies"}</span></div>
            </>
          ) : (
            <div className="m-num"><b>{fmtDuration(mt.duration)}</b><span>clip</span></div>
          )}
          <div className="m-num"><b>{result.strokes.length}</b><span>strokes</span></div>
        </div>
        <div className="m-line" role="img" aria-label={hasRallies ? `${mt.rallies.length} rallies, ${fmtDuration(mt.active)} play, ${fmtDuration(mt.dead)} dead time` : "Strokes over the clip"}>
          {mt.rallies.map((r, i) => (
            <a key={i} className="m-rally" style={{ left: pct(r.start), width: pct(r.end - r.start) }} href={replay(jobId, r.strokes[0])}
              title={`Rally ${i + 1} · ${r.strokes.length} strokes · ${fmtDuration(r.end - r.start)}`} aria-label={`Rally ${i + 1}`} />
          ))}
          {result.strokes.map((s) => (
            <a key={s.id} className={`m-tick t-${s.type}`} style={{ left: pct(tOf(s.ball_contact_frame ?? s.frames.contact)) }} href={replay(jobId, s.id)}
              title={`Stroke ${s.id} · ${s.type}`} aria-label={`Stroke ${s.id}`} />
          ))}
        </div>
        <div className="m-axis"><span>0:00</span><span>{fmtDuration(mt.duration)}</span></div>
      </section>

      {dots.mode !== "none" && (
        <section className={`panel m-table${hasRallies ? "" : " wide"}`}>
          <TopTable dots={dots} jobId={jobId} />
        </section>
      )}

      {hasRallies && (
        <section className={`panel m-per${dots.mode === "none" ? " wide" : ""}`}>
          <span className="kicker">Strokes / rally</span>
          <div className="m-bars">
            {mt.rallies.map((r, i) => (
              <a key={i} className="m-bar" href={replay(jobId, r.strokes[0])} title={`Rally ${i + 1} · ${r.strokes.length} strokes (${r.n_hits} hits both sides)`}>
                <b>{r.strokes.length}</b>
                <span style={{ height: `calc(${Math.max(0.04, r.strokes.length / maxN).toFixed(3)} * (100% - 60px))` }} />
                <i>{i + 1}</i>
              </a>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

const L = 2.74, W = 1.525;

/** Top-down table, near end on the left, camera side at the bottom. 100 px per metre. */
function TopTable({ dots, jobId }: { dots: TableDots; jobId: string }) {
  const player = dots.mode === "player";
  const { x0, x1, y0, y1 } = tableView(dots);
  const X = (x: number) => (x - x0) * 100, Y = (y: number) => (y1 - y) * 100;
  const kinds = [...new Set(dots.dots.map((d) => d.kind))];
  return (
    <>
      <div className="m-table-head">
        <span className="kicker">{player ? "Where you stood" : "Ball landings"}</span>
        {dots.mode === "landings" && <em className="exp">exp</em>}
        <span className="m-legend">
          {kinds.map((k) => <span key={k}><i className={`k-${k}`} />{player ? TYPE_SHORT[k] ?? k : k}</span>)}
        </span>
      </div>
      <svg className="m-svg" viewBox={`0 0 ${(x1 - x0) * 100} ${(y1 - y0) * 100}`} role="img"
        aria-label={player ? `Top view: where you stood at ${dots.dots.length} contacts` : `Top view: ${dots.dots.length} ball landings`}>
        {player && <rect className="m-floor" x={X(x0)} y={0} width={X(0)} height={(y1 - y0) * 100} />}
        <rect className="m-top" x={X(0)} y={Y(W)} width={L * 100} height={W * 100} rx={2} />
        <line className="m-mid" x1={X(0)} y1={Y(W / 2)} x2={X(L)} y2={Y(W / 2)} />
        <line className="m-net" x1={X(L / 2)} y1={Y(W) - 8} x2={X(L / 2)} y2={Y(0) + 8} />
        {dots.dots.map((d, i) => {
          const c = <circle key={i} className={`m-dot k-${d.kind}`} cx={X(d.x)} cy={Y(d.y)} r={player ? 7 : 5.5}><title>{d.id != null ? `Stroke ${d.id}` : d.kind}</title></circle>;
          return d.id != null ? <a key={i} href={replay(jobId, d.id)}>{c}</a> : c;
        })}
      </svg>
    </>
  );
}
