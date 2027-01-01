import { useState } from "react";
import type { Result } from "../types";
import { countsByType, fmtNum, keyFindings, mainType, metricValues, plural, speedStats, strokesOfType, type Finding } from "../util/insights";
import { mean, sd } from "../util/logic";
import { typeColor } from "./Timeline";
import { TopTips } from "./coach";

export const typeNoun = (type: string, n: number) => plural(n, type === "unknown" ? "stroke" : type).replace(/^\d+ /, "");

const ICON: Record<Finding["kind"], string> = { good: "✓", info: "i", watch: "!" };

export function SummaryHero({ result, onPick, quality, coachHref, jobId }: { result: Result; onPick: (strokeId: number) => void; quality: React.ReactNode; coachHref?: string; jobId?: string }) {
  const type = mainType(result);
  const strokes = strokesOfType(result, type);
  const counts = countsByType(result);
  const speeds = speedStats(result, strokes);
  const findings = keyFindings(result);
  const [more, setMore] = useState(false);
  const main = counts.find((c) => c.type === type);
  const rest = counts.filter((c) => c.type !== type);

  if (!result.strokes.length) {
    return (
      <section className="hero card">
        <h2 className="hero-title">No swings detected</h2>
        <p className="muted">We tracked your body but did not find any strokes. Make sure the clip shows you hitting the ball, side-on or at 45°, with the whole body in view.</p>
        {quality}
      </section>
    );
  }

  const tiles: { label: string; value: string; sub: string; note?: string; color?: string }[] = [];
  for (const s of speeds) {
    tiles.push({
      label: `${s.label}${s.experimental ? " · experimental" : ""}`,
      value: fmtNum(s.mean, s.unit),
      sub: `avg of ${s.n}${s.n > 1 ? ` · ±${fmtNum(s.sd, s.unit)} between strokes` : ""}`,
      note: s.unc != null ? `Each stroke is measured to about ±${fmtNum(s.unc, s.unit)}.${s.key === "peak_racket_speed" ? " Racket speed comes from tracking the blade's colour and is still being validated." : " Hand (knuckle) speed, not racket speed."}` : undefined,
      color: s.key === "peak_racket_speed" ? "#ec4899" : "#f97316",
    });
  }
  const extra = (key: string, label: string) => {
    const v = metricValues(strokes, key);
    if (v.length < 2) return;
    const unit = strokes.find((s) => s.metrics[key])!.metrics[key].unit;
    const uncs = v.map((x) => x.unc).filter((u): u is number => u != null);
    tiles.push({
      label,
      value: fmtNum(mean(v.map((x) => x.v)), unit),
      sub: `±${fmtNum(sd(v.map((x) => x.v)), unit)} between strokes`,
      note: uncs.length ? `Measured to about ±${fmtNum(mean(uncs), unit)} per stroke.` : undefined,
    });
  };
  extra("contact_in_front", "Contact in front of hips");
  if (tiles.length < 4) extra("trunk_rotation", "Shoulder turn (forward swing)");

  return (
    <section className="hero card" aria-label="Summary">
      <div className="hero-head">
        <div>
          <h2 className="hero-title">
            {main ? <><span className="hero-n" style={{ color: typeColor(main.type) }}>{main.n}</span> {typeNoun(main.type, main.n)} analysed</> : "Strokes analysed"}
          </h2>
          {rest.length > 0 && <div className="muted small">plus {rest.map((c) => `${c.n} ${c.type === "unknown" ? "unclassified" : c.type}`).join(", ")} · figures below are for the {type === "unknown" ? "strokes" : `${type}s`}</div>}
        </div>
        {quality}
      </div>
      <div className="tiles">
        {tiles.slice(0, 4).map((t) => (
          <div key={t.label} className="tile" title={t.note}>
            <div className="tile-label">{t.color && <i style={{ background: t.color }} />}{t.label}</div>
            <div className="tile-value mono">{t.value}</div>
            <div className="tile-sub">{t.sub}</div>
          </div>
        ))}
      </div>
      {findings.length > 0 && (
        <div className="findings">
          <h3>What stands out</h3>
          <ul>
            {findings.slice(0, more ? 6 : 3).map((f) => (
              <li key={f.id} className={`finding f-${f.kind}`}>
                <span className="f-icon" aria-hidden>{ICON[f.kind]}</span>
                <div>
                  <div className="f-title">{f.title}</div>
                  <div className="f-detail">{f.detail}</div>
                  {f.strokeIds && (
                    <div className="row gap wrap f-actions">
                      {f.strokeIds.map((id) => <button key={id} className="btn tiny" onClick={() => onPick(id)}>▶ watch #{id}</button>)}
                    </div>
                  )}
                </div>
              </li>
            ))}
          </ul>
          {findings.length > 3 && <button className="linklike small more-btn" onClick={() => setMore((m) => !m)}>{more ? "Show fewer" : `Show ${findings.length - 3} more`}</button>}
        </div>
      )}
      {jobId && (
        <div className="top-tips-wrap">
          <h3>What to work on</h3>
          <TopTips result={result} jobId={jobId} onJump={onPick} max={3} onMore={coachHref ? () => { location.hash = coachHref; } : undefined} />
        </div>
      )}
      {coachHref && !jobId && (
        <a className="coach-cta" href={coachHref}>
          <span><b>Coaching tips &amp; comparison</b> <span className="muted">— how your numbers compare with published studies of advanced players or any reference video, and what to work on.</span></span>
          <span aria-hidden>→</span>
        </a>
      )}
      <p className="honest small muted">
        Single-camera estimate: depth is inferred, so every number has a ± (hover a tile). Speeds are provisional. Sizes are scaled from your height ({result.subject.height_m.toFixed(2)} m).
      </p>
    </section>
  );
}
