import { useState } from "react";
import type { CoachItem, CoachMetric, CoachType, Coaching, Tip } from "../../types";
import "./coach.css";

const CONF_TEXT: Record<string, string> = {
  high: "high confidence",
  medium: "medium confidence",
  low: "low confidence",
  watch: "within error",
};
const EVIDENCE_TEXT: Record<string, string> = {
  measured: "target from published measurements",
  heuristic: "target is a coaching rule of thumb",
  proxy: "target borrowed from a related sport / quantity",
  reference: "target from the chosen reference",
};

/** Full coaching report for one job (all stroke types). Self-contained: needs only the `coach` object
 * from the comparison endpoint. Falls back to the flat `tips` list for older servers. */
export function CoachView({ coach, tips, onJump, refLabel }: { coach?: Coaching; tips?: Tip[]; onJump: (strokeId: number) => void; refLabel?: string }) {
  const types = coach ? Object.keys(coach.by_type) : [];
  const [type, setType] = useState<string>(coach?.main_type ?? types[0] ?? "");
  if (!coach) return tips ? <LegacyTips tips={tips} onJump={onJump} /> : null;
  const d = coach.by_type[type] ?? coach.by_type[types[0]];
  if (!d) {
    return (
      <section className="co card-inner">
        <h3>Coach's notes</h3>
        <p className="muted">{coach.headline}</p>
      </section>
    );
  }
  return (
    <section className="co">
      <div className="co-head card-inner">
        <div className="row gap center wrap">
          <h3 className="co-h">Coach's notes</h3>
          {types.length > 1 && (
            <div className="seg small-seg">
              {types.map((t) => <button key={t} className={t === type ? "on" : ""} onClick={() => setType(t)}>{t} ({coach.by_type[t].n})</button>)}
            </div>
          )}
        </div>
        <p className="co-headline">{d.headline}</p>
        {d.style.text && <p className="small muted co-line">{d.style.text}</p>}
        {d.speed && <p className="small muted co-line">{d.speed.text}</p>}
        {refLabel && <p className="tiny muted co-line">Targets: built-in published values and coaching rules{refLabel ? `, overridden where "${refLabel}" has its own numbers` : ""}.</p>}
      </div>

      {d.focus.length > 0 && (
        <div className="co-block">
          <h4 className="co-sec">Work on {d.focus.length === 1 ? "this" : `these ${d.focus.length}`}</h4>
          <ol className="co-focus">
            {d.focus.map((it, i) => <FocusCard key={it.id} item={it} rank={i + 1} onJump={onJump} n={d.n} />)}
          </ol>
        </div>
      )}
      {d.focus.length === 0 && (
        <div className="card-inner"><p className="muted">Nothing stands out beyond our measurement error for these strokes. Keep going — and film again at 120 fps for finer detail.</p></div>
      )}

      {d.strengths.length > 0 && (
        <div className="co-block">
          <h4 className="co-sec">Already good</h4>
          <ul className="co-good">
            {d.strengths.map((s) => (
              <li key={s.id}>
                <span className="co-tick" aria-hidden>✓</span>
                <div>
                  <b>{s.title}</b> <span className={`co-conf c-${s.confidence}`}>{CONF_TEXT[s.confidence]}</span>
                  <div className="small muted">{s.why} {s.saw}</div>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      <StrokePicks d={d} onJump={onJump} />

      {(d.also.length > 0 || d.watch.length > 0) && <AlsoList d={d} onJump={onJump} />}

      <details className="co-caveats small muted">
        <summary>How sure are these numbers?</summary>
        <ul>{coach.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
        <p>Confidence compares the gap to the target with our measurement error for that number: we only coach when the gap is bigger than the error; "high" needs a gap over twice the error in most strokes against a measured target.</p>
      </details>
    </section>
  );
}

function FocusCard({ item, rank, onJump, n }: { item: CoachItem; rank: number; onJump: (id: number) => void; n: number }) {
  const [open, setOpen] = useState(true);
  const ids = item.stroke_ids ?? [];
  return (
    <li className={`co-card r-${rank}`}>
      <div className="co-card-head" onClick={() => setOpen((o) => !o)} role="button" aria-expanded={open}>
        <span className="co-rank">{rank}</span>
        <div className="co-title">
          <h4>{item.title}</h4>
          <div className="tiny muted">{item.area_label} · <span className={`co-conf c-${item.confidence}`} title={item.confidence_note}>{CONF_TEXT[item.confidence]}</span></div>
        </div>
        <span className="co-toggle" aria-hidden>{open ? "–" : "+"}</span>
      </div>
      {item.cue && <p className="co-cue">“{item.cue}”</p>}
      {open && (
        <div className="co-body">
          <Field label="What we saw">{item.saw}</Field>
          {item.metrics.filter((m) => m.target_lo != null || m.target_hi != null).slice(0, 3).map((m) => <TargetBar key={m.metric} m={m} />)}
          {item.why && <Field label="Why it matters">{item.why}</Field>}
          {item.fix && <Field label="What to change">{item.fix}</Field>}
          {item.drill && <Field label="Drill">{item.drill}</Field>}
          {item.good && <Field label="What good looks like">{item.good}</Field>}
          <p className="tiny muted co-note">
            {item.confidence_note} {EVIDENCE_TEXT[item.evidence_level] ? `(${EVIDENCE_TEXT[item.evidence_level]}.)` : ""}
            {item.sources.length > 0 && <> Source: {item.sources.join("; ")}.</>}
          </p>
          {ids.length > 0 && ids.length < n && (
            <div className="row gap wrap co-jump">
              <span className="small muted">See it in stroke</span>
              {ids.slice(0, 12).map((id) => <button key={id} className="btn tiny" onClick={() => onJump(id)}>#{id}</button>)}
              {ids.length > 12 && <span className="small muted">+{ids.length - 12} more</span>}
            </div>
          )}
        </div>
      )}
    </li>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="co-field">
      <div className="co-label">{label}</div>
      <div>{children}</div>
    </div>
  );
}

/** You (dot ± error bar) against the target band. */
export function TargetBar({ m }: { m: CoachMetric }) {
  const W = 260, H = 30;
  const vals = [m.you];
  if (m.you_unc != null) vals.push(m.you - m.you_unc, m.you + m.you_unc);
  if (m.target_lo != null) vals.push(m.target_lo);
  if (m.target_hi != null) vals.push(m.target_hi);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.25;
  lo -= pad; hi += pad;
  const x = (v: number) => ((v - lo) / (hi - lo)) * W;
  const bandLo = m.target_lo != null ? x(m.target_lo) : 0;
  const bandHi = m.target_hi != null ? x(m.target_hi) : W;
  const inside = (m.target_lo == null || m.you >= m.target_lo) && (m.target_hi == null || m.you <= m.target_hi);
  const col = inside ? "#14b8a6" : "#f59e0b";
  return (
    <div className="co-bar">
      <div className="tiny muted co-bar-label">{m.label}: <b className="mono">{m.display}{m.display_unc ? ` ± ${m.display_unc}` : ""}</b> · target {m.target_text}</div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" height={H} role="img" aria-label={`${m.label}: you ${m.display}, target ${m.target_text}`}>
        <line x1={0} x2={W} y1={H / 2} y2={H / 2} stroke="rgba(148,163,184,0.3)" />
        <rect x={bandLo} width={Math.max(2, bandHi - bandLo)} y={H / 2 - 8} height={16} rx={4} fill="rgba(20,184,166,0.22)" stroke="rgba(20,184,166,0.5)" />
        {m.you_unc != null && <line x1={x(m.you - m.you_unc)} x2={x(m.you + m.you_unc)} y1={H / 2} y2={H / 2} stroke={col} strokeWidth={3} strokeLinecap="round" />}
        <circle cx={x(m.you)} cy={H / 2} r={6} fill={col} stroke="#0f1720" strokeWidth={1.5} />
      </svg>
    </div>
  );
}

function StrokePicks({ d, onJump }: { d: CoachType; onJump: (id: number) => void }) {
  const { best, worst } = d.strokes;
  if (!best && !worst) return null;
  return (
    <div className="co-block co-picks">
      {best && (
        <div className="co-pick good">
          <div className="co-label">Best stroke</div>
          <button className="btn tiny" onClick={() => onJump(best.id)}>#{best.id} ▶</button>
          <p className="small">{best.why}</p>
        </div>
      )}
      {worst && (
        <div className="co-pick bad">
          <div className="co-label">Weakest stroke</div>
          <button className="btn tiny" onClick={() => onJump(worst.id)}>#{worst.id} ▶</button>
          <p className="small">{worst.why}</p>
        </div>
      )}
    </div>
  );
}

function AlsoList({ d, onJump }: { d: CoachType; onJump: (id: number) => void }) {
  return (
    <details className="co-block co-also">
      <summary><b>Also noticed</b> <span className="small muted">({d.also.length} lower-priority, {d.watch.length} within measurement error)</span></summary>
      <ul>
        {d.also.map((a) => (
          <li key={a.id}>
            <b>{a.title}</b> <span className={`co-conf c-${a.confidence}`}>{CONF_TEXT[a.confidence]}</span>
            <div className="small">{a.saw}</div>
            {a.fix && <div className="small muted">{a.fix} {a.drill ? `Drill: ${a.drill}` : ""}</div>}
            {a.stroke_ids && a.stroke_ids.length > 0 && a.stroke_ids.length < d.n && (
              <div className="row gap wrap">{a.stroke_ids.slice(0, 8).map((id) => <button key={id} className="btn tiny" onClick={() => onJump(id)}>#{id}</button>)}</div>
            )}
          </li>
        ))}
        {d.watch.map((w) => (
          <li key={w.id} className="muted">
            <b>{w.title}</b> <span className="co-conf c-watch">{CONF_TEXT.watch}</span>
            <div className="small">{w.saw}</div>
          </li>
        ))}
      </ul>
    </details>
  );
}

function LegacyTips({ tips, onJump }: { tips: Tip[]; onJump: (id: number) => void }) {
  return (
    <section className="card-inner">
      <h3>Coaching tips</h3>
      {tips.length === 0 && <p className="muted">Nothing stands out against this reference.</p>}
      <ol className="tips">
        {tips.map((t) => (
          <li key={t.id + t.stroke_type} className={`tip p-${t.priority}`}>
            <div className="tip-head"><h4>{t.title}</h4><span className={`chip conf conf-${t.confidence}`}>confidence: {t.confidence}</span></div>
            <p>{t.message}</p>
            <p className="why"><b>Why:</b> {t.reason}</p>
            <p className="evidence mono small">{t.evidence}</p>
            {t.drill && <p className="drill small"><b>Drill:</b> {t.drill}</p>}
            <div className="row gap wrap">{t.stroke_ids.slice(0, 10).map((id) => <button key={id} className="btn tiny" onClick={() => onJump(id)}>#{id}</button>)}</div>
          </li>
        ))}
      </ol>
    </section>
  );
}
