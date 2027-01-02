import { useState } from "react";
import type { Quality, Result, Stroke, Summary } from "../types";
import { fmtMetric } from "../util/logic";

const TYPE_COLORS: Record<string, string> = { forehand: "#2dd4bf", backhand: "#a78bfa", unknown: "#94a3b8" };
const typeColor = (t: string) => TYPE_COLORS[t] ?? TYPE_COLORS.unknown;

const PREFERRED = ["peak_hand_speed", "peak_racket_speed", "trunk_rotation", "elbow_angle_contact", "max_x_factor", "elbow_contact", "hand_speed_contact"];

export function keyMetrics(strokes: Stroke[], n = 3): string[] {
  const all = new Set<string>();
  strokes.forEach((s) => Object.keys(s.metrics).forEach((k) => all.add(k)));
  const pick = PREFERRED.filter((k) => all.has(k));
  for (const k of all) if (!pick.includes(k)) pick.push(k);
  return pick.slice(0, n);
}

export function TypeChip({ type, conf }: { type: string; conf?: number }) {
  return (
    <span className="type-chip" style={{ background: typeColor(type) }} title={conf != null ? `type confidence ${(conf * 100).toFixed(0)}%` : undefined}>
      {type}{conf != null && conf < 0.6 ? "?" : ""}
    </span>
  );
}

export function StrokeTable({ strokes, selected, onSelect }: { strokes: Stroke[]; selected: number | null; onSelect: (s: Stroke) => void }) {
  if (!strokes.length) return <p className="muted">No strokes were detected in this video.</p>;
  const keys = keyMetrics(strokes);
  const first = strokes[0];
  return (
    <div className="table-wrap">
      <table className="tbl strokes-tbl">
        <thead>
          <tr>
            <th>#</th>
            <th>Type</th>
            {keys.map((k) => (
              <th key={k} title={first.metrics[k]?.help}>{first.metrics[k]?.label ?? k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {strokes.map((s) => (
            <tr key={s.id} className={selected === s.id ? "sel" : ""} onClick={() => onSelect(s)} tabIndex={0} onKeyDown={(e) => { if (e.key === "Enter") onSelect(s); }}>
              <td className="mono">{s.id}</td>
              <td><TypeChip type={s.type} conf={s.type_confidence} /></td>
              {keys.map((k) => {
                const m = s.metrics[k];
                return <td key={k} className="num">{m ? fmtMetric(m.value, m.unit, m.uncertainty) : "—"}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function StrokeDetail({ stroke, fps }: { stroke: Stroke | null; fps: number }) {
  if (!stroke) return <div className="card-inner muted">Select a stroke in the timeline or the table to see all its metrics.</div>;
  const f = stroke.frames;
  return (
    <div className="card-inner stroke-detail">
      <div className="row gap center">
        <h3>Stroke #{stroke.id}</h3>
        <TypeChip type={stroke.type} />
        <span className="muted small">type confidence {(stroke.type_confidence * 100).toFixed(0)}%</span>
      </div>
      <div className="phases small">
        <span>backswing {((f.backswing_end - f.start) / fps).toFixed(2)} s</span>
        <span>forward to contact {((f.contact - f.backswing_end) / fps).toFixed(2)} s</span>
        <span>follow-through {((f.end - f.contact) / fps).toFixed(2)} s</span>
      </div>
      <dl className="metric-list">
        {Object.entries(stroke.metrics).map(([k, m]) => (
          <div key={k} className="metric">
            <dt>{m.label}</dt>
            <dd>
              <b className="mono">{fmtMetric(m.value, m.unit, m.uncertainty)}</b>
              {m.uncertainty == null && <span className="chip chip-muted tiny-chip" title="No accuracy estimate for this metric">± unknown</span>}
            </dd>
            <p className="help">{m.help}</p>
          </div>
        ))}
      </dl>
    </div>
  );
}

export function SummaryPanel({ summary }: { summary: Summary }) {
  const types = Object.entries(summary.by_type);
  if (!types.length) return <p className="muted">No strokes to summarise.</p>;
  return (
    <div className="summary">
      <p className="muted small">{summary.n_strokes} strokes. CV = sd / mean: lower is more consistent (under 10% is very repeatable).</p>
      <div className="summary-grid">
        {types.map(([type, info]) => (
          <div key={type} className="card-inner">
            <div className="row gap center"><TypeChip type={type} /><b>{info.n}</b><span className="muted small">stroke{info.n === 1 ? "" : "s"}</span></div>
            <table className="tbl compact">
              <thead><tr><th>Metric</th><th className="num">mean</th><th className="num">sd</th><th className="num">CV</th></tr></thead>
              <tbody>
                {Object.entries(info.metrics).map(([k, m]) => (
                  <tr key={k}>
                    <td>{m.label}</td>
                    <td className="num mono">{fmtMetric(m.mean, m.unit, null)}</td>
                    <td className="num mono">{info.n > 1 ? fmtMetric(m.sd, m.unit, null) : "—"}</td>
                    <td className="num"><CvBar cv={m.cv} n={info.n} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </div>
    </div>
  );
}

function CvBar({ cv, n }: { cv: number; n: number }) {
  if (n < 2 || !Number.isFinite(cv)) return <span className="muted">—</span>;
  const pct = cv * 100;
  const cls = pct < 10 ? "good" : pct < 20 ? "mid" : "bad";
  return (
    <span className={`cv cv-${cls}`} title={pct < 10 ? "consistent" : pct < 20 ? "somewhat variable" : "variable"}>
      <span className="cv-bar" style={{ width: `${Math.min(100, pct * 3)}%` }} />
      <span className="mono">{pct.toFixed(0)}%</span>
    </span>
  );
}

function level(v: number, good: number, ok: number, higherBetter = true): "good" | "mid" | "bad" {
  if (higherBetter) return v >= good ? "good" : v >= ok ? "mid" : "bad";
  return v <= good ? "good" : v <= ok ? "mid" : "bad";
}

export function qualityItems(q: Quality) {
  return [
    { label: "Keypoint confidence", value: `${(q.mean_keypoint_score * 100).toFixed(0)}%`, lv: level(q.mean_keypoint_score, 0.8, 0.6), help: "Average confidence of the 2D body keypoint detector." },
    { label: "Frames tracked", value: `${(q.valid_fraction * 100).toFixed(0)}%`, lv: level(q.valid_fraction, 0.95, 0.8), help: "Share of frames where the person was found and tracking looked reliable." },
    { label: "Reprojection error", value: `${q.reprojection_px.toFixed(1)} px`, lv: level(q.reprojection_px, 8, 15, false), help: "Median distance between the 3D fit drawn back onto the video and the 2D keypoints." },
    { label: "Bone length variation", value: `${(q.bone_length_cv * 100).toFixed(0)}%`, lv: level(q.bone_length_cv, 0.08, 0.15, false), help: "How much raw bone lengths varied before they were fixed; high values mean unstable depth." },
  ];
}

export function qualityLevel(q: Quality): "good" | "mid" | "bad" {
  const items = qualityItems(q);
  return items.some((i) => i.lv === "bad") ? "bad" : items.some((i) => i.lv === "mid") || q.warnings.length > 2 ? "mid" : "good";
}

const Q_WORD = { good: "Good", mid: "Fair", bad: "Poor" } as const;
const Q_SENTENCE = {
  good: "Tracking was solid. Numbers are still single-camera estimates with the ± shown.",
  mid: "Usable, but some keypoints were uncertain; treat small differences with care.",
  bad: "Tracking struggled; numbers may be off. Re-film with more light, the whole body in view and the phone steady.",
} as const;

/** Compact quality pill for the summary; expands to the details on click. */
export function QualityBadge({ q, result, onMore }: { q: Quality; result: Result; onMore?: () => void }) {
  const [open, setOpen] = useState(false);
  const lv = qualityLevel(q);
  return (
    <div className="qbadge-wrap">
      <button className={`qbadge q-${lv}`} onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className="qdot" /> Measurement quality: <b>{Q_WORD[lv]}</b> <span className="caret">{open ? "▴" : "▾"}</span>
      </button>
      {open && (
        <div className="qpop card">
          <p className="small">{Q_SENTENCE[lv]}</p>
          <div className="quality-items">
            {qualityItems(q).map((i) => (
              <div key={i.label} className={`qitem lv-${i.lv}`} title={i.help}>
                <span className="qdot" />
                <span className="qlabel">{i.label}</span>
                <b className="mono">{i.value}</b>
              </div>
            ))}
          </div>
          {q.warnings.length > 0 && <ul className="warnings">{q.warnings.map((w, k) => <li key={k}>{w}</li>)}</ul>}
          <p className="small muted">Camera focal length {result.camera.focal_source === "default" ? "assumed (default)" : result.camera.focal_source} · {result.video.fps.toFixed(0)} fps.{" "}
            {onMore && <button className="linklike" onClick={onMore}>All details</button>}
          </p>
        </div>
      )}
    </div>
  );
}

export function QualityBox({ q, result }: { q: Quality; result: Result }) {
  const items = qualityItems(q);
  const overall = qualityLevel(q);
  const word = Q_WORD[overall];
  return (
    <section className={`quality q-${overall}`} aria-label="Measurement quality">
      <div className="quality-head">
        <div>
          <h2>Measurement quality: {word}</h2>
          <p className="small">
            Single-camera estimate. 3D depth is inferred, not measured; numbers are shown with ± uncertainty from our accuracy study.
            Camera focal length: <b>{result.camera.focal_source === "default" ? "assumed (default)" : result.camera.focal_source}</b> · handedness: <b>{result.subject.handedness}</b> ({result.subject.handedness_source === "auto" ? "detected" : "as entered"}) · {result.video.fps.toFixed(0)} fps.
          </p>
        </div>
      </div>
      <div className="quality-items">
        {items.map((i) => (
          <div key={i.label} className={`qitem lv-${i.lv}`} title={i.help}>
            <span className="qdot" />
            <span className="qlabel">{i.label}</span>
            <b className="mono">{i.value}</b>
          </div>
        ))}
      </div>
      {q.warnings.length > 0 && (
        <ul className="warnings">
          {q.warnings.map((w, k) => <li key={k}>{w}</li>)}
        </ul>
      )}
    </section>
  );
}
