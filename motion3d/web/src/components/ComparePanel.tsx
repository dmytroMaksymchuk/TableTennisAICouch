import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { CompareRow, Comparison, Reference, Result } from "../types";
import { CoachView } from "./coach/CoachView";
import { defaultRefId } from "../util/coachData";
import { fmtMetric, playingHandIndex, poseAtRel } from "../util/logic";
import { BodyRig, COL_GHOST, Stage, Trail, type ViewPreset } from "./stage3d";
import { TypeChip } from "./Panels";

export function ComparePanel({ result, jobId, onJump, refsVersion }: { result: Result; jobId: string; onJump: (strokeId: number) => void; refsVersion: number }) {
  const [refs, setRefs] = useState<Reference[] | null>(null);
  const [refId, setRefId] = useState<string>("");
  const [cmp, setCmp] = useState<Comparison | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api.listReferences().then((r) => {
      const usable = r.filter((x) => x.id !== `clip:${jobId}` && x.id !== `self:${jobId}`);
      setRefs(usable);
      setRefId((cur) => cur || defaultRefId(r, jobId));
    }).catch((e) => setErr((e as Error).message));
  }, [jobId, refsVersion]);

  useEffect(() => {
    if (!refId) return;
    setLoading(true);
    setErr(null);
    api.compare(jobId, refId).then(setCmp).catch((e) => { setCmp(null); setErr((e as Error).message); }).finally(() => setLoading(false));
  }, [jobId, refId]);

  const del = async (r: Reference) => {
    if (!confirm(`Delete reference "${r.label}"? This cannot be undone.`)) return;
    await api.deleteReference(r.id).catch((e) => alert((e as Error).message));
    setRefs((rs) => rs?.filter((x) => x.id !== r.id) ?? null);
    if (refId === r.id) setRefId("");
  };

  const selected = refs?.find((r) => r.id === refId);

  return (
    <div className="compare">
      <div className="card-inner ref-picker">
        <label>
          <span className="small muted">Compare with</span>
          <select value={refId} onChange={(e) => setRefId(e.target.value)} disabled={!refs?.length}>
            {!refs?.length && <option value="">No references available</option>}
            {refs?.map((r) => (
              <option key={r.id} value={r.id}>{r.label}{r.kind === "clip" ? " (clip)" : ""}</option>
            ))}
          </select>
        </label>
        {selected && (
          <div className="small muted ref-meta">
            {selected.kind === "literature" ? "Published numbers (no motion)" : `${selected.kind === "profile" ? "Player group" : "Clip"}${selected.has_motion ? " with 3D motion" : ""} · ${Object.entries(selected.n_strokes).filter(([, n]) => n > 0).map(([t, n]) => `${n} ${t}`).join(", ")}`}
            {selected.note && <span className="muted"> · {selected.note}</span>}
            {selected.licence && <span className="muted"> · licence: {selected.licence}</span>}
            {selected.kind === "clip" && <button className="btn tiny ghost danger" onClick={() => del(selected)}>delete reference</button>}
          </div>
        )}
      </div>
      {err && <div className="alert">Comparison failed: {err}</div>}
      {loading && <p className="muted">Comparing…</p>}
      {cmp && !loading && (
        <>
          <CoachView coach={cmp.coach} tips={cmp.tips} onJump={onJump} refLabel={cmp.ref.label} />
          <ByTypeTable cmp={cmp} />
          {cmp.ghost && cmp.you_mean && Object.keys(cmp.ghost).some((t) => cmp.you_mean![t]) ? (
            <GhostView cmp={cmp} result={result} />
          ) : (
            <p className="muted small">Motion overlay is available when comparing against a clip reference (one with 3D motion).</p>
          )}
        </>
      )}
    </div>
  );
}

const VERDICT_TEXT: Record<string, string> = { below: "below ref", within: "within ref", above: "above ref", unclear: "unclear" };

function ByTypeTable({ cmp }: { cmp: Comparison }) {
  const sources = useMemo(() => {
    const s: string[] = [];
    Object.values(cmp.by_type).flat().forEach((r) => { if (r.source && !s.includes(r.source)) s.push(r.source); });
    return s;
  }, [cmp]);
  const types = Object.entries(cmp.by_type);
  return (
    <section className="card-inner">
      <h3>Your averages vs {cmp.ref.label}</h3>
      <p className="small muted">Dot = you, with the bar showing measurement uncertainty. Band = reference mean ± sd (or published range); tick = reference mean. "Unclear" means the gap is smaller than our measurement error.</p>
      {types.length === 0 && <p className="muted">No comparable metrics for this reference.</p>}
      {types.map(([type, rows]) => (
        <div key={type} className="cmp-type">
          <div className="row gap center"><TypeChip type={type} /></div>
          <div className="table-wrap">
            <table className="tbl cmp-tbl">
              <thead>
                <tr><th>Metric</th><th className="num">You</th><th className="num">Reference</th><th className="plotcol">Plot</th><th>Verdict</th></tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.metric}>
                    <td>{r.label}<sup className="fn">[{sources.indexOf(r.source) + 1}]</sup></td>
                    <td className="num mono">{fmtMetric(r.you, r.unit, r.you_unc)}</td>
                    <td className="num mono">
                      {r.ref_sd != null ? fmtMetric(r.ref_mean, r.unit, r.ref_sd) : r.ref_range ? `${fmtMetric(r.ref_range[0], "", null)}–${fmtMetric(r.ref_range[1], r.unit, null)}` : fmtMetric(r.ref_mean, r.unit, null)}
                      {r.z != null && <div className="tiny muted">z = {r.z.toFixed(1)}</div>}
                    </td>
                    <td className="plotcol"><DotPlot row={r} /></td>
                    <td><span className={`chip verdict v-${r.verdict}`}>{VERDICT_TEXT[r.verdict] ?? r.verdict}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ))}
      {sources.length > 0 && (
        <ol className="footnotes small muted">
          {sources.map((s) => <li key={s}>{s}</li>)}
        </ol>
      )}
    </section>
  );
}

export function plotDomain(r: CompareRow): [number, number] {
  const vals = [r.you, r.ref_mean];
  if (r.you_unc != null) vals.push(r.you - r.you_unc, r.you + r.you_unc);
  if (r.ref_sd != null) vals.push(r.ref_mean - r.ref_sd, r.ref_mean + r.ref_sd);
  if (r.ref_range) vals.push(...r.ref_range);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.15;
  lo -= pad; hi += pad;
  return [lo, hi];
}

function DotPlot({ row }: { row: CompareRow }) {
  const W = 170, H = 26;
  const [lo, hi] = plotDomain(row);
  const x = (v: number) => ((v - lo) / (hi - lo)) * W;
  const band: [number, number] | null = row.ref_sd != null ? [row.ref_mean - row.ref_sd, row.ref_mean + row.ref_sd] : row.ref_range;
  const col = { below: "#f59e0b", above: "#f59e0b", within: "#14b8a6", unclear: "#94a3b8" }[row.verdict];
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="dotplot" role="img" aria-label={`you ${row.you}, reference ${row.ref_mean}`}>
      <line x1={0} x2={W} y1={H / 2} y2={H / 2} stroke="rgba(148,163,184,0.3)" />
      {band && <rect x={x(band[0])} width={Math.max(1, x(band[1]) - x(band[0]))} y={H / 2 - 7} height={14} rx={3} fill="rgba(148,163,184,0.28)" />}
      <line x1={x(row.ref_mean)} x2={x(row.ref_mean)} y1={H / 2 - 9} y2={H / 2 + 9} stroke="#cbd5e1" strokeWidth={2} />
      {row.you_unc != null && (
        <line x1={x(row.you - row.you_unc)} x2={x(row.you + row.you_unc)} y1={H / 2} y2={H / 2} stroke={col} strokeWidth={2.5} strokeLinecap="round" />
      )}
      <circle cx={x(row.you)} cy={H / 2} r={5} fill={col} stroke="#0f1720" strokeWidth={1.5} />
    </svg>
  );
}

function GhostView({ cmp, result }: { cmp: Comparison; result: Result }) {
  const types = Object.keys(cmp.ghost!).filter((t) => cmp.you_mean![t]);
  const [type, setType] = useState(types[0]);
  const ghost = cmp.ghost![type] ?? cmp.ghost![types[0]];
  const you = cmp.you_mean![type] ?? cmp.you_mean![types[0]];
  const t0 = Math.max(ghost.t_rel[0], you.t_rel[0]);
  const t1 = Math.min(ghost.t_rel[ghost.t_rel.length - 1], you.t_rel[you.t_rel.length - 1]);
  const [t, setT] = useState(t0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(0.25);
  const [showYou, setShowYou] = useState(true);
  const [showRef, setShowRef] = useState(true);
  const host = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const draw = useRef<(t: number) => void>(() => {});
  const tRef = useRef(t); tRef.current = t;
  const showYouRef = useRef(showYou); showYouRef.current = showYou;
  const showRefRef = useRef(showRef); showRefRef.current = showRef;

  useEffect(() => { setT(t0); }, [type, t0]);

  useEffect(() => {
    const el = host.current!;
    let stage: Stage;
    try { stage = new Stage(el); } catch { el.textContent = "WebGL not available."; return; }
    stage.handSign = result.subject.handedness === "left" ? -1 : 1;
    stage.frame({ min: [-0.8, 0, -0.7], max: [0.8, 1.85, 0.7] }, false);
    stage.setView("side");
    stageRef.current = stage;
    const opts = { height: result.subject.height_m, hand: result.subject.handedness };
    const rigYou = new BodyRig(result.skeleton.joints, opts);
    const rigRef = new BodyRig(ghost.joints, { ...opts, ghost: true });
    stage.scene.add(rigYou.group, rigRef.group);
    const hy = playingHandIndex(result.skeleton.joints, result.subject.handedness);
    const hr = playingHandIndex(ghost.joints, result.subject.handedness);
    const pathYou = new Trail(you.pose3d.length + 1, 0x2dd4bf);
    const pathRef = new Trail(ghost.pose3d.length + 1, COL_GHOST, 0.007);
    stage.scene.add(pathYou.mesh, pathRef.mesh);
    stage.onFrame = () => {
      if (hy >= 0) pathYou.set(you.pose3d.map((p) => p[hy]), stage.camera);
      if (hr >= 0) pathRef.set(ghost.pose3d.map((p) => p[hr]), stage.camera);
    };
    draw.current = (tt: number) => {
      rigYou.update(poseAtRel(you.t_rel, you.pose3d, tt));
      rigRef.update(poseAtRel(ghost.t_rel, ghost.pose3d, tt));
      rigYou.group.visible = showYouRef.current;
      pathYou.mesh.visible = showYouRef.current;
      rigRef.group.visible = showRefRef.current;
      pathRef.mesh.visible = showRefRef.current;
      stage.render();
    };
    draw.current(tRef.current);
    return () => { stage.dispose(); stageRef.current = null; };
  }, [ghost, you, result]);

  useEffect(() => { draw.current(t); }, [t, showYou, showRef]);

  useEffect(() => {
    if (!playing) return;
    let raf = 0, last = performance.now();
    const step = (now: number) => {
      const dt = ((now - last) / 1000) * rate;
      last = now;
      setT((cur) => { const n = cur + dt; return n > t1 ? t0 : n; });
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [playing, rate, t0, t1]);

  return (
    <section className="card-inner ghost">
      <div className="row gap center wrap">
        <h3>Technique overlay: your mean stroke vs reference</h3>
        <div className="seg small-seg">
          {types.map((x) => <button key={x} className={x === type ? "on" : ""} onClick={() => setType(x)}>{x}</button>)}
        </div>
      </div>
      <p className="small muted">Both mean strokes are aligned at ball contact (t = 0), with the pelvis at the origin at contact and the same facing direction. Solid = you, translucent white = {cmp.ref.label}. Lines show the full playing-hand path.</p>
      <div className="viewer3d ghost-viewer">
        <div ref={host} className="viewer3d-canvas" />
        <div className="viewbtns">
          {(["side", "front", "top", "persp"] as ViewPreset[]).map((v) => (
            <button key={v} className="btn tiny" onClick={() => stageRef.current?.setView(v)}>{v === "persp" ? "3/4" : v}</button>
          ))}
        </div>
        <div className="ghost-time mono">t = {t >= 0 ? "+" : ""}{t.toFixed(2)} s {Math.abs(t) < 0.012 ? "· contact" : t < 0 ? "· before contact" : "· after contact"}</div>
      </div>
      <div className="transport">
        <button className="btn icon primary" onClick={() => setPlaying((p) => !p)} aria-label={playing ? "Pause" : "Play"}>{playing ? "❚❚" : "▶"}</button>
        <input className="scrub" type="range" min={t0} max={t1} step={0.001} value={t} onChange={(e) => { setPlaying(false); setT(parseFloat(e.target.value)); }} aria-label="time relative to contact" />
        <div className="seg small-seg">
          {[0.1, 0.25, 0.5, 1].map((r) => <button key={r} className={r === rate ? "on" : ""} onClick={() => setRate(r)}>{r}×</button>)}
        </div>
        <label className="check small"><input type="checkbox" checked={showYou} onChange={(e) => setShowYou(e.target.checked)} /> you</label>
        <label className="check small"><input type="checkbox" checked={showRef} onChange={(e) => setShowRef(e.target.checked)} /> reference</label>
      </div>
    </section>
  );
}

/** Map bone pairs from one joint list to another by joint name (drops bones with missing joints). */
export function remapBones(from: string[], bones: [number, number][], to: string[]): [number, number][] {
  return bones
    .map(([a, b]) => [to.indexOf(from[a]), to.indexOf(from[b])] as [number, number])
    .filter(([a, b]) => a >= 0 && b >= 0);
}
