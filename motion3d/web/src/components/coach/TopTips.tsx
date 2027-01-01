import { useEffect, useState } from "react";
import { api } from "../../api";
import type { Comparison, Reference, Result } from "../../types";
import "./coach.css";

/** Pick the default reference for coaching: the published elite profile if present, else any literature
 * profile, else the first one that is not this job itself. */
export function defaultRefId(refs: Reference[], jobId: string): string {
  const usable = refs.filter((r) => r.id !== `clip:${jobId}` && r.id !== `self:${jobId}`);
  return (usable.find((r) => r.id === "lit:elite") ?? usable.find((r) => r.kind === "literature") ?? usable[0])?.id ?? "";
}

/** Compact "Coach's notes": the top N things to work on plus what is already good.
 * Self-contained: fetches its own comparison against the default reference (or `refId`). */
export function TopTips({ result, jobId, onJump, max = 3, refId, onMore }: {
  result: Result; jobId: string; onJump: (strokeId: number) => void; max?: number; refId?: string; onMore?: () => void;
}) {
  const [cmp, setCmp] = useState<Comparison | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setErr(null);
    (async () => {
      const rid = refId || defaultRefId(await api.listReferences(), jobId);
      if (!rid) throw new Error("no reference available");
      const c = await api.compare(jobId, rid);
      if (alive) setCmp(c);
    })().catch((e) => alive && setErr((e as Error).message));
    return () => { alive = false; };
  }, [jobId, refId, result.job_id]);

  if (err) return <div className="co-top card-inner"><p className="small muted">Coaching not available: {err}</p></div>;
  if (!cmp) return <div className="co-top card-inner"><p className="small muted">Preparing coaching notes…</p></div>;

  const co = cmp.coach;
  if (!co) {
    const tips = cmp.tips.slice(0, max);
    return (
      <div className="co-top card-inner">
        <h3 className="co-h">Coach's notes</h3>
        {tips.length === 0 ? <p className="muted small">Nothing stands out beyond measurement error.</p> : (
          <ol className="co-top-list">{tips.map((t) => <li key={t.id + t.stroke_type}><b>{t.title}</b><div className="small muted">{t.message}</div></li>)}</ol>
        )}
      </div>
    );
  }
  const d = co.main_type ? co.by_type[co.main_type] : undefined;
  if (!d) return <div className="co-top card-inner"><h3 className="co-h">Coach's notes</h3><p className="small muted">{co.headline}</p></div>;
  const focus = d.focus.slice(0, max);
  return (
    <div className="co-top card-inner">
      <div className="row gap center wrap">
        <h3 className="co-h">Coach's notes</h3>
        <span className="tiny muted">{d.n} {co.main_type}s{d.style.label !== "unknown" ? ` · ${d.style.label}` : ""}</span>
      </div>
      {focus.length > 0 ? (
        <ol className="co-top-list">
          {focus.map((f, i) => (
            <li key={f.id}>
              <div className="co-top-row">
                <span className="co-rank sm">{i + 1}</span>
                <div>
                  <b>{f.title}</b> <span className={`co-conf c-${f.confidence}`} title={f.confidence_note}>{f.confidence}</span>
                  {f.cue && <div className="co-cue sm">“{f.cue}”</div>}
                  <div className="small muted">{f.saw}</div>
                  {f.drill && <div className="small"><b>Drill:</b> {f.drill}</div>}
                  {f.stroke_ids && f.stroke_ids.length > 0 && f.stroke_ids.length < d.n && (
                    <div className="row gap wrap co-jump">
                      {f.stroke_ids.slice(0, 6).map((id) => <button key={id} className="btn tiny" onClick={() => onJump(id)}>#{id}</button>)}
                    </div>
                  )}
                </div>
              </div>
            </li>
          ))}
        </ol>
      ) : <p className="small muted">Nothing stands out beyond our measurement error.</p>}
      {d.strengths.length > 0 && (
        <p className="small co-top-good"><span className="co-tick" aria-hidden>✓</span> Already good: {d.strengths.slice(0, 3).map((s) => s.title.toLowerCase()).join(" · ")}</p>
      )}
      {(d.strokes.best || d.strokes.worst) && (
        <p className="small muted">
          {d.strokes.best && <>Best stroke <button className="btn tiny" onClick={() => onJump(d.strokes.best!.id)}>#{d.strokes.best.id}</button> </>}
          {d.strokes.worst && <>weakest <button className="btn tiny" onClick={() => onJump(d.strokes.worst!.id)}>#{d.strokes.worst.id}</button></>}
        </p>
      )}
      {onMore && <button className="btn tiny ghost" onClick={onMore}>Full coaching report →</button>}
    </div>
  );
}
