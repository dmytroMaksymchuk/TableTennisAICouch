// "All data": charts, every stroke, reference comparison and measurement quality.
import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { Job, Result } from "../types";
import { Clock } from "../util/clock";
import { mainType, strokeLoopWindow } from "../util/insights";
import { jobHref } from "../util/router";
import { Charts } from "./Charts";
import { ComparePanel } from "./ComparePanel";
import { QualityBox, StrokeTable, SummaryPanel } from "./Panels";

const TABS = ["Charts", "Strokes", "Compare", "Quality"] as const;
type TabName = (typeof TABS)[number];

export function DataDrawer({ job, result, initial, onRefsChanged }: { job: Job; result: Result; initial: TabName; onRefsChanged: () => void }) {
  const [tab, setTab] = useState<TabName>(initial);
  const clock = useMemo(() => new Clock(result.video.duration_s), [result]);
  useEffect(() => () => clock.dispose(), [clock]);
  const first = result.strokes.find((s) => s.type === mainType(result)) ?? result.strokes[0] ?? null;
  const [selected, setSelected] = useState<number | null>(first?.id ?? null);
  const stroke = result.strokes.find((s) => s.id === selected) ?? null;
  const [zoom, setZoom] = useState(true);
  const [refsVersion, setRefsVersion] = useState(0);
  const win = zoom && stroke ? strokeLoopWindow(stroke, result.video.fps, result.frames.t, result.video.duration_s, 0.4) : null;

  useEffect(() => {
    if (stroke) clock.seek(result.frames.t[stroke.frames.contact] ?? 0);
  }, [clock, result, stroke]);
  useEffect(() => {
    const on = (e: KeyboardEvent) => { if (e.key === "Escape") location.hash = jobHref(job.id); };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [job.id]);

  return (
    <div className="drawer-back" onClick={() => { location.hash = jobHref(job.id); }}>
      <div className="drawer" role="dialog" aria-modal="true" aria-label="All data" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-head">
          <div className="seg-pill" role="tablist">
            {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}
          </div>
          <a className="btn-pill" href={jobHref(job.id)} aria-label="Close">✕</a>
        </div>
        {tab === "Charts" && (
          <section className="card">
            <div className="seg small-seg" role="radiogroup" aria-label="Chart range">
              <button role="radio" aria-checked={zoom} className={zoom ? "on" : ""} onClick={() => setZoom(true)}>Stroke {stroke?.id}</button>
              <button role="radio" aria-checked={!zoom} className={!zoom ? "on" : ""} onClick={() => setZoom(false)}>Whole clip</button>
            </div>
            <Charts result={result} clock={clock} stroke={stroke} zoom={win} />
          </section>
        )}
        {tab === "Strokes" && (
          <>
            <section className="card"><StrokeTable strokes={result.strokes} selected={selected} onSelect={(s) => setSelected(s.id)} /></section>
            <section className="card"><SummaryPanel summary={result.summary} /></section>
          </>
        )}
        {tab === "Compare" && (
          <section className="card">
            <MakeReference jobId={job.id} defaultLabel={job.label} onMade={() => { setRefsVersion((v) => v + 1); onRefsChanged(); }} />
            <ComparePanel result={result} jobId={job.id} onJump={(id) => { location.hash = `${jobHref(job.id, "replay")}?s=${id}`; }} refsVersion={refsVersion} />
          </section>
        )}
        {tab === "Quality" && <QualityBox q={result.quality} result={result} />}
      </div>
    </div>
  );
}

function MakeReference({ jobId, defaultLabel, onMade }: { jobId: string; defaultLabel: string; onMade: () => void }) {
  const [state, setState] = useState<"idle" | "busy" | "done" | string>("idle");
  const submit = async () => {
    setState("busy");
    try {
      await api.makeReference(jobId, defaultLabel.slice(0, 120));
      setState("done");
      onMade();
    } catch (e) {
      setState((e as Error).message);
    }
  };
  return (
    <div className="make-ref">
      <button className="btn-pill" disabled={state === "busy" || state === "done"} onClick={submit} title="Save this video's strokes so other videos can be compared against them">
        {state === "done" ? "Saved ✓" : state === "busy" ? "Saving…" : "Save as reference"}
      </button>
      {state !== "idle" && state !== "busy" && state !== "done" && <span className="err small">{state}</span>}
    </div>
  );
}
