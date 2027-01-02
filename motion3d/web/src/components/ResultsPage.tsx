import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { Job, Result } from "../types";
import { defaultRefId, motionRefs, useComparison, useRefs } from "../util/coachData";
import type { RefMotion } from "../util/ghost";
import { mainType } from "../util/insights";
import { jobHref } from "../util/router";
import { DataDrawer } from "./DataDrawer";
import { ProcessingCard } from "./HomePage";
import { qualityItems, qualityLevel } from "./Panels";
import { Replay } from "./Replay";
import { Match } from "./Match";
import { Report } from "./Report";
import { TableTap } from "./TableTap";

export type Screen = "report" | "replay" | "data" | "table" | "match";
export const screenOf = (t?: string): Screen => (t === "replay" ? "replay" : t === "match" ? "match" : t === "table" ? "table" : t === "data" || t === "details" || t === "compare" ? "data" : "report");

export function ResultsPage({ id, tab, query }: { id: string; tab?: string; query?: Record<string, string> }) {
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const requeued = () => { setResult(null); setJob(null); setReload((n) => n + 1); location.hash = jobHref(id); };

  useEffect(() => {
    let stop = false;
    let timer = 0;
    const load = async () => {
      try {
        const j = await api.getJob(id);
        if (stop) return;
        setJob(j);
        if (j.status === "done") {
          const r = await api.getResult(id);
          if (!stop) setResult(r);
        } else if (j.status !== "error") {
          timer = window.setTimeout(load, 1000);
        }
      } catch (e) {
        if (!stop) setError((e as Error).message);
      }
    };
    void load();
    return () => { stop = true; clearTimeout(timer); };
  }, [id, reload]);

  if (error) return <div className="page-msg card"><h2>Could not load this analysis</h2><p className="err">{error}</p><a className="btn" href="#/">Back to your videos</a></div>;
  if (!job) return <div className="page-msg muted">Loading…</div>;
  if (job.status !== "done") return <div className="page-msg"><a href="#/" className="small muted back">← your videos</a><ProcessingCard job={job} /></div>;
  if (!result) return <div className="page-msg muted">Loading results…</div>;
  return <Results job={job} result={result} screen={screenOf(tab)} tab={tab} query={query} onRequeued={requeued} />;
}

function useImageLoads(src: string | null): boolean {
  const [ok, setOk] = useState<string | null>(null);
  useEffect(() => {
    if (!src) return;
    const img = new Image();
    img.onload = () => setOk(src);
    img.src = src;
    return () => { img.onload = null; };
  }, [src]);
  return !!src && ok === src;
}

const Q_WORD = { good: "Good", mid: "Fair", bad: "Poor" } as const;

function Results({ job, result, screen, tab, query, onRequeued }: { job: Job; result: Result; screen: Screen; tab?: string; query?: Record<string, string>; onRequeued: () => void }) {
  // tapping the corners needs the server's still frame; the button shows only when no table was found
  const background = !result.scene?.table || screen === "table" ? api.backgroundUrl(job.id) : null;
  const canMark = useImageLoads(background);
  const [refsVersion, setRefsVersion] = useState(0);
  const refs = useRefs(refsVersion);
  const coachRef = refs ? defaultRefId(refs, job.id) || null : null;
  const { cmp, error } = useComparison(job.id, coachRef);

  const ghostOptions = useMemo(() => (refs ? motionRefs(refs, job.id) : []), [refs, job.id]);
  const [pickedGhost, setGhostId] = useState<string | null>(null);
  const ghostId = pickedGhost ?? ghostOptions[0]?.id ?? "";
  const { cmp: ghostCmp } = useComparison(job.id, ghostId || null);

  // the reference's mean stroke of the player's main stroke type
  const motion: RefMotion | null = useMemo(() => {
    const type = ghostCmp?.coach?.main_type ?? mainType(result);
    return (type && ghostCmp?.ghost?.[type]) || null;
  }, [ghostCmp, result]);

  const q = qualityLevel(result.quality);
  const qTitle = qualityItems(result.quality).map((i) => `${i.label} ${i.value}`).join(" · ");
  const title = (job.label || job.id).split(/[,(]| - /)[0].trim();
  const sub = screen === "replay" || screen === "match";

  return (
    <div className={`results screen-${screen}`}>
      <header className="rhead">
        <a href={sub ? jobHref(job.id) : "#/"} className="btn-pill" aria-label={sub ? "Back to report" : "Back to your videos"}>‹</a>
        <span className="rtitle" title={job.label}>{title}</span>
        <a className={`q q-${q}`} href={jobHref(job.id, "data")} title={`Measurement quality: ${qTitle}`}><i />{Q_WORD[q]}</a>
        {canMark && !result.scene?.table && <a className="btn-pill" href={jobHref(job.id, "table")} title="No table found: mark it by hand">+ Table</a>}
        <nav className="seg-pill" aria-label="View">
          <a className={screen === "report" || screen === "data" ? "on" : ""} href={jobHref(job.id)}>Strokes</a>
          <a className={screen === "match" ? "on" : ""} href={jobHref(job.id, "match")}>Match</a>
        </nav>
        <a className="btn-pill" href={jobHref(job.id, "data")}>Data</a>
      </header>

      {screen === "table" && canMark ? (
        <TableTap jobId={job.id} src={background!} width={result.video.width} height={result.video.height} onDone={onRequeued} />
      ) : screen === "match" ? (
        <Match jobId={job.id} result={result} />
      ) : screen === "replay" ? (
        <Replay jobId={job.id} result={result} cmp={cmp} query={query} motion={motion} ghostOptions={ghostOptions} ghostId={ghostId} setGhostId={setGhostId} />
      ) : (
        <Report jobId={job.id} result={result} cmp={cmp} cmpError={error ?? (refs && !coachRef ? "no reference" : null)} motion={motion} />
      )}
      {screen === "data" && <DataDrawer job={job} result={result} initial={tab === "compare" ? "Compare" : "Charts"} onRefsChanged={() => setRefsVersion((v) => v + 1)} />}
    </div>
  );
}
