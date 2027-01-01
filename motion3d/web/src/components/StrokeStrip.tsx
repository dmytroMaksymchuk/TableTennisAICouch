// Film strip of strokes: thumbnail at contact, type, speed bar. Filter by type, sort by time or speed.
import { useEffect, useMemo, useRef, useState } from "react";
import type { Result, Stroke } from "../types";
import { countsByType, fmtNum, phaseFrames, speedKey } from "../util/insights";
import { FrameThumb } from "./Thumbs";
import { typeColor } from "./Timeline";

export function StrokeStrip({ result, src, selected, onSelect }: { result: Result; src: string | null; selected: number | null; onSelect: (s: Stroke) => void }) {
  const counts = countsByType(result);
  const [filter, setFilter] = useState<string>("all");
  const [sort, setSort] = useState<"time" | "speed">("time");
  const key = speedKey(result);
  const val = (s: Stroke) => (key ? s.metrics[key]?.value ?? null : null);
  const unit = key ? result.strokes.find((s) => s.metrics[key])?.metrics[key].unit ?? "m/s" : "";

  const list = useMemo(() => {
    const l = result.strokes.filter((s) => filter === "all" || s.type === filter);
    if (sort === "speed") l.sort((a, b) => (val(b) ?? -1) - (val(a) ?? -1));
    return l;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result, filter, sort, key]);

  // best / worst per type
  const badges = useMemo(() => {
    const m = new Map<number, string>();
    if (!key) return m;
    for (const { type } of counts) {
      const l = result.strokes.filter((s) => s.type === type && val(s) != null);
      if (l.length < 3) continue;
      l.sort((a, b) => val(b)! - val(a)!);
      m.set(l[0].id, "fastest");
      m.set(l[l.length - 1].id, "slowest");
    }
    return m;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result, key]);

  const vmax = Math.max(1e-6, ...result.strokes.map((s) => val(s) ?? 0));
  const scroller = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = scroller.current?.querySelector<HTMLElement>(`[data-sid="${selected}"]`);
    const box = scroller.current;
    if (el && box) {
      const l = el.offsetLeft - box.clientWidth / 2 + el.clientWidth / 2;
      box.scrollTo({ left: l, behavior: "smooth" });
    }
  }, [selected, filter, sort]);

  if (!result.strokes.length) return null;
  return (
    <div className="strip">
      <div className="strip-head">
        <h3>Your strokes</h3>
        {counts.length > 1 && (
          <div className="seg small-seg" role="radiogroup" aria-label="Filter strokes">
            <button role="radio" aria-checked={filter === "all"} className={filter === "all" ? "on" : ""} onClick={() => setFilter("all")}>All {result.strokes.length}</button>
            {counts.map((c) => (
              <button key={c.type} role="radio" aria-checked={filter === c.type} className={filter === c.type ? "on" : ""} onClick={() => setFilter(c.type)}>
                {c.type === "unknown" ? "Unclassified" : cap(c.type)} {c.n}
              </button>
            ))}
          </div>
        )}
        {key && (
          <div className="seg small-seg" role="radiogroup" aria-label="Sort strokes">
            <button role="radio" aria-checked={sort === "time"} className={sort === "time" ? "on" : ""} onClick={() => setSort("time")}>In order</button>
            <button role="radio" aria-checked={sort === "speed"} className={sort === "speed" ? "on" : ""} onClick={() => setSort("speed")}>Fastest first</button>
          </div>
        )}
      </div>
      <div className="strip-scroll" ref={scroller} role="listbox" aria-label="Strokes">
        {list.map((s) => {
          const v = val(s);
          const b = badges.get(s.id);
          const contact = phaseFrames(s, result.video.n_frames)[2].frame;
          return (
            <button
              key={s.id}
              data-sid={s.id}
              role="option"
              aria-selected={selected === s.id}
              className={`scard${selected === s.id ? " sel" : ""}`}
              onClick={() => onSelect(s)}
              title={`Stroke #${s.id}, ${s.type}${s.type_confidence < 0.6 ? " (unsure)" : ""}`}
            >
              <FrameThumb result={result} src={src} frame={contact} alt={`Stroke ${s.id} at contact`} priority={selected === s.id} />
              <div className="scard-top">
                <span className="scard-id">#{s.id}</span>
                {b && <span className={`scard-badge b-${b}`}>{b}</span>}
              </div>
              <div className="scard-meta">
                <span className="scard-type" style={{ color: typeColor(s.type) }}>{SHORT[s.type] ?? s.type}{s.type_confidence < 0.6 && s.type !== "unknown" ? "?" : ""}</span>
                <span className="mono scard-speed">{v != null ? fmtNum(v, unit) : "–"}</span>
              </div>
              <div className="scard-bar"><span style={{ width: `${v != null ? (v / vmax) * 100 : 0}%`, background: typeColor(s.type) }} /></div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

const SHORT: Record<string, string> = { forehand: "FH", backhand: "BH", unknown: "?" };
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
