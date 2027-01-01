import { useEffect, useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import type { Result, SeriesGroup, Stroke } from "../types";
import type { Clock } from "../util/clock";
import { frameToTime, GROUP_TITLES, groupSeries } from "../util/logic";

const PALETTE = ["#f97316", "#14b8a6", "#8b5cf6", "#eab308", "#ec4899", "#38bdf8", "#84cc16", "#f43f5e"];

export function Charts({ result, clock, stroke, zoom = null }: { result: Result; clock: Clock; stroke: Stroke | null; zoom?: [number, number] | null }) {
  const groups = useMemo(() => groupSeries(result.series, result.series_meta), [result]);
  if (!groups.length) return <p className="muted">No time series in this result.</p>;
  return (
    <div className="charts">
      {groups.map((g) => (
        <GroupChart key={g.group} result={result} clock={clock} group={g.group} keys={g.keys} stroke={stroke} zoom={zoom} />
      ))}
    </div>
  );
}

function GroupChart({ result, clock, group, keys, stroke, zoom }: { result: Result; clock: Clock; group: SeriesGroup; keys: string[]; stroke: Stroke | null; zoom: [number, number] | null }) {
  const host = useRef<HTMLDivElement>(null);
  const cursor = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const win = useRef<[number, number, number] | null>(null);
  const moveRef = useRef<() => void>(() => {});
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const [shown, setShown] = useState<Record<string, boolean>>(() => Object.fromEntries(keys.map((k) => [k, group !== "position" || k !== "com_y"])));
  const [open, setOpen] = useState(group !== "position");
  const meta = result.series_meta;
  const unit = meta[keys[0]]?.unit ?? "";

  // stroke window, in seconds
  win.current = stroke
    ? [frameToTime(stroke.frames.start, result.video.fps, result.frames.t), frameToTime(stroke.frames.end, result.video.fps, result.frames.t), frameToTime(stroke.frames.contact, result.video.fps, result.frames.t)]
    : null;

  useEffect(() => {
    if (!open) return;
    const el = host.current!;
    const data: uPlot.AlignedData = [result.frames.t, ...keys.map((k) => result.series[k] as (number | null)[])];
    const opts: uPlot.Options = {
      width: Math.max(200, el.clientWidth),
      height: 170,
      legend: { show: false },
      cursor: { drag: { x: false, y: false }, points: { show: false }, y: false },
      scales: { x: { time: false } },
      axes: [
        { stroke: "#8aa0b2", grid: { stroke: "rgba(148,163,184,0.12)" }, ticks: { stroke: "rgba(148,163,184,0.2)" }, values: (_u, v) => v.map((x) => `${x}s`) },
        { stroke: "#8aa0b2", grid: { stroke: "rgba(148,163,184,0.12)" }, ticks: { stroke: "rgba(148,163,184,0.2)" }, label: unit, labelSize: 18, size: 52 },
      ],
      series: [
        {},
        ...keys.map((k, i) => ({
          label: meta[k].label,
          stroke: PALETTE[i % PALETTE.length],
          width: 1.6,
          spanGaps: false,
          show: shown[k] !== false,
        })),
      ],
      hooks: {
        drawClear: [
          (u) => {
            const w = win.current;
            if (!w) return;
            const ctx = u.ctx;
            const x0 = u.valToPos(w[0], "x", true), x1 = u.valToPos(w[1], "x", true), xc = u.valToPos(w[2], "x", true);
            ctx.save();
            ctx.fillStyle = "rgba(20,184,166,0.12)";
            ctx.fillRect(x0, u.bbox.top, x1 - x0, u.bbox.height);
            ctx.strokeStyle = "rgba(244,63,94,0.7)";
            ctx.setLineDash([4, 3]);
            ctx.lineWidth = 1 * devicePixelRatio;
            ctx.beginPath();
            ctx.moveTo(xc, u.bbox.top);
            ctx.lineTo(xc, u.bbox.top + u.bbox.height);
            ctx.stroke();
            ctx.restore();
          },
        ],
      },
    };
    const u = new uPlot(opts, data, el);
    plot.current = u;
    if (zoomRef.current) u.setScale("x", { min: zoomRef.current[0], max: zoomRef.current[1] });
    u.over.addEventListener("click", () => {
      const left = u.cursor.left;
      if (left != null && left >= 0) clock.seek(u.posToVal(left, "x"));
    });
    const moveCursor = () => {
      const c = cursor.current;
      if (!c) return;
      const x = u.valToPos(clock.time, "x");
      const left = u.over.offsetLeft;
      c.style.display = x >= 0 && x <= u.over.clientWidth ? "block" : "none";
      c.style.transform = `translateX(${left + x}px)`;
      c.style.top = `${u.over.offsetTop}px`;
      c.style.height = `${u.over.clientHeight}px`;
    };
    moveRef.current = moveCursor;
    moveCursor();
    const unsub = clock.subscribe(moveCursor);
    const ro = new ResizeObserver(() => { u.setSize({ width: Math.max(200, el.clientWidth), height: 170 }); moveCursor(); });
    ro.observe(el);
    return () => { unsub(); ro.disconnect(); u.destroy(); plot.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result, keys.join(","), open, clock]);

  // stroke highlight changes → redraw
  useEffect(() => { plot.current?.redraw(false, false); }, [stroke]);

  // zoom to the stroke window (or back to the whole clip); y re-fits to the visible range
  const z0 = zoom?.[0], z1 = zoom?.[1];
  useEffect(() => {
    const u = plot.current;
    if (!u) return;
    const t = result.frames.t;
    const [a, b] = z0 != null && z1 != null ? [z0, z1] : [t[0] ?? 0, t[t.length - 1] ?? 1];
    u.setScale("x", { min: a, max: b });
    moveRef.current();
  }, [z0, z1, result]);

  const toggle = (k: string, i: number) => {
    const v = !(shown[k] !== false);
    setShown((s) => ({ ...s, [k]: v }));
    plot.current?.setSeries(i + 1, { show: v });
  };

  return (
    <div className="chart card-inner">
      <div className="chart-head">
        <button className="chart-title" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          <span className="caret">{open ? "▾" : "▸"}</span> {GROUP_TITLES[group] ?? group} <span className="muted small">({unit})</span>
        </button>
        {open && (
          <div className="series-toggles">
            {keys.map((k, i) => (
              <label key={k} className={`stog${shown[k] !== false ? " on" : ""}`}>
                <input type="checkbox" checked={shown[k] !== false} onChange={() => toggle(k, i)} />
                <i style={{ background: PALETTE[i % PALETTE.length] }} />
                {meta[k].label}
              </label>
            ))}
          </div>
        )}
      </div>
      {open && (
        <div className="chart-body">
          <div ref={host} className="chart-host" />
          <div ref={cursor} className="chart-cursor" />
        </div>
      )}
    </div>
  );
}
