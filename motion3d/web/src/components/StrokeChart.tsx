// Speed curve of one stroke, zoomed to the stroke window, x = time relative to ball contact.
import { useEffect, useRef } from "react";
import uPlot from "uplot";
import type { Result, Stroke } from "../types";
import type { Clock } from "../util/clock";
import { frameToTime } from "../util/logic";
import { phaseFrames } from "../util/insights";

const SERIES: { key: string; label: string; color: string }[] = [
  { key: "racket_speed", label: "Racket head (experimental)", color: "#ec4899" },
  { key: "hand_speed", label: "Hand", color: "#f97316" },
  { key: "elbow_speed", label: "Elbow", color: "#8b5cf6" },
];

export function StrokeChart({ result, clock, stroke, height = 160 }: { result: Result; clock: Clock; stroke: Stroke; height?: number }) {
  const host = useRef<HTMLDivElement>(null);
  const cursor = useRef<HTMLDivElement>(null);
  const { fps, n_frames } = result.video;
  const times = result.frames.t;

  const phases = phaseFrames(stroke, n_frames);
  const present = SERIES.filter((s) => {
    const arr = result.series[s.key];
    if (!arr) return false;
    for (let f = stroke.frames.start; f <= stroke.frames.end; f++) if (arr[f] != null && Number.isFinite(arr[f] as number)) return true;
    return false;
  });

  useEffect(() => {
    const el = host.current;
    if (!el || !present.length) return;
    const pad = Math.round(0.15 * fps);
    const a = Math.max(0, stroke.frames.start - pad), b = Math.min(n_frames - 1, stroke.frames.end + pad);
    const tc = frameToTime(phases[2].frame, fps, times);
    const xs: number[] = [];
    for (let f = a; f <= b; f++) xs.push(frameToTime(f, fps, times) - tc);
    const data: uPlot.AlignedData = [xs, ...present.map((s) => {
      const arr = result.series[s.key];
      return xs.map((_, i) => { const v = arr[a + i]; return v == null || !Number.isFinite(v) ? null : v; });
    })];
    const marks = phases.map((p) => ({ x: frameToTime(p.frame, fps, times) - tc, key: p.key }));
    const opts: uPlot.Options = {
      width: Math.max(200, el.clientWidth),
      height,
      legend: { show: false },
      cursor: { drag: { x: false, y: false }, points: { show: false }, y: false },
      scales: { x: { time: false } },
      axes: [
        { stroke: "#8aa0b2", grid: { stroke: "rgba(148,163,184,0.10)" }, ticks: { stroke: "rgba(148,163,184,0.2)" }, values: (_u, v) => { const d = v.length > 1 && Math.abs(v[1] - v[0]) < 0.1 - 1e-9 ? 2 : 1; return v.map((x) => `${x > 1e-9 ? "+" : ""}${Math.abs(x) < 1e-9 ? "0" : x.toFixed(d)}s`); } },
        { stroke: "#8aa0b2", grid: { stroke: "rgba(148,163,184,0.10)" }, ticks: { stroke: "rgba(148,163,184,0.2)" }, size: 40, values: (_u, v) => v.map((x) => `${x}`) },
      ],
      series: [{}, ...present.map((s) => ({ label: s.label, stroke: s.color, width: s.key === "hand_speed" ? 2.2 : 1.6, spanGaps: false, points: { show: false } }))],
      hooks: {
        drawClear: [
          (u) => {
            const ctx = u.ctx;
            ctx.save();
            for (const m of marks) {
              const x = u.valToPos(m.x, "x", true);
              ctx.strokeStyle = m.key === "contact" ? "rgba(244,63,94,0.9)" : m.key === "backswing" ? "rgba(253,230,138,0.7)" : "rgba(148,163,184,0.35)";
              ctx.setLineDash(m.key === "contact" ? [] : [4, 3]);
              ctx.lineWidth = (m.key === "contact" ? 2 : 1) * devicePixelRatio;
              ctx.beginPath();
              ctx.moveTo(x, u.bbox.top);
              ctx.lineTo(x, u.bbox.top + u.bbox.height);
              ctx.stroke();
            }
            ctx.restore();
          },
        ],
      },
    };
    const u = new uPlot(opts, data, el);
    u.over.addEventListener("click", () => {
      const left = u.cursor.left;
      if (left != null && left >= 0) { clock.pause(); clock.seek(u.posToVal(left, "x") + tc); }
    });
    const move = () => {
      const c = cursor.current;
      if (!c) return;
      const x = u.valToPos(clock.time - tc, "x");
      const inside = x >= 0 && x <= u.over.clientWidth;
      c.style.display = inside ? "block" : "none";
      c.style.transform = `translateX(${u.over.offsetLeft + x}px)`;
      c.style.top = `${u.over.offsetTop}px`;
      c.style.height = `${u.over.clientHeight}px`;
    };
    move();
    const unsub = clock.subscribe(move);
    const ro = new ResizeObserver(() => { u.setSize({ width: Math.max(200, el.clientWidth), height }); move(); });
    ro.observe(el);
    return () => { unsub(); ro.disconnect(); u.destroy(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result, stroke, clock, height, present.map((p) => p.key).join(",")]);

  if (!present.length) return null;
  return (
    <div className="stroke-chart">
      <div className="sc-legend small muted">
        <span>Speed (m/s)</span>
        {present.map((s) => <span key={s.key}><i style={{ background: s.color }} />{s.label}</span>)}
        <span><i className="mk ct" />contact</span>
        <span><i className="mk bs" />backswing end</span>
      </div>
      <div className="chart-body">
        <div ref={host} className="chart-host" />
        <div ref={cursor} className="chart-cursor" />
      </div>
    </div>
  );
}
