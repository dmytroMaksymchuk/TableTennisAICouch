// When the pipeline could not find the table: tap its 4 top corners on a still frame.
import { useState } from "react";
import { api } from "../api";

export const CORNERS = ["near left", "near right", "far right", "far left"];

/** Click position inside the shown image -> video pixels, clamped to the frame. */
export function toVideoPx(x: number, y: number, shownW: number, shownH: number, width: number, height: number): [number, number] {
  const c = (v: number, max: number) => Math.round(Math.min(max, Math.max(0, v)));
  return [c((x / (shownW || 1)) * width, width), c((y / (shownH || 1)) * height, height)];
}

export function TableTap({ jobId, src, width, height, onDone }: { jobId: string; src: string; width: number; height: number; onDone: () => void }) {
  const [pts, setPts] = useState<[number, number][]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const r = width / 90;
  const confirm = async () => {
    setBusy(true);
    setErr(null);
    try {
      await api.setTable(jobId, pts);
      onDone();
    } catch (e) {
      setErr((e as Error).message);
      setBusy(false);
    }
  };
  return (
    <section className="tabletap panel">
      <h2>{pts.length < 4 ? `Tap the table corner: ${CORNERS[pts.length]}` : "Looks right?"}</h2>
      <div className="tap-img" onClick={(e) => {
        if (pts.length >= 4) return;
        const b = e.currentTarget.getBoundingClientRect();
        setPts([...pts, toVideoPx(e.clientX - b.left, e.clientY - b.top, b.width, b.height, width, height)]);
      }}>
        <img src={src} alt="Still frame of your video without the player" />
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden>
          {pts.length > 1 && <polyline points={[...pts, ...(pts.length === 4 ? [pts[0]] : [])].join(" ")} fill="none" stroke="#2dd4bf" strokeWidth={r / 3} />}
          {pts.map(([x, y], i) => (
            <g key={i}>
              <circle cx={x} cy={y} r={r} fill="none" stroke="#ffb020" strokeWidth={r / 3} />
              <text x={x} y={y - r * 1.5} textAnchor="middle" fill="#fff" stroke="#000" strokeWidth={r / 5} paintOrder="stroke" fontSize={r * 2.4}>{i + 1}</text>
            </g>
          ))}
        </svg>
      </div>
      <div className="tap-actions">
        <button className="btn-pill" disabled={!pts.length || busy} onClick={() => setPts(pts.slice(0, -1))}>Undo</button>
        <button className="btn-pill on" disabled={pts.length < 4 || busy} onClick={confirm}>{busy ? "Sending…" : "Confirm"}</button>
        {err && <span className="err">{err}</span>}
      </div>
    </section>
  );
}
