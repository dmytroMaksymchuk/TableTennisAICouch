// Mark the table by hand: the two corners at the player's end, then the two far points on the same sides.
import { useState } from "react";
import { api } from "../api";

/** What to tap next; the points go round the table (the order the server expects). */
export const STEPS = [
  "a corner at your end",
  "the other corner at your end",
  "far end, on the side of 2 (corner or net)",
  "far end, on the side of 1 (corner or net)",
];

/** Click position inside the shown image -> video pixels, clamped to the frame. */
export function toVideoPx(x: number, y: number, shownW: number, shownH: number, width: number, height: number): [number, number] {
  const c = (v: number, max: number) => Math.round(Math.min(max, Math.max(0, v)));
  return [c((x / (shownW || 1)) * width, width), c((y / (shownH || 1)) * height, height)];
}

const GUIDE: [number, number][] = [[14, 56], [106, 56], [84, 12], [36, 12]];

/** Small drawing of the order, player's end at the bottom; the next point is filled. */
function Guide({ next }: { next: number }) {
  return (
    <svg className="tap-guide" viewBox="0 0 120 68" aria-hidden>
      <polygon points={GUIDE.join(" ")} fill="#1d5c8f" stroke="#eef3f8" strokeWidth="1.5" />
      {GUIDE.map(([x, y], i) => (
        <g key={i}>
          <circle cx={x} cy={y} r="9" fill={i === next ? "#ffb020" : i < next ? "#2dd4bf" : "#171c23"} stroke="#eef3f8" />
          <text x={x} y={y + 4} textAnchor="middle" fontSize="12" fontWeight="700" fill={i <= next ? "#111" : "#eef3f8"}>{i + 1}</text>
        </g>
      ))}
    </svg>
  );
}

export function TableTap({ jobId, src, width, height, onDone }: { jobId: string; src: string; width: number; height: number; onDone: () => void }) {
  const [pts, setPts] = useState<[number, number][]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const r = width / 130;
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
      <div className="tap-head">
        <Guide next={pts.length} />
        <h2>{pts.length < 4 ? `Tap ${pts.length + 1}: ${STEPS[pts.length]}` : "Looks right?"}</h2>
      </div>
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
              <text x={x} y={y - r * 1.6} textAnchor="middle" fill="#fff" stroke="#000" strokeWidth={r / 3} paintOrder="stroke" fontSize={r * 2.4}>{i + 1}</text>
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
