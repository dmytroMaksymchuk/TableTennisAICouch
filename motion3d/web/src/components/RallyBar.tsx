// The whole clip: rallies as bars, dead time as gaps. Tap to play from there.
import type { Rally } from "../types";
import { useClock, type Clock } from "../util/clock";

export function RallyBar({ clock, rallies, duration, skip, whole, onSeek, onSkip }: {
  clock: Clock; rallies: Rally[]; duration: number; skip: boolean; whole: boolean;
  onSeek: (t: number) => void; onSkip: () => void;
}) {
  useClock(clock);
  const pct = (t: number) => `${Math.min(100, Math.max(0, (t / (duration || 1)) * 100))}%`;
  return (
    <div className="rallybar">
      <div className="rally-track" title="Rallies. Tap to play the clip from there" onClick={(e) => {
        const b = e.currentTarget.getBoundingClientRect();
        onSeek(((e.clientX - b.left) / (b.width || 1)) * duration);
      }}>
        {rallies.map((r, i) => (
          <button key={i} className="rally" style={{ left: pct(r.start), width: pct(r.end - r.start) }}
            aria-label={`Play rally ${i + 1}, ${r.n_hits} hits`} title={`Rally ${i + 1} · ${r.n_hits} hits`}
            onClick={(e) => { e.stopPropagation(); onSeek(r.start); }}>{r.n_hits}</button>
        ))}
        <span className={`rally-head${whole ? " live" : ""}`} style={{ left: pct(clock.time) }} />
      </div>
      <button className={`btn-pill${skip ? " on" : ""}`} aria-pressed={skip} onClick={onSkip} title="Play the clip without the pauses between rallies">Skip dead time</button>
    </div>
  );
}
