import { decimalsFor } from "../util/logic";
import { gaugeDomain, gaugeState, type GaugeState } from "../util/gauge";
import { fmtUnit } from "../util/tips";

const WORD: Record<GaugeState, string> = { good: "on target", fix: "off target", unsure: "too close to call", none: "no target" };

/** Value against a target range: teal inside, amber outside, grey and hollow when the measurement
 * error reaches across a target edge. The whisker is the measurement error. */
export function Gauge({ label, value, unc, unit, lo, hi, targetText, big }: {
  label?: string; value: number | null | undefined; unc?: number | null; unit: string;
  lo: number | null; hi: number | null; targetText?: string; big?: boolean;
}) {
  const state = gaugeState(value, unc, lo, hi);
  const [a, b] = gaugeDomain(value, unc, lo, hi);
  const pct = (v: number) => Math.min(100, Math.max(0, ((v - a) / (b - a)) * 100));
  const ok = value != null && Number.isFinite(value);
  const u = fmtUnit(unit);
  const text = ok ? value!.toFixed(u === "m/s" ? 1 : decimalsFor(value!, u)) : "–";
  const title = `${label ?? ""} ${text}${u}${unc != null ? ` ± ${unc.toFixed(1)}` : ""} · ${WORD[state]}${targetText ? ` · ${targetText}` : ""}`.trim();
  return (
    <div className={`gauge g-${state}${big ? " g-big" : ""}`} role="img" aria-label={title} title={title}>
      <div className="g-head">
        {label && <span className="g-label">{label}</span>}
        <span className="g-value">{text}<i>{u}</i></span>
      </div>
      <div className="g-track">
        {(lo != null || hi != null) && <span className="g-band" style={{ left: `${lo == null ? 0 : pct(lo)}%`, right: `${hi == null ? 0 : 100 - pct(hi)}%` }} />}
        {ok && unc != null && <span className="g-err" style={{ left: `${pct(value! - unc)}%`, right: `${100 - pct(value! + unc)}%` }} />}
        {ok && <span className="g-dot" style={{ left: `${pct(value!)}%` }} />}
      </div>
    </div>
  );
}
