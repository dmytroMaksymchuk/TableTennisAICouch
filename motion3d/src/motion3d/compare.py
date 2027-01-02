"""Compare a job against a reference and turn the gaps into tips (see rules/*.yaml, SCHEMA.md)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from . import coaching
from . import skeleton as S
from .references import Reference
from .strokes import stroke_t_rel

RULES_FILE = Path(__file__).resolve().parents[2] / "rules" / "table_tennis.yaml"


def load_rules(path: Path = RULES_FILE) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or []


def _row(metric: str, label: str, unit: str, you: float, you_unc: float | None, st, source: str) -> dict:
    z = (you - st.mean) / st.sd if st.sd else None
    gap = you - st.mean
    unc = you_unc or 0.0
    if abs(gap) <= unc:
        verdict = "unclear"
    elif z is not None:
        verdict = "within" if abs(z) <= 1 else ("below" if z < 0 else "above")
    elif st.range is not None:
        verdict = "within" if st.range[0] <= you <= st.range[1] else ("below" if you < st.range[0] else "above")
    else:
        verdict = "within" if abs(gap) <= 0.1 * abs(st.mean) else ("below" if gap < 0 else "above")
    return {"metric": metric, "label": label, "unit": unit, "you": round(you, 4),
            "you_unc": you_unc, "ref_mean": round(st.mean, 4), "ref_sd": None if st.sd is None else round(st.sd, 4),
            "ref_range": None if st.range is None else [round(st.range[0], 4), round(st.range[1], 4)],
            "z": None if z is None else round(z, 2), "verdict": verdict,
            "source": source + (f" ({st.note})" if getattr(st, "note", "") else "")}


def _fmt(v: float, unit: str) -> str:
    if unit in ("deg", "deg/s", "ms", "m/s²", "m/s^2"):
        return f"{v:.0f}{'°' if unit == 'deg' else ' ' + unit}"
    if unit == "s":
        return f"{v:.2f} s"
    return f"{v:.2f} {unit}"


def compare(result: dict, ref: Reference, job_dir: Path | None = None, rules: list[dict] | None = None) -> dict:
    rules = rules if rules is not None else load_rules()
    strokes = result["strokes"]
    by_type_rows: dict[str, list] = {}
    for typ, d in sorted(result["summary"]["by_type"].items(), key=lambda kv: -kv[1]["n"]):
        if d["n"] < 3 or typ == "unknown":  # too few strokes for an average worth comparing
            continue
        rs = ref.stats.get(typ, {})
        rows = []
        for k, m in d["metrics"].items():
            if k not in rs:
                continue
            uncs = [s["metrics"][k]["uncertainty"] for s in strokes if s["type"] == typ and s["metrics"].get(k, {}).get("uncertainty") is not None]
            # uncertainty of a mean of n strokes: systematic part dominates, so do not divide by sqrt(n)
            u = float(np.median(uncs)) if uncs else None
            rows.append(_row(k, m["label"], m["unit"], m["mean"], u, rs[k], rs[k].source))
        by_type_rows[typ] = rows

    per_stroke = []
    for s in strokes:
        rs = ref.stats.get(s["type"], {})
        rows = [_row(k, m["label"], m["unit"], m["value"], m["uncertainty"], rs[k], rs[k].source)
                for k, m in s["metrics"].items() if k in rs and m["value"] is not None]
        per_stroke.append({"id": s["id"], "rows": rows})

    # coaching engine (coaching.py): prioritised focus / strengths / per-stroke notes; `tips` is its flat legacy view
    co = coaching.coach(result, ref)
    tips = coaching.as_tips(co)
    out = {"ref": ref.public(), "strokes": per_stroke, "by_type": by_type_rows, "tips": tips, "coach": co}

    if ref.motion:
        t_rel = stroke_t_rel()
        scale = 1.0
        out["ghost"] = {typ: {"joints": S.JOINTS, "t_rel": np.round(t_rel, 4).tolist(),
                              "pose3d": np.round(np.asarray(m) * scale, 3).tolist()} for typ, m in ref.motion.items()}
    if job_dir is not None and (job_dir / "canonical.npz").exists():
        canon = np.load(job_dir / "canonical.npz")
        h = result["subject"]["height_m"] / 1.75  # canonical motion is scaled to 1.75 m; show at the user's size
        t_rel = stroke_t_rel()
        out["you_mean"] = {k: {"t_rel": np.round(t_rel, 4).tolist(), "pose3d": np.round(canon[k].mean(0) * h, 3).tolist()}
                           for k in canon.files}
        if "ghost" in out:
            for g in out["ghost"].values():
                g["pose3d"] = np.round(np.asarray(g["pose3d"]) * h, 3).tolist()
    return out


def make_tips(result: dict, ref: Reference, by_type_rows: dict[str, list], rules: list[dict]) -> list[dict]:
    """Legacy YAML rule engine (rules/table_tennis.yaml). No longer used by compare(); kept for scripts."""
    strokes = result["strokes"]
    fps = result["video"]["fps"]
    tips = []
    for rule in rules:
        when = rule["when"]
        for typ in rule.get("stroke_types", ["forehand", "backhand"]):
            ss = [s for s in strokes if s["type"] == typ]
            if len(ss) < int(rule.get("min_strokes", 3)):
                continue
            summ = result["summary"]["by_type"].get(typ, {}).get("metrics", {})
            metric = rule.get("metric")
            m = summ.get(metric) if metric else None
            fired, evidence, conf = False, "", "medium"
            ids = [s["id"] for s in ss]

            if "vs_ref" in when:
                row = next((r for r in by_type_rows.get(typ, []) if r["metric"] == metric), None)
                if row is None or row["verdict"] in ("within", "unclear"):
                    continue
                min_z = float(when.get("min_z", 1.0))
                if row["verdict"] != when["vs_ref"]:
                    continue
                if row["z"] is not None and abs(row["z"]) < min_z:
                    continue
                fired = True
                refs = f"{_fmt(row['ref_mean'], row['unit'])}" + (f" ± {_fmt(row['ref_sd'], row['unit'])}" if row["ref_sd"] else "")
                unc = f" ± {_fmt(row['you_unc'], row['unit'])}" if row["you_unc"] else ""
                evidence = f"Your {row['label'].lower()}: {_fmt(row['you'], row['unit'])}{unc} (reference {refs}; {row['source']})"
                gap = abs(row["you"] - row["ref_mean"])
                u = row["you_unc"] or 0
                conf = "high" if (u and gap > 2.5 * u and ref.kind == "clip") else ("medium" if gap > 2 * u else "low")
                if ref.kind == "literature" and conf == "high":
                    conf = "medium"
                # strokes where the individual value is on the wrong side
                bad = []
                for s in ss:
                    v = s["metrics"].get(metric, {}).get("value")
                    if v is None:
                        continue
                    if (when["vs_ref"] == "below" and v < row["ref_mean"]) or (when["vs_ref"] == "above" and v > row["ref_mean"]):
                        bad.append(s["id"])
                ids = bad or ids
            elif "abs_below" in when or "abs_above" in when:
                if not m:
                    continue
                thr = when.get("abs_below", when.get("abs_above"))
                below = "abs_below" in when
                if (below and m["mean"] < thr) or (not below and m["mean"] > thr):
                    fired = True
                    unc = _median_unc(ss, metric)
                    evidence = f"Your average {m['label'].lower()}: {_fmt(m['mean'], m['unit'])}" + (f" ± {_fmt(unc, m['unit'])}" if unc else "") + \
                               f" (rule of thumb: {'at least' if below else 'at most'} {_fmt(thr, m['unit'])})"
                    conf = "medium" if (unc is None or abs(m["mean"] - thr) > unc) else "low"
                    ids = [s["id"] for s in ss if s["metrics"][metric]["value"] is not None and
                           ((below and s["metrics"][metric]["value"] < thr) or (not below and s["metrics"][metric]["value"] > thr))] or ids
            elif "cv_above" in when or "sd_above" in when:
                if not m or len(ss) < 4:
                    continue
                if "cv_above" in when and m["cv"] is not None and m["cv"] > when["cv_above"]:
                    fired = True
                    evidence = f"{m['label']} varies by {m['cv'] * 100:.0f}% between your {typ}s (SD {_fmt(m['sd'], m['unit'])}, {len(ss)} strokes)"
                elif "sd_above" in when and m["sd"] > when["sd_above"]:
                    fired = True
                    evidence = f"{m['label']} varies by ± {_fmt(m['sd'], m['unit'])} between your {typ}s ({len(ss)} strokes)"
                conf = "medium"
            elif "order" in when:
                a, b = when["order"]
                gap_ms = float(when.get("min_gap_ms", 0))
                frame_ms = 1000.0 / fps
                wrong = [s["id"] for s in ss if s["metrics"].get(a, {}).get("value") is not None and
                         s["metrics"][a]["value"] - s["metrics"][b]["value"] > gap_ms + frame_ms]
                share = len(wrong) / len(ss)
                if len(ss) >= 3 and share >= float(when.get("share", 0.6)):
                    fired = True
                    ids = wrong
                    ma, mb = summ.get(a), summ.get(b)
                    evidence = (f"In {len(wrong)} of {len(ss)} {typ}s the order is reversed"
                                + (f" (average peaks: {ma['label'].split(' peak')[0].lower()} {ma['mean']:.0f} ms, "
                                   f"{mb['label'].split(' peak')[0].lower()} {mb['mean']:.0f} ms relative to contact)" if ma and mb else ""))
                    conf = "medium" if share > 0.75 else "low"
            if not fired:
                continue
            evidence = f"{typ.capitalize()}s ({len(ss)}): " + evidence[0].lower() + evidence[1:]
            tips.append({"id": rule["id"], "stroke_type": typ, "priority": rule.get("priority", "medium"),
                         "title": rule["title"], "message": rule["message"], "reason": " ".join(rule["reason"].split()),
                         "evidence": evidence, "confidence": conf, "stroke_ids": ids, "drill": rule.get("drill")})
    order = {"high": 0, "medium": 1, "low": 2}
    tips.sort(key=lambda t: (order[t["priority"]], order[t["confidence"]]))
    return tips


def _median_unc(ss, metric):
    u = [s["metrics"][metric]["uncertainty"] for s in ss if s["metrics"].get(metric, {}).get("uncertainty") is not None]
    return float(np.median(u)) if u else None


def save_clip_ref(job_dir: Path, data_dir: Path, label: str) -> dict:
    from .references import clip_ref_from_job
    d = clip_ref_from_job(job_dir, label)
    rd = data_dir / "references"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / f"{job_dir.name}.json").write_text(json.dumps(d))
    return d
