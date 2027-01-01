"""Reference profiles to compare against.

- Literature profiles: numbers from published lab studies (references/literature.yaml), mapped onto
  our metrics only where the definitions match closely enough. No motion, numbers only.
- Clip profiles: any analysed video turned into a reference (per-type metric means/SDs and the
  mean 3D stroke motion). Stored as JSON under <data>/references/.
- Built-in profiles: JSON files in the same format under references/profiles/ (shipped with the code),
  e.g. the TT4D pro profile and the national-level literature template (eval/pros/). They may add per-metric
  "range", "source" and "note", a top-level "kind" (profile / literature) and a "licence".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
LIT_FILE = ROOT / "references" / "literature.yaml"
PROFILE_DIR = ROOT / "references" / "profiles"

STROKE_MAP = {"forehand": "forehand_topspin", "backhand": "backhand_topspin"}

# our metric -> (literature quantity, transform(mean) , note on comparability)
LIT_MAP: dict[str, tuple] = {
    "peak_hand_accel": ("hand_acceleration_max", "x",
                        "Published value is from a hand-worn accelerometer (IMU); ours is from video."),
    "peak_pelvis_angvel": ("pelvis_rotation_angular_velocity_peak", "x", ""),
    "peak_trunk_angvel": ("trunk_rotation_angular_velocity_peak", "x", ""),
    "knee_flexion_backswing": ("knee_flexion_backswing_end", "x",
                               "Studies disagree on whether better players bend more; read as a range."),
    "elbow_angle_contact": ("elbow_flexion_at_impact", "180-x",
                            "Converted from elbow flexion (0 = straight) to elbow angle (180 = straight)."),
    "peak_racket_speed": (("racket_speed_peak", "racket_speed_at_impact"), "x",
                          "Studies use markers on the racket at 100-500 Hz; ours is a colour-tracked blade at 60 fps (about ±20%)."),
    "backswing_time": ("backswing_duration", "x/1000",
                       "Backswing start is defined slightly differently in each study."),
}

LIT_LEVELS = {
    "lit:elite": ({"elite", "advanced"}, "Published: elite and advanced players (lab studies)"),
    "lit:subelite": ({"sub_elite", "amateur", "beginner"}, "Published: intermediate and amateur players (lab studies)"),
}


@dataclass
class RefStat:
    mean: float
    sd: float | None
    range: tuple[float, float] | None
    n: int
    source: str
    note: str = ""


@dataclass
class Reference:
    id: str
    label: str
    kind: str
    source: str
    stats: dict[str, dict[str, RefStat]] = field(default_factory=dict)   # type -> metric -> stat
    motion: dict[str, np.ndarray] = field(default_factory=dict)          # type -> T x J x 3
    n_strokes: dict[str, int] = field(default_factory=dict)
    height_m: float | None = None
    licence: str = ""
    note: str = ""

    def public(self) -> dict:
        out = {"id": self.id, "label": self.label, "kind": self.kind, "source": self.source,
               "n_strokes": self.n_strokes, "has_motion": bool(self.motion)}
        if self.licence:
            out["licence"] = self.licence
        if self.note:
            out["note"] = self.note
        return out


def _short_cite(src: str) -> str:
    s = src.split("(")[0].strip().rstrip(",")
    first = s.split(",")[0].split(" ")[0]
    year = ""
    if "(" in src:
        year = src.split("(")[1].split(")")[0]
    return f"{first} et al. {year}".strip()


def _apply(tf: str, x: float) -> float:
    return {"x": x, "180-x": 180 - x, "x/1000": x / 1000}[tf]


def _transform_sd(tf: str, sd: float | None) -> float | None:
    if sd is None:
        return None
    return sd / 1000 if tf == "x/1000" else sd


def literature_refs(path: Path = LIT_FILE) -> list[Reference]:
    if not path.exists():
        return []
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    out = []
    for rid, (levels, label) in LIT_LEVELS.items():
        ref = Reference(id=rid, label=label, kind="literature", source="")
        cites = set()
        for typ, lit_stroke in STROKE_MAP.items():
            for key, (qty, tf, note) in LIT_MAP.items():
                es = [e for e in entries if e.get("stroke") == lit_stroke and e.get("quantity") in (qty if isinstance(qty, tuple) else (qty,))
                      and e.get("level") in levels and e.get("mean") is not None]
                if not es:
                    continue
                means = [_apply(tf, float(e["mean"])) for e in es]
                sds = [_transform_sd(tf, e.get("sd")) for e in es]
                sds = [s for s in sds if s is not None]
                src = "; ".join(sorted({_short_cite(e["source"]) for e in es}))
                cites.update(src.split("; "))
                ref.stats.setdefault(typ, {})[key] = RefStat(
                    mean=float(np.mean(means)), sd=float(np.mean(sds)) if sds else None,
                    range=(min(means), max(means)) if len(means) > 1 else None,
                    n=int(sum(int(e.get("n") or 0) for e in es)), source=src, note=note)
        ref.source = "; ".join(sorted(cites))
        ref.n_strokes = {t: 0 for t in ref.stats}
        if ref.stats:
            out.append(ref)
    return out


# ---------------------------------------------------------------- clip references

def clip_ref_from_job(job_dir: Path, label: str) -> dict:
    res = json.loads((job_dir / "result.json").read_text())
    canon = np.load(job_dir / "canonical.npz") if (job_dir / "canonical.npz").exists() else {}
    stats = {}
    for typ, d in res["summary"]["by_type"].items():
        if typ == "unknown":
            continue
        stats[typ] = {k: {"mean": v["mean"], "sd": v["sd"] if d["n"] > 1 else None, "n": d["n"]} for k, v in d["metrics"].items()}
    motion = {k: np.asarray(canon[k]).mean(0).round(4).tolist() for k in getattr(canon, "files", []) if k != "unknown"}
    return {"id": f"clip:{job_dir.name}", "label": label, "kind": "clip", "source": f"Video: {label}",
            "height_m": res["subject"]["height_m"], "stats": stats, "motion": motion,
            "n_strokes": {t: d["n"] for t, d in res["summary"]["by_type"].items() if t != "unknown"}}


def load_clip_ref(path: Path) -> Reference:
    """Clip reference or built-in profile JSON. Optional per metric: range [lo, hi], source, note;
    optional top level: kind (default clip), licence, note."""
    d = json.loads(path.read_text(encoding="utf-8"))
    ref = Reference(id=d["id"], label=d["label"], kind=d.get("kind", "clip"), source=d["source"], n_strokes=d["n_strokes"],
                    height_m=d.get("height_m"), licence=d.get("licence", ""), note=d.get("note", ""))
    for typ, ms in d["stats"].items():
        ref.stats[typ] = {k: RefStat(mean=float(v["mean"]), sd=None if v.get("sd") is None else float(v["sd"]),
                                     range=tuple(v["range"]) if v.get("range") else None, n=int(v.get("n") or 0),
                                     source=v.get("source") or d["label"], note=v.get("note", ""))
                          for k, v in ms.items()}
    ref.motion = {k: np.asarray(v) for k, v in d.get("motion", {}).items()}
    return ref


def profile_refs(path: Path = PROFILE_DIR) -> list[Reference]:
    out = []
    if path.exists():
        for p in sorted(path.glob("*.json")):
            try:
                out.append(load_clip_ref(p))
            except Exception:  # pragma: no cover - a broken file should not break the list
                continue
    return out


def all_refs(data_dir: Path) -> list[Reference]:
    refs = literature_refs() + profile_refs()
    rd = data_dir / "references"
    if rd.exists():
        for p in sorted(rd.glob("*.json")):
            try:
                refs.append(load_clip_ref(p))
            except Exception:  # pragma: no cover - a broken file should not break the list
                continue
    return refs
