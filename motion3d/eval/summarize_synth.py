"""Aggregate eval/out/synth/*.json into markdown tables (eval/out/synth_summary.md) and JSON."""

from __future__ import annotations

import json

import numpy as np

import common as C

D = C.OUT / "synth"
runs = {p.stem: json.loads(p.read_text()) for p in sorted(D.glob("*.json"))}

REL = {"peak_hand_speed", "peak_hand_accel", "forward_path_length", "peak_pelvis_angvel", "peak_trunk_angvel"}


def metric_errors(names: list[str], key: str = "est") -> dict:
    out = {}
    for k in C.METRICS:
        d, g = [], []
        for n in names:
            for r in runs[n]["rows"]:
                a, b = r.get(key, r["est"])[k], r["gt"][k]
                if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
                    continue
                d.append(a - b)
                g.append(b)
        d, g = np.array(d), np.array(g)
        if len(d) < 3:
            continue
        mad = 1.4826 * np.median(np.abs(d - np.median(d)))
        rel = d / np.abs(g) if k in REL else None
        out[k] = dict(n=len(d), bias=float(d.mean()), sd=float(d.std(ddof=1)), rmse=float(np.sqrt((d ** 2).mean())),
                      robust_sd=float(mad), p90_abs=float(np.percentile(np.abs(d), 90)), gt_mean=float(g.mean()),
                      gt_sd=float(g.std(ddof=1)),
                      rel_bias=float(np.median(rel)) if rel is not None else None,
                      rel_sd=float(1.4826 * np.median(np.abs(rel - np.median(rel)))) if rel is not None else None)
    return out


def fmt(x, nd=3):
    return "–" if x is None else f"{x:.{nd}g}" if abs(x) < 1000 else f"{x:.0f}"


lines = ["# Synthetic camera study: per-run summary", "",
         "| run | MPJPE world (cm) | MPJPE root-rel (cm) | depth RMSE root-rel (cm) | drill root-rel (cm) | hand root-rel (cm) | bone |err| mean (cm) | up err (°) | facing err (°) | reproj px | depth scale | strokes match/gt/est | FH label agree | hand speed ratio |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
table = {}
for n, r in runs.items():
    e = r["err"]
    be = np.mean([abs(v) for k, v in r["bone_err"].items()]) * 100
    agree = np.mean([row["gt_type"] == row["est_type"] for row in r["rows"]]) if r["rows"] else float("nan")
    table[n] = dict(mpjpe_world=e["mpjpe_world"], mpjpe_rootrel=e["mpjpe_rootrel"], depth=e["rmse_rootrel_cam_depth"],
                    drill_rootrel=e.get("drill", {}).get("mpjpe_rootrel"), hand=e["hand_rootrel_err"], bone=be,
                    up=r["up_err_deg"], facing=r["facing_err_deg"], n_match=r["n_match"], n_gt=r["n_gt"], n_est=r["n_est"],
                    label_agree=agree, hs_ratio=r["hand_speed_ratio"])
    dr = e.get("drill", {}).get("mpjpe_rootrel")
    lines.append(f"| {n} | {e['mpjpe_world']*100:.1f} | {e['mpjpe_rootrel']*100:.1f} | {e['rmse_rootrel_cam_depth']*100:.1f} | "
                 f"{'–' if dr is None else f'{dr*100:.1f}'} | {e['hand_rootrel_err']*100:.1f} | {be:.1f} | {r['up_err_deg']:.1f} | {r['facing_err_deg']:.1f} | "
                 f"{r['reproj_px']:.1f} | {r['depth_scale']:.2f} | {r['n_match']}/{r['n_gt']}/{r['n_est']} | {agree:.2f} | {fmt(r['hand_speed_ratio'])} |")

groups = {
    "motionbert_nominal": [n for n in runs if n.startswith("motionbert_az") and n.count("_") == 2],
    "rtmw3d_nominal": [n for n in runs if n.startswith("rtmw3d_az") and n.count("_") == 2],
}
for src in ("motionbert", "rtmw3d"):
    for az in (90, 45, 0):
        groups[f"{src}_az{az}"] = [n for n in runs if n.startswith(f"{src}_az{az}_d") and n.count("_") == 2]
    for tag in ("f0.9", "f1.1", "h0.97", "h1.03", "fast", "noisy", "clean"):
        g = [n for n in runs if n.startswith(src) and n.endswith(tag)]
        if g:
            groups[f"{src}_{tag}"] = g
summary = {"runs": table, "groups": {g: metric_errors(ns) for g, ns in groups.items() if ns}, "group_members": groups}
for src in ("motionbert", "rtmw3d"):
    summary["groups"][f"{src}_nominal_oracle_events"] = metric_errors(groups[f"{src}_nominal"], "est_oracle")

for g in ("motionbert_nominal", "rtmw3d_nominal", "motionbert_nominal_oracle_events", "rtmw3d_nominal_oracle_events"):
    if g not in summary["groups"]:
        continue
    lines += ["", f"## Stroke metric error, {g} ({len(groups[g.replace('_oracle_events', '')])} runs pooled; est − truth on matched strokes)", "",
              "| metric | unit | n | truth mean ± SD (stroke-to-stroke) | bias | SD | robust SD | 90th pct |abs| | rel. bias | rel. SD |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in summary["groups"][g].items():
        u = C.ST.METRIC_INFO[k][1] if hasattr(C, "ST") else ""
        lines.append(f"| {k} | {u} | {m['n']} | {fmt(m['gt_mean'])} ± {fmt(m['gt_sd'])} | {fmt(m['bias'])} | {fmt(m['sd'])} | "
                     f"{fmt(m['robust_sd'])} | {fmt(m['p90_abs'])} | {fmt(m['rel_bias'])} | {fmt(m['rel_sd'])} |")

# focal/height bias table
lines += ["", "## Mean bias (est − truth) per metric under wrong focal / height / faster motion / heavier noise", ""]
tags = [g for g in summary["groups"] if any(g.endswith(t) for t in ("f0.9", "f1.1", "h0.97", "h1.03", "fast", "noisy", "clean"))]
lines.append("| metric | " + " | ".join(tags) + " |")
lines.append("|---|" + "---|" * len(tags))
for k in C.METRICS:
    row = []
    for t in tags:
        m = summary["groups"][t].get(k)
        row.append("–" if m is None else (f"{fmt(m['bias'])} ({fmt(m['rel_bias'])})" if m["rel_bias"] is not None else fmt(m["bias"])))
    lines.append(f"| {k} | " + " | ".join(row) + " |")

# per camera placement (MotionBERT): robust SD / bias of key metrics
keys = ["peak_hand_speed", "peak_hand_accel", "contact_height", "elbow_angle_contact", "trunk_rotation", "pelvis_rotation",
        "x_factor_max", "knee_flexion_min_backswing", "trunk_lean_contact", "t_pelvis_peak"]
lines += ["", "## MotionBERT by camera azimuth (bias / robust SD; speed & accel relative)", "", "| azimuth | " + " | ".join(keys) + " |",
          "|---|" + "---|" * len(keys)]
for az in (0, 45, 90):
    g = summary["groups"].get(f"motionbert_az{az}", {})
    row = []
    for k in keys:
        m = g.get(k)
        if m is None:
            row.append("–")
        elif m["rel_bias"] is not None:
            row.append(f"{m['rel_bias']*100:+.0f}% / {m['rel_sd']*100:.0f}%")
        else:
            row.append(f"{fmt(m['bias'])} / {fmt(m['robust_sd'])}")
    lines.append(f"| {az} | " + " | ".join(row) + " |")

(C.OUT / "synth_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(C.OUT / "synth_summary.json").write_text(json.dumps(summary, indent=1, default=float))
print("\n".join(lines))
