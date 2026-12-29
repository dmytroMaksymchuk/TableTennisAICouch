"""Compare depth sources (3D lifters) on the synthetic nominal grid and on a real clip.

Synthetic: reads eval/out/lifters/synth/<src>_az<A>_d<D>.json written by
    python eval/synth.py nominal --srcs motionbert,mb_pretrain,... --out lifters/synth
Real: fits work/<clip>/pose.npz once per source (cached in eval/out/lifters/real/<clip>_<src>.npz; never touches
work/<clip>/result.json) and reports forehand stroke-to-stroke spread like eval/real.py.

usage (from eval/):  python lifters/compare.py [synth] [real <clip> [height_m]]
Writes eval/out/lifters/compare_synth.md / compare_real.md (+ .json).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

OUT = C.OUT / "lifters"
REL = {"peak_hand_speed", "peak_hand_accel", "forward_path_length", "peak_pelvis_angvel", "peak_trunk_angvel"}
NAME = re.compile(r"^(?P<src>.+)_az(?P<az>\d+)_d(?P<d>[\d.]+)$")


def fmt(x, nd=3):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}g}" if abs(x) < 1000 else f"{x:.0f}"


def metric_errors(runs: list[dict]) -> dict:
    out = {}
    for k in C.METRICS:
        d, g = [], []
        for r in runs:
            for row in r["rows"]:
                a, b = row["est"][k], row["gt"][k]
                if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
                    continue
                d.append(a - b)
                g.append(b)
        d, g = np.array(d), np.array(g)
        if len(d) < 3:
            continue
        rel = d / np.abs(g) if k in REL else None
        out[k] = dict(n=len(d), bias=float(d.mean()), robust_sd=float(1.4826 * np.median(np.abs(d - np.median(d)))),
                      rmse=float(np.sqrt((d ** 2).mean())), gt_sd=float(g.std(ddof=1)),
                      rel_bias=float(np.median(rel)) if rel is not None else None,
                      rel_sd=float(1.4826 * np.median(np.abs(rel - np.median(rel)))) if rel is not None else None)
    return out


def synth() -> None:
    D = OUT / "synth"
    by_src: dict[str, dict[str, dict]] = {}
    for p in sorted(D.glob("*.json")):
        m = NAME.match(p.stem)
        if m:
            by_src.setdefault(m["src"], {})[p.stem] = json.loads(p.read_text())
    srcs = sorted(by_src, key=lambda s: (s != "motionbert", s))
    L = ["# Lifter comparison, synthetic nominal grid (3 azimuths × 3 distances, seed 0)", "",
         "Means over runs; cm. Depth = RMSE of the root-relative error along the camera axis.", "",
         "| source | runs | MPJPE world | MPJPE root-rel | depth RMSE | hand root-rel | root-rel az0 / az45 / az90 | depth az0 / az45 / az90 | strokes match/gt/est | fit s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for s in srcs:
        rs = by_src[s]
        e = lambda k: np.mean([r["err"][k] for r in rs.values()]) * 100  # noqa: E731
        per_az = {az: [r for n, r in rs.items() if f"_az{az}_" in n] for az in (0, 45, 90)}
        rr = " / ".join(fmt(np.mean([r["err"]["mpjpe_rootrel"] for r in v]) * 100) if v else "–" for v in per_az.values())
        dd = " / ".join(fmt(np.mean([r["err"]["rmse_rootrel_cam_depth"] for r in v]) * 100) if v else "–" for v in per_az.values())
        nm = sum(r["n_match"] for r in rs.values()); ng = sum(r["n_gt"] for r in rs.values()); ne = sum(r["n_est"] for r in rs.values())
        summ[s] = dict(runs=len(rs), mpjpe_world=e("mpjpe_world"), mpjpe_rootrel=e("mpjpe_rootrel"),
                       depth=e("rmse_rootrel_cam_depth"), hand=e("hand_rootrel_err"),
                       metrics=metric_errors(list(rs.values())))
        L.append(f"| {s} | {len(rs)} | {summ[s]['mpjpe_world']:.1f} | {summ[s]['mpjpe_rootrel']:.1f} | {summ[s]['depth']:.1f} | "
                 f"{summ[s]['hand']:.1f} | {rr} | {dd} | {nm}/{ng}/{ne} | {np.mean([r['fit_s'] for r in rs.values()]):.0f} |")
    L += ["", "## Stroke metrics: bias / robust SD (est − truth, matched strokes pooled over the 9 runs; speed, accel, path, "
          "angular velocities relative)", "", "| metric | truth SD | " + " | ".join(srcs) + " |", "|---|---|" + "---|" * len(srcs)]
    for k in C.METRICS:
        cells = []
        for s in srcs:
            m = summ[s]["metrics"].get(k)
            if m is None:
                cells.append("–")
            elif m["rel_bias"] is not None:
                cells.append(f"{m['rel_bias']*100:+.0f}% / {m['rel_sd']*100:.0f}%")
            else:
                cells.append(f"{fmt(m['bias'])} / {fmt(m['robust_sd'])}")
        ref = summ[srcs[0]]["metrics"].get(k)
        L.append(f"| {k} ({C.ST.METRIC_INFO[k][1]}) | {fmt(ref['gt_sd']) if ref else '–'} | " + " | ".join(cells) + " |")
    # head-to-head: in how many metrics is each source's robust SD lower than motionbert's?
    if "motionbert" in summ:
        L += ["", "## Robust SD vs motionbert (count of metrics lower / higher; mean ratio)", "", "| source | lower | higher | mean robust-SD ratio |", "|---|---|---|---|"]
        for s in srcs[1:]:
            ratios = []
            for k, m in summ[s]["metrics"].items():
                b = summ["motionbert"]["metrics"].get(k)
                if b is None:
                    continue
                key = "rel_sd" if m["rel_sd"] is not None else "robust_sd"
                if b[key] > 0:
                    ratios.append(m[key] / b[key])
            ratios = np.array(ratios)
            L.append(f"| {s} | {(ratios < 1).sum()} | {(ratios > 1).sum()} | {ratios.mean():.2f} |")
    (OUT / "compare_synth.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "compare_synth.json").write_text(json.dumps(summ, indent=1, default=float))
    print("\n".join(L))


def real(clip: str, height: float, srcs: list[str]) -> None:
    from motion3d import fit as FT
    from motion3d.pose import PoseTrack

    job = C.WORK / clip
    RD = OUT / "real"
    RD.mkdir(parents=True, exist_ok=True)
    tr = PoseTrack.load(job / "pose.npz")
    fits = {}
    for s in srcs:
        p = RD / f"{clip}_{s}.npz"
        if not p.exists():
            fr = FT.fit(tr, height_m=height, depth_source=s)
            np.savez_compressed(p, P=fr.joints_world, valid=fr.valid, fps=np.array(tr.fps), reproj=np.array(fr.reproj_px))
        d = np.load(p)
        fits[s] = {k: d[k] for k in d}
    fps = float(tr.fps)
    A0 = C.analyse_P(fits[srcs[0]]["P"], fps, fits[srcs[0]]["valid"])
    hand = A0["hand"]
    res = {}
    for s in srcs:
        A = A0 if s == srcs[0] else C.analyse_P(fits[s]["P"], fps, fits[s]["valid"], hand)
        fh = [x for x in A["strokes"] if x["type"] == "forehand"]
        st = {}
        for k in C.METRICS:
            v = np.array([x["metrics"][k] for x in fh], float)
            v = v[np.isfinite(v)]
            if len(v) < 3:
                continue
            med = np.median(v)
            st[k] = dict(n=len(v), median=float(med), robust_sd=float(1.4826 * np.median(np.abs(v - med))), sd=float(v.std(ddof=1)))
        P, P0, v = fits[s]["P"], fits[srcs[0]]["P"], fits[srcs[0]]["valid"]
        rr = lambda Q: Q - 0.5 * (Q[:, 9:10] + Q[:, 10:11])  # noqa: E731
        res[s] = dict(n_strokes=len(A["strokes"]), n_fh=len(fh), reproj=float(fits[s]["reproj"]), stats=st,
                      rootrel_vs_first=float(np.linalg.norm(rr(P) - rr(P0), axis=-1)[v].mean()))
    L = [f"# Lifter comparison on real clip {clip} (height {height} m): forehand stroke-to-stroke spread", "",
         "Lower robust SD = more repeatable, but only if the player really is repeating the stroke (a drill); "
         "over-smoothing also lowers it.", "",
         "| source | strokes (FH) | reproj px | root-rel diff vs " + srcs[0] + " (cm) |", "|---|---|---|---|"]
    for s in srcs:
        L.append(f"| {s} | {res[s]['n_strokes']} ({res[s]['n_fh']}) | {res[s]['reproj']:.1f} | {res[s]['rootrel_vs_first']*100:.1f} |")
    L += ["", "| metric | " + " | ".join(f"{s} median / robust SD" for s in srcs) + " |", "|---|" + "---|" * len(srcs)]
    for k in C.METRICS:
        cells = [f"{fmt(res[s]['stats'][k]['median'])} / {fmt(res[s]['stats'][k]['robust_sd'])}" if k in res[s]["stats"] else "–" for s in srcs]
        L.append(f"| {k} ({C.ST.METRIC_INFO[k][1]}) | " + " | ".join(cells) + " |")
    (OUT / f"compare_real_{clip}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / f"compare_real_{clip}.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:] or ["synth"]
    if a[0] == "synth":
        synth()
    elif a[0] == "real":
        srcs = ["motionbert", "mb_pretrain", "mb_lite", "mb_ens", "mb_rtm_avg", "rtmw3d"]
        real(a[1], float(a[2]) if len(a) > 2 else 1.80, srcs)
