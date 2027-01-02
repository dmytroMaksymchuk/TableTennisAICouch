"""Compare two motion3d result.json files (speed work, ROUND6 C2).

    .venv/Scripts/python eval/speed/compare.py eval/speed/ref_result.json work/speed/job/result.json [-v]

Pass criteria (eval/ROUND6.md C2): stroke count identical; every per-stroke metric within 2 % of the reference
or within its uncertainty (absolute); ball flight count within +-1. Prints the failures and a summary line;
exit code 0 = pass.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path


def load(p: str) -> dict:
    path = Path(p)
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text())


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def compare(a: dict, b: dict, verbose: bool = False) -> bool:
    ok = True
    sa, sb = a["strokes"], b["strokes"]
    print(f"strokes: {len(sa)} vs {len(sb)}")
    if len(sa) != len(sb):
        ok = False
        print("  FAIL stroke count differs")
    n_cmp = n_bad = n_none = 0
    worst: list[tuple] = []
    for x, y in zip(sa, sb):
        if x["frames"] != y["frames"]:
            print(f"  stroke {x['id']}: frames differ {x['frames']} vs {y['frames']}")
        if x["type"] != y["type"]:
            ok = False
            print(f"  FAIL stroke {x['id']}: type {x['type']} vs {y['type']}")
        for k in sorted(set(x["metrics"]) | set(y["metrics"])):
            ma, mb = x["metrics"].get(k, {}), y["metrics"].get(k, {})
            va, vb = _num(ma.get("value")), _num(mb.get("value"))
            if va is None and vb is None:
                continue
            if (va is None) != (vb is None):
                n_none += 1
                n_bad += 1
                worst.append((float("inf"), x["id"], k, va, vb, None))
                continue
            n_cmp += 1
            d = abs(va - vb)
            unc = _num(ma.get("uncertainty")) or 0.0
            tol = max(0.02 * abs(va), unc, 1e-6)
            if d > tol:
                n_bad += 1
                worst.append((d / tol, x["id"], k, va, vb, unc))
            elif verbose and d > 0:
                print(f"  ok stroke {x['id']} {k}: {va} vs {vb} (tol {tol:.4g})")
    worst.sort(key=lambda w: -w[0])
    for r, sid, k, va, vb, unc in worst[:40]:
        print(f"  FAIL stroke {sid} {k}: {va} vs {vb} (unc {unc}, {r:.1f}x tol)")
    if n_bad:
        ok = False
    print(f"metrics: {n_cmp} compared, {n_bad} outside 2 %/uncertainty ({n_none} present in only one)")

    fa = len((a.get("ball") or {}).get("flights", []))
    fb = len((b.get("ball") or {}).get("flights", []))
    la = len((a.get("ball") or {}).get("landings", []))
    lb = len((b.get("ball") or {}).get("landings", []))
    print(f"ball flights: {fa} vs {fb}; landings: {la} vs {lb}")
    if abs(fa - fb) > 1:
        ok = False
        print("  FAIL flight count differs by more than 1")
    ta, tb = a.get("timings", {}), b.get("timings", {})
    if ta or tb:
        keys = [k for k in ta if k in tb] or list(tb)
        print("timings: " + ", ".join(f"{k} {ta.get(k)}->{tb.get(k)}" for k in keys))
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("-")]
    sys.exit(0 if compare(load(args[0]), load(args[1]), "-v" in sys.argv) else 1)
