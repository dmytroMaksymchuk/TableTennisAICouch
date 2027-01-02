"""Agreement between eye labels and blade.py per-frame classes.

Usage: python eval/blade/compare.py <tag> [<tag> ...]
Reads out/<tag>_label_key.json (from label_sheet.py), labels_<tag>.json (eye labels, "?" = cannot tell) and
out/<tag>_frames.json (from run.py). Prints per-frame rows and exact / within-one-bin / sign agreement, over all
labelled frames and over the frames the estimator marks good.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORD = {"closed": -1, "neutral": 0, "open": 1}
tot = {"all": [], "good": []}
for tag in sys.argv[1:]:
    key = json.loads((HERE / "out" / f"{tag}_label_key.json").read_text())
    lab = json.loads((HERE / f"labels_{tag}.json").read_text())
    rows = {(r["stroke"], r["t"]): r for r in json.loads((HERE / "out" / f"{tag}_frames.json").read_text())}
    for k, info in key.items():
        L = lab.get(k, "?")
        r = rows.get((info["stroke"], info["t"]))
        if L == "?" or r is None:
            print(f"{tag} #{k:>2} s{info['stroke']} t{info['t']}: label {L}, skipped")
            continue
        est = r["cls"]
        print(f"{tag} #{k:>2} s{info['stroke']} t{info['t']} ({info['offset']:+d}): eye {L:8s} est {str(est):8s}"
              f" {r['angle'] if r['angle'] is not None else float('nan'):+6.1f} +- {r['unc'] or 0:4.1f} good={r['good']}")
        item = (L, est)
        tot["all"].append(item)
        if r["good"]:
            tot["good"].append(item)
for name, items in tot.items():
    n = len(items)
    if not n:
        continue
    have = [(a, b) for a, b in items if b is not None]
    exact = sum(a == b for a, b in have)
    near = sum(abs(ORD[a] - ORD[b]) <= 1 for a, b in have)
    sign = [(a, b) for a, b in have if a != "neutral" and b != "neutral"]
    sgn_ok = sum(a == b for a, b in sign)
    print(f"[{name}] labelled {n}, with estimate {len(have)}: exact {exact}/{len(have)} = {exact / max(len(have), 1):.0%}, "
          f"within one bin {near}/{len(have)}, open-vs-closed sign {sgn_ok}/{len(sign)}")
