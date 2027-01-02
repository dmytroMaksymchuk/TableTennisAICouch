"""Build the pro and club reference ranges from analysed jobs (ROUND6 D2).

  .venv/Scripts/python eval/pros/build_pro_ranges.py [data_dir]

Writes references/profiles/pro_video.json (Fan Zhendong + Ma Long) and references/profiles/club_openttgames.json,
and prints the per-metric table (n strokes, thin flag) and the built-in targets the pros violate.
Which jobs are used and why the others are not: src/motion3d/coaching_pro.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from motion3d import coaching as CO
from motion3d import coaching_pro as P

data = Path(sys.argv[1]) if len(sys.argv) > 1 else P.ROOT / "data"
pro = P.build_profile(data / "jobs", P.PRO_SOURCES, "pro:video",
                      "Pro players in training, measured by this app (Fan Zhendong, Ma Long)", "pro")
club = P.build_profile(data / "jobs", P.CLUB_SOURCES, "club:openttgames",
                       "Club-level player, measured by this app (OpenTTGames test_2)", "club")
pro["suspect_builtin_targets"] = P.suspect_targets(pro, CO.TARGETS)
P.PRO_FILE.write_text(json.dumps(pro, indent=1), encoding="utf-8")
P.CLUB_FILE.write_text(json.dumps(club, indent=1), encoding="utf-8")

print(f"{'type':9s} {'metric':27s} {'pro range':>22s} {'n':>4s} thin  {'club range':>22s}")
for typ, ms in pro["stats"].items():
    for k, v in ms.items():
        c = club["stats"].get(typ, {}).get(k)
        cr = f"[{c['range'][0]:.3g}, {c['range'][1]:.3g}] n{c['n']}" if c else "-"
        lo, hi = v["range"]
        pr = f"[{lo:.3g}, {hi:.3g}]"
        print(f"{typ:9s} {k:27s} {pr:>22s} {v['n']:4d} {'THIN' if v['thin'] else '    '}  {cr:>22s}")
print("n strokes:", pro["n_strokes"], "club:", club["n_strokes"])
print("built-in targets the pros violate:")
for s in pro["suspect_builtin_targets"]:
    print("  ", s["type"], s["metric"], "built-in", s["builtin"], "pro median", s["pro_median"], s["per_player"])
