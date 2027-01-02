"""Rally splitting on the raw phone clips in videos/ (audio only). Prints rallies and dead time.
usage: python rally_scan.py [IMG_6724 ...]   -> out/rallies_<name>.json"""
import json, sys
import numpy as np
from common import A, REPO, OUT

names = sys.argv[1:] or ["IMG_6724", "IMG_6725", "IMG_6726", "IMG_6728", "IMG_6730", "IMG_6731",
                         "IMG_6733", "IMG_6734", "IMG_6735"]
OUT.mkdir(exist_ok=True)
for n in names:
    src = REPO / "videos" / f"{n}.MOV"
    x, sr = A.load_audio(src)
    dur = len(x) / sr
    ev = A.onsets(x, sr)
    hits = [e["t"] for e in ev if e["kind"] == "hit"]
    allc = [e["t"] for e in ev if e["kind"] in ("hit", "bounce")]
    ra = A.rallies(hits, dur)
    play = sum(r["end"] - r["start"] for r in ra)
    print(f"{n}: {dur:5.1f}s onsets={len(ev)} hits={len(hits)} rallies={len(ra)} in-play {play:5.1f}s ({play/dur:.0%})")
    print("   ", "  ".join(f"[{r['start']:.1f}-{r['end']:.1f} n={r['n_hits']}]" for r in ra))
    (OUT / f"rallies_{n}.json").write_text(json.dumps({"duration": dur, "rallies": ra,
                                                        "onsets": ev}, indent=1))
