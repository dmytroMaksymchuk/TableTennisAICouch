"""Command line: analyse one video without the web app."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .pipeline import analyse


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyse one video into 3D motion, strokes and metrics")
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output folder (result.json, video.mp4, pose.npz)")
    ap.add_argument("--height", type=float, default=1.75, help="subject height in metres")
    ap.add_argument("--hand", default="auto", choices=["auto", "left", "right"])
    ap.add_argument("--focal", type=float, default=None, help="focal length in pixels, if known")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    last = [""]

    def prog(stage: str, p: float) -> None:
        if stage != last[0]:
            print(f"[{p:4.0%}] {stage}", flush=True)
            last[0] = stage

    r = analyse(a.out, a.video, height_m=a.height, handedness=a.hand, focal_px=a.focal, device=a.device, progress=prog)
    print(f"{r['summary']['n_strokes']} strokes:", {k: v["n"] for k, v in r["summary"]["by_type"].items()})
    for w in r["quality"]["warnings"]:
        print("note:", w)
