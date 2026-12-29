"""Run the KieDani/UpliftingTableTennis ball detector only on frame windows around each stroke's contact.

Runs in the CV env (C:/Projects/TableTennisAICouch/.venv-cv), NOT the motion3d env:
    ..\\.venv-cv\\Scripts\\python.exe -I eval/ball/run_uplifting.py --job data/jobs/demo6730 --out eval/ball/out/6730_ball.npz

Same upstream loading as backend/src/ttcoach/ball/uplifting_runner.py (read-only reference; this is a
copy restricted to windows because the full-video run is ~1.8 frames/s on an RTX 3070).
Weights: KieDani/UpliftingTableTennis has no licence file -> personal / research use only.

Output npz: frames [m] (frame indices), primary [m, 3] (x, y, visibility in video px), aux likewise if
--aux-model is given.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HUB_REPO = "KieDani/UpliftingTableTennis"
HUB_REF = "1a64bf6488f3a142f733e73e8de00bfecf044b23"


def load(model_name: str):
    import torch

    cached = Path(torch.hub.get_dir()) / f"{HUB_REPO.replace('/', '_')}_{HUB_REF}"
    return torch.hub.load(str(cached), "ball_detection", source="local", model_name=model_name)


def main() -> int:
    import cv2

    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, help="dir with video.mp4 + result.json")
    p.add_argument("--out", required=True)
    p.add_argument("--half", type=int, default=15, help="frames each side of contact")
    p.add_argument("--model", default="segformerpp_b2")
    p.add_argument("--aux-model", default="")
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    job = Path(a.job)
    res = json.loads((job / "result.json").read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(job / "video.mp4"))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want: set[int] = set()
    for s in res["strokes"]:
        c = s["frames"]["contact"]
        want.update(range(max(1, c - a.half), min(total - 1, c + a.half + 1)))
    need = sorted(want)
    print(f"{len(need)} frames of {total}", flush=True)
    models = {"primary": load(a.model)}
    if a.aux_model:
        models["aux"] = load(a.aux_model)
    resl = {k: tuple(m.resolution) for k, m in models.items()}

    # sequential decode (seeking is unreliable on some mp4s); keep a 3-frame window
    frames_out: list[int] = []
    rows: dict[str, list[np.ndarray]] = {k: [] for k in models}
    batch: list[list[np.ndarray]] = []
    bidx: list[int] = []
    prev2 = prev1 = None
    wh = None
    t0 = time.time()

    def flush() -> None:
        for k, m in models.items():
            pos, _ = m.predict(batch)
            out = np.array(pos, dtype=np.float64).reshape(-1, 3)
            out[:, 0] *= wh[0] / resl[k][0]
            out[:, 1] *= wh[1] / resl[k][1]
            rows[k].append(out)
        frames_out.extend(bidx)
        batch.clear()
        bidx.clear()
        print(f"PROGRESS {len(frames_out)} {len(need)} {time.time() - t0:.0f}s", flush=True)

    last = max(need) + 1
    for i in range(last + 1):
        ok, fr = cap.read()
        if not ok:
            break
        wh = (fr.shape[1], fr.shape[0])
        # triplet centred on frame i-1
        if prev2 is not None and (i - 1) in want:
            batch.append([prev2, prev1, fr])
            bidx.append(i - 1)
            if len(batch) >= a.batch:
                flush()
        prev2, prev1 = prev1, fr
    if batch:
        flush()
    cap.release()
    np.savez(a.out, frames=np.array(frames_out), **{k: np.concatenate(v) for k, v in rows.items()},
             seconds=time.time() - t0)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
