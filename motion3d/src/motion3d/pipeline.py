"""End-to-end: video -> normalised mp4 -> 2D+depth pose -> 3D fit -> kinematics -> strokes -> result.json."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Callable

import numpy as np

from . import fit as FT
from . import kinematics as K
from . import skeleton as S
from . import strokes as ST
from .pose import PoseTrack, extract
from .uncertainty import metric_uncertainty
from .video import normalize, probe

log = logging.getLogger(__name__)

Progress = Callable[[str, float], None]


def _r(x, nd=3):
    """Round nested arrays for JSON, NaN -> None."""
    a = np.asarray(x, dtype=float)
    a = np.round(a, nd)
    out = a.tolist()
    if np.isnan(a).any():
        def fix(v):
            if isinstance(v, list):
                return [fix(i) for i in v]
            return None if (isinstance(v, float) and math.isnan(v)) else v
        out = fix(out)
    return out


def _bone_cv(P: np.ndarray, valid: np.ndarray) -> float:
    """Median coefficient of variation of the fitted bone lengths over time (0 = perfectly rigid)."""
    bl = np.array([np.linalg.norm(P[valid][:, a] - P[valid][:, b], axis=-1) for a, b in S.BONE_PAIRS])
    return float(np.median(bl.std(1) / np.maximum(bl.mean(1), 1e-6)))


def analyse(job_dir: Path, src_video: Path | None, height_m: float = 1.75, handedness: str = "auto",
            focal_px: float | None = None, progress: Progress | None = None, device: str = "cuda",
            fit_iters: int = 1500, depth_source: str = "motionbert") -> dict:
    prog = progress or (lambda s, p: None)
    job_dir.mkdir(parents=True, exist_ok=True)
    vid = job_dir / "video.mp4"
    if src_video is not None and not vid.exists():
        prog("Converting video", 0.01)
        normalize(src_video, vid)
    info = probe(vid)

    pose_path = job_dir / "pose.npz"
    if pose_path.exists():
        track = PoseTrack.load(pose_path)
    else:
        def pp(i, n):
            prog(f"Finding the body: frame {i}/{n}", 0.03 + 0.62 * i / max(n, 1))
        track = extract(vid, device=device, progress=pp)
        track.save(pose_path)

    prog("Fitting 3D skeleton", 0.66)
    fitres = FT.fit(track, height_m=height_m, focal_px=focal_px, device=device, iters=fit_iters, depth_source=depth_source,
                    progress=lambda i, n: prog("Fitting 3D skeleton", 0.66 + 0.24 * i / n))
    fps = track.fps
    P_raw = fitres.joints_world
    valid = fitres.valid

    prog("Measuring motion", 0.92)
    hand_src = "user"
    hand = handedness
    if hand not in ("left", "right"):
        hand = ST.detect_handedness(K.lowpass(P_raw, fps, 10), fps)
        hand_src = "auto"
    ser, meta, P = K.series(P_raw, fps, hand)

    hidx = S.IDX[("r" if hand == "right" else "l") + "_hand_mid"]
    found = ST.find_strokes(ser["hand_speed"], fps, valid, hand_vel=K.derivative(P[:, hidx], fps), hand_pos=P[:, hidx])
    strokes = []
    for i, fr in enumerate(found, 1):
        typ, conf = ST.classify(P, fr, fps, hand)
        mets = ST.stroke_metrics(P, ser, fr, fps, hand)
        strokes.append({
            "id": i, "type": typ, "type_confidence": round(conf, 2), "frames": fr,
            "metrics": {k: {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                            "value": round(float(v), 4) if np.isfinite(v) else None,
                            "uncertainty": metric_uncertainty(k, v)} for k, v in mets.items()},
        })

    by_type: dict[str, dict] = {}
    for typ in sorted({s["type"] for s in strokes}):
        ss = [s for s in strokes if s["type"] == typ]
        mets = {}
        for k in ST.METRIC_INFO:
            vals = np.array([s["metrics"][k]["value"] for s in ss if s["metrics"][k]["value"] is not None], dtype=float)
            if len(vals) == 0:
                continue
            mean, sd = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            mets[k] = {"mean": round(mean, 4), "sd": round(sd, 4), "cv": round(sd / abs(mean), 3) if abs(mean) > 1e-6 else None,
                       "unit": ST.METRIC_INFO[k][1], "label": ST.METRIC_INFO[k][0]}
        by_type[typ] = {"n": len(ss), "metrics": mets}

    warnings = []
    vf = float(valid.mean())
    if vf < 0.9:
        warnings.append(f"The body was found in only {vf:.0%} of frames; gaps are filled or skipped.")
    if fps < 50:
        warnings.append(f"Video is {fps:.0f} fps. Fast swings need 60 fps or more; peak speeds and accelerations will read low.")
    if handedness not in ("left", "right"):
        warnings.append(f"Playing hand detected automatically as {hand}; set it if that is wrong.")
    if not strokes:
        warnings.append("No swings were found (no clear peaks in hand speed).")
    if fitres.reproj_px > 8:
        warnings.append(f"The 3D skeleton matches the 2D keypoints loosely (median {fitres.reproj_px:.1f} px).")
    warnings.append(
        "Single-camera 3D: depth (towards/away from the camera) is the least certain direction. "
        "Absolute size comes from your height, so a wrong height scales all distances and speeds.")

    T = len(valid)
    t = np.arange(T) / fps
    # hide filter edge effects next to untracked stretches (the pose jumps there)
    from scipy.ndimage import binary_dilation
    ser_ok = valid & ~binary_dilation(~valid, iterations=max(1, int(0.1 * fps)))
    series_json = {k: _r(np.where(ser_ok, v, np.nan), 3) for k, v in ser.items()}
    result = {
        "version": 1,
        "job_id": job_dir.name,
        "video": {"fps": fps, "width": track.width, "height": track.height, "n_frames": T, "duration_s": T / fps},
        "subject": {"height_m": height_m, "handedness": hand, "handedness_source": hand_src},
        "camera": {"focal_px": fitres.focal_px, "focal_source": "user" if focal_px else "default", "pitch_deg": round(fitres.pitch_deg, 1)},
        "skeleton": {"joints": S.JOINTS, "bones": [list(b) for b in S.DRAW_BONES],
                     "bone_lengths_m": {k: round(v, 3) for k, v in fitres.bone_lengths.items()}},
        "frames": {"t": _r(t, 4), "valid": valid.tolist()},
        "pose3d": _r(P, 3),
        "pose2d": _r(np.concatenate([fitres.kp2d, fitres.score[..., None]], -1), 1),
        "series": series_json,
        "series_meta": meta,
        "strokes": strokes,
        "summary": {"n_strokes": len(strokes), "by_type": by_type},
        "quality": {
            "mean_keypoint_score": round(float(track.score[track.valid][:, S.WB_INDEX].mean()), 3),
            "valid_fraction": round(vf, 3),
            "reprojection_px": round(fitres.reproj_px, 2),
            "bone_length_cv": round(_bone_cv(P_raw, valid), 4),
            "warnings": warnings,
        },
    }
    # mean canonical strokes per type (for comparison / ghost overlay)
    canon: dict[str, list] = {}
    for s in strokes:
        q = ST.canonical_stroke(P, s["frames"]["contact"], fps, hand, height_m)
        if q is not None:
            canon.setdefault(s["type"], []).append(q)
    np.savez_compressed(job_dir / "canonical.npz", **{k: np.stack(v) for k, v in canon.items()})
    (job_dir / "result.json").write_text(json.dumps(result, separators=(",", ":")))
    prog("Done", 1.0)
    return result
