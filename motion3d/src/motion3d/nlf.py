"""NLF-S (Neural Localizer Fields, Sarandi & Pons-Moll 2024) as an occlusion-robust per-frame 3D joint source.

The official TorchScript release (`nlf_s_multi_0.2.2.torchscript`, github.com/isarandi/nlf, weights for
non-commercial research use only) is loaded with `torch.jit.load`, nothing else from the release is run.
Put it in motion3d/models/nlf/ (git-ignored) or point M3D_NLF_MODEL at it.

We query only the 24 SMPL joints, inside the subject's box from pose.npz (no NLF detector), with our own
camera intrinsics, on every `step`-th frame of a half-resolution decode (ffmpeg); the fit interpolates
between them. Output per sampled frame: camera-frame joints (m) and NLF's per-joint uncertainty (m).
Cached per job as nlf.npz. The fit uses it as bone-direction targets (fit.py, w_nlf) -- NLF sees the
image, so a hidden arm behind the body still gets a plausible direction where the 2D keypoint is lost.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = "nlf_s_multi_0.2.2.torchscript"

# SMPL-24 joint indices
SMPL = {"pelvis": 0, "l_hip": 1, "r_hip": 2, "l_knee": 4, "r_knee": 5, "l_ankle": 7, "r_ankle": 8,
        "l_foot": 10, "r_foot": 11, "neck": 12, "head": 15, "l_shoulder": 16, "r_shoulder": 17,
        "l_elbow": 18, "r_elbow": 19, "l_wrist": 20, "r_wrist": 21, "l_hand": 22, "r_hand": 23}

# our bone (a, b) -> SMPL (a, b) whose direction it should follow
BONE_MAP: list[tuple[str, str, str, str]] = [
    ("l_shoulder", "l_elbow", "l_shoulder", "l_elbow"),
    ("r_shoulder", "r_elbow", "r_shoulder", "r_elbow"),
    ("l_elbow", "l_wrist", "l_elbow", "l_wrist"),
    ("r_elbow", "r_wrist", "r_elbow", "r_wrist"),
    ("l_wrist", "l_hand_mid", "l_wrist", "l_hand"),
    ("r_wrist", "r_hand_mid", "r_wrist", "r_hand"),
    ("l_hip", "l_knee", "l_hip", "l_knee"),
    ("r_hip", "r_knee", "r_hip", "r_knee"),
    ("l_knee", "l_ankle", "l_knee", "l_ankle"),
    ("r_knee", "r_ankle", "r_knee", "r_ankle"),
    ("r_shoulder", "l_shoulder", "r_shoulder", "l_shoulder"),
    ("r_hip", "l_hip", "r_hip", "l_hip"),
]
ARM_BONES = 6  # the first six entries are the arms

_model = None


def model_path() -> Path:
    return Path(os.environ.get("M3D_NLF_MODEL") or ROOT / "models" / "nlf" / MODEL_FILE)


def available() -> bool:
    return model_path().exists()


def _load(device: str):
    global _model
    if _model is None:
        import torch
        import torchvision  # noqa: F401  (registers the torchvision ops the TorchScript file needs)
        _model = torch.jit.load(str(model_path()), map_location=device).eval()
        log.info("NLF loaded from %s", model_path())
    return _model


def _frames(video: Path, step: int, scale: float, width: int, height: int):
    """Yield (index, HxWx3 uint8 RGB) for frames 0, step, 2*step, ... at `scale` of the full resolution."""
    w, h = int(round(width * scale / 2)) * 2, int(round(height * scale / 2)) * 2
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='not(mod(n\\,{step}))',scale={w}:{h}",
           "-fps_mode", "vfr", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    n = w * h * 3
    i = 0
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield i * step, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        p.stdout.close()
        p.wait()


def run(video: Path, bbox: np.ndarray, valid: np.ndarray, width: int, height: int, focal_px: float,
        step: int = 3, scale: float = 0.5, device: str = "cuda", batch: int = 24) -> dict:
    """NLF joints for every `step`-th frame inside the subject boxes (F x 4 xyxy, full-res px)."""
    import queue
    import threading

    import torch
    t0 = time.perf_counter()
    q: queue.Queue = queue.Queue(maxsize=4 * batch)  # decode in a thread, overlapping the model load and the GPU

    def reader():
        try:
            for item in _frames(video, step, scale, width, height):
                q.put(item)
        finally:
            q.put(None)
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    m = _load(device)
    K = torch.tensor([[focal_px * scale, 0, width * scale / 2], [0, focal_px * scale, height * scale / 2], [0, 0, 1]],
                     dtype=torch.float32, device=device)[None]
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        weights = m.get_weights_for_canonical_points(m.cano_all["smpl"][-24:])
    idx, J, U = [], [], []

    def flush(imgs, boxes, ids):
        # optimized_execution(False): the profiling JIT otherwise spends ~35 s re-optimising each new batch shape
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            x = torch.from_numpy(np.stack(imgs)).to(device).permute(0, 3, 1, 2).contiguous()
            bx = [torch.tensor(b[None], dtype=torch.float32, device=device) for b in boxes]
            out = m.estimate_poses_batched(x, bx, weights, intrinsic_matrix=K, num_aug=1, internal_batch_size=batch)
        J.append(torch.stack([p_[0] for p_ in out["poses3d"]]).float().cpu().numpy() / 1000.0)
        U.append(torch.stack([u_[0] for u_ in out["uncertainties"]]).float().cpu().numpy())
        idx.extend(ids)

    imgs, boxes, ids = [], [], []
    F = len(valid)
    while (item := q.get()) is not None:
        t, img = item
        if t >= F or not valid[t]:
            continue
        x0, y0, x1, y1 = bbox[t] * scale
        boxes.append(np.array([x0, y0, x1 - x0, y1 - y0], np.float32)); imgs.append(img); ids.append(t)
        if len(imgs) == batch:
            flush(imgs, boxes, ids); imgs, boxes, ids = [], [], []
    if imgs:
        flush(imgs, boxes, ids)
    th.join()
    dt = time.perf_counter() - t0
    log.info("NLF: %d frames in %.1f s", len(idx), dt)
    return {"frames": np.array(idx, int), "joints": np.concatenate(J).astype(np.float32).reshape(-1, 24, 3) if J else np.zeros((0, 24, 3), np.float32),
            "unc": np.concatenate(U).astype(np.float32).reshape(-1, 24) if U else np.zeros((0, 24), np.float32), "meta": np.array([focal_px, step, scale, width, height]),
            "seconds": dt}


def load_or_run(job_dir: Path, track, focal_px: float, device: str = "cuda", **kw) -> dict:
    """Cached nlf.npz (recomputed when the focal length differs by > 1 %)."""
    p = Path(job_dir) / "nlf.npz"
    if p.exists():
        d = dict(np.load(p))
        if abs(float(d["meta"][0]) - focal_px) / focal_px < 0.01:
            d["seconds"] = 0.0
            return d
    d = run(Path(job_dir) / "video.mp4", track.bbox, track.valid, track.width, track.height, focal_px, device=device, **kw)
    np.savez_compressed(p, **{k: v for k, v in d.items() if k != "seconds"})
    return d


def dense(d: dict, n_frames: int, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the sampled NLF joints to every frame: (F x 24 x 3 metres, F x 24 uncertainty, inf = none).
    Frames further than max_gap from a sample on either side get no value."""
    fr = np.asarray(d["frames"], int)
    Jd = np.full((n_frames, 24, 3), np.nan, np.float32)
    Ud = np.full((n_frames, 24), np.inf, np.float32)
    if len(fr) < 2:
        return Jd, Ud
    t = np.arange(n_frames)
    k = np.clip(np.searchsorted(fr, t), 1, len(fr) - 1)
    a, b = fr[k - 1], fr[k]
    ok = (t >= a) & (t <= b) & (b - a <= max_gap)
    w = np.where(b > a, (t - a) / np.maximum(b - a, 1), 0.0)[:, None, None]
    Jd[ok] = ((1 - w) * d["joints"][k - 1] + w * d["joints"][k])[ok]
    Ud[ok] = np.maximum(d["unc"][k - 1], d["unc"][k])[ok]
    return Jd, Ud


def enabled() -> bool:
    """NLF in the pipeline: M3D_NLF=1 turns it on, 0 off; the default is DEFAULT_ON (needs the model file)."""
    v = os.environ.get("M3D_NLF")
    return (DEFAULT_ON if v is None else v.strip() not in ("0", "", "false", "off")) and available()


DEFAULT_ON = False


def for_fit(job_dir: Path, track, focal_px: float | None, device: str = "cuda") -> dict | None:
    """The pipeline's hook: NLF joints for the fit (cached nlf.npz), or None when off, missing or failing."""
    if not enabled():
        return None
    try:
        from .fit import default_focal
        return load_or_run(Path(job_dir), track, float(focal_px or default_focal(track.width, track.height)), device=device)
    except Exception as e:  # noqa: BLE001 -- never fail the analysis because of NLF
        log.warning("NLF failed, fitting without it: %s", e)
        return None
