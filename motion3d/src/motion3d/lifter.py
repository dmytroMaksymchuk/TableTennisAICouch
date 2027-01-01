"""Temporal 2D -> 3D lifting with MotionBERT (DSTformer, fine-tuned on Human3.6M).

MotionBERT looks at 243 frames at once, so its depth is far steadier over time than a per-frame
model's. It only knows the 17 Human3.6M joints; hands, feet and ears get their depth offsets from
RTMW3D relative to the nearest MotionBERT joint (see `relative_depth`).

Inputs are resampled to 50 Hz (Human3.6M's rate) and the output back to the video rate.
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from functools import partial

import numpy as np

from . import skeleton as S

log = logging.getLogger(__name__)

HF_REPO = "walterzhu/MotionBERT"
HF_FILE = "checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin"
# Checkpoints in the authors' HF repo (Apache-2.0). "ft_h36m" is the default; the others are
# alternatives compared in eval/lifters/README.md.
#   pretrain:    MB_release pretrained on AMASS + H36M with synthetic 2D noise and masking (no H36M fine-tune)
#   lite_global: MB-lite fine-tuned on H36M, non-root-relative output (the authors' in-the-wild demo model)
VARIANTS = {
    "ft_h36m": dict(file=HF_FILE, dim_feat=512, mlp_ratio=2),
    "pretrain": dict(file="checkpoint/pretrain/MB_release/latest_epoch.bin", dim_feat=512, mlp_ratio=2),
    "lite_global": dict(file="checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin", dim_feat=256, mlp_ratio=4),
}
CLIP = 243
H36M_FPS = 50.0

# H36M-17 order: 0 pelvis, 1 r_hip, 2 r_knee, 3 r_ankle, 4 l_hip, 5 l_knee, 6 l_ankle, 7 spine, 8 thorax,
# 9 nose, 10 head, 11 l_shoulder, 12 l_elbow, 13 l_wrist, 14 r_shoulder, 15 r_elbow, 16 r_wrist
H36M_FROM_OURS = {1: "r_hip", 2: "r_knee", 3: "r_ankle", 4: "l_hip", 5: "l_knee", 6: "l_ankle", 9: "nose",
                  11: "l_shoulder", 12: "l_elbow", 13: "l_wrist", 14: "r_shoulder", 15: "r_elbow", 16: "r_wrist"}
# our joints without an H36M counterpart -> parent joint that has one
PARENT = {"l_ear": "nose", "r_ear": "nose", "l_bigtoe": "l_ankle", "l_heel": "l_ankle", "r_bigtoe": "r_ankle",
          "r_heel": "r_ankle", "l_hand_index": "l_wrist", "l_hand_mid": "l_wrist", "l_hand_pinky": "l_wrist",
          "r_hand_index": "r_wrist", "r_hand_mid": "r_wrist", "r_hand_pinky": "r_wrist"}

_models: dict = {}


def _load(device, variant: str = "ft_h36m"):
    if variant in _models:
        return _models[variant]
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download

    from .third_party.motionbert.DSTformer import DSTformer

    v = VARIANTS[variant]
    try:  # no network round trip when the weights are already in the Hugging Face cache
        path = hf_hub_download(HF_REPO, v["file"], local_files_only=True)
    except Exception:
        path = hf_hub_download(HF_REPO, v["file"])
    m = DSTformer(dim_in=3, dim_out=3, dim_feat=v["dim_feat"], dim_rep=512, depth=5, num_heads=8, mlp_ratio=v["mlp_ratio"],
                  norm_layer=partial(nn.LayerNorm, eps=1e-6), maxlen=243, num_joints=17)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model_pos"].items()}
    m.load_state_dict(sd, strict=True)
    m.eval().to(device)
    _models[variant] = m
    return m


def to_h36m(kp: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Our 25 joints (F x J x 2, F x J) -> H36M-17 (F x 17 x 3 with confidence)."""
    I = S.IDX
    F = len(kp)
    y = np.zeros((F, 17, 3))
    for h, n in H36M_FROM_OURS.items():
        y[:, h, :2] = kp[:, I[n]]
        y[:, h, 2] = sc[:, I[n]]
    y[:, 0] = 0.5 * (y[:, 1] + y[:, 4])
    y[:, 8] = 0.5 * (y[:, 11] + y[:, 14])
    y[:, 7] = 0.5 * (y[:, 0] + y[:, 8])
    ears = 0.5 * (kp[:, I["l_ear"]] + kp[:, I["r_ear"]])
    y[:, 10, :2] = ears + 0.55 * (ears - y[:, 8, :2])  # approximate head top
    y[:, 10, 2] = 0.5 * (sc[:, I["l_ear"]] + sc[:, I["r_ear"]])
    return y


def _flip(x: np.ndarray) -> np.ndarray:
    left, right = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]
    y = x.copy()
    y[..., 0] *= -1
    y[..., left + right, :] = y[..., right + left, :]
    return y


_lift_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
LIFT_CACHE_SIZE = 6


def _lift_key(kp, sc, fps, width, height, variant) -> str:
    h = hashlib.sha1()
    for a in (kp, sc):
        a = np.ascontiguousarray(a, dtype=np.float64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    h.update(f"{fps:.6f}|{width}|{height}|{variant}".encode())
    return h.hexdigest()


def lift(kp: np.ndarray, sc: np.ndarray, fps: float, width: int, height: int, device: str = "cuda",
         variant: str = "ft_h36m") -> np.ndarray:
    """Returns H36M-17 root-relative 3D, F x 17 x 3, in units of min(width, height)/2 pixels at the
    subject's depth (x right, y down, z away from the camera).

    Results are memoised in-process on the exact inputs (a re-analysis with another height or handedness
    feeds MotionBERT the same 2D keypoints)."""
    key = _lift_key(kp, sc, fps, width, height, variant)
    if key in _lift_cache:
        _lift_cache.move_to_end(key)
        return _lift_cache[key].copy()
    out = _lift(kp, sc, fps, width, height, device, variant)
    _lift_cache[key] = out
    while len(_lift_cache) > LIFT_CACHE_SIZE:
        _lift_cache.popitem(last=False)
    return out.copy()


def _lift(kp, sc, fps, width, height, device, variant) -> np.ndarray:
    import torch

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = _load(dev, variant)
    x = to_h36m(kp, sc)
    s = min(width, height) / 2.0
    x[..., :2] = (x[..., :2] - np.array([width, height]) / 2.0) / s

    F = len(x)
    t_src = np.arange(F) / fps
    n50 = max(int(np.floor(t_src[-1] * H36M_FPS)) + 1, 2)
    t50 = np.arange(n50) / H36M_FPS
    x50 = np.empty((n50, 17, 3))
    for j in range(17):
        for c in range(3):
            x50[:, j, c] = np.interp(t50, t_src, x[:, j, c])

    # sliding windows, half overlap, triangular blending
    if n50 < CLIP:
        pad = CLIP - n50
        xin = np.concatenate([x50, np.repeat(x50[-1:], pad, 0)], 0)
    else:
        xin = x50
    N = len(xin)
    starts = list(range(0, max(N - CLIP, 0) + 1, CLIP // 2))
    if starts[-1] != N - CLIP:
        starts.append(N - CLIP)
    out = np.zeros((N, 17, 3))
    wsum = np.zeros((N, 1, 1))
    w = np.minimum(np.arange(1, CLIP + 1), np.arange(CLIP, 0, -1)).astype(float)[:, None, None]
    with torch.no_grad():
        batch = np.stack([xin[s0:s0 + CLIP] for s0 in starts]).astype(np.float32)
        bt = torch.from_numpy(batch).to(dev)
        preds = []
        for i in range(0, len(bt), 8):
            b = bt[i:i + 8]
            p1 = model(b)
            p2 = model(torch.from_numpy(_flip(b.cpu().numpy())).to(dev))
            p = 0.5 * (p1 + torch.from_numpy(_flip(p2.cpu().numpy())).to(dev))
            preds.append(p.cpu().numpy())
        preds = np.concatenate(preds)
    for k, s0 in enumerate(starts):
        out[s0:s0 + CLIP] += w * preds[k]
        wsum[s0:s0 + CLIP] += w
    out = out / wsum
    out = out[:n50]
    out = out - out[:, :1]  # root relative

    res = np.empty((F, 17, 3))
    for j in range(17):
        for c in range(3):
            res[:, j, c] = np.interp(t_src, t50, out[:, j, c])
    return res


def relative_depth(mb: np.ndarray, rtm_z: np.ndarray) -> np.ndarray:
    """Per-joint depth relative to the pelvis for our 25 joints, F x J, in MotionBERT units.

    rtm_z: RTMW3D relative depth (metres) for our joints, F x J; it is rescaled to MotionBERT units
    per video by matching the spread of the two on the shared joints.
    """
    I = S.IDX
    F = len(mb)
    dz = np.zeros((F, S.J))
    for h, n in H36M_FROM_OURS.items():
        dz[:, I[n]] = mb[:, h, 2]
    # scale RTMW3D depth differences into MotionBERT units
    shared = [I[n] for n in H36M_FROM_OURS.values()]
    pel_rtm = 0.5 * (rtm_z[:, I["l_hip"]] + rtm_z[:, I["r_hip"]])
    a = (rtm_z[:, shared] - pel_rtm[:, None]).ravel()
    b = dz[:, shared].ravel()
    k = float(np.dot(a, b) / max(np.dot(a, a), 1e-9))
    k = k if k > 0 else float(np.std(b) / max(np.std(a), 1e-9))
    for n, p in PARENT.items():
        dz[:, I[n]] = dz[:, I[p]] + k * (rtm_z[:, I[n]] - rtm_z[:, I[p]])
    return dz
