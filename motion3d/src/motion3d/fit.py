"""Fit a metric 3D skeleton with constant bone lengths to per-frame 2D keypoints + relative depth.

Model: pinhole camera (focal f px, principal point at image centre). Unknowns are the camera-frame
3D positions of every joint in every frame, one length per bone (shared by all frames, left and
right pulled together), and a depth scale for the network's relative depth.

Loss terms
- reprojection: projected joints match the 2D keypoints (Huber, weighted by keypoint confidence)
- depth: joint depth relative to the pelvis follows the network's relative depth (weak)
- bones: each bone keeps its length in every frame
- scale: shank + thigh + torso = 0.779 x the subject's height (anthropometric prior)
- smoothness: small penalty on 3D acceleration (lets real fast motion through)

Afterwards the camera-frame result is rotated into a floor-aligned world frame (see SCHEMA.md).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from . import skeleton as S
from .pose import PoseTrack

log = logging.getLogger(__name__)


@dataclass
class Fit3D:
    joints_world: np.ndarray     # F x J x 3
    joints_cam: np.ndarray       # F x J x 3
    kp2d: np.ndarray             # F x J x 2 (after left/right fixes and gap filling)
    score: np.ndarray            # F x J
    valid: np.ndarray            # F
    bone_lengths: dict[str, float]
    R_world: np.ndarray          # 3x3, world = R @ (cam - origin)
    origin_cam: np.ndarray       # 3
    focal_px: float
    pitch_deg: float
    reproj_px: float
    raw_bone_cv: float
    depth_scale: float
    depth_rel: np.ndarray | None = None  # F x J depth target relative to the pelvis (m), diagnostic
    kp2d_display: np.ndarray | None = None  # F x J x 2 smoothed keypoints for drawing (smooth_2d_display)


# ---------------------------------------------------------------- 2D clean-up

_CHAINS = {
    "arm": ["shoulder", "elbow", "wrist", "hand_index", "hand_mid", "hand_pinky"],
    "leg": ["hip", "knee", "ankle", "bigtoe", "heel"],
}


def fix_left_right(kp: np.ndarray, sc: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Undo frame-to-frame left/right label swaps per limb chain (common in side views)."""
    kp, sc = kp.copy(), sc.copy()
    swaps = 0
    last = None
    for t in range(len(kp)):
        if not valid[t]:
            continue
        if last is not None:
            for parts in _CHAINS.values():
                li = [S.IDX["l_" + p] for p in parts]
                ri = [S.IDX["r_" + p] for p in parts]
                same = np.linalg.norm(kp[t, li] - kp[last, li], axis=1).sum() + np.linalg.norm(kp[t, ri] - kp[last, ri], axis=1).sum()
                swap = np.linalg.norm(kp[t, ri] - kp[last, li], axis=1).sum() + np.linalg.norm(kp[t, li] - kp[last, ri], axis=1).sum()
                if swap < 0.5 * same:
                    kp[t, li], kp[t, ri] = kp[t, ri].copy(), kp[t, li].copy()
                    sc[t, li], sc[t, ri] = sc[t, ri].copy(), sc[t, li].copy()
                    swaps += 1
        last = t
    return kp, sc, swaps


def fill_gaps(x: np.ndarray, valid: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation over short invalid runs along axis 0. Returns (x, new_valid)."""
    x = x.copy()
    v = valid.copy()
    F = len(valid)
    t = 0
    while t < F:
        if valid[t]:
            t += 1
            continue
        s = t
        while t < F and not valid[t]:
            t += 1
        e = t  # first valid after gap
        if s > 0 and e < F and (e - s) <= max_gap:
            a, b = x[s - 1], x[e]
            for k in range(s, e):
                w = (k - s + 1) / (e - s + 1)
                x[k] = (1 - w) * a + w * b
            v[s:e] = True
    return x, v


def smooth_2d_display(kp: np.ndarray, sc: np.ndarray, valid: np.ndarray, fps: float, px_per_m: float) -> np.ndarray:
    """Steadier 2D keypoints for drawing on the video (the fit itself uses the raw ones).

    Per joint: low-confidence points (< 0.3) and isolated spikes (> 40 px off a 9-frame median with
    score < 0.6) are replaced by linear interpolation over at most 0.3 s; then the speed-adaptive
    zero-lag filter of kinematics.adaptive_lowpass (near-raw above ~2 m/s, 3 Hz when still), with the
    speed thresholds converted to pixels at the subject's distance."""
    from scipy.ndimage import median_filter

    from .kinematics import adaptive_lowpass
    kp = kp.astype(np.float64).copy()
    F = len(kp)
    if F < 16:
        return kp
    med = median_filter(kp, size=(9, 1, 1), mode="nearest")
    off = np.linalg.norm(kp - med, axis=-1)
    bad = (sc < 0.3) | ((off > 40.0) & (sc < 0.6)) | ~valid[:, None]
    max_gap = int(round(0.3 * fps))
    for j in range(kp.shape[1]):
        good = ~bad[:, j]
        if good.sum() < 2:
            continue
        x, _ = fill_gaps(kp[:, j], good, max_gap)
        kp[:, j] = x
    return adaptive_lowpass(kp, fps, hi_hz=min(24.0, 0.4 * fps), lo_hz=3.0, v_lo=0.6 * px_per_m, v_hi=2.0 * px_per_m)


# ---------------------------------------------------------------- depth target clean-up

# joints whose depth comes from per-frame RTMW3D offsets to a parent joint (see lifter.relative_depth)
from .lifter import PARENT as CHILD_PARENT  # noqa: E402


def smooth_child_depth(dz: np.ndarray, fps: float, cutoff_hz: float = 4.0) -> np.ndarray:
    """Robustly low-pass the depth offsets of hands/feet/ears relative to their parent joint.

    Those offsets come from the per-frame RTMW3D depth and flicker by 3-8 cm RMS above 6 Hz (the
    MotionBERT joints by 1-3 mm), which made feet slide and hands wobble in depth. The offset's size
    is fixed by the bone length and the 2D keypoints in the fit anyway; the target only has to say
    in front or behind, which changes slowly. Median (5 frames) against spikes, then zero-lag
    Butterworth."""
    from scipy.ndimage import median_filter

    from .kinematics import lowpass
    dz = dz.copy()
    med = max(3, int(round(5 * fps / 60.0)) | 1)
    for n, p in CHILD_PARENT.items():
        j, k = S.IDX[n], S.IDX[p]
        off = median_filter(dz[:, j] - dz[:, k], size=med, mode="nearest")
        if len(off) > 15:
            off = lowpass(off, fps, cutoff_hz)
        dz[:, j] = dz[:, k] + off
    return dz


# ---------------------------------------------------------------- fit

# depth_source -> MotionBERT checkpoints whose relative depth is averaged ([] = RTMW3D depth only).
# "motionbert" is the default; the others are alternatives benchmarked in eval/lifters/README.md.
DEPTH_SOURCES = {
    "motionbert": ["ft_h36m"],
    "rtmw3d": [],
    "mb_pretrain": ["pretrain"],
    "mb_lite": ["lite_global"],
    "mb_ens": ["ft_h36m", "pretrain"],
    "mb_rtm_avg": ["ft_h36m"],
}

def default_focal(width: int, height: int) -> float:
    """Phone main camera, ~26 mm equivalent; video crops to ~65 deg horizontal FOV on the long side."""
    long_side = max(width, height)
    return 0.5 * long_side / np.tan(np.radians(65.0) / 2)


def _init_depth(kp: np.ndarray, sc: np.ndarray, f: float, height_m: float) -> np.ndarray:
    """Per-frame pelvis depth from pixel lengths of long bones vs their prior metric lengths."""
    names = ["l_thigh", "r_thigh", "l_shank", "r_shank", "l_torso", "r_torso", "l_upper_arm", "r_upper_arm"]
    bones = {b[0]: (S.IDX[b[1]], S.IDX[b[2]]) for b in S.BONES}
    num = np.zeros(len(kp))
    den = np.zeros(len(kp))
    for n in names:
        a, b = bones[n]
        lpx = np.linalg.norm(kp[:, a] - kp[:, b], axis=1)
        w = np.minimum(sc[:, a], sc[:, b])
        L = S.prior_length(n, height_m)
        # foreshortening only shrinks pixel length; take the less foreshortened via max later
        num += w * L
        den += w * lpx
    z = f * num / np.maximum(den, 1e-3)
    # foreshortening biases z upward; robust: lower envelope over a 1 s window
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    z = uniform_filter1d(minimum_filter1d(z, size=31), size=31) * 1.05
    return z


def fit(track: PoseTrack, height_m: float = 1.75, focal_px: float | None = None,
        device: str = "cuda", iters: int = 1500, progress=None, depth_source: str = "motionbert",
        w_depth: float = 3.0, learn_depth_scale: bool = False, w_smooth: float = 0.5, w_pz: float = 0.5,
        floor: str = "blend", up_cam: np.ndarray | None = None,
        floor_plane_cam: tuple[np.ndarray, float] | None = None, w_floor: float = 0.0,
        child_depth_hz: float = 4.0, occ_smooth: float = 30.0, w_contact: float = 3.0,
        nlf_data: dict | str | None = None, nlf_2d: bool = True, nlf_score: float = 1.0, nlf_thr: float = 0.5,
        nlf_joints: str = "arms", w_nlf: float = 0.0, nlf_vis: float = 0.0, nlf_hz: float = 6.0,
        nlf_sigma: float = 0.1, nlf_arms_only: bool = False) -> Fit3D:
    """up_cam / floor_plane_cam (optional, e.g. from a table calibration, eval/table/): world up as a camera-frame
    unit vector, or the floor plane (n, d) with n . X + d = 0 in camera metres (n = up). Either replaces the
    feet-based floor direction; floor_plane_cam also fixes the floor height (only meaningful when the metric
    scale of the calibration and of the height prior agree). Defaults (None) keep the feet-based frame.
    w_floor > 0 (with floor_plane_cam): extra loss pulling the lowest foot point of every frame onto that floor
    (3 cm above it, sigma 2 cm), which makes the absolute distance observable without the height prior.
    child_depth_hz: low-pass (Hz) for the depth offsets of hands, feet and ears relative to their parent joint
    (see smooth_child_depth); 0 keeps the raw per-frame offsets.
    occ_smooth: extra smoothness for joints the 2D detector is unsure about (weight 1 + occ_smooth * (1 - conf)^2),
    so hidden joints follow a smooth path instead of the detector's noise.
    w_contact: weight of the planted-foot loss: foot points that stand still in the image (foot_contacts) keep
    the same 3D position from frame to frame.
    nlf_data (optional, nlf.load_or_run or a path to nlf.npz): NLF-S joints on sampled frames.
    nlf_2d: where the 2D detector is unsure (score < nlf_thr) the 2D keypoint of elbows and wrists
    (nlf_joints="arms", the default; "limbs" adds knees/ankles, which raised foot jitter) is blended towards NLF's projected joint, with score up to
    nlf_score x NLF confidence, fading out as the detector's score reaches nlf_thr. This feeds the lifter and the
    reprojection term; Fit3D.kp2d/score keep the detector's values.
    w_nlf > 0: also a bone-direction loss:
    arm, leg and shoulder/hip-line bones point the way NLF's do (low-passed at nlf_hz), residual |unit bone - NLF
    direction| in units of nlf_sigma; per frame weighted by NLF's confidence and by how unsure the 2D is
    (nlf_vis + (1 - nlf_vis) * (1 - 2D weight of the bone's less visible end)), so it mostly steers hidden joints."""
    import torch

    F = len(track.valid)
    kp = track.kp2d[:, S.WB_INDEX].astype(np.float64)
    sc = track.score[:, S.WB_INDEX].astype(np.float64)
    k3 = track.kp3d[:, S.WB_INDEX].astype(np.float64)
    valid = track.valid.copy()

    kp, sc, n_swaps = fix_left_right(kp, sc, valid)
    if isinstance(nlf_data, str):  # a path to an nlf.npz (eval scripts pass kwargs as JSON)
        nlf_data = dict(np.load(nlf_data))
    max_gap = int(round(0.3 * track.fps))
    kp_f, valid_f = fill_gaps(kp.reshape(F, -1), valid, max_gap)
    kp = kp_f.reshape(F, S.J, 2)
    zrel, _ = fill_gaps(k3[:, :, 2], valid, max_gap)
    sc_f, _ = fill_gaps(sc, valid, max_gap)
    sc = np.where(valid[:, None], sc, 0.3 * sc_f)  # interpolated frames get low weight
    valid = valid_f
    if valid.sum() < 10:
        raise RuntimeError("subject not found in enough frames")

    # carry first/last valid frame outward so every frame has numbers
    vi = np.flatnonzero(valid)
    kp[: vi[0]] = kp[vi[0]]; kp[vi[-1] + 1:] = kp[vi[-1]]
    zrel[: vi[0]] = zrel[vi[0]]; zrel[vi[-1] + 1:] = zrel[vi[-1]]
    kp_det, sc_det = kp, sc  # the detector's keypoints, returned in Fit3D and used for the reported reprojection
    w2d_det = np.clip((np.where(valid[:, None], sc, 0.0) - 0.2) / 0.6, 0, 1)
    if nlf_data is not None and nlf_2d:
        kp, sc = nlf_fill_2d(kp, sc, valid, nlf_data, track.width, track.height, nlf_score, nlf_thr, nlf_joints)
    w2d = np.where(valid[:, None], sc, 0.0)
    w2d = np.clip((w2d - 0.2) / 0.6, 0, 1)

    f = float(focal_px or default_focal(track.width, track.height))
    cx, cy = track.width / 2, track.height / 2

    # raw bone length variability (diagnostic): pixel bone length / pelvis depth estimate
    zr = _init_depth(kp, w2d + 1e-3, f, height_m)

    pelvis_rel = 0.5 * (zrel[:, S.IDX["l_hip"]] + zrel[:, S.IDX["r_hip"]])
    dz = zrel - pelvis_rel[:, None]  # RTMW3D relative depth, metres (approx)
    if depth_source not in DEPTH_SOURCES:
        raise ValueError(f"depth_source must be one of {sorted(DEPTH_SOURCES)}")
    variants = DEPTH_SOURCES[depth_source]
    if variants:
        from . import lifter
        unit_px = min(track.width, track.height) / 2.0
        sc_in = np.where(valid[:, None], sc, 0.3)
        dzs = [lifter.relative_depth(lifter.lift(kp, sc_in, track.fps, track.width, track.height, device=device, variant=v), zrel)
               * unit_px * zr[:, None] / f for v in variants]
        if depth_source == "mb_rtm_avg":  # test-time average of MotionBERT and RTMW3D relative depth
            dzs.append(dz)
        dz = np.mean(dzs, axis=0)
    if child_depth_hz > 0:
        dz = smooth_child_depth(dz, track.fps, child_depth_hz)

    Z0 = zr[:, None] + dz
    X0 = (kp[..., 0] - cx) * Z0 / f
    Y0 = (kp[..., 1] - cy) * Z0 / f
    P0 = np.stack([X0, Y0, Z0], -1)

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    tt = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    P = torch.nn.Parameter(tt(P0))
    bone_idx = torch.tensor(S.BONE_PAIRS, device=dev)
    L0 = np.array([np.median(np.linalg.norm(P0[valid][:, a] - P0[valid][:, b], axis=-1)) for a, b in S.BONE_PAIRS])
    Lp = np.array([S.prior_length(n, height_m) for n, _, _ in S.BONES])
    logL = torch.nn.Parameter(tt(np.log(np.clip(0.5 * L0 + 0.5 * Lp, 0.02, 1.0))))
    log_dscale = torch.nn.Parameter(tt(np.zeros(1)))

    kp_t, w_t, dz_t = tt(kp), tt(w2d), tt(dz)
    valid_t = tt(valid.astype(float))
    sym = torch.tensor(S.symmetric_pairs(), device=dev)
    chain = [[i for i, (n, _, _) in enumerate(S.BONES) if n in (f"l_{c}", f"r_{c}")] for c in S.STATURE_CHAIN]
    target_chain = S.STATURE_CHAIN_FRACTION * height_m
    lp_t = tt(Lp)
    if w_floor > 0 and floor_plane_cam is not None:
        feet_i = torch.tensor([S.IDX[n] for n in ("l_heel", "r_heel", "l_bigtoe", "r_bigtoe")], device=dev)
        fn_t = tt(np.asarray(floor_plane_cam[0], float))

    # px-equivalent of 1 m at the subject: f / depth
    px_per_m = float(f / np.median(zr[valid]))
    # hands blur at contact (low confidence exactly when they are fastest): keep their extra smoothing small
    occ_j = np.full(S.J, occ_smooth)
    for n in S.JOINTS:
        if "wrist" in n or "hand" in n:
            occ_j[S.IDX[n]] = 0.1 * occ_smooth
    ws_t = tt(1.0 + occ_j[None] * (1.0 - w2d) ** 2)[1:-1]
    contact = foot_contacts(kp_det, sc_det, valid, track.fps, px_per_m) if w_contact > 0 else None
    if contact is not None:
        c_idx = torch.tensor([S.IDX[n] for n in FOOT_POINTS], device=dev)
        c_mask = tt(contact[1:] & contact[:-1])
    sigma_px = 3.0
    dt = 1.0 / track.fps
    nlf_t = _nlf_targets(nlf_data, F, track.fps, w2d, nlf_vis, nlf_hz, nlf_arms_only, tt) if (nlf_data is not None and w_nlf > 0) else None

    params = [P, logL] + ([log_dscale] if learn_depth_scale else [])
    opt = torch.optim.Adam(params, lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-4)
    for it in range(iters):
        opt.zero_grad()
        Z = P[..., 2].clamp(min=0.3)
        u = f * P[..., 0] / Z + cx
        v = f * P[..., 1] / Z + cy
        r = torch.sqrt((u - kp_t[..., 0]) ** 2 + (v - kp_t[..., 1]) ** 2 + 1e-6) / sigma_px
        huber = torch.where(r < 1, 0.5 * r ** 2, r - 0.5)
        l_reproj = (w_t * huber).sum() / w_t.sum().clamp(min=1)

        pel_z = 0.5 * (P[:, S.IDX["l_hip"], 2] + P[:, S.IDX["r_hip"], 2])
        dz_fit = P[..., 2] - pel_z[:, None]
        l_depth = ((dz_fit - torch.exp(log_dscale) * dz_t) ** 2 * (w_t > 0)).sum() / (w_t > 0).sum().clamp(min=1)
        l_depth = l_depth * px_per_m ** 2 / sigma_px ** 2

        L = torch.exp(logL)
        blen = torch.linalg.norm(P[:, bone_idx[:, 0]] - P[:, bone_idx[:, 1]], dim=-1)
        l_bone = (((blen - L[None]) * px_per_m / sigma_px) ** 2).mean()
        l_sym = (((L[sym[:, 0]] - L[sym[:, 1]]) * px_per_m / sigma_px) ** 2).sum()
        l_prior = (((L - lp_t) / (0.15 * lp_t)) ** 2).mean()  # weak: ±15% around anthropometric
        chain_len = sum(L[c].mean() for c in chain)
        l_scale = ((chain_len - target_chain) / (0.01 * height_m)) ** 2

        acc = (P[2:] - 2 * P[1:-1] + P[:-2]) / dt ** 2  # m/s^2
        l_smooth = ((acc / 150.0) ** 2 * ws_t[..., None]).mean()
        l_contact = torch.zeros((), device=dev)
        if contact is not None:
            dv = torch.linalg.norm(P[1:, c_idx] - P[:-1, c_idx], dim=-1) * px_per_m / 1.0  # px per frame
            l_contact = (c_mask * dv ** 2).sum() / c_mask.sum().clamp(min=1)
        # pelvis depth drifts are the least observable: smooth them more
        pz = pel_z
        l_pz = ((((pz[2:] - 2 * pz[1:-1] + pz[:-2]) / dt ** 2) / 20.0) ** 2).mean()
        l_dscale = (log_dscale ** 2).sum() / 0.3 ** 2

        l_floor = torch.zeros((), device=dev)
        if w_floor > 0 and floor_plane_cam is not None:
            fh = P[:, feet_i] @ fn_t + float(floor_plane_cam[1])      # height of foot points above the floor
            r_f = (fh.min(dim=1).values - 0.03) / 0.02
            l_floor = (torch.where(r_f.abs() < 1, 0.5 * r_f ** 2, r_f.abs() - 0.5) * valid_t).sum() / valid_t.sum().clamp(min=1)
        l_nlf = torch.zeros((), device=dev)
        if nlf_t is not None:
            ia, ib, d_t, wn_t = nlf_t
            vb = P[:, ib] - P[:, ia]
            ub = vb / torch.linalg.norm(vb, dim=-1, keepdim=True).clamp(min=1e-4)
            r_n = torch.linalg.norm(ub - d_t, dim=-1) / nlf_sigma
            l_nlf = (wn_t * torch.where(r_n < 1, 0.5 * r_n ** 2, r_n - 0.5)).sum() / valid_t.sum().clamp(min=1)
        loss = l_reproj + w_depth * l_depth + w_nlf * l_nlf + 2.0 * l_bone + l_sym + 0.2 * l_prior + l_scale + w_smooth * l_smooth + w_pz * l_pz + l_dscale + w_floor * l_floor + w_contact * l_contact
        loss.backward()
        opt.step()
        sched.step()
        if progress and it % 100 == 0:
            progress(it, iters)
        if it % 500 == 0:
            log.info("it %d loss %.3f reproj %.3f depth %.3f bone %.3f smooth %.3f", it, loss.item(), l_reproj.item(),
                     l_depth.item(), l_bone.item(), l_smooth.item())

    Pc = P.detach().cpu().numpy().astype(np.float64)
    Lf = torch.exp(logL).detach().cpu().numpy()
    Z = Pc[..., 2]
    u = f * Pc[..., 0] / Z + cx
    v = f * Pc[..., 1] / Z + cy
    err = np.sqrt((u - kp_det[..., 0]) ** 2 + (v - kp_det[..., 1]) ** 2)
    good = (w2d_det > 0.5)
    reproj = float(np.median(err[good])) if good.any() else float("nan")

    # raw bone variability: unconstrained init P0 bone lengths
    raw = np.array([np.linalg.norm(P0[valid][:, a] - P0[valid][:, b], axis=-1) for a, b in S.BONE_PAIRS])
    raw_cv = float(np.median(raw.std(1) / np.maximum(raw.mean(1), 1e-6)))

    if floor_plane_cam is not None:
        up_cam = floor_plane_cam[0]
    R, origin, pitch = world_frame(Pc, valid, floor=floor, up=up_cam,
                                   floor_d=None if floor_plane_cam is None else float(floor_plane_cam[1]))
    Pw = (Pc - origin) @ R.T
    return Fit3D(
        joints_world=Pw, joints_cam=Pc, kp2d=kp_det, score=sc_det, valid=valid,
        bone_lengths={n: float(Lf[i]) for i, (n, _, _) in enumerate(S.BONES)},
        R_world=R, origin_cam=origin, focal_px=f, pitch_deg=pitch, reproj_px=reproj,
        raw_bone_cv=raw_cv, depth_scale=float(np.exp(log_dscale.item())), depth_rel=dz,
        kp2d_display=smooth_2d_display(kp_det, sc_det, valid, track.fps, px_per_m),
    )


NLF_FILL = {"arms": ["elbow", "wrist"], "limbs": ["elbow", "wrist", "knee", "ankle"]}


def nlf_fill_2d(kp: np.ndarray, sc: np.ndarray, valid: np.ndarray, d: dict, width: int, height: int,
                score: float = 1.0, thr: float = 0.5, joints: str = "limbs") -> tuple[np.ndarray, np.ndarray]:
    """Blend unsure 2D keypoints towards NLF's projected joints (see fit(nlf_2d=...)). Returns new (kp, sc)."""
    from . import nlf as NL
    F = len(kp)
    step = int(d["meta"][1])
    Jd, Ud = NL.dense(d, F, max_gap=2 * step + 1)
    f_n = float(d["meta"][0])  # project with the focal NLF was given: its 2D is what it saw in the image
    have = np.isfinite(Jd[..., 0]).all(1) & valid
    kp, sc = kp.copy(), sc.copy()
    for side in "lr":
        for n in NLF_FILL[joints]:
            j, k = S.IDX[f"{side}_{n}"], NL.SMPL[f"{side}_{n}"]
            X = Jd[have, k]
            uv = f_n * X[:, :2] / np.maximum(X[:, 2:], 0.3) + np.array([width / 2, height / 2])
            c = score * 0.05 ** 2 / (0.05 ** 2 + Ud[have, k] ** 2)
            s0 = sc[have, j]
            c_eff = c * np.clip(1 - s0 / thr, 0, 1)
            a = c_eff / np.maximum(c_eff + s0, 1e-6)
            kp[have, j] = (1 - a[:, None]) * kp[have, j] + a[:, None] * uv
            sc[have, j] = np.maximum(s0, c_eff)
    return kp, sc


def _nlf_targets(d: dict, F: int, fps: float, w2d: np.ndarray, vis: float, hz: float, arms_only: bool, tt):
    """Per-frame unit bone directions from NLF (camera frame) and their weights, for the fit's NLF loss."""
    import torch

    from . import nlf as NL
    from .kinematics import lowpass
    step = int(d["meta"][1]) if "meta" in d else 3
    Jd, Ud = NL.dense(d, F, max_gap=2 * step + 1)
    have = np.isfinite(Jd[..., 0]).all(1)
    if have.sum() < 10:
        return None
    # fill frames without NLF by the nearest sampled value (their weight is 0), then low-pass
    t = np.arange(F); src = np.flatnonzero(have)
    near = src[np.clip(np.searchsorted(src, t), 0, len(src) - 1)]
    Jd = np.where(have[:, None, None], Jd, Jd[near])
    if hz > 0 and F > 15:
        Jd = lowpass(Jd, fps, hz)
    bones = NL.BONE_MAP[:NL.ARM_BONES] if arms_only else NL.BONE_MAP
    ia = np.array([S.IDX[a] for a, _, _, _ in bones]); ib = np.array([S.IDX[b] for _, b, _, _ in bones])
    na = np.array([NL.SMPL[a] for _, _, a, _ in bones]); nb = np.array([NL.SMPL[b] for _, _, _, b in bones])
    dv = Jd[:, nb] - Jd[:, na]
    dv /= np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-6)
    u2 = Ud[:, na] ** 2 + Ud[:, nb] ** 2
    conf = np.where(have[:, None], 0.05 ** 2 / (0.05 ** 2 + u2), 0.0)
    gate = vis + (1 - vis) * (1 - np.minimum(w2d[:, ia], w2d[:, ib]))
    dev = tt(np.zeros(1)).device
    return (torch.tensor(ia, device=dev), torch.tensor(ib, device=dev), tt(dv), tt(conf * gate))


FOOT_POINTS = ("l_heel", "l_bigtoe", "l_ankle", "r_heel", "r_bigtoe", "r_ankle")


def foot_contacts(kp: np.ndarray, sc: np.ndarray, valid: np.ndarray, fps: float, px_per_m: float,
                  v_max: float = 0.25, min_s: float = 0.08) -> np.ndarray:
    """F x 6 bool: foot points (FOOT_POINTS) planted on the floor. The camera is static, so a planted foot
    stands still in the image: 2D speed (median-filtered) under v_max m/s for at least min_s seconds, with a
    confident detection. Heel, toe and ankle of one foot share the foot's decision per point."""
    from scipy.ndimage import median_filter, binary_opening
    F = len(kp)
    out = np.zeros((F, len(FOOT_POINTS)), bool)
    k = max(3, int(round(0.05 * fps)) | 1)
    for j, n in enumerate(FOOT_POINTS):
        i = S.IDX[n]
        x = median_filter(kp[:, i], size=(k, 1), mode="nearest")
        v = np.linalg.norm(np.gradient(x, axis=0), axis=-1) * fps / px_per_m
        ok = (v < v_max) & (sc[:, i] > 0.4) & valid
        out[:, j] = binary_opening(ok, structure=np.ones(max(2, int(round(min_s * fps)))))
    return out


# ---------------------------------------------------------------- world frame

def _fit_plane(pts: np.ndarray, iters: int = 300, thr: float = 0.03, rng=None) -> tuple[np.ndarray, float]:
    rng = rng or np.random.default_rng(0)
    best, best_in = None, -1
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ s[0]
        inl = np.abs(pts @ n + d) < thr
        if inl.sum() > best_in:
            best_in, best = inl.sum(), inl
    q = pts[best]
    c = q.mean(0)
    _, _, vt = np.linalg.svd(q - c)
    n = vt[-1]
    return n, -n @ c


def world_frame(Pc: np.ndarray, valid: np.ndarray, floor: str = "planted", up: np.ndarray | None = None,
                floor_d: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Rotation and origin taking camera coords (x right, y down, z forward) to the world frame.

    up (optional): known world-up unit vector in camera coords (e.g. from a table calibration); skips the
    feet-based floor direction. floor_d (optional, with up): floor plane up . X + floor_d = 0 (camera metres);
    replaces the feet-based floor height.

    floor="blend": halfway between the two (best on the synthetic test when the phone is roughly level).
    floor="planted": up = normal of a plane fitted to slow-moving foot points (works for a tilted camera,
    but depth errors tilt it by 4-15°); floor="level": assume the phone was level (up = camera up)."""
    feet = [S.IDX[n] for n in ("l_heel", "r_heel", "l_bigtoe", "r_bigtoe")]
    pts = Pc[valid][:, feet].reshape(-1, 3)
    # planted feet: keep points that are among the lowest (largest camera y) per frame
    cam_down = np.array([0.0, 1.0, 0.0])
    fixed_up = up is not None
    up = -cam_down if up is None else np.asarray(up, float) / np.linalg.norm(up)
    if fixed_up and up @ cam_down > 0:
        raise ValueError("up must point up in the camera frame (negative camera y)")
    try:
        if floor == "level" or fixed_up:
            raise StopIteration
        # only frames where a foot point is slow (planted)
        vel = np.linalg.norm(np.diff(Pc[:, feet], axis=0), axis=-1)
        vel = np.concatenate([vel[:1], vel])[valid].reshape(-1)
        planted = pts[vel < np.percentile(vel, 40)]
        if len(planted) > 50:
            n, _ = _fit_plane(planted)
            if n @ cam_down > 0:
                n = -n
            # trust it only if it is within 35 deg of camera-up (phone roughly level)
            if np.degrees(np.arccos(np.clip(n @ up, -1, 1))) < 35:
                if floor == "blend":  # halfway between the feet plane and a level phone
                    n = n + up
                    n /= np.linalg.norm(n)
                up = n
    except StopIteration:
        pass
    except Exception as e:  # pragma: no cover
        log.warning("floor fit failed: %s", e)

    lh, rh = Pc[valid][:, S.IDX["l_hip"]], Pc[valid][:, S.IDX["r_hip"]]
    ls, rs = Pc[valid][:, S.IDX["l_shoulder"]], Pc[valid][:, S.IDX["r_shoulder"]]
    left = ((lh - rh) + (ls - rs)).mean(0)
    left -= (left @ up) * up
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    R = np.stack([left, up, fwd])  # rows: world x (left), y (up), z (facing)

    # origin: floor point under the mean pelvis
    pel = 0.5 * (lh + rh)
    foot_h = (Pc[valid][:, feet] @ up)
    floor_h = np.percentile(foot_h, 5) if floor_d is None or not fixed_up else -float(floor_d)
    pel_mean = pel.mean(0)
    origin = pel_mean - ((pel_mean @ up) - floor_h) * up
    pitch = float(np.degrees(np.arcsin(np.clip(-(up @ np.array([0, 0, 1.0])), -1, 1))))
    return R, origin, pitch
