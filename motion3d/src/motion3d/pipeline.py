"""End-to-end: video -> normalised mp4 -> 2D+depth pose -> 3D fit -> kinematics -> strokes -> result.json."""

from __future__ import annotations

import json
import subprocess
import logging
import gzip
import math
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import fit as FT
from . import kinematics as K
from . import racket as RK
from . import skeleton as S
from . import strokes as ST
from . import thumbs as TH
from .pose import PoseTrack, extract
from .uncertainty import metric_uncertainty
from .video import normalize, probe

log = logging.getLogger(__name__)

Progress = Callable[[str, float], None]
MAX_STROKE_TURN_DEG = 120.0  # a hip turn larger than this in one "swing" is the player turning round
RACKET_MIN_DETECTED = 0.6  # hide racket speed when the blade was seen in fewer of the frames before contact
MAX_FIT_REPROJ_PX = 40.0  # a diverged fit (seen at ~1500 px on a steep overhead view); normal clips are 3-8 px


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


def write_result(job_dir: Path, result: dict) -> None:
    """result.json plus a gzip copy next to it (the server sends that one: ~3.5x smaller)."""
    raw = json.dumps(result, separators=(",", ":")).encode()
    (job_dir / "result.json").write_bytes(raw)
    tmp = job_dir / f"result.json.gz.{threading.get_ident()}.tmp"
    tmp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    tmp.replace(job_dir / "result.json.gz")  # written after result.json, so the server sees it as fresh


class _BallThread:
    """BA.track_ball started before the fit, in a worker process of flightpool (so the tracker's Python work does
    not compete with the fit for the GIL; a thread if the pool cannot start). With handedness "auto" it guesses
    the hand from the 2D wrists; result(hand) re-runs the tracker if the pipeline settles on the other hand."""

    def __init__(self, vid, track, fps, handedness):
        from . import ball as BA
        self.vid, self.track, self.fps = vid, track, fps
        self.hand = handedness if handedness in ("left", "right") else BA.racket_side(track.kp2d, track.score)
        self.res = self.err = self.fut = self.th = None
        try:
            from . import flightpool as FP
            self.fut = FP.call("ball", "track_ball", vid, track, fps=fps, hand=self.hand)
        except Exception as e:  # noqa: BLE001
            log.warning("ball tracker process not started (%s); using a thread", e)
            self.th = threading.Thread(target=self._run, daemon=True, name="ball-track")
            self.th.start()

    def _run(self):
        from . import ball as BA
        try:
            self.res = BA.track_ball(self.vid, self.track, fps=self.fps, hand=self.hand)
        except BaseException as e:  # noqa: BLE001 - surfaced in result()
            self.err = e

    def result(self, hand: str) -> dict:
        from . import ball as BA
        if hand != self.hand:
            if self.fut is not None:
                self.fut.cancel()
            return BA.track_ball(self.vid, self.track, fps=self.fps, hand=hand)
        if self.fut is not None:
            try:
                return self.fut.result()
            except Exception as e:  # noqa: BLE001 - worker died: run it here
                log.warning("ball tracker process failed (%s); tracking here", e)
                return BA.track_ball(self.vid, self.track, fps=self.fps, hand=hand)
        self.th.join()
        if self.err is not None:
            raise self.err
        return self.res


def analyse(job_dir: Path, src_video: Path | None, height_m: float = 1.75, handedness: str = "auto",
            focal_px: float | None = None, progress: Progress | None = None, device: str = "cuda",
            fit_iters: int = 1500, depth_source: str = "motionbert", racket: bool = True,
            table_corners: list | None = None) -> dict:
    prog = progress or (lambda s, p: None)
    timings: dict[str, float] = {}  # wall seconds per stage, saved in result["timings"]
    t_all = t_stage = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal t_stage
        now = time.perf_counter()
        timings[name] = round(timings.get(name, 0.0) + now - t_stage, 2)
        t_stage = now

    job_dir.mkdir(parents=True, exist_ok=True)
    vid = job_dir / "video.mp4"
    if src_video is not None and not vid.exists():
        prog("Converting video", 0.01)
        normalize(src_video, vid)
    info = probe(vid)
    # the soundtrack (ball clicks) for contact timing and rallies; video.mp4 itself has no audio
    wav = job_dir / "audio.wav"
    src_any = src_video or next((p_ for p_ in job_dir.glob("source.*")), None)
    if not wav.exists() and src_any is not None:
        try:
            from . import audio as AU
            if AU.has_audio(src_any):
                subprocess.run([AU._ffmpeg(), "-y", "-v", "error", "-i", str(src_any), "-vn", "-ac", "1", "-ar", "48000",
                                "-c:a", "pcm_s16le", str(wav)], check=True)
        except Exception as e:  # noqa: BLE001
            log.warning("audio extraction failed: %s", e)
    lap("video")

    pose_path = job_dir / "pose.npz"
    if pose_path.exists():
        track = PoseTrack.load(pose_path)
    else:
        def pp(i, n):
            prog(f"Finding the body: frame {i}/{n}", 0.03 + 0.62 * i / max(n, 1))
        track = extract(vid, device=device, progress=pp)
        track.save(pose_path)
    lap("pose")
    # the 2D ball tracker needs only the video and the 2D pose: it runs in a thread (ffmpeg + OpenCV, GIL released)
    # while the 3D fit runs on the GPU; the flight-fit worker processes start now too
    ball_bg = _BallThread(vid, track, track.fps, handedness)

    # table first: a calibration from tapped corners (or a clear 4-corner top) also gives the focal length
    prog("Finding the table", 0.655)
    cal, tinfo = None, {}
    try:
        from . import table as TB
        from .fit import default_focal
        f_def = focal_px or default_focal(track.width, track.height)
        if table_corners:
            cal, tinfo = TB.calib_from_taps(np.asarray(table_corners, float), track.width, track.height, f_def)
            tinfo["method"] = "user_taps"
        else:
            cal, tinfo = TB.calibrate(vid, track, f_def)
        if cal is not None and not TB.plausible(cal):
            log.info("table calibration rejected: %s", cal.summary())
            cal = None
        if cal is not None and focal_px is None and cal.method.startswith("corners"):
            focal_px = float(cal.focal_px)
    except Exception as e:  # never fail the analysis because of the table
        log.warning("table calibration failed: %s", e)
        cal = None
    lap("table")
    prog("Fitting 3D skeleton", 0.66)
    from . import nlf as NLF  # optional occlusion-robust 3D joints for hidden arms/legs (M3D_NLF, see nlf.py)
    nlf_d = NLF.for_fit(job_dir, track, focal_px, device)
    lap("nlf")
    fitres = FT.fit(track, height_m=height_m, focal_px=focal_px, device=device, iters=fit_iters, depth_source=depth_source,
                    progress=lambda i, n: prog("Fitting 3D skeleton", 0.66 + 0.24 * i / n),
                    **({"nlf_data": nlf_d} if nlf_d is not None else {}))
    lap("fit")
    if not np.isfinite(fitres.reproj_px) or fitres.reproj_px > MAX_FIT_REPROJ_PX:
        raise RuntimeError(f"3D fit failed (skeleton drawn back onto the video is {fitres.reproj_px:.0f} px off the body). "
                           "Steep camera angles or the player leaving the frame cause this: film side-on at hip-chest height "
                           "with the whole body in view.")
    fps = track.fps
    scene: dict = {}
    if cal is not None:
        try:
            px_m = fitres.focal_px / float(np.median(fitres.joints_cam[fitres.valid][:, S.IDX["l_hip"], 2]))
            con = FT.foot_contacts(fitres.kp2d, fitres.score, fitres.valid, track.fps, px_m)
            tb = TB.scene_table(cal, fitres.joints_cam, fitres.kp2d, fitres.score, fitres.valid, fitres.R_world,
                                fitres.origin_cam, track.fps, fitres.focal_px, track.width, track.height, con, FT.FOOT_POINTS)
            tb["source"] = tinfo.get("method")
            # the body's depth is ~15-20 % off on low views; a much larger foot offset means a wrong calibration
            if tinfo.get("method") == "user_taps" or float(np.hypot(tb["foot_offset_m"][0], tb["foot_offset_m"][2])) < 1.2:
                scene["table"] = tb
            else:
                log.info("table placement rejected (feet %.2f m off the calibrated floor)",
                         float(np.hypot(tb["foot_offset_m"][0], tb["foot_offset_m"][2])))
        except Exception as e:  # noqa: BLE001
            log.warning("table placement failed: %s", e)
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
    n_turns = 0
    for k_fr, fr in enumerate(found):
        nxt = found[k_fr + 1]["start"] if k_fr + 1 < len(found) else None
        mets = ST.stroke_metrics(P, ser, fr, fps, hand, height_m=height_m, next_start=nxt)
        if min(abs(mets.get("pelvis_rotation", 0.0)), abs(mets.get("trunk_rotation", 0.0))) > MAX_STROKE_TURN_DEG:  # whole body turning round (walking off), not a swing; both hips and shoulders (hip direction is unreliable in end-on views)
            n_turns += 1
            continue
        typ, conf = ST.classify(P, fr, fps, hand)
        strokes.append({
            "id": len(strokes) + 1, "ball_contact_frame": round(ST.ball_contact_frame(fr, fps), 2), "type": typ, "type_confidence": round(conf, 2), "frames": fr,
            "metrics": {k: {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                            "value": round(float(v), 4) if np.isfinite(v) else None,
                            "uncertainty": metric_uncertainty(k, v)} for k, v in mets.items()},
        })

    # ball contact from the sound of the hit (3-5 ms vs hand-labelled contacts, eval/audio) where it is clear
    rallies = []
    if wav.exists() and strokes:
        try:
            from . import audio as AU
            smp, sr = AU.load_audio(wav)
            evs = AU.onsets(smp, sr)
            dist = float(np.median(fitres.joints_cam[valid][:, S.IDX["l_hip"], 2]))
            off = dist / 343.0  # sound travel time to the phone
            ct = AU.contact_times(evs, [(s["frames"]["contact"] / fps, 0.15) for s in strokes], offset=off)
            for s, c in zip(strokes, ct):
                if c is not None:
                    s["ball_contact_frame"] = round(c["t"] * fps, 2)
                    s["contact_source"] = "sound"
                    s["contact_confidence"] = round(c["confidence"], 2)
                else:
                    s["contact_source"] = "arm"
            hits = [e["t"] - off for e in evs if e.get("kind") == "hit"]
            rallies = [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
                       for r in AU.rallies(hits, len(valid) / fps, pose_activity=ser["hand_speed"], activity_fps=fps)]
        except Exception as e:  # noqa: BLE001
            log.warning("audio analysis failed: %s", e)
    lap("strokes")
    # racket head (experimental): colour tracking of the blade around each contact
    rk = None
    # stroke thumbnails (GET /api/jobs/{id}/thumbs/{frame}.jpg) from frames the racket stage decodes anyway
    thumb_frames = {math.floor(s["ball_contact_frame"] + 0.5) for s in strokes} | \
        {s["frames"][k] for s in strokes for k in ("start", "backswing_end", "contact", "end")}
    shutil.rmtree(job_dir / "thumbs", ignore_errors=True)  # a re-analysis may move the crops

    def thumb_hook(t, img):
        TH.save_from_frame(job_dir, t, img, track.kp2d, track.score, track.valid, track.bbox)
    blade_meas: dict = {}  # blade outline measurements, made while the racket stage has the frames decoded
    blade_res = None
    if racket and strokes:
        from . import blade as BL
        uv_hand = BL._project(fitres.joints_cam, fitres.focal_px, track.width, track.height)[:, hidx]

        def blade_hook(sid, res, ppm, fc):
            blade_meas[sid] = BL.measure_window(res, ppm, fc, uv_hand,
                                                fitres.joints_cam[:, S.IDX[("r" if hand == "right" else "l") + "_wrist"], 2])
        try:
            rk = RK.track_racket(vid, track.kp2d, track.score, fitres.joints_cam, fitres.R_world, fitres.origin_cam,
                                 fitres.focal_px, fps, track.width, track.height, strokes, hand,
                                 progress=lambda i, n: prog(f"Tracking the racket: swing {i}/{n}", 0.93 + 0.06 * i / n),
                                 frame_hook=thumb_hook, hook_frames=thumb_frames, window_hook=blade_hook)
            ser["racket_speed"] = rk.speed
            meta["racket_speed"] = {"label": "Racket head speed (experimental)", "unit": "m/s", "group": "speed"}
        except Exception as e:  # never fail the analysis because of the racket
            log.warning("racket tracking failed: %s", e)
    lap("racket")
    if rk is not None and blade_meas and len(blade_meas) == len(strokes):
        try:  # blade face angle (experimental); never fail the analysis because of it
            from . import blade as BL
            blade_res = BL.blade_orientation(vid, rk, fitres, strokes, fps, hand, pose=track, measurements=blade_meas)
        except Exception as e:  # noqa: BLE001
            log.warning("blade orientation failed: %s", e)
    lap("blade")
    blade_frames = [None] * len(valid)  # result.racket.blade: one entry per frame, good frames only
    for s in strokes:
        b = blade_res["per_stroke"].get(s["id"]) if blade_res else None
        good_b = b is not None and b["quality"] == "good"
        ang = b["face_angle_deg"] if good_b else None
        s["metrics"]["racket_face_angle"] = {
            "label": ST.METRIC_INFO["racket_face_angle"][0], "unit": ST.METRIC_INFO["racket_face_angle"][1],
            "help": ST.METRIC_INFO["racket_face_angle"][2], "value": ang,
            "uncertainty": (b["face_angle_unc_deg"] if good_b else None) if b else metric_uncertainty("racket_face_angle", ang)}
        s["face_class"] = b["face_class"] if good_b else None
        s["hitting_face"] = b["hitting_face"] if b else None
        if b:
            se = b["series"]
            for t, g, c, n in zip(se["frames"], se["good"], se["center_world"], se["normal_world"]):
                if g and c is not None and n is not None and n[0] is not None and 0 <= t < len(blade_frames):
                    blade_frames[t] = {"frame": int(t), "center": c, "normal": n}
    for s in strokes:
        r = rk.per_stroke.get(s["id"]) if rk else None
        det = r["racket_detected_fraction"] if r else None
        v = r["peak_racket_speed"] if (r and det >= RACKET_MIN_DETECTED) else None
        for k, val in (("peak_racket_speed", v), ("racket_detected_fraction", det)):
            s["metrics"][k] = {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                               "value": round(float(val), 4) if val is not None and np.isfinite(val) else None,
                               "uncertainty": metric_uncertainty(k, val)}

    # ball (experimental): 2D tracker, then physics fits of the flights to and from the racket in 3D
    ball_out = bres = None
    if cal is not None and strokes:
        try:
            from . import ball as BA
            from . import ball3d as B3
            prog("Tracking the ball", 0.99)
            bres = ball_bg.result(hand) if ball_bg is not None else BA.track_ball(vid, track, fps=fps, hand=hand)
            if rk is not None and np.isfinite(rk.head_world).any():
                head_cam = rk.head_world @ fitres.R_world + fitres.origin_cam
            else:
                head_cam = np.full((len(valid), 3), np.nan)
            hh = "r" if hand == "right" else "l"
            Pc = fitres.joints_cam
            fa = Pc[:, S.IDX[f"{hh}_hand_mid"]] - Pc[:, S.IDX[f"{hh}_elbow"]]
            proxy = Pc[:, S.IDX[f"{hh}_hand_mid"]] + 0.15 * fa / (np.linalg.norm(fa, axis=1, keepdims=True) + 1e-9)
            head_cam = np.where(np.isfinite(head_cam), head_cam, proxy)  # racket head, or hand + 15 cm along the forearm
            from . import flightpool as FP  # the same as B3.analyse_flights, its fits spread over processes
            ball_out = FP.analyse_flights(bres, cal, head_cam, fps, strokes, fitres.R_world, fitres.origin_cam)
            ball_out["tracked_fraction"] = round(float(np.isfinite(np.asarray(bres["frames"]["x"], float)).mean()), 3)
            log.info("ball: %d 3D flights, %d landings", len(ball_out["flights"]), len(ball_out["landings"]))
        except Exception as e:  # noqa: BLE001 - never fail the analysis because of the ball
            log.warning("ball tracking failed: %s", e)
            ball_out = None
    lap("ball")
    match_out = None
    try:  # match analysis (rallies, who hit, reaction time, placement); never fail the analysis because of it
        from . import match as MA
        match_out = MA.from_pipeline(job_dir, strokes, fps, len(valid), P, hand, bres, ball_out, cal, track.kp2d, track.score,
                                     float(np.median(fitres.joints_cam[valid][:, S.IDX["l_hip"], 2])))
    except Exception as e:  # noqa: BLE001
        log.warning("match analysis failed: %s", e)
    lap("match")
    for s in strokes:
        bi = (s.get("ball") or {})
        bf = (bi.get("in") or {}).get("bounce_frame")
        val = (bf - s["frames"]["backswing_end"]) / fps * 1000 if bf is not None else None
        k = "ready_before_bounce"
        s["metrics"][k] = {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                           "value": round(val) if val is not None else None, "uncertainty": metric_uncertainty(k, val)}
        for k, d in (("ball_speed_in", bi.get("in")), ("ball_speed_out", bi.get("out"))):
            val = d["speed"] if d else None
            s["metrics"][k] = {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                               "value": val, "uncertainty": metric_uncertainty(k, val)}

    if "table" in scene:  # where the player stands relative to the table at contact (pelvis, table frame)
        from . import table as TB
        pel = TB.to_table_frame(0.5 * (P[:, S.IDX["l_hip"]] + P[:, S.IDX["r_hip"]]), scene["table"])
        for s in strokes:
            c = int(s["frames"]["contact"])
            L = scene["table"]["size"][0]
            x = float(pel[c, 0]); behind = -x if x < L / 2 else x - L  # behind the nearer end line (+ = behind)
            for k, val in (("distance_behind_table", behind), ("position_across_table", float(pel[c, 1]))):
                s["metrics"][k] = {"label": ST.METRIC_INFO[k][0], "unit": ST.METRIC_INFO[k][1], "help": ST.METRIC_INFO[k][2],
                                   "value": round(val, 4), "uncertainty": metric_uncertainty(k, val)}

    # per-stroke trust (0..1): playing-arm keypoint confidence, tracking, racket seen, partial / unusual swings
    arm = [S.WB_INDEX[S.IDX[f"{'r' if hand == 'right' else 'l'}_{j}"]] for j in ("shoulder", "elbow", "wrist", "hand_mid")]
    ST.stroke_quality(strokes, track.score[:, arm].mean(1), valid, fps)

    by_type: dict[str, dict] = {}
    for typ in sorted({s["type"] for s in strokes}):
        ss = [s for s in strokes if s["type"] == typ]
        mets = {}
        for k in ST.METRIC_INFO:
            vals = np.array([s["metrics"][k]["value"] for s in ss if s["metrics"].get(k, {}).get("value") is not None], dtype=float)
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
    if n_turns:
        log.info("dropped %d swing candidates where the whole body turned round", n_turns)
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
        "racket": {"tracked": rk is not None, "head_offset_m": round(rk.L, 3) if rk else None,
                   **({"blade": blade_frames, "hitting_face": blade_res.get("hitting_face")} if blade_res else {})},
        "camera": {"focal_px": fitres.focal_px, "focal_source": "user" if focal_px else "default", "pitch_deg": round(fitres.pitch_deg, 1)},
        "scene": scene,
        "skeleton": {"joints": S.JOINTS, "bones": [list(b) for b in S.DRAW_BONES],
                     "bone_lengths_m": {k: round(v, 3) for k, v in fitres.bone_lengths.items()}},
        "frames": {"t": _r(t, 4), "valid": valid.tolist()},
        "pose3d": _r(P, 3),
        "pose2d": _r(np.concatenate([fitres.kp2d if fitres.kp2d_display is None else fitres.kp2d_display, fitres.score[..., None]], -1), 1),
        "series": series_json,
        "series_meta": meta,
        "strokes": strokes,
        "summary": {"n_strokes": len(strokes), "by_type": by_type},
        "rallies": rallies,
        **({"match": match_out} if match_out else {}),
        **({"ball": {k: v for k, v in ball_out.items() if k != "ball3d"}, "ball3d": ball_out["ball3d"]} if ball_out else {}),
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
    lap("measure")
    result["timings"] = timings | {"total": round(time.perf_counter() - t_all, 2)}  # up to here; timings.json adds "write"
    write_result(job_dir, result)
    lap("write")
    timings["total"] = round(time.perf_counter() - t_all, 2)
    (job_dir / "timings.json").write_text(json.dumps(timings))
    log.info("timings (s): %s", timings)
    prog("Done", 1.0)
    return result
