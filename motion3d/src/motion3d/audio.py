"""Ball-click audio events for table-tennis video (numpy + scipy only, ffmpeg for decoding).

Ball-racket and ball-table impacts are short (1-3 ms) broadband clicks with most energy in
2-8 kHz. Audio is sampled at 48 kHz, so an impact can be timed to well under 1 ms, against
16.7 ms per video frame at 60 fps.

Public API
----------
load_audio(video_path, sr=48000)            -> (samples float32 mono, sr) or None
onsets(samples, sr)                         -> [{t, strength, kind, loud_db, centroid, decay_ms, ...}]
av_offset(onset_times, visual_event_times)  -> {offset, confidence, n_matched, residual_ms}
rallies(hit_times, duration, pose_activity=None, activity_fps=None) -> [{start, end, n_hits}]
contact_times(onsets, stroke_windows, offset=0) -> [{t, confidence, kind, ...} | None] per window

Typical use::

    x, sr = load_audio(video)                  # None -> no audio track, skip
    ev = onsets(x, sr)
    hits = [e["t"] for e in ev if e["kind"] == "hit"]
    off = av_offset(hits, visual_contact_times)   # or offset ~ camera distance / 343 m/s
    ct = contact_times(ev, [(t_peak, 0.15) for t_peak in peaks], offset=off["offset"])
    ra = rallies(hits, len(x) / sr, pose_activity=hand_speed, activity_fps=fps)

Accuracy on our clips: eval/audio/README.md.

Sign convention for offsets: ``offset = t_audio - t_video`` for the same physical event; to put
an audio time on the video clock use ``t_video = t_audio - offset``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy import signal

BAND = (2000.0, 8000.0)          # Hz, click band for detection
HOP_S = 0.0005                   # 0.5 ms envelope hop
WIN_S = 0.001                    # 1 ms RMS window
MIN_GAP_S = 0.060                # two real clicks are never closer than ~60 ms
THRESH_DB = 8.0                  # onset = band envelope this many dB above the +-1 s median


# --------------------------------------------------------------------------- loading

def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for cand in (r"C:\ffmpeg\bin\ffmpeg.exe", "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("ffmpeg not found (PATH or C:\\ffmpeg\\bin)")


def has_audio(video_path: str | Path) -> bool:
    ffprobe = str(Path(_ffmpeg()).with_name("ffprobe" + Path(_ffmpeg()).suffix))
    if not os.path.exists(ffprobe):
        ffprobe = shutil.which("ffprobe") or "ffprobe"
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index", "-of", "csv=p=0", str(video_path)],
                         capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() != ""


def load_audio(video_path: str | Path, sr: int = 48000, start: float | None = None,
               duration: float | None = None) -> tuple[np.ndarray, int] | None:
    """Decode the first audio track to mono float32 at ``sr``. None if there is no audio track.

    Time 0 of the returned samples is the container's time 0 (ffmpeg keeps the audio start
    offset by padding/trimming), so audio and video times share a clock up to the recorder's
    own A/V latency (see ``av_offset``).
    """
    video_path = str(video_path)
    if not os.path.exists(video_path) or not has_audio(video_path):
        return None
    cmd = [_ffmpeg(), "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", video_path]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    # aresample=async keeps the audio aligned with the container clock (pads an initial gap)
    cmd += ["-map", "0:a:0", "-vn", "-af", "aresample=async=1:first_pts=0", "-ac", "1",
            "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0 or not out.stdout:
        return None
    x = np.frombuffer(out.stdout, dtype="<f4").astype(np.float32)
    return x, sr


# --------------------------------------------------------------------------- onsets

def _bandpass(x: np.ndarray, sr: int, band=BAND) -> np.ndarray:
    hi = min(band[1], 0.45 * sr)
    sos = signal.butter(4, [band[0], hi], btype="band", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)


def _rolling_median_mad(v: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Median and MAD over a centred window, computed on a decimated grid (fast)."""
    step = max(1, win // 8)
    centres = np.arange(0, len(v), step)
    med = np.empty(len(centres))
    mad = np.empty(len(centres))
    h = win // 2
    for i, c in enumerate(centres):
        seg = v[max(0, c - h): c + h + 1]
        m = np.median(seg)
        med[i] = m
        mad[i] = np.median(np.abs(seg - m))
    return np.interp(np.arange(len(v)), centres, med), np.interp(np.arange(len(v)), centres, mad)


def band_envelope(samples: np.ndarray, sr: int, band=BAND, hop_s: float = HOP_S,
                  win_s: float = WIN_S) -> tuple[np.ndarray, np.ndarray, float]:
    """RMS envelope of the band-passed signal and its level above the local background.

    Returns (env, db_above_background, frame_rate). Background = running median of the
    envelope over +-1 s, so steady hall noise, voices and far tables set the floor.
    """
    y = _bandpass(np.asarray(samples, dtype=np.float64), sr, band)
    hop = max(1, int(round(hop_s * sr)))
    win = max(hop, int(round(win_s * sr)))
    e = np.sqrt(np.convolve(y * y, np.ones(win) / win, mode="same")[::hop]) + 1e-9
    fr = sr / hop
    bg, _ = _rolling_median_mad(e, int(2.0 * fr))
    db = 20 * np.log10(e / np.maximum(bg, 1e-9))
    return e, db, fr


def _refine(y_band: np.ndarray, sr: int, t0: float, search_s: float = 0.004) -> float:
    """Sub-ms onset: first sample where the Hilbert envelope crosses 30 % of the local peak."""
    i0 = int(round((t0 - search_s) * sr))
    i1 = int(round((t0 + search_s) * sr))
    i0, i1 = max(0, i0), min(len(y_band), i1)
    if i1 - i0 < 8:
        return t0
    seg = y_band[i0:i1]
    env = np.abs(signal.hilbert(seg))
    env = np.convolve(env, np.ones(5) / 5, mode="same")
    k = int(np.argmax(env))
    pre = env[: k + 1]
    base = np.median(np.abs(y_band[max(0, i0 - int(0.02 * sr)): i0])) if i0 > 0 else 0.0
    thr = base + 0.3 * (env[k] - base)
    below = np.nonzero(pre < thr)[0]
    j = below[-1] + 1 if len(below) else 0
    # linear interpolation between j-1 and j
    if 0 < j <= k:
        a, b = env[j - 1], env[j]
        frac = (thr - a) / (b - a) if b != a else 0.0
        return (i0 + j - 1 + frac) / sr
    return (i0 + j) / sr


def _features(x: np.ndarray, y_band: np.ndarray, sr: int, t: float) -> dict:
    """Spectral centroid (0.5-16 kHz, first 3 ms) and band-envelope decay time."""
    i = int(round(t * sr))
    n = int(0.003 * sr)
    seg = x[max(0, i - int(0.0005 * sr)): i + n]
    out = {"centroid": float("nan"), "decay_ms": float("nan"), "lf_ratio": float("nan"),
           "peak": 0.0}
    if len(seg) < n // 2:
        return out
    w = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * w, n=1024)) ** 2
    f = np.fft.rfftfreq(1024, 1 / sr)
    m = (f >= 500) & (f <= min(16000, 0.45 * sr))
    if spec[m].sum() > 0:
        out["centroid"] = float((f[m] * spec[m]).sum() / spec[m].sum())
        lo = (f >= 500) & (f < 2000)
        out["lf_ratio"] = float(spec[lo].sum() / spec[m].sum())
    env = np.abs(signal.hilbert(y_band[max(0, i - 48): i + int(0.03 * sr)]))
    env = np.convolve(env, np.ones(24) / 24, mode="same")
    if len(env):
        k = int(np.argmax(env))
        pk = env[k]
        out["peak"] = float(pk)
        after = np.nonzero(env[k:] < pk * 10 ** (-12 / 20))[0]   # -12 dB decay time
        out["decay_ms"] = float(after[0] / sr * 1000) if len(after) else 30.0
    return out


def onsets(samples: np.ndarray, sr: int, band=BAND, thresh_db: float = THRESH_DB,
           min_gap_s: float = MIN_GAP_S, classify: bool = True) -> list[dict]:
    """Ball-click transients.

    Each onset: ``t`` (s, sub-ms), ``strength`` (band-envelope peak in dB above the
    local background), ``kind`` ('hit' | 'bounce' | 'other' | 'click'), ``centroid`` (Hz), ``decay_ms``.
    ``kind`` is 'click' when ``classify`` is False or when the features do not separate.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.size < sr * 0.05:
        return []
    _, db, fr = band_envelope(x, sr, band)
    dist = max(1, int(round(min_gap_s * fr)))
    peaks, _ = signal.find_peaks(db, height=thresh_db, distance=dist)
    y_band = _bandpass(x, sr, band)
    # spectral features on a 500 Hz high-passed copy: hum / voices would bias the centroid
    x_hp = signal.sosfiltfilt(signal.butter(4, 500.0, btype="high", fs=sr, output="sos"), x)
    res = []
    for p in peaks:
        t0 = p / fr
        t = _refine(y_band, sr, t0)
        ev = {"t": float(t), "strength": float(db[p]), "kind": "click"}
        ev.update(_features(x_hp, y_band, sr, t))
        res.append(ev)
    if classify:
        classify_kinds(res)
    return res


def classify_kinds(evs: list[dict], near_db: float = -10.0) -> None:
    """Label onsets in place: 'hit' / 'bounce' / 'other' / 'click' (undecided).

    What is actually separable on our phone clips (eval/audio/README.md): the filmed player's
    racket hits are the loudest clicks (median 13 dB above table bounces), because the racket is
    the impact nearest the microphone and the blade radiates well. Spectrum alone separates
    hits from bounces only weakly (AUC 0.6-0.8: hits are duller, centroid ~1.8-2.5 kHz vs
    ~3-4 kHz). So:

    * ``loud_db`` = peak level relative to the clip's loud-click level (median of the top 10 %);
    * 'hit'    : short (decay <= 8 ms) and loud_db >= near_db. Soft or off-centre hits are
      quieter and land in 'other'; ``contact_times`` still finds them via the timing prior;
    * 'bounce' : quieter, bright (centroid >= 2.5 kHz), short;
    * 'other'  : quieter and dull, or long decay (voices, shoes, far tables);
    * 'click'  : fewer than 6 onsets, nothing to calibrate against.

    The 'hit' label means "near-field impact"; an opponent's hit far from the camera reads as
    'bounce'/'other'. Use stroke windows (``contact_times``) to attribute hits to strokes.
    """
    for e in evs:
        e.setdefault("loud_db", float("nan"))
    if len(evs) < 6:
        return
    pk = np.array([e.get("peak", 0.0) for e in evs], float)
    pk = np.maximum(pk, 1e-9)
    top = np.sort(pk)[-max(3, len(pk) // 10):]
    ref = float(np.median(top))
    for e, p in zip(evs, pk):
        ld = float(20 * np.log10(p / ref))
        e["loud_db"] = ld
        dec = e.get("decay_ms", 0.0)
        cen = e.get("centroid", float("nan"))
        if dec > 8.0:
            e["kind"] = "other"
        elif ld >= near_db:
            e["kind"] = "hit"
        elif np.isfinite(cen) and cen >= 2500:
            e["kind"] = "bounce"
        else:
            e["kind"] = "other"


# --------------------------------------------------------------------------- A/V offset

def av_offset(onset_times: Sequence[float], visual_event_times: Sequence[float],
              max_offset: float = 0.25, tol: float = 0.012) -> dict:
    """Estimate ``offset = t_audio - t_video`` by robust matching of two event lists.

    Grid-searches the offset in [-max_offset, max_offset] maximising the number of visual
    events with an audio onset within ``tol`` (ties: smaller summed abs residual), then
    refines with the median residual of the matched pairs. ``visual_event_times`` are
    video-clock estimates of the same events (they may be biased; e.g. peak hand speed is
    ~25 ms after contact, so pass peak - 0.025 or pass bias separately).

    confidence in [0, 1]: matched fraction x peak prominence over the second-best offset
    (well separated from ``tol``) x residual tightness.
    """
    a = np.sort(np.asarray(onset_times, float))
    v = np.sort(np.asarray(visual_event_times, float))
    out = {"offset": 0.0, "confidence": 0.0, "n_matched": 0, "n_visual": int(len(v)),
           "residual_ms": float("nan")}
    if len(a) == 0 or len(v) == 0:
        return out
    grid = np.arange(-max_offset, max_offset + 1e-9, 0.001)

    def score(off):
        d = _nearest_diff(v + off, a)
        m = np.abs(d) < tol
        return m.sum(), np.abs(d[m]).sum(), d

    counts = np.empty(len(grid))
    costs = np.empty(len(grid))
    for i, off in enumerate(grid):
        n, c, _ = score(off)
        counts[i], costs[i] = n, c
    best = counts.max()
    if best == 0:
        return out
    cand = np.nonzero(counts == best)[0]
    i = cand[np.argmin(costs[cand])]
    off = grid[i]
    # refine: median residual of matches, iterate twice
    for _ in range(3):
        d = _nearest_diff(v + off, a)
        m = np.abs(d) < tol
        if m.sum() == 0:
            break
        off = off + np.median(d[m])
    d = _nearest_diff(v + off, a)
    m = np.abs(d) < tol
    n = int(m.sum())
    resid = float(1.4826 * np.median(np.abs(d[m] - np.median(d[m]))) * 1000) if n else float("nan")
    # second-best peak at least 2*tol away
    far = np.abs(grid - off) > 2 * tol
    second = counts[far].max() if far.any() else 0
    frac = n / len(v)
    prom = 1.0 - second / max(best, 1)
    tight = float(np.exp(-(resid / (tol * 1000 / 2)) ** 2)) if n else 0.0
    conf = float(np.clip(frac, 0, 1) * np.clip(prom * 2, 0, 1) * (0.5 + 0.5 * tight)) if n >= 3 else 0.0
    out.update(offset=float(off), confidence=conf, n_matched=n, residual_ms=resid,
               second_best_matches=int(second))
    return out


def _nearest_diff(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """For each q, ref_nearest - q (ref sorted)."""
    j = np.searchsorted(ref, q)
    j0 = np.clip(j - 1, 0, len(ref) - 1)
    j1 = np.clip(j, 0, len(ref) - 1)
    d0 = ref[j0] - q
    d1 = ref[j1] - q
    return np.where(np.abs(d0) < np.abs(d1), d0, d1)


# --------------------------------------------------------------------------- rallies

def rallies(onset_times: Sequence[float], duration: float, pose_activity: Sequence[float] | None = None,
            activity_fps: float | None = None, max_gap: float = 1.8, min_hits: int = 3,
            pre_roll: float = 0.5, post_roll: float = 0.5, activity_thresh: float | None = None,
            activity_window: float = 0.5, min_ioi: float = 0.35) -> list[dict]:
    """Group clicks into rallies: consecutive clicks closer than ``max_gap`` seconds.

    Pass the near-field clicks (``kind == 'hit'``): with all clicks, other tables in a club
    hall fill every gap. Groups with fewer than ``min_hits`` clicks are dropped.

    ``pose_activity`` (optional): one value per video frame at ``activity_fps``, e.g. the
    playing-hand speed in m/s. A click is kept only if the activity peaks above
    ``activity_thresh`` (default 35 % of the clip's 95th percentile) within
    +-``activity_window`` s. This removes ball bouncing on the racket or table while the
    player walks, picks up or waits (the hand is slow then).
    Clicks closer than ``min_ioi`` s are one exchange event (a bounce + hit pair, or ball
    bouncing on the racket, which repeats every 0.1-0.35 s); ``n_hits`` counts those events.
    In a rally the near-field player hits are >= ~0.5 s apart.
    Returned: [{start, end, n_hits, first_click, last_click}] (seconds, audio clock).
    """
    t = np.sort(np.asarray(list(onset_times), float))
    if pose_activity is not None and activity_fps and len(t):
        act = np.nan_to_num(np.asarray(pose_activity, float), nan=0.0)
        k = max(1, int(round(activity_window * activity_fps)))
        # running max over +-k frames
        pad = np.pad(act, k, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1).max(axis=1)
        thr = activity_thresh if activity_thresh is not None else 0.35 * np.percentile(act, 95)
        idx = np.clip(np.round(t * activity_fps).astype(int), 0, len(win) - 1)
        t = t[win[idx] >= thr]
    out = []
    if len(t) == 0:
        return out
    groups = np.split(t, np.nonzero(np.diff(t) > max_gap)[0] + 1)
    for g in groups:
        n_ev = 1 + int((np.diff(g) >= min_ioi).sum()) if min_ioi > 0 else len(g)
        if n_ev < min_hits:
            continue
        out.append({"start": float(max(0.0, g[0] - pre_roll)),
                    "end": float(min(duration, g[-1] + post_roll)),
                    "n_hits": n_ev,
                    "first_click": float(g[0]), "last_click": float(g[-1])})
    return out


# --------------------------------------------------------------------------- stroke contacts

def contact_times(onset_list: Sequence[dict], stroke_windows: Iterable[tuple[float, float] | dict],
                  offset: float = 0.0, expect_before_peak: float = 0.020, sigma: float = 0.025,
                  min_confidence: float = 0.25) -> list[dict | None]:
    """Racket-contact time (video clock) for each stroke window, when a confident onset exists.

    ``stroke_windows``: (t_peak, half_width) pairs, or dicts {peak, half_width} / {start, end}
    (video clock, s; typically peak hand speed +- 0.15 s). ``offset`` = t_audio - t_video from
    ``av_offset`` (or the acoustic delay distance/343 m/s when unknown).

    Ball contact precedes peak hand speed by ~15-30 ms. Each onset in the window is scored by
    loudness x kind weight x a Gaussian prior around ``peak - expect_before_peak`` (``sigma``);
    the best one is returned if its confidence >= ``min_confidence``, else None.
    Returned: {t (video clock), t_audio, strength, loud_db, kind, confidence, dt_to_peak_ms}.
    """
    kind_w = {"hit": 1.0, "click": 0.8, "other": 0.5, "bounce": 0.3}
    evs = list(onset_list)
    ts = np.array([e["t"] - offset for e in evs]) if evs else np.zeros(0)
    res: list[dict | None] = []
    for w in stroke_windows:
        if isinstance(w, dict):
            if "peak" in w:
                peak, hw = float(w["peak"]), float(w.get("half_width", 0.15))
                lo, hi = peak - hw, peak + hw
            else:
                lo, hi = float(w["start"]), float(w["end"])
                peak = 0.5 * (lo + hi)
        else:
            peak, hw = float(w[0]), float(w[1])
            lo, hi = peak - hw, peak + hw
        m = (ts >= lo) & (ts <= hi)
        if not m.any():
            res.append(None)
            continue
        idx = np.nonzero(m)[0]
        exp_t = peak - expect_before_peak
        prior = np.exp(-0.5 * ((ts[idx] - exp_t) / sigma) ** 2)
        loud = np.array([evs[i].get("loud_db", np.nan) for i in idx], float)
        loud = np.where(np.isfinite(loud), loud, -10.0)
        lin = 10 ** (np.clip(loud, -30, 6) / 20)                 # amplitude relative to loud clicks
        kw = np.array([kind_w.get(evs[i].get("kind", "click"), 0.5) for i in idx])
        sc = lin * kw * prior
        k = int(np.argmax(sc))
        j = idx[k]
        e = evs[j]
        rest = np.delete(sc, k)
        iso = 1.0 - (rest.max() / sc[k] if len(rest) and sc[k] > 0 else 0.0)
        loud_term = float(np.clip((loud[k] + 24) / 18, 0, 1))   # -24 dB -> 0, -6 dB -> 1
        conf = float(np.clip(prior[k] * (0.3 + 0.7 * loud_term) * (0.5 + 0.5 * iso) * (0.6 + 0.4 * kw[k]), 0, 1))
        if conf < min_confidence:
            res.append(None)
            continue
        res.append({"t": float(ts[j]), "t_audio": float(e["t"]), "strength": float(e["strength"]),
                    "loud_db": float(loud[k]), "kind": e.get("kind", "click"), "confidence": conf,
                    "dt_to_peak_ms": float((ts[j] - peak) * 1000)})
    return res
