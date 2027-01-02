"""Tests for motion3d.audio (synthetic signals; real clips only if present)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from motion3d import audio as A

SR = 48000
ROOT = Path(__file__).resolve().parents[1]


def click(sr=SR, f0=3500.0, dur=0.004, tau=0.0008, amp=1.0, seed=0):
    """Ball-impact-like click: broadband burst with a fast exponential decay."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = np.arange(n) / sr
    env = np.exp(-t / tau)
    tone = np.sin(2 * np.pi * f0 * t) + 0.6 * np.sin(2 * np.pi * 1.7 * f0 * t + 1.0)
    return amp * env * (0.6 * tone + 0.4 * rng.standard_normal(n))


def synth(times, amps=None, dur=None, noise=0.002, seed=1, f0s=None):
    dur = dur or (max(times) + 1.0)
    rng = np.random.default_rng(seed)
    x = noise * rng.standard_normal(int(dur * SR))
    # add some low-frequency hum / speech-band energy that the band-pass must ignore
    tt = np.arange(len(x)) / SR
    x += 0.05 * np.sin(2 * np.pi * 120 * tt) + 0.02 * np.sin(2 * np.pi * 450 * tt)
    amps = amps if amps is not None else [0.3] * len(times)
    f0s = f0s if f0s is not None else [3500.0] * len(times)
    for i, (t, a, f0) in enumerate(zip(times, amps, f0s)):
        c = click(amp=a, f0=f0, seed=i)
        k = int(round(t * SR))
        x[k:k + len(c)] += c
    return x.astype(np.float32)


def test_onsets_timing_submillisecond():
    times = np.round(np.cumsum(np.full(12, 0.55)) + 0.3 + np.linspace(0, 0.01, 12), 5)
    x = synth(list(times))
    ev = A.onsets(x, SR)
    got = np.array([e["t"] for e in ev])
    assert len(got) == len(times)
    err = got - times
    assert np.abs(err).max() < 0.0008, err          # < 0.8 ms
    assert all(e["strength"] > 15 for e in ev)


def test_onsets_min_gap_and_quiet():
    # two clicks 30 ms apart -> one onset; very quiet click below threshold -> none
    x = synth([0.5, 0.53, 1.5], amps=[0.3, 0.3, 0.0005])
    ev = A.onsets(x, SR)
    assert len(ev) == 1 and abs(ev[0]["t"] - 0.5) < 0.001


def test_onsets_empty_and_silent():
    assert A.onsets(np.zeros(100, np.float32), SR) == []
    assert A.onsets(np.zeros(SR, np.float32), SR) == []


def test_classify_loud_vs_quiet():
    rng = np.random.default_rng(3)
    times = np.arange(0.3, 12.0, 0.45)
    loud = rng.random(len(times)) < 0.5
    amps = np.where(loud, 0.4, 0.04)          # -20 dB
    x = synth(list(times), amps=list(amps), f0s=[2000.0 if l else 4500.0 for l in loud])
    ev = A.onsets(x, SR)
    assert len(ev) == len(times)
    kinds = np.array([e["kind"] for e in ev])
    assert (kinds[loud] == "hit").all()
    assert (kinds[~loud] != "hit").all()
    assert (kinds[~loud] == "bounce").mean() > 0.8


def test_av_offset_recovers_shift():
    rng = np.random.default_rng(5)
    vis = np.sort(rng.uniform(1, 60, 40))
    true = 0.037
    aud = vis + true + rng.normal(0, 0.003, len(vis))
    aud = np.concatenate([aud[:32], rng.uniform(0, 60, 60)])       # 8 missed, 60 distractors
    r = A.av_offset(aud, vis)
    assert abs(r["offset"] - true) < 0.002
    assert r["n_matched"] >= 30 and r["confidence"] > 0.5


def test_av_offset_no_relation_low_confidence():
    rng = np.random.default_rng(6)
    vis = np.sort(rng.uniform(0, 60, 25))
    aud = np.sort(rng.uniform(0, 60, 25))
    assert A.av_offset(aud, vis)["confidence"] < 0.3
    assert A.av_offset([], vis)["confidence"] == 0.0


def test_rallies_grouping_and_pose_gate():
    r1 = list(np.arange(2.0, 10.0, 1.0))                 # 8 hits
    pickup = [13.0, 13.2, 13.4]                          # ball bouncing on racket
    r2 = list(np.arange(18.0, 24.0, 0.9))
    lone = [30.0]
    t = r1 + pickup + r2 + lone
    ra = A.rallies(t, 40.0)
    assert [q["n_hits"] for q in ra] == [8, len(r2)]
    assert abs(ra[0]["start"] - 1.5) < 1e-9 and abs(ra[0]["end"] - 9.5) < 1e-9
    # pose gate: hand still during 17-25 s -> second rally removed
    fps = 30.0
    act = np.full(int(40 * fps), 6.0)
    act[int(17 * fps):int(25 * fps)] = 0.5
    ra2 = A.rallies(t, 40.0, pose_activity=act, activity_fps=fps)
    assert len(ra2) == 1 and ra2[0]["n_hits"] == 8


def test_contact_times_prior_and_none():
    evs = [
        {"t": 1.000 - 0.020, "strength": 25, "loud_db": -1, "kind": "hit"},     # true contact
        {"t": 1.000 + 0.090, "strength": 26, "loud_db": 0, "kind": "hit"},      # later, outside prior
        {"t": 1.000 - 0.140, "strength": 14, "loud_db": -14, "kind": "bounce"},  # own-side bounce
        {"t": 3.000 + 0.120, "strength": 12, "loud_db": -16, "kind": "bounce"},  # only a late bounce
    ]
    off = 0.008
    evs_a = [dict(e, t=e["t"] + off) for e in evs]
    res = A.contact_times(evs_a, [(1.0, 0.15), {"peak": 3.0, "half_width": 0.15}, (5.0, 0.15)], offset=off)
    assert res[0] is not None and abs(res[0]["t"] - 0.980) < 1e-9
    assert res[0]["confidence"] > 0.5
    assert res[1] is None and res[2] is None


def _ffmpeg_ok():
    try:
        A._ffmpeg()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _ffmpeg_ok(), reason="ffmpeg not available")
def test_load_audio_roundtrip(tmp_path):
    """Encode synthetic clicks into an mp4 (with a video track) and get them back on time."""
    times = [0.5, 1.25, 2.0, 2.6]
    x = synth(times, dur=3.0)
    raw = tmp_path / "a.f32"
    raw.write_bytes(x.astype("<f4").tobytes())
    mp4 = tmp_path / "v.mp4"
    subprocess.run([A._ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30:d=3",
                    "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(raw),
                    "-c:v", "mpeg4", "-c:a", "aac", "-b:a", "192k", "-shortest", str(mp4)], check=True)
    noaudio = tmp_path / "n.mp4"
    subprocess.run([A._ffmpeg(), "-v", "error", "-y", "-i", str(mp4), "-an", "-c:v", "copy", str(noaudio)], check=True)
    assert A.load_audio(noaudio) is None
    assert A.load_audio(tmp_path / "missing.mp4") is None
    y, sr = A.load_audio(mp4)
    assert sr == SR and abs(len(y) / sr - 3.0) < 0.1
    got = np.array([e["t"] for e in A.onsets(y, sr)])
    assert len(got) == len(times)
    assert np.abs(got - times).max() < 0.002        # AAC priming is compensated by ffmpeg


@pytest.mark.skipif(not (ROOT.parent / "videos" / "IMG_6730.MOV").exists() or not _ffmpeg_ok(),
                    reason="real clip not present")
def test_real_clip_contacts_near_peaks():
    """IMG_6730: audio contacts precede peak hand speed by 0-45 ms for most strokes."""
    import json
    y, sr = A.load_audio(ROOT.parent / "videos" / "IMG_6730.MOV")
    ev = A.onsets(y, sr)
    r = json.loads((ROOT / "data/jobs/demo6730/result.json").read_text())
    n = r["video"]["n_frames"]
    fps = (n - 1) / 45.33          # original file: 2711 frames over 45.33 s of pts
    peaks = np.array([s["frames"]["contact"] for s in r["strokes"]]) / fps
    ct = A.contact_times(ev, [(p, 0.15) for p in peaks])
    d = np.array([c["dt_to_peak_ms"] for c in ct if c is not None])
    assert len(d) >= 0.8 * len(peaks)
    assert np.median(d) < -5 and np.median(d) > -45
