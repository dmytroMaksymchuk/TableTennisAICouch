"""Video probing and normalisation (ffmpeg)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    n_frames: int
    duration_s: float


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def probe(path: Path) -> VideoInfo:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_packets,duration:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    d = json.loads(out.stdout)
    s = d["streams"][0]
    rate = s.get("avg_frame_rate") or s.get("r_frame_rate")
    if not rate or rate == "0/0":
        rate = s["r_frame_rate"]
    fps = float(Fraction(rate))
    nominal = float(Fraction(s["r_frame_rate"])) if s.get("r_frame_rate") not in (None, "0/0") else fps
    if abs(nominal - fps) / fps < 0.02:  # phones record slightly variable rates around a nominal one
        fps = nominal
    dur = float(s.get("duration") or d.get("format", {}).get("duration") or 0)
    n = int(s.get("nb_read_packets") or round(dur * fps))
    return VideoInfo(int(s["width"]), int(s["height"]), fps, n, dur or n / fps)


def _stream_props(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,start_time:stream_side_data=rotation:stream_tags=rotate",
         "-of", "json", str(path)], capture_output=True, text=True, check=True)
    st = json.loads(out.stdout).get("streams", [{}])
    return st[0] if st else {}


def web_ready(path: Path, max_height: int = 1080) -> bool:
    """Already what normalize() would make (H.264 4:2:0, constant frame rate, upright, small enough)?
    Then a remux (no re-encode) is enough."""
    try:
        return _web_ready(_stream_props(path), max_height)
    except Exception:
        return False


def _web_ready(s: dict, max_height: int) -> bool:
    if s.get("codec_name") != "h264" or s.get("pix_fmt") not in ("yuv420p", "yuvj420p"):
        return False
    if min(int(s.get("width", 0)), int(s.get("height", 0))) > max_height or not s.get("width"):
        return False
    rot = [sd.get("rotation") for sd in s.get("side_data_list", []) if "rotation" in sd]
    if any(r not in (None, 0, "0") for r in rot) or s.get("tags", {}).get("rotate", "0") not in ("0", 0):
        return False
    avg, nom = s.get("avg_frame_rate"), s.get("r_frame_rate")
    if not avg or avg == "0/0" or Fraction(avg) != Fraction(nom):  # variable frame rate: needs -fps_mode cfr
        return False
    if abs(float(s.get("start_time") or 0.0)) > 1e-3:  # offset start / edit list: transcode so t = frame / fps
        return False
    return True


def normalize(src: Path, dst: Path, max_height: int = 1080) -> VideoInfo:
    """Transcode to H.264 mp4, constant frame rate at the source's rate, upright, <= max_height.

    The browser plays this file and the pose stage reads this same file, so frame indices agree.
    A source that is already like that is only remuxed (stream copy + faststart), which takes a second.
    """
    if web_ready(src, max_height):
        try:
            subprocess.run([_ffmpeg(), "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-an", "-c:v", "copy",
                            "-movflags", "+faststart", str(dst)], check=True)
            return probe(dst)
        except subprocess.CalledProcessError:
            pass  # fall back to a full transcode
    info = probe(src)
    fps = info.fps
    # keep common rates exact (59.94 etc.)
    rate = str(Fraction(fps).limit_denominator(1001))
    vf = f"scale=-2:'min({max_height},ih)'" if max(info.width, info.height) > 0 else "null"
    if info.width < info.height:  # portrait: limit the width instead
        vf = f"scale='min({max_height},iw)':-2"
    cmd = [
        _ffmpeg(), "-y", "-v", "error", "-i", str(src),
        "-map", "0:v:0", "-an",
        "-vf", vf, "-fps_mode", "cfr", "-r", rate,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(dst),
    ]
    subprocess.run(cmd, check=True)
    return probe(dst)
