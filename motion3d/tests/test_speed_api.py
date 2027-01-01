"""Server additions: gzip result, thumbnails, job step / error codes; fast frame reading and racket helpers."""
import gzip
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "jobs" / "demo6730"


def _tiny_video(path: Path, n: int = 30, w: int = 160, h: int = 120) -> None:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for i in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[:, :, 1] = (i * 7) % 255
        cv2.rectangle(img, (10 + i, 20), (50 + i, 100), (255, 255, 255), -1)
        vw.write(img)
    vw.release()


def test_parallel_reader_matches_plain_read(tmp_path):
    from motion3d.frames import ParallelReader
    v = tmp_path / "v.mp4"
    _tiny_video(v)
    cap = cv2.VideoCapture(str(v))
    ref = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        ref.append(img)
    got = list(ParallelReader(v, workers=3))
    assert [i for i, _ in got] == list(range(len(ref)))
    assert all(np.array_equal(a, b) for (_, a), b in zip(got, ref))
    sub = [3, 4, 5, 17, 29]
    got = dict(ParallelReader(v, sub, workers=2))
    assert sorted(got) == sub and all(np.array_equal(got[i], ref[i]) for i in sub)


def test_frame_cache_plan_and_fallback(tmp_path):
    from motion3d.racket2d import FrameCache
    v = tmp_path / "v.mp4"
    _tiny_video(v)
    cap = cv2.VideoCapture(str(v))
    ref = [cap.read()[1] for _ in range(30)]
    fc = FrameCache(str(v), size=50, plan=list(range(5, 20)))
    for t in (5, 6, 10, 19, 2, 25, 7):  # in plan, skipped ahead, then behind / outside the plan (seek)
        assert np.array_equal(fc.get(t), ref[t])


def test_median4_and_max3_exact():
    from motion3d.racket2d import _max3, _median4
    rng = np.random.default_rng(0)
    a = [rng.integers(0, 256, (7, 9, 3), dtype=np.uint8) for _ in range(4)]
    ref = np.median(np.stack(a), axis=0).astype(np.int16)
    assert np.array_equal(_median4(*a), ref)
    x = rng.integers(-300, 300, (7, 9, 3)).astype(np.int16)
    assert np.array_equal(_max3(x), x.max(-1))


def test_lift_cache_key_changes_with_input():
    from motion3d.lifter import _lift_key
    kp = np.zeros((5, 25, 2)); sc = np.ones((5, 25))
    k1 = _lift_key(kp, sc, 60.0, 1920, 1080, "ft_h36m")
    kp2 = kp.copy(); kp2[2, 3, 0] = 1e-3
    assert k1 == _lift_key(kp.copy(), sc, 60.0, 1920, 1080, "ft_h36m")
    assert k1 != _lift_key(kp2, sc, 60.0, 1920, 1080, "ft_h36m")
    assert k1 != _lift_key(kp, sc, 60.0, 1920, 1080, "pretrain")


def test_web_ready_detects_h264_cfr(tmp_path):
    from motion3d.video import web_ready
    v = tmp_path / "v.mp4"
    _tiny_video(v)  # mp4v, not H.264
    assert not web_ready(v)
    h = tmp_path / "h.mp4"
    try:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(v), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(h)], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("ffmpeg with libx264 not available")
    assert web_ready(h)


def test_stage_steps_and_error_codes():
    from motion3d.api import error_code, stage_step
    assert stage_step("Converting video") == 1
    assert stage_step("Finding the body: frame 10/100") == 2
    assert stage_step("Fitting 3D skeleton") == 3
    assert stage_step("Tracking the racket: swing 2/9") == 4
    assert stage_step("Waiting") == 0
    assert error_code(RuntimeError("subject not found in enough frames")) == "no_person"
    assert error_code(subprocess.CalledProcessError(1, "ffmpeg")) == "decode"
    assert error_code(ValueError("boom")) == "other"


@pytest.mark.skipif(not (REAL / "result.json").exists(), reason="demo job not present")
def test_api_gzip_result_and_thumbs(tmp_path):
    import shutil

    from fastapi.testclient import TestClient

    from motion3d.api import create_app
    data = tmp_path / "data"
    jd = data / "jobs" / "job1"
    jd.mkdir(parents=True)
    shutil.copy(REAL / "result.json", jd / "result.json")
    if (REAL / "pose.npz").exists():
        shutil.copy(REAL / "pose.npz", jd / "pose.npz")
    _tiny_video(jd / "video.mp4", n=10, w=320, h=240)
    (jd / "job.json").write_text(json.dumps({"id": "job1", "label": "x", "created": "2026-12-29T10:00:00", "status": "done",
                                             "stage": "Done", "progress": 1.0, "height_m": 1.8, "handedness": "auto"}))
    c = TestClient(create_app(data, start_worker=False))
    r = c.get("/api/jobs/job1/result", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"
    assert r.json()["job_id"] == json.loads((jd / "result.json").read_text())["job_id"]  # client decodes
    assert (jd / "result.json.gz").exists()
    assert json.loads(gzip.decompress((jd / "result.json.gz").read_bytes())) == json.loads((jd / "result.json").read_text())
    r = c.get("/api/jobs/job1/result", headers={"Accept-Encoding": "identity"})
    assert r.status_code == 200 and "content-encoding" not in r.headers
    r = c.get("/api/jobs/job1/thumbs/3.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[0] == 240
    assert (jd / "thumbs" / "3.jpg").exists()
    # video is never gzipped (range requests)
    r = c.get("/api/jobs/job1/video", headers={"Accept-Encoding": "gzip", "Range": "bytes=0-99"})
    assert r.status_code == 206 and "content-encoding" not in r.headers
    # API JSON lists are compressed when large enough
    r = c.get("/api/references", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200


def test_frame_cache_hook_sees_each_frame_once(tmp_path):
    from motion3d.racket2d import FrameCache
    v = tmp_path / "v.mp4"
    _tiny_video(v)
    cap = cv2.VideoCapture(str(v))
    ref = [cap.read()[1] for _ in range(30)]
    seen = {}
    fc = FrameCache(str(v), size=50, plan=sorted(set(range(10, 15)) | {2, 12, 25}), hook=lambda t, img: seen.setdefault(t, []).append(img),
                    hook_frames={2, 12, 25})
    for t in range(10, 15):
        fc.get(t)
    fc.finish_hooks()
    assert sorted(seen) == [2, 12, 25] and all(len(x) == 1 for x in seen.values())
    assert all(np.array_equal(seen[t][0], ref[t]) for t in seen)
