"""Local web server: upload videos, run analyses one at a time in a worker thread, serve results."""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import queue
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import compare as C
from . import references as R
from . import thumbs as TH
from .pipeline import analyse

log = logging.getLogger("motion3d.api")
# Windows can map .js to text/plain via the registry, which browsers refuse for module scripts
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")
ROOT = Path(__file__).resolve().parents[2]


class Store:
    def __init__(self, data_dir: Path):
        self.data = data_dir
        self.jobs_dir = data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.q: queue.Queue[str] = queue.Queue()
        # requeue jobs interrupted by a restart
        for j in self.list():
            if j["status"] in ("queued", "running"):
                self.update(j["id"], status="queued", stage="Waiting", progress=0.0)
                self.q.put(j["id"])

    def path(self, jid: str) -> Path:
        p = (self.jobs_dir / jid).resolve()
        if p.parent != self.jobs_dir.resolve() or not p.exists():
            raise HTTPException(404, "job not found")
        return p

    def get(self, jid: str) -> dict:
        return json.loads((self.path(jid) / "job.json").read_text())

    def update(self, jid: str, **kw) -> dict:
        with self.lock:
            p = self.path(jid) / "job.json"
            d = json.loads(p.read_text())
            d.update(kw)
            p.write_text(json.dumps(d))
            return d

    def list(self) -> list[dict]:
        out = []
        for p in self.jobs_dir.glob("*/job.json"):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                continue
        return sorted(out, key=lambda d: d["created"], reverse=True)


# Job.step: 0 Upload, 1 Prepare video, 2 Find your body, 3 Build 3D skeleton, 4 Measure strokes
_STEPS = (("Converting video", 1), ("Finding the body", 2), ("Fitting 3D skeleton", 3), ("Measuring motion", 4),
          ("Tracking the racket", 4), ("Done", 4))


def stage_step(stage: str) -> int:
    for prefix, step in _STEPS:
        if stage.startswith(prefix):
            return step
    return 0


def error_code(e: BaseException) -> str:
    """Job.error_code for a failed analysis: no_person | decode | other (no_strokes is set on finished jobs)."""
    msg = str(e).lower()
    if "subject not found" in msg or "no person" in msg:
        return "no_person"
    if isinstance(e, subprocess.CalledProcessError) or "decode" in msg or "ffmpeg" in msg or "ffprobe" in msg \
            or "moov atom" in msg or "invalid data" in msg:
        return "decode"
    return "other"


class _Progress:
    """Progress callback: stage, progress, step, and eta_s (from the progress rate), at most ~4 writes/s."""

    def __init__(self, store: Store, jid: str):
        self.store, self.jid = store, jid
        self.t0 = time.monotonic()
        self.last = 0.0
        self.last_key = None

    def __call__(self, stage: str, p: float) -> None:
        now = time.monotonic()
        step = stage_step(stage)
        key = stage.split(":")[0]  # "Finding the body: frame 10/2711" -> throttled; a new stage is always written
        if key == self.last_key and now - self.last < 0.25 and p < 1.0:
            return
        self.last, self.last_key = now, key
        el = now - self.t0
        eta = round(el * (1 - p) / p) if p > 0.04 and el > 3 else None
        self.store.update(self.jid, stage=stage, progress=round(p, 3), step=step, eta_s=eta)


def worker(store: Store, device: str) -> None:
    while True:
        jid = store.q.get()
        try:
            job = store.get(jid)
            jd = store.path(jid)
            src = next((p for p in jd.glob("source.*")), None)
            store.update(jid, status="running", stage="Starting", progress=0.0, step=1, eta_s=None, error_code=None)
            res = analyse(jd, src, height_m=job["height_m"], handedness=job["handedness"], device=device,
                          progress=_Progress(store, jid), table_corners=job.get("table_corners"))
            store.update(jid, status="done", stage="Done", progress=1.0, step=4, eta_s=0,
                         error_code=None if res["summary"]["n_strokes"] else "no_strokes",
                         timings=res.get("timings"))
        except HTTPException:
            pass  # deleted meanwhile
        except Exception as e:  # pragma: no cover
            log.exception("job %s failed", jid)
            try:
                store.update(jid, status="error", error=f"{type(e).__name__}: {e}", stage="Failed", eta_s=None,
                             error_code=error_code(e), trace=traceback.format_exc()[-2000:])
            except Exception:
                pass


class TableBody(BaseModel):
    corners: list[list[float]]  # 4 x [x, y] px in video pixels: near-left, near-right, far-right, far-left


class RefBody(BaseModel):
    label: str


def create_app(data_dir: Path, device: str = "cuda", start_worker: bool = True) -> FastAPI:
    app = FastAPI(title="motion3d")
    # JSON and the web bundle compressed on the fly; video (byte ranges) and images never; result.json is sent
    # pre-compressed (result.json.gz, see get_result), which the middleware leaves alone
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5,
                       exclude_content_types=DEFAULT_EXCLUDED_CONTENT_TYPES + ("video/*", "image/*"))
    store = Store(data_dir)
    app.state.store = store
    if start_worker:
        threading.Thread(target=worker, args=(store, device), daemon=True).start()

    @app.post("/api/jobs")
    async def create_job(file: UploadFile = File(...), height_m: float = Form(1.75), handedness: str = Form("auto"),
                         label: str = Form("")):
        if not (1.0 <= height_m <= 2.3):
            raise HTTPException(400, "height_m must be between 1.0 and 2.3")
        if handedness not in ("auto", "left", "right"):
            raise HTTPException(400, "handedness must be auto, left or right")
        jid = datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        jd = store.jobs_dir / jid
        jd.mkdir(parents=True)
        ext = Path(file.filename or "video.mp4").suffix.lower()[:8] or ".mp4"
        with open(jd / f"source{ext}", "wb") as f:
            shutil.copyfileobj(file.file, f, length=4 << 20)
        job = {"id": jid, "label": label or (file.filename or jid), "created": datetime.now().isoformat(timespec="seconds"),
               "status": "queued", "stage": "Waiting", "progress": 0.0, "height_m": height_m, "handedness": handedness}
        (jd / "job.json").write_text(json.dumps(job))
        store.q.put(jid)
        return job

    @app.get("/api/jobs/{jid}/background.jpg")
    def job_background(jid: str):
        """Still frame with the player removed (median of frames), for tapping the table corners."""
        jd = store.path(jid)
        bg = jd / "background.jpg"
        if not bg.exists():
            import cv2
            from . import table as TB
            from .pose import PoseTrack
            vid = jd / "video.mp4"
            if not vid.exists():
                raise HTTPException(409, "video not ready")
            boxes = PoseTrack.load(jd / "pose.npz").bbox if (jd / "pose.npz").exists() else None
            cv2.imwrite(str(bg), TB.median_background(str(vid), n=60, boxes=boxes), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return FileResponse(bg, media_type="image/jpeg")

    @app.post("/api/jobs/{jid}/table")
    def set_table(jid: str, body: TableBody):
        """Save 4 tapped table-top corners and re-run the analysis (the pose step is cached, ~1 min)."""
        c = body.corners
        if len(c) != 4 or any(len(q) != 2 for q in c):
            raise HTTPException(400, "need 4 corners [x, y]")
        job = store.get(jid)
        if job.get("status") in ("queued", "running"):
            raise HTTPException(409, "job is busy")
        store.update(jid, table_corners=c, status="queued", stage="Waiting", progress=0.0)
        store.q.put(jid)
        return {"ok": True}

    @app.get("/api/jobs")
    def list_jobs():
        return [{k: v for k, v in j.items() if k != "trace"} for j in store.list()]

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str):
        return {k: v for k, v in store.get(jid).items() if k != "trace"}

    @app.delete("/api/jobs/{jid}")
    def delete_job(jid: str):
        shutil.rmtree(store.path(jid), ignore_errors=True)
        return {"ok": True}

    @app.get("/api/jobs/{jid}/result")
    def get_result(jid: str, request: Request):
        jd = store.path(jid)
        p = jd / "result.json"
        if not p.exists():
            raise HTTPException(404, "not ready")
        gz = jd / "result.json.gz"
        if "gzip" in request.headers.get("accept-encoding", "").lower():
            if not gz.exists() or gz.stat().st_mtime < p.stat().st_mtime:  # results written before the .gz existed
                import gzip
                tmp = jd / f"result.json.gz.{threading.get_ident()}.tmp"
                tmp.write_bytes(gzip.compress(p.read_bytes(), compresslevel=6, mtime=0))
                tmp.replace(gz)
            return FileResponse(gz, media_type="application/json",
                                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        return FileResponse(p, media_type="application/json")

    @app.get("/api/jobs/{jid}/thumbs/{frame}.jpg")
    def get_thumb(jid: str, frame: int):
        jd = store.path(jid)
        if not (jd / "video.mp4").exists():
            raise HTTPException(404, "not ready")
        out = TH.get(jd, frame)
        if out is None:
            raise HTTPException(404, "frame not readable or out of range")
        # revalidate (ETag / Last-Modified): a re-analysis remakes the crops under the same URL
        return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.get("/api/jobs/{jid}/video")
    def get_video(jid: str):
        p = store.path(jid) / "video.mp4"
        if not p.exists():
            raise HTTPException(404, "not ready")
        return FileResponse(p, media_type="video/mp4")

    @app.get("/api/references")
    def list_refs():
        return [r.public() for r in R.all_refs(data_dir)]

    @app.post("/api/jobs/{jid}/reference")
    def make_ref(jid: str, body: RefBody):
        jd = store.path(jid)
        if not (jd / "result.json").exists():
            raise HTTPException(409, "job is not finished")
        d = C.save_clip_ref(jd, data_dir, body.label.strip() or jid)
        return {k: d[k] for k in ("id", "label", "kind", "source", "n_strokes")} | {"has_motion": bool(d["motion"])}

    @app.delete("/api/references/{rid}")
    def delete_ref(rid: str):
        if not rid.startswith("clip:"):
            raise HTTPException(400, "only clip references can be deleted")
        p = (data_dir / "references" / f"{rid[5:]}.json").resolve()
        if p.parent != (data_dir / "references").resolve():
            raise HTTPException(400, "bad id")
        p.unlink(missing_ok=True)
        return {"ok": True}

    @app.get("/api/jobs/{jid}/compare")
    def compare(jid: str, ref: str):
        jd = store.path(jid)
        if not (jd / "result.json").exists():
            raise HTTPException(409, "job is not finished")
        refs = {r.id: r for r in R.all_refs(data_dir)}
        if ref not in refs:
            raise HTTPException(404, "reference not found")
        res = json.loads((jd / "result.json").read_text())
        return JSONResponse(C.compare(res, refs[ref], jd))

    dist = ROOT / "web" / "dist"
    if dist.exists():
        @app.middleware("http")
        async def no_cache_index(request, call_next):  # the bundle names change on each build; never serve a stale index
            resp = await call_next(request)
            if not request.url.path.startswith(("/api/", "/assets/")):
                resp.headers["Cache-Control"] = "no-cache"
            return resp

        @app.get("/jobs/{rest:path}")
        def spa(rest: str):  # client-side routes
            # the bundle is built with base "./", so a deep link like /jobs/<id> asks for /jobs/assets/<file>
            i = rest.find("assets/")
            if i >= 0:
                f = (dist / rest[i:]).resolve()
                if f.parent == (dist / "assets").resolve() and f.is_file():
                    return FileResponse(f)
                raise HTTPException(404, "not found")
            return FileResponse(dist / "index.html")
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="motion3d local server")
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 lets a phone on the same Wi-Fi upload")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    import uvicorn
    uvicorn.run(create_app(a.data, a.device), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
