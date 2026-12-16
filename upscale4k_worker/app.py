"""GPU worker HTTP API.

Run on the rented GPU machine:

    UPSCALE4K_TOKEN=... uvicorn server.app:app --host 0.0.0.0 --port 8000

Jobs run one at a time (one GPU). Uploads and downloads are streamed, and
downloads support HTTP Range so an interrupted transfer can resume.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse

from . import engines

DATA = Path(os.environ.get("UPSCALE4K_DATA", "/workspace/upscale4k-jobs"))
TOKEN = os.environ.get("UPSCALE4K_TOKEN", "")
MAX_UPLOAD = int(os.environ.get("UPSCALE4K_MAX_UPLOAD_GB", "200")) * 1024**3


@dataclass
class Job:
    id: str
    filename: str
    engine: str
    preset: str
    target: str
    fmt: str
    state: str = "queued"       # queued | running | done | failed
    stage: str = "queued"
    progress: float = 0.0
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    result_size: int | None = None

    @property
    def dir(self) -> Path:
        return DATA / self.id

    def save(self) -> None:
        tmp = self.dir / "job.json.tmp"
        tmp.write_text(json.dumps(asdict(self)))
        tmp.replace(self.dir / "job.json")


class Queue:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.jobs: dict[str, Job] = {}
        DATA.mkdir(parents=True, exist_ok=True)
        for meta in DATA.glob("*/job.json"):
            job = Job(**json.loads(meta.read_text()))
            if job.state == "running":  # worker restarted mid-job: run it again
                job.state, job.stage, job.progress = "queued", "queued", 0.0
                job.save()
            self.jobs[job.id] = job
        threading.Thread(target=self._worker, daemon=True).start()

    def add(self, job: Job) -> None:
        with self.lock:
            self.jobs[job.id] = job
            job.save()
        self.wake.set()

    def _next(self) -> Job | None:
        with self.lock:
            queued = [j for j in self.jobs.values() if j.state == "queued"]
            return min(queued, key=lambda j: j.created) if queued else None

    def _worker(self) -> None:
        while True:
            job = self._next()
            if job is None:
                self.wake.wait(5)
                self.wake.clear()
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        job.state, job.stage = "running", "starting"
        job.save()

        def progress(p: float, stage: str) -> None:
            job.progress, job.stage = round(p, 4), stage
            job.save()

        spec = engines.JobSpec(source=job.dir / f"input{Path(job.filename).suffix}",
                               workdir=job.dir, engine=job.engine, preset=job.preset,
                               target=job.target, fmt=job.fmt)
        try:
            result = engines.process(spec, progress)
            job.state, job.stage, job.progress = "done", "done", 1.0
            job.result_size = result.stat().st_size
            spec.source.unlink(missing_ok=True)  # free disk; result is all we need now
        except Exception as exc:  # noqa: BLE001 - report any failure to the client
            job.state, job.stage, job.error = "failed", "failed", str(exc)[-2000:]
        job.finished = time.time()
        job.save()

    def busy(self) -> bool:
        return any(j.state in ("queued", "running") for j in self.jobs.values())


def auth(authorization: str = Header(default="")) -> None:
    if not TOKEN:
        raise HTTPException(500, "Server has no UPSCALE4K_TOKEN set")
    if not secrets.compare_digest(authorization, f"Bearer {TOKEN}"):
        raise HTTPException(401, "Bad token")


app = FastAPI(title="upscale4k worker")
queue: Queue | None = None


@app.on_event("startup")
def _startup() -> None:
    global queue
    queue = Queue()


def _q() -> Queue:
    assert queue is not None
    return queue


@app.get("/health", dependencies=[Depends(auth)])
def health() -> dict:
    usage = shutil.disk_usage(DATA)
    return {"ok": True, "gpu": engines.gpu_name(), "engines": engines.available_engines(),
            "formats": list(engines.FORMATS), "busy": _q().busy(),
            "disk_free_gb": round(usage.free / 1024**3, 1)}


@app.post("/jobs", dependencies=[Depends(auth)])
async def create_job(request: Request, filename: str, engine: str = "seedvr2",
                     preset: str = "live-action", target: str = "4k",
                     fmt: str = "mp4-hevc") -> dict:
    if engine not in engines.available_engines():
        raise HTTPException(400, f"Unknown engine {engine}")
    if not engines.available_engines()[engine]:
        raise HTTPException(400, f"Engine {engine} is not installed on this worker")
    if fmt not in engines.FORMATS:
        raise HTTPException(400, f"Unknown format {fmt}")
    if target not in engines.TARGET_SHORT_SIDE:
        raise HTTPException(400, f"Unknown target {target}")
    safe_name = Path(filename).name or "video.mp4"
    job = Job(id=uuid.uuid4().hex[:12], filename=safe_name, engine=engine,
              preset=preset, target=target, fmt=fmt)
    job.dir.mkdir(parents=True)
    dest = job.dir / f"input{Path(safe_name).suffix}"
    size = 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Upload too large")
                f.write(chunk)
    except BaseException:
        shutil.rmtree(job.dir, ignore_errors=True)
        raise
    expected = request.headers.get("x-content-length")
    if expected and int(expected) != size:
        shutil.rmtree(job.dir, ignore_errors=True)
        raise HTTPException(400, f"Upload incomplete: got {size} of {expected} bytes")
    _q().add(job)
    return asdict(job)


@app.get("/jobs", dependencies=[Depends(auth)])
def list_jobs() -> list[dict]:
    return [asdict(j) for j in sorted(_q().jobs.values(), key=lambda j: j.created)]


def _get(job_id: str) -> Job:
    job = _q().jobs.get(job_id)
    if not job:
        raise HTTPException(404, "No such job")
    return job


@app.get("/jobs/{job_id}", dependencies=[Depends(auth)])
def job_status(job_id: str) -> dict:
    return asdict(_get(job_id))


@app.get("/jobs/{job_id}/result", dependencies=[Depends(auth)])
def job_result(job_id: str) -> FileResponse:
    job = _get(job_id)
    if job.state != "done":
        raise HTTPException(409, f"Job is {job.state}")
    ext = engines.FORMATS[job.fmt][0]
    path = job.dir / f"result{ext}"
    name = f"{Path(job.filename).stem}_{job.target}{ext}"
    return FileResponse(path, filename=name)  # Starlette handles Range requests


@app.get("/jobs/{job_id}/log", dependencies=[Depends(auth)])
def job_log(job_id: str) -> dict:
    log = _get(job_id).dir / "engine.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    return {"log": text[-20000:]}


@app.delete("/jobs/{job_id}", dependencies=[Depends(auth)])
def delete_job(job_id: str) -> dict:
    job = _get(job_id)
    if job.state == "running":
        raise HTTPException(409, "Job is running")
    with _q().lock:
        _q().jobs.pop(job_id, None)
    shutil.rmtree(job.dir, ignore_errors=True)
    return {"deleted": job_id}
