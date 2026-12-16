"""Client for the GPU worker's HTTP API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import requests

ProgressCb = Callable[[int, int], None]
CHUNK = 4 * 1024 * 1024


class WorkerError(RuntimeError):
    pass


class _ProgressFile:
    """File-like wrapper so requests streams the body and we see progress."""

    def __init__(self, path: Path, cb: ProgressCb | None):
        self.f = open(path, "rb")
        self.total = path.stat().st_size
        self.sent = 0
        self.cb = cb

    def read(self, n: int = -1) -> bytes:
        data = self.f.read(CHUNK if n is None or n < 0 else min(n, CHUNK))
        self.sent += len(data)
        if self.cb:
            self.cb(self.sent, self.total)
        return data

    def __len__(self) -> int:
        return self.total

    def close(self) -> None:
        self.f.close()


class WorkerClient:
    def __init__(self, base_url: str, token: str, timeout: float = 30):
        self.base = base_url.rstrip("/")
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {token}"
        self.timeout = timeout

    def _check(self, r: requests.Response) -> requests.Response:
        if not r.ok:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise WorkerError(f"{r.status_code}: {detail}")
        return r

    def health(self) -> dict:
        return self._check(self.s.get(f"{self.base}/health", timeout=self.timeout)).json()

    def upload(self, path: Path, engine: str, preset: str, target: str, fmt: str,
               progress: ProgressCb | None = None) -> dict:
        body = _ProgressFile(path, progress)
        try:
            url = (f"{self.base}/jobs?filename={quote(path.name)}&engine={engine}"
                   f"&preset={preset}&target={target}&fmt={fmt}")
            headers = {"Content-Type": "application/octet-stream",
                       "X-Content-Length": str(body.total)}
            r = self.s.post(url, data=body, headers=headers, timeout=(self.timeout, 3600))
        finally:
            body.close()
        return self._check(r).json()

    def job(self, job_id: str) -> dict:
        return self._check(self.s.get(f"{self.base}/jobs/{job_id}", timeout=self.timeout)).json()

    def jobs(self) -> list[dict]:
        return self._check(self.s.get(f"{self.base}/jobs", timeout=self.timeout)).json()

    def log(self, job_id: str) -> str:
        r = self.s.get(f"{self.base}/jobs/{job_id}/log", timeout=self.timeout)
        return self._check(r).json().get("log", "")

    def download(self, job_id: str, dest: Path, progress: ProgressCb | None = None) -> Path:
        """Download the result to ``dest``, resuming a partial ``.part`` file if present."""
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        with self.s.get(f"{self.base}/jobs/{job_id}/result", headers=headers, stream=True,
                        timeout=(self.timeout, 600)) as r:
            if r.status_code == 416:  # already complete
                r.close()
            else:
                self._check(r)
                if r.status_code == 200:  # server ignored the range: start over
                    have = 0
                total = have + int(r.headers.get("content-length", 0))
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        have += len(chunk)
                        if progress:
                            progress(have, total)
        os.replace(part, dest)
        return dest

    def delete(self, job_id: str) -> None:
        self._check(self.s.delete(f"{self.base}/jobs/{job_id}", timeout=self.timeout))
