"""GPU providers: how to start and stop the rented machine.

Each provider only controls power. Whether the worker is reachable is always
checked through the worker's own /health endpoint, so every provider behaves
the same once the machine is up. Add a provider by subclassing ``Provider``.
"""

from __future__ import annotations

import json
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import Settings, app_dir


class Provider:
    name = "manual"
    can_power = False
    rents = False  # True: a new machine is rented per batch, with its own URL and password

    def configured(self) -> bool:
        return bool(self.server_url() and self.token())

    def token(self) -> str:
        return self.s.server_token

    def setup_seconds(self) -> float:
        return 0.0

    def mark_answered(self) -> None:
        """Called when the worker answers its health check."""

    def __init__(self, settings: Settings):
        self.s = settings

    def server_url(self) -> str:
        return self.s.server_url.rstrip("/")

    def start(self) -> None:
        """Ask the provider to power the machine on. No-op if unsupported."""

    def stop(self) -> None:
        """Ask the provider to power the machine off (keeping its disk)."""

    def status(self) -> str:
        return "unknown"


class ManualProvider(Provider):
    """A machine you start and stop yourself; only the URL is needed."""


class RunPodProvider(Provider):
    """Rents a fresh RunPod GPU when clips are waiting and deletes it when the queue is done.

    Nothing is kept on RunPod between uses, so no storage bills while the app is idle. Each pod
    gets its own one-off server password, downloads the worker's start script from GitHub and sets
    itself up (about 5 to 15 minutes), the same way Story Creator's "Upscale to 4K" does. The pod
    being used is remembered in ``rented_pod.json`` so a restart of the app picks it up again
    instead of leaving it behind. As safety nets the pod deletes itself after
    ``POD_IDLE_MINUTES`` with nothing to do, and RunPod stops it after ``POD_MAX_HOURS``.
    """

    name = "runpod"
    can_power = True
    rents = True
    API = "https://api.runpod.io/v2/pods"
    POD_NAME = "upscale4k-app"
    # 48 GB cards SeedVR2 fits on at 4K, best value first (RunPod's GPU type ids).
    GPUS = ("NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40",
            "NVIDIA RTX A6000", "NVIDIA A40")
    WORKER_REPO = "andrewhasemail-tech/video-editer"
    POD_IDLE_MINUTES = 20
    POD_MAX_HOURS = 12
    UP = ("RUNNING", "STARTING", "PROVISIONING", "CREATED", "RESTARTING")

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.pod: dict | None = self._load()

    # ---- the remembered pod -------------------------------------------
    @staticmethod
    def _record_path() -> Path:
        return app_dir() / "rented_pod.json"

    def _load(self) -> dict | None:
        try:
            pod = json.loads(self._record_path().read_text(encoding="utf-8"))
            return pod if pod.get("id") and pod.get("token") else None
        except (OSError, ValueError, AttributeError):
            return None

    def _remember(self, pod: dict | None) -> None:
        self.pod = pod
        p = self._record_path()
        if pod is None:
            p.unlink(missing_ok=True)
        else:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(pod), encoding="utf-8")
            tmp.replace(p)

    # ---- what the queue needs ---------------------------------------------
    def configured(self) -> bool:
        return bool(self.s.provider_api_key.strip())

    def server_url(self) -> str:
        return f"https://{self.pod['id']}-8000.proxy.runpod.net" if self.pod else ""

    def token(self) -> str:
        return self.pod["token"] if self.pod else ""

    def setup_seconds(self) -> float:
        """How long the current pod has been setting itself up (0 once it has answered, or with none)."""
        if not self.pod or self.pod.get("answered"):
            return 0.0
        return time.time() - self.pod.get("rented_at", time.time())

    def mark_answered(self) -> None:
        if self.pod and not self.pod.get("answered"):
            self._remember({**self.pod, "answered": True})

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.s.provider_api_key.strip()}",
                "Content-Type": "application/json"}

    def check_key(self) -> int:
        """Lists the account's pods to check the API key; returns how many there are."""
        r = requests.get(self.API, headers=self._headers(), timeout=30)
        if r.status_code in (401, 403):
            raise RuntimeError("RunPod refused the API key. Use a key with read/write access to pods.")
        r.raise_for_status()
        data = r.json()
        pods = data if isinstance(data, list) else (data.get("data") or data.get("pods") or [])
        return len(pods)

    def status(self) -> str:
        """The current pod's status, "GONE" if RunPod no longer has it, or "NONE" if none was rented."""
        if not self.pod:
            return "NONE"
        r = requests.get(f"{self.API}/{self.pod['id']}", headers=self._headers(), timeout=30)
        if r.status_code == 404:
            return "GONE"
        if not r.ok:
            return "UNKNOWN"
        data = r.json() or {}
        return str(data.get("desiredStatus") or data.get("status") or "UNKNOWN").upper()

    def pod_request(self, gpu: str, token: str, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        branch = self.s.runpod_worker_branch
        start_sh = (f"https://raw.githubusercontent.com/{self.WORKER_REPO}/{branch}"
                    "/workers/upscale-pod/start.sh")
        stop_at = datetime.fromtimestamp(now + self.POD_MAX_HOURS * 3600, timezone.utc)
        return {
            "name": self.POD_NAME,
            "image": "python:3.12-slim-bookworm",
            "gpu": {"id": gpu, "count": 1},
            "cloud": "SECURE",
            "disk": 80,
            "ports": ["8000/http"],
            "env": {
                "UPSCALE4K_TOKEN": token,
                "UPSCALE4K_BRANCH": branch,
                "UPSCALE4K_ROOT": "/root/upscale4k",
                "UPSCALE4K_IDLE_ACTION": "terminate",
                "UPSCALE4K_IDLE_STOP_MINUTES": str(self.POD_IDLE_MINUTES),
            },
            "cmd": ["bash", "-c",
                    "python3 -c \"import urllib.request as u; open('/start.sh','wb')"
                    f".write(u.urlopen('{start_sh}').read())\" && bash /start.sh"],
            "stopAt": stop_at.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        }

    def start(self) -> None:
        """Make sure a pod is up or on its way: reuse the remembered one, else rent a new one."""
        if self.pod:
            st = self.status()
            if st in self.UP or st == "UNKNOWN":
                return
            if st != "GONE":  # stopped or exited: it can't be trusted to come back, so replace it
                self._terminate(self.pod["id"])
            self._remember(None)
        token = secrets.token_hex(20)
        tried = []
        for gpu in self.GPUS:
            r = requests.post(self.API, json=self.pod_request(gpu, token),
                              headers=self._headers(), timeout=60)
            if r.ok:
                pod_id = (r.json() or {}).get("id")
                if not pod_id:
                    raise RuntimeError("RunPod did not say which pod it made")
                self._remember({"id": pod_id, "token": token, "gpu": gpu,
                                "rented_at": time.time()})
                return
            if r.status_code in (401, 403):
                raise RuntimeError("RunPod refused the API key. Use a key with read/write access to pods.")
            tried.append(f"{gpu.replace('NVIDIA ', '')}: {r.status_code}")
        raise RuntimeError("No 48 GB GPU is free on RunPod right now; trying again in a few "
                           "minutes. (" + ", ".join(tried) + ")")

    def _terminate(self, pod_id: str) -> None:
        r = requests.delete(f"{self.API}/{pod_id}", headers=self._headers(), timeout=30)
        if r.status_code == 404:
            return
        if not r.ok:  # older API form
            r2 = requests.post(f"{self.API}/{pod_id}/action", json={"action": "terminate"},
                               headers=self._headers(), timeout=30)
            if r2.status_code != 404:
                r2.raise_for_status()

    def stop(self) -> None:
        """Delete the rented pod (nothing on RunPod is kept)."""
        if self.pod:
            self._terminate(self.pod["id"])
            self._remember(None)


class VastProvider(Provider):
    name = "vast"
    can_power = True
    API = "https://console.vast.ai/api/v0/instances"

    def _put_state(self, state: str) -> None:
        r = requests.put(f"{self.API}/{self.s.provider_instance_id}/",
                         json={"state": state}, timeout=30,
                         headers={"Authorization": f"Bearer {self.s.provider_api_key}"})
        r.raise_for_status()

    def start(self) -> None:
        self._put_state("running")

    def stop(self) -> None:
        self._put_state("stopped")


PROVIDERS = {p.name: p for p in (ManualProvider, RunPodProvider, VastProvider)}


def make_provider(settings: Settings) -> Provider:
    return PROVIDERS.get(settings.provider, ManualProvider)(settings)
