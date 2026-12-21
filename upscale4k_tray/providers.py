"""GPU providers: how to start and stop the rented machine.

Each provider only controls power. Whether the worker is reachable is always
checked through the worker's own /health endpoint, so every provider behaves
the same once the machine is up. Add a provider by subclassing ``Provider``.
"""

from __future__ import annotations

import requests

from .config import Settings


class Provider:
    name = "manual"
    can_power = False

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
    name = "runpod"
    can_power = True
    API = "https://api.runpod.io/v2/pods"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.s.provider_api_key}",
                "Content-Type": "application/json"}

    def server_url(self) -> str:
        if self.s.server_url:
            return self.s.server_url.rstrip("/")
        # RunPod's HTTPS proxy for port 8000 of the pod.
        return f"https://{self.s.provider_instance_id}-8000.proxy.runpod.net"

    def _action(self, action: str) -> dict:
        r = requests.post(f"{self.API}/{self.s.provider_instance_id}/action",
                          json={"action": action}, headers=self._headers(), timeout=30)
        r.raise_for_status()
        return r.json() if r.content else {}

    def start(self) -> None:
        if self.status() in ("RUNNING", "STARTING", "PROVISIONING"):
            return
        self._action("start")

    def stop(self) -> None:
        self._action("stop")

    def status(self) -> str:
        r = requests.get(f"{self.API}/{self.s.provider_instance_id}",
                         headers=self._headers(), timeout=30)
        if not r.ok:
            return "unknown"
        data = r.json()
        return str(data.get("status") or data.get("desiredStatus") or "unknown").upper()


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
