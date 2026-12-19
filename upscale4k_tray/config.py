"""Settings, stored as JSON in the user's app-data folder."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_NAME = "Upscale4K"


def app_dir() -> Path:
    base = os.environ.get("UPSCALE4K_HOME")
    if base:
        root = Path(base)
    elif os.name == "nt":
        root = Path(os.environ.get("APPDATA", Path.home())) / APP_NAME
    else:
        root = Path.home() / ".config" / APP_NAME.lower()
    root.mkdir(parents=True, exist_ok=True)
    return root


def default_video_dir() -> Path:
    videos = Path.home() / "Videos"
    return videos if videos.exists() else Path.home()


@dataclass
class Settings:
    in_dir: str = str(default_video_dir() / "Upscale In")
    out_dir: str = str(default_video_dir() / "Upscale Out")
    # What to do with each clip
    content: str = "live-action"   # "live-action" (SeedVR2) | "anime" (Real-ESRGAN)
    target: str = "4k"             # "4k" | "1440p" | "1080p"
    fmt: str = "mp4-hevc"          # "mp4-hevc" | "mp4-h264" | "mov-prores"
    # Where the GPU is
    provider: str = "manual"       # "manual" | "runpod" | "vast"
    server_url: str = ""           # e.g. https://<pod-id>-8000.proxy.runpod.net
    server_token: str = ""
    provider_api_key: str = ""
    provider_instance_id: str = ""   # Vast.ai only; RunPod rents a fresh pod per batch
    # Branch of andrewhasemail-tech/video-editer whose workers/upscale-pod a rented RunPod pod runs
    # (the same worker Story Creator's "Upscale to 4K" rents).
    runpod_worker_branch: str = "claude/project-thread-rezg6h"
    # Cost control
    auto_start: bool = True        # start the GPU when a clip is waiting
    auto_shutdown: bool = True     # stop the GPU when the queue is empty
    idle_minutes: int = 10
    # Housekeeping
    move_done_originals: bool = True  # move finished sources to "Upscale In/Done"
    max_parallel_uploads: int = 2

    @property
    def engine(self) -> str:
        return "realesrgan" if self.content == "anime" else "seedvr2"

    @property
    def preset(self) -> str:
        return "anime" if self.content == "anime" else "live-action"

    @classmethod
    def path(cls) -> Path:
        return app_dir() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        p = cls.path()
        if not p.exists():
            s = cls()
            s.save()
            return s
        raw = json.loads(p.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self) -> None:
        p = self.path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(p)
