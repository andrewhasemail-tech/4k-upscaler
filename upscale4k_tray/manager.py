"""The batch queue: watches "Upscale In", sends clips to the GPU worker,
downloads results into "Upscale Out", and powers the GPU down when idle.

This module has no UI code so it can run headless and be tested anywhere.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import requests

from .api import WorkerClient, WorkerError
from .config import Settings, app_dir
from .providers import Provider, make_provider

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mts", ".m2ts", ".ts",
              ".wmv", ".mpg", ".mpeg", ".flv", ".3gp", ".mxf", ".dv", ".vob"}
ACTIVE = ("waiting", "uploading", "processing", "downloading")
MAX_RETRIES = 3
SETUP_LIMIT = 40 * 60  # a rented GPU that hasn't answered by then is deleted


@dataclass
class Item:
    key: str
    source: str
    size: int
    state: str = "waiting"   # waiting|uploading|processing|downloading|done|failed
    stage: str = ""
    progress: float = 0.0
    job_id: str | None = None
    output: str | None = None
    error: str | None = None
    retries: int = 0
    added: float = field(default_factory=time.time)
    state_since: float = field(default_factory=time.time)  # for time-left estimates
    # Settings captured when the clip was queued, so changing settings later
    # doesn't change clips already in flight.
    engine: str = "seedvr2"
    preset: str = "live-action"
    target: str = "4k"
    fmt: str = "mp4-hevc"

    @property
    def name(self) -> str:
        return Path(self.source).name


Notify = Callable[[str, str], None]


class Manager:
    def __init__(self, settings: Settings, notify: Notify | None = None,
                 on_change: Callable[[], None] | None = None, poll: float = 3.0):
        self.settings = settings
        self.notify = notify or (lambda title, msg: None)
        self.on_change = on_change or (lambda: None)
        self.poll = poll
        self.lock = threading.RLock()
        self.items: dict[str, Item] = {}
        self.processed: set[str] = set()  # finished clips cleared from the list
        self.paused = False
        self.gpu_state = "unknown"   # unknown|starting|online|offline|stopping|stopped
        self.gpu_info: dict = {}
        self._sizes: dict[str, int] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._last_active = time.time()
        self._last_start_request = 0.0
        self._last_health = 0.0
        self._last_note = ""
        self._client_key: tuple[str, str] | None = None
        self._stop = threading.Event()
        self._load()
        self.apply_settings(settings)

    # ---- persistence -------------------------------------------------
    @staticmethod
    def _state_path() -> Path:
        return app_dir() / "queue.json"

    def _load(self) -> None:
        p = self._state_path()
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):  # older format
                data = {"items": data}
            self.processed = set(data.get("processed", []))
            for raw in data.get("items", []):
                item = Item(**raw)
                if item.state == "uploading":       # interrupted: upload again
                    item.state, item.progress, item.job_id = "waiting", 0.0, None
                self.items[item.key] = item
        except (ValueError, TypeError):
            pass

    def _save(self) -> None:
        # Upload, download and the main loop all save; hold the lock for the
        # whole write so two threads never share the temp file.
        with self.lock:
            data = {"items": [asdict(i) for i in self.items.values()],
                    "processed": sorted(self.processed)}
            p = self._state_path()
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            tmp.replace(p)

    def _changed(self) -> None:
        self._save()
        try:
            self.on_change()
        except Exception:  # noqa: BLE001 - never let the UI break the queue
            traceback.print_exc()

    # ---- settings ----------------------------------------------------
    def apply_settings(self, settings: Settings) -> None:
        self.settings = settings
        self.provider: Provider = make_provider(settings)
        self._client_key = None
        self._sync_client()
        Path(settings.in_dir).mkdir(parents=True, exist_ok=True)
        Path(settings.out_dir).mkdir(parents=True, exist_ok=True)

    # ---- public controls ---------------------------------------------
    def snapshot(self) -> list[Item]:
        with self.lock:
            return sorted((Item(**asdict(i)) for i in self.items.values()), key=lambda i: i.added)

    def retry(self, key: str) -> None:
        with self.lock:
            it = self.items.get(key)
            if it and it.state == "failed":
                it.state, it.error, it.retries, it.progress = "waiting", None, 0, 0.0
                it.job_id = None
        self._changed()

    def remove(self, key: str) -> None:
        with self.lock:
            it = self.items.get(key)
            if it and it.state not in ("uploading", "downloading"):
                self.items.pop(key)
        self._changed()

    def clear_finished(self) -> None:
        with self.lock:
            for k in [k for k, i in self.items.items() if i.state == "done"]:
                self.items.pop(k)
                self.processed.add(k)
        self._changed()

    def update_output_options(self, **kw) -> None:
        """Change footage type / resolution / format for clips added from now on."""
        for k, v in kw.items():
            setattr(self.settings, k, v)
        self.settings.save()
        self._changed()

    def add_files(self, paths: list[Path]) -> int:
        """Copy videos (or videos inside folders) into Upscale In, in the background."""
        in_dir = Path(self.settings.in_dir)
        files: list[Path] = []
        for p in paths:
            if p.is_dir():
                files += [f for f in sorted(p.iterdir()) if f.suffix.lower() in VIDEO_EXTS]
            elif p.suffix.lower() in VIDEO_EXTS:
                files.append(p)
        files = [f for f in files if f.parent.resolve() != in_dir.resolve()]

        def copy_all() -> None:
            for f in files:
                tmp = in_dir / f".{f.name}.copying"   # dot-files are ignored by scan()
                try:
                    shutil.copy2(f, tmp)
                    dest = in_dir / f.name
                    n = 2
                    while dest.exists():
                        dest = in_dir / f"{f.stem} ({n}){f.suffix}"
                        n += 1
                    tmp.replace(dest)
                except OSError as exc:
                    tmp.unlink(missing_ok=True)
                    self.notify("Couldn't add a clip", f"{f.name}: {exc}"[:200])

        if files:
            threading.Thread(target=copy_all, daemon=True).start()
        return len(files)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self._changed()

    def stop_gpu_now(self) -> None:
        threading.Thread(target=self._power_off, daemon=True).start()

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run, daemon=True, name="upscale4k-manager")
        t.start()
        return t

    def shutdown(self) -> None:
        self._stop.set()

    # ---- main loop ---------------------------------------------------
    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - keep the loop alive
                traceback.print_exc()
            self._stop.wait(self.poll)

    def tick(self) -> None:
        self.scan()
        if self.paused:
            return
        pending = [i for i in self.snapshot() if i.state in ACTIVE]
        if pending:
            self._last_active = time.time()
            self._last_note = ""
            if not self._ensure_gpu():
                return
            self._dispatch(pending)
        else:
            # Even with nothing queued, keep an eye on the GPU so one left
            # running (e.g. started by hand) still gets shut down when idle.
            if time.time() - self._last_health > 60:
                self._healthy()
                if self.provider.rents and self.provider.server_url() and self.gpu_state != "online":
                    self.gpu_state = "starting"   # a pod from before is still around: let idle shutdown see it
            self._maybe_idle_shutdown()

    # ---- folder watching ---------------------------------------------
    def scan(self) -> None:
        in_dir = Path(self.settings.in_dir)
        seen = set()
        for p in sorted(in_dir.iterdir()) if in_dir.exists() else []:
            if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS or p.name.startswith("."):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            key = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
            seen.add(str(p))
            # Only queue a file once its size has stopped changing (copy finished).
            prev = self._sizes.get(str(p))
            self._sizes[str(p)] = st.st_size
            if prev != st.st_size or st.st_size == 0:
                continue
            if not self._readable(p):
                continue
            with self.lock:
                if key in self.items or key in self.processed:
                    continue
                s = self.settings
                self.items[key] = Item(key=key, source=str(p), size=st.st_size,
                                       engine=s.engine, preset=s.preset,
                                       target=s.target, fmt=s.fmt)
            self._changed()
        for gone in set(self._sizes) - seen:
            self._sizes.pop(gone, None)

    @staticmethod
    def _readable(p: Path) -> bool:
        """On Windows a file still being copied is locked; opening it fails."""
        try:
            with open(p, "rb") as f:
                f.read(1)
            return True
        except OSError:
            return False

    # ---- GPU power ---------------------------------------------------
    def _sync_client(self) -> None:
        """Point the worker client at the provider's current machine (a rented pod changes)."""
        key = (self.provider.server_url(), self.provider.token())
        if key != self._client_key:
            self._client_key = key
            self.client = WorkerClient(*key)

    def _notify_once(self, title: str, msg: str) -> None:
        """Notify, but don't repeat the same message every few minutes."""
        if (title, msg) != self._last_note:
            self._last_note = (title, msg)
            self.notify(title, msg)

    def _healthy(self) -> bool:
        self._last_health = time.time()
        if not self.provider.configured() and not (self.provider.rents and self.settings.provider_api_key.strip()):
            self.gpu_state = "not set up"
            return False
        self._sync_client()
        if not self.provider.server_url():   # renting provider with no pod right now
            if self.gpu_state in ("unknown", "online"):
                self.gpu_state = "stopped"
                self._changed()
            return False
        try:
            self.gpu_info = self.client.health()
            self.provider.mark_answered()
            if self.gpu_state != "online":
                self.gpu_state = "online"
                self._changed()
            return True
        except (requests.RequestException, WorkerError):
            return False

    def _ensure_gpu(self) -> bool:
        if self._healthy():
            return True
        if self.gpu_state == "not set up":
            self._changed()
            return False
        s = self.settings
        if self.provider.can_power and s.auto_start:
            if self.provider.rents and self.provider.setup_seconds() > SETUP_LIMIT:
                # The pod never answered: don't keep paying for it.
                self._power_off(quiet=True)
                self.paused = True
                self.notify("The GPU didn't finish setting up",
                            f"It was deleted after {SETUP_LIMIT // 60:.0f} minutes. Press Resume to try a new one.")
                self._changed()
                return False
            # Ask at most every 3 minutes; the provider may take a while.
            if time.time() - self._last_start_request > 180:
                self._last_start_request = time.time()
                had = self.provider.server_url()
                try:
                    self.provider.start()
                    self._sync_client()
                    if not self.provider.rents:
                        self.notify("Starting GPU", "Your clips will start once the GPU is up.")
                    elif self.provider.server_url() != had:
                        self.notify("Renting a GPU", "A fresh GPU sets itself up in about 5 to 15 "
                                    "minutes, then your clips start.")
                except (requests.RequestException, RuntimeError) as exc:
                    self._notify_once("Couldn't start the GPU", str(exc)[:200])
            if self.gpu_state != "starting":
                self.gpu_state = "starting"
                self._changed()
        elif self.gpu_state != "offline":
            self.gpu_state = "offline"
            self._changed()
        return False

    def _maybe_idle_shutdown(self) -> None:
        s = self.settings
        if not (s.auto_shutdown and self.provider.can_power):
            return
        if self.gpu_state not in ("online", "starting"):
            return
        if time.time() - self._last_active < s.idle_minutes * 60:
            return
        try:
            if self.client.health().get("busy"):
                self._last_active = time.time()
                return
        except (requests.RequestException, WorkerError):
            pass
        self._power_off()

    def _power_off(self, quiet: bool = False) -> None:
        self.gpu_state = "stopping"
        self._changed()
        try:
            self.provider.stop()
            self._sync_client()
            self.gpu_state = "stopped"
            if quiet:
                pass
            elif self.provider.rents:
                self.notify("GPU deleted", "The queue is empty, so the rented GPU was deleted. "
                            "Nothing is billing now.")
            else:
                self.notify("GPU stopped", "The queue is empty, so the GPU was shut down.")
        except (requests.RequestException, RuntimeError) as exc:
            self.gpu_state = "online"
            self.notify("Couldn't stop the GPU", f"Stop it in your provider's dashboard. {exc}"[:200])
        self._changed()

    # ---- job dispatch ------------------------------------------------
    def _busy(self, key: str) -> bool:
        t = self._threads.get(key)
        return t is not None and t.is_alive()

    def _spawn(self, item: Item, fn) -> None:
        t = threading.Thread(target=fn, args=(item.key,), daemon=True)
        self._threads[item.key] = t
        t.start()

    def _dispatch(self, pending: list[Item]) -> None:
        uploading = sum(1 for i in pending if i.state == "uploading" and self._busy(i.key))
        for it in pending:
            if self._busy(it.key):
                continue
            if it.state in ("waiting", "uploading") and uploading < self.settings.max_parallel_uploads:
                uploading += 1
                self._spawn(it, self._upload)
            elif it.state == "processing":
                self._poll_job(it.key)
            elif it.state == "downloading":
                self._spawn(it, self._download)

    def _update(self, key: str, **kw) -> Item | None:
        with self.lock:
            it = self.items.get(key)
            if it:
                if "state" in kw and kw["state"] != it.state:
                    it.state_since = time.time()
                for k, v in kw.items():
                    setattr(it, k, v)
        return it

    def _fail_or_retry(self, key: str, err: str, back_to: str) -> None:
        with self.lock:
            it = self.items.get(key)
            if not it:
                return
            it.retries += 1
            if it.retries > MAX_RETRIES:
                it.state, it.error = "failed", err
                self.notify("Upscale failed", f"{it.name}: {err[:150]}")
            else:
                it.state, it.error = back_to, f"Retrying: {err[:150]}"
        self._changed()

    def _upload(self, key: str) -> None:
        it = self._update(key, state="uploading", stage="uploading", progress=0.0, error=None)
        if not it:
            return
        self._changed()
        last = [0.0]

        def cb(sent: int, total: int) -> None:
            frac = sent / max(total, 1)
            if frac - last[0] >= 0.01 or sent == total:
                last[0] = frac
                self._update(key, progress=frac)
                self.on_change()

        try:
            job = self.client.upload(Path(it.source), it.engine, it.preset, it.target, it.fmt, cb)
        except FileNotFoundError:
            self._update(key, state="failed", error="Source file was moved or deleted")
            self._changed()
            return
        except (requests.RequestException, WorkerError) as exc:
            self._fail_or_retry(key, str(exc), "waiting")
            return
        self._update(key, state="processing", stage="queued on GPU", progress=0.0,
                     job_id=job["id"], retries=0)
        self._changed()

    def _poll_job(self, key: str) -> None:
        it = self.items.get(key)
        if not it or not it.job_id:
            return
        try:
            job = self.client.job(it.job_id)
        except WorkerError as exc:
            if str(exc).startswith("404"):
                # Worker lost the job (e.g. disk wiped): send it again.
                self._update(key, state="waiting", job_id=None, error="Worker lost the job; re-sending")
                self._changed()
            return
        except requests.RequestException:
            return
        if job["state"] == "done":
            self._update(key, state="downloading", stage="downloading", progress=0.0)
            self._changed()
        elif job["state"] == "failed":
            self._update(key, state="failed", error=job.get("error") or "Unknown error")
            self.notify("Upscale failed", f"{it.name}: {(job.get('error') or '')[-150:]}")
            self._changed()
        else:
            changed = (it.progress, it.stage) != (job["progress"], job["stage"])
            self._update(key, progress=job["progress"], stage=job["stage"])
            if changed:
                self._changed()

    def _out_path(self, it: Item) -> Path:
        ext = {"mov-prores": ".mov"}.get(it.fmt, ".mp4")
        out_dir = Path(self.settings.out_dir)
        stem = f"{Path(it.source).stem}_{it.target}"
        if it.output:
            return Path(it.output)
        cand = out_dir / f"{stem}{ext}"
        n = 2
        while cand.exists():
            cand = out_dir / f"{stem} ({n}){ext}"
            n += 1
        return cand

    def _download(self, key: str) -> None:
        it = self.items.get(key)
        if not it or not it.job_id:
            return
        dest = self._out_path(it)
        self._update(key, output=str(dest))
        last = [0.0]

        def cb(got: int, total: int) -> None:
            frac = got / max(total, 1)
            if frac - last[0] >= 0.01:
                last[0] = frac
                self._update(key, progress=frac)
                self.on_change()

        try:
            self.client.download(it.job_id, dest, cb)
        except WorkerError as exc:
            if str(exc).startswith("404"):
                # The GPU was replaced before the result came back: send the clip again.
                self._update(key, state="waiting", job_id=None, error="GPU was replaced; re-sending")
                self._changed()
                return
            self._fail_or_retry(key, str(exc), "downloading")
            return
        except requests.RequestException as exc:
            self._fail_or_retry(key, str(exc), "downloading")
            return
        try:
            self.client.delete(it.job_id)
        except (requests.RequestException, WorkerError):
            pass
        if self.settings.move_done_originals:
            self._archive_source(Path(it.source))
        self._update(key, state="done", stage="done", progress=1.0, error=None)
        self.notify("Upscale finished", f"{dest.name} is in {dest.parent}")
        self._changed()

    def _archive_source(self, src: Path) -> None:
        done = src.parent / "Done"
        try:
            done.mkdir(exist_ok=True)
            target = done / src.name
            n = 2
            while target.exists():
                target = done / f"{src.stem} ({n}){src.suffix}"
                n += 1
            shutil.move(str(src), str(target))
        except OSError:
            pass
