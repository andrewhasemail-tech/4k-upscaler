"""Tray-app queue manager <-> GPU worker, over real HTTP, with real files."""
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from conftest import make_clip, streams

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "test-token"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def worker(tmp_path):
    fake = tmp_path / "seedvr2"
    fake.mkdir()
    shutil.copy(Path(__file__).with_name("fake_seedvr2_cli.py"), fake / "inference_cli.py")
    port = free_port()
    env = {**os.environ, "UPSCALE4K_DATA": str(tmp_path / "jobs"), "UPSCALE4K_TOKEN": TOKEN,
           "SEEDVR2_DIR": str(fake), "PORT": str(port), "HOST": "127.0.0.1",
           "PYTHONPATH": str(ROOT)}
    proc = subprocess.Popen([sys.executable, "-m", "upscale4k_worker"], env=env, cwd=tmp_path)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            requests.get(f"{url}/health", headers={"Authorization": f"Bearer {TOKEN}"}, timeout=1)
            break
        except requests.ConnectionError:
            time.sleep(0.2)
    yield url
    proc.terminate()
    proc.wait(10)


def run_until(manager, cond, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        manager.tick()
        if cond():
            return
        time.sleep(0.3)
    raise AssertionError(f"timed out; items={manager.snapshot()}")


def make_manager(tmp_path, monkeypatch, url, **kw):
    from upscale4k_tray.config import Settings
    from upscale4k_tray.manager import Manager

    monkeypatch.setenv("UPSCALE4K_HOME", str(tmp_path / "home"))
    s = Settings(in_dir=str(tmp_path / "Upscale In"), out_dir=str(tmp_path / "Upscale Out"),
                 provider="manual", server_url=url, server_token=TOKEN, **kw)
    notes = []
    m = Manager(s, notify=lambda t, msg: notes.append((t, msg)), poll=0.2)
    return m, notes


def test_auth_required(worker):
    assert requests.get(f"{worker}/health", timeout=5).status_code == 401
    r = requests.get(f"{worker}/health", headers={"Authorization": f"Bearer {TOKEN}"}, timeout=5)
    assert r.json()["engines"] == {"seedvr2": True, "realesrgan": True}


def test_batch_live_action_seedvr2(worker, tmp_path, monkeypatch):
    m, notes = make_manager(tmp_path, monkeypatch, worker, content="live-action",
                            target="1080p", fmt="mp4-h264")
    make_clip(Path(m.settings.in_dir) / "a.mp4")
    make_clip(Path(m.settings.in_dir) / "b.mov")
    (Path(m.settings.in_dir) / "notes.txt").write_text("not a video")
    run_until(m, lambda: len(m.items) == 2 and all(i.state == "done" for i in m.items.values()))
    out = sorted(p.name for p in Path(m.settings.out_dir).iterdir())
    assert out == ["a_1080p.mp4", "b_1080p.mp4"]
    info = streams(Path(m.settings.out_dir) / "a_1080p.mp4")
    assert "h264,video,1920,1080" in info and "audio" in info
    done = sorted(p.name for p in (Path(m.settings.in_dir) / "Done").iterdir())
    assert done == ["a.mp4", "b.mov"]
    assert [t for t, _ in notes].count("Upscale finished") == 2
    # Worker cleaned up after download.
    r = requests.get(f"{worker}/jobs", headers={"Authorization": f"Bearer {TOKEN}"}, timeout=5)
    assert r.json() == []


def test_anime_realesrgan(worker, tmp_path, monkeypatch):
    m, _ = make_manager(tmp_path, monkeypatch, worker, content="anime",
                        target="1080p", fmt="mp4-hevc")
    make_clip(Path(m.settings.in_dir) / "toon.mkv", seconds=0.25)
    run_until(m, lambda: m.items and all(i.state in ("done", "failed") for i in m.items.values()),
              timeout=600)
    it = next(iter(m.items.values()))
    assert it.state == "done", it.error
    info = streams(Path(m.settings.out_dir) / "toon_1080p.mp4")
    assert "hevc,video,1920,1080" in info and "audio" in info


def test_restart_resumes_queue(worker, tmp_path, monkeypatch):
    m, _ = make_manager(tmp_path, monkeypatch, worker, target="1080p", fmt="mp4-h264")
    make_clip(Path(m.settings.in_dir) / "c.mp4")
    run_until(m, lambda: any(i.state == "processing" for i in m.items.values()))
    # Simulate the laptop app being closed and reopened.
    m2, _ = make_manager(tmp_path, monkeypatch, worker, target="1080p", fmt="mp4-h264")
    run_until(m2, lambda: all(i.state == "done" for i in m2.items.values()))
    assert (Path(m2.settings.out_dir) / "c_1080p.mp4").exists()


def test_failure_is_reported(worker, tmp_path, monkeypatch):
    m, notes = make_manager(tmp_path, monkeypatch, worker, target="1080p", fmt="mp4-h264")
    (Path(m.settings.in_dir) / "broken.mp4").write_bytes(b"not really a video")
    run_until(m, lambda: m.items and all(i.state == "failed" for i in m.items.values()))
    assert any(t == "Upscale failed" for t, _ in notes)


def test_gpu_not_set_up(tmp_path, monkeypatch):
    m, _ = make_manager(tmp_path, monkeypatch, "", target="1080p")
    make_clip(Path(m.settings.in_dir) / "d.mp4")
    for _ in range(3):
        m.tick()
    assert m.gpu_state == "not set up"
    assert all(i.state == "waiting" for i in m.items.values())


def test_idle_shutdown_calls_provider(tmp_path, monkeypatch, worker):
    m, notes = make_manager(tmp_path, monkeypatch, worker, idle_minutes=1)
    calls = []

    from upscale4k_tray.providers import Provider

    class FakePower(Provider):
        can_power = True
        def server_url(self): return worker
        def start(self): calls.append("start")
        def stop(self): calls.append("stop")

    m.provider = FakePower(m.settings)
    m.tick()                      # healthy, nothing queued
    assert m.gpu_state == "online" and calls == []
    m._last_active -= 61          # a minute of idleness passes
    m.tick()
    assert calls == ["stop"] and m.gpu_state == "stopped"
    assert any(t == "GPU stopped" for t, _ in notes)


def test_add_files_copies_videos_into_upscale_in(tmp_path, monkeypatch):
    m, _ = make_manager(tmp_path, monkeypatch, "")
    src = tmp_path / "camera"
    src.mkdir()
    make_clip(src / "one.mp4")
    make_clip(src / "two.mov")
    (src / "readme.txt").write_text("x")
    loose = make_clip(tmp_path / "loose.mkv")
    assert m.add_files([src, loose, tmp_path / "nope.txt"]) == 3
    in_dir = Path(m.settings.in_dir)
    for _ in range(50):
        names = sorted(p.name for p in in_dir.iterdir())
        if names == ["loose.mkv", "one.mp4", "two.mov"]:
            break
        time.sleep(0.1)
    assert names == ["loose.mkv", "one.mp4", "two.mov"]
    # Partially copied files are hidden from the scanner until complete.
    assert not list(in_dir.glob(".*.copying"))


class FakeRunPod:
    """Stands in for RunPod's pod API; a "rented pod" is the local test worker."""

    def __init__(self, worker_url):
        self.worker_url = worker_url
        self.pods = {}
        self.calls = []

    def install(self, monkeypatch):
        import upscale4k_tray.providers as prov

        fake = self

        class Resp:
            def __init__(self, code, body=None):
                self.status_code, self._body = code, body
                self.ok = code < 400
                self.content = b"x"
            def json(self): return self._body
            def raise_for_status(self):
                if not self.ok:
                    raise requests.HTTPError(str(self.status_code))

        def post(url, json=None, headers=None, timeout=None):
            fake.calls.append(("POST", url, json))
            pid = f"pod{len(fake.pods) + 1}"
            fake.pods[pid] = {"id": pid, "desiredStatus": "RUNNING", "env": json["env"]}
            return Resp(200, {"id": pid})

        def get(url, headers=None, timeout=None):
            pid = url.rsplit("/", 1)[1]
            if pid == "pods":
                return Resp(200, list(fake.pods.values()))
            return Resp(200, fake.pods[pid]) if pid in fake.pods else Resp(404, {})

        def delete(url, headers=None, timeout=None):
            pid = url.rsplit("/", 1)[1]
            fake.calls.append(("DELETE", pid, None))
            return Resp(200, {}) if fake.pods.pop(pid, None) else Resp(404, {})

        monkeypatch.setattr(prov.requests, "post", post)
        monkeypatch.setattr(prov.requests, "get", get)
        monkeypatch.setattr(prov.requests, "delete", delete)
        monkeypatch.setattr(prov.RunPodProvider, "server_url",
                            lambda self: fake.worker_url if self.pod else "")


def test_runpod_rents_a_gpu_per_batch_and_deletes_it(tmp_path, monkeypatch, worker):
    rp = FakeRunPod(worker)
    rp.install(monkeypatch)
    m, notes = make_manager(tmp_path, monkeypatch, "", target="1080p", idle_minutes=1)
    m.settings.provider, m.settings.provider_api_key = "runpod", "key"
    m.apply_settings(m.settings)
    # The worker fixture only accepts TOKEN; make the rented pod's one-off password that.
    monkeypatch.setattr("upscale4k_tray.providers.secrets.token_hex", lambda n: TOKEN)

    m.tick()
    assert m.gpu_state == "stopped" and not rp.pods            # nothing rented while idle

    make_clip(Path(m.settings.in_dir) / "r.mp4")
    run_until(m, lambda: all(i.state == "done" for i in m.items.values()) and m.items)
    assert len(rp.pods) == 1
    body = rp.calls[0][2]
    assert body["name"] == "upscale4k-app" and body["gpu"]["id"] == "NVIDIA L40S"
    assert body["env"]["UPSCALE4K_IDLE_ACTION"] == "terminate" and "start.sh" in body["cmd"][2]
    assert any(t == "Renting a GPU" for t, _ in notes)

    m._last_active -= 61
    m.tick()
    assert not rp.pods and m.gpu_state == "stopped"            # deleted, nothing billing
    assert any(t == "GPU deleted" for t, _ in notes)
    assert not (Path(os.environ["UPSCALE4K_HOME"]) / "rented_pod.json").exists()


def test_runpod_replaces_a_pod_that_disappeared(tmp_path, monkeypatch, worker):
    rp = FakeRunPod(worker)
    rp.install(monkeypatch)
    m, _ = make_manager(tmp_path, monkeypatch, "", target="1080p")
    m.settings.provider, m.settings.provider_api_key = "runpod", "key"
    m.apply_settings(m.settings)
    m.provider._remember({"id": "oldpod", "token": "stale", "rented_at": time.time()})
    m.provider.start()                                        # oldpod is gone on RunPod
    assert m.provider.pod["id"] == "pod1" and m.provider.pod["token"] != "stale"


def test_runpod_gives_up_on_a_pod_that_never_answers(tmp_path, monkeypatch, worker):
    rp = FakeRunPod("http://127.0.0.1:9")                     # nothing listens there
    rp.install(monkeypatch)
    m, notes = make_manager(tmp_path, monkeypatch, "", target="1080p")
    m.settings.provider, m.settings.provider_api_key = "runpod", "key"
    m.apply_settings(m.settings)
    make_clip(Path(m.settings.in_dir) / "n.mp4")
    for _ in range(3):
        m.tick()
    assert len(rp.pods) == 1 and m.gpu_state == "starting"
    m.provider.pod["rented_at"] -= 41 * 60
    m.tick()
    assert not rp.pods and m.paused
    assert any("didn't finish" in t for t, _ in notes)
