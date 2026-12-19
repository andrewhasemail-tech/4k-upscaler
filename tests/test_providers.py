from upscale4k_tray.config import Settings
from upscale4k_tray.providers import ManualProvider, RunPodProvider, make_provider


def test_runpod_url_comes_from_the_rented_pod(tmp_path, monkeypatch):
    monkeypatch.setenv("UPSCALE4K_HOME", str(tmp_path))
    p = make_provider(Settings(provider="runpod", provider_api_key="k"))
    assert isinstance(p, RunPodProvider) and p.rents
    assert p.server_url() == "" and p.token() == ""           # nothing rented yet
    p._remember({"id": "abc123", "token": "t", "rented_at": 0})
    again = make_provider(Settings(provider="runpod", provider_api_key="k"))  # survives a restart
    assert again.server_url() == "https://abc123-8000.proxy.runpod.net" and again.token() == "t"


def test_runpod_pod_request(tmp_path, monkeypatch):
    monkeypatch.setenv("UPSCALE4K_HOME", str(tmp_path))
    p = make_provider(Settings(provider="runpod", provider_api_key="k"))
    body = p.pod_request("NVIDIA L40S", "secret", now=0)
    assert body["ports"] == ["8000/http"] and body["env"]["UPSCALE4K_TOKEN"] == "secret"
    assert body["stopAt"] == "1970-01-01T12:00:00.000Z"
    assert "video-editer/claude/project-thread-rezg6h/workers/upscale-pod/start.sh" in body["cmd"][2]


def test_unknown_provider_falls_back_to_manual():
    p = make_provider(Settings(provider="nope", server_url="http://x:8000/"))
    assert isinstance(p, ManualProvider) and not p.can_power
    assert p.server_url() == "http://x:8000"


def test_settings_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("UPSCALE4K_HOME", str(tmp_path))
    s = Settings.load()
    s.content = "anime"
    s.save()
    again = Settings.load()
    assert again.content == "anime" and again.engine == "realesrgan" and again.preset == "anime"
