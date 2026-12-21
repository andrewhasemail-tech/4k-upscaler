from upscale4k_tray.config import Settings
from upscale4k_tray.providers import ManualProvider, RunPodProvider, make_provider


def test_runpod_url_derived_from_pod_id():
    s = Settings(provider="runpod", provider_instance_id="abc123")
    p = make_provider(s)
    assert isinstance(p, RunPodProvider)
    assert p.server_url() == "https://abc123-8000.proxy.runpod.net"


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
