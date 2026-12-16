"""Model registry, downloading and tiled inference.

Every model here is an openly licensed checkpoint fetched from its authors'
own release page. Any other checkpoint that spandrel can load (for example
the ones published in Sirosky/Upscale-Hub or on OpenModelDB) can be used
with ``--model-path``.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    scale: int
    kind: str  # "sr" | "face" | "detector"
    license: str
    notes: str


REGISTRY: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            "realesrgan-x4plus",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
            4, "sr", "BSD-3-Clause",
            "Best general live-action quality of the bundled models; heavy (RRDB).",
        ),
        ModelSpec(
            "realesrgan-x2plus",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
            "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
            2, "sr", "BSD-3-Clause",
            "2x live-action model for 1080p sources.",
        ),
        ModelSpec(
            "realesr-general-x4v3",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
            "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
            4, "sr", "BSD-3-Clause",
            "Fast compact live-action model (about 10x faster than x4plus).",
        ),
        ModelSpec(
            "realesr-animevideov3",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
            "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
            4, "sr", "BSD-3-Clause",
            "Fast anime/cartoon video model.",
        ),
        ModelSpec(
            "gfpgan-v1.4",
            "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
            "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
            1, "face", "Apache-2.0",
            "Face restoration.",
        ),
        ModelSpec(
            "yunet",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            1, "detector", "MIT",
            "Face detector with 5 landmarks (OpenCV Zoo).",
        ),
    ]
}

# Presets choose the SR model per content type.
PRESETS = {
    "live-action": "realesrgan-x4plus",
    "live-action-fast": "realesr-general-x4v3",
    "anime": "realesr-animevideov3",
}


def cache_dir() -> Path:
    root = os.environ.get("UPSCALE4K_MODELS") or Path.home() / ".cache" / "upscale4k"
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str) -> Path:
    """Return a local path to a registry model, downloading and verifying it once."""
    spec = REGISTRY[name]
    dest = cache_dir() / Path(spec.url).name
    if dest.exists() and _sha256(dest) == spec.sha256:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {spec.name} from {spec.url}")
    urllib.request.urlretrieve(spec.url, tmp)
    digest = _sha256(tmp)
    if digest != spec.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {name}: got {digest}")
    tmp.replace(dest)
    return dest


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_spandrel(path: Path, device: torch.device, half: bool):
    import spandrel

    # spandrel loads with weights_only semantics for .pth/.safetensors, so a
    # downloaded community checkpoint cannot run arbitrary pickle code.
    desc = spandrel.ModelLoader(device=device).load_from_file(str(path))
    desc.model.eval()
    use_half = half and device.type == "cuda" and desc.supports_half
    if use_half:
        desc.model.half()
    return desc, use_half


class Upscaler:
    """Runs a spandrel super-resolution model over RGB uint8 frames with tiling."""

    def __init__(self, model_path: Path, device: torch.device, tile: int = 0,
                 tile_pad: int = 16, half: bool = True):
        self.device = device
        self.desc, self.half = load_spandrel(model_path, device, half)
        self.scale = int(self.desc.scale)
        self.tile = tile
        self.tile_pad = tile_pad

    @torch.inference_mode()
    def _run(self, x: torch.Tensor) -> torch.Tensor:
        return self.desc(x)

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(img).to(self.device).permute(2, 0, 1).unsqueeze(0)
        t = t.half() if self.half else t.float()
        return t / 255.0

    @torch.inference_mode()
    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = self._to_tensor(img)
        if self.tile <= 0:
            y = self._run(x)
        else:
            y = self._tiled(x)
        y = (y.clamp_(0, 1) * 255.0).round_().byte()
        return y[0].permute(1, 2, 0).cpu().numpy()

    def _tiled(self, x: torch.Tensor) -> torch.Tensor:
        _, c, h, w = x.shape
        s, t, p = self.scale, self.tile, self.tile_pad
        out = x.new_zeros((1, c, h * s, w * s))
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                py0, px0 = max(y0 - p, 0), max(x0 - p, 0)
                py1, px1 = min(y1 + p, h), min(x1 + p, w)
                patch = self._run(x[:, :, py0:py1, px0:px1])
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = patch[
                    :, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s
                ]
        return out
