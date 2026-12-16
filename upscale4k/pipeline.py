"""The upscaling pipeline: decode -> SR -> faces -> resize -> temporal -> encode."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import models
from .faces import FaceRestorer
from .temporal import TemporalStabilizer, is_scene_cut
from .video_io import FrameReader, FrameWriter, probe

TARGETS = {"4k": (3840, 2160), "1440p": (2560, 1440), "1080p": (1920, 1080), "8k": (7680, 4320)}


def target_size(w: int, h: int, sar: Fraction, box: tuple[int, int]) -> tuple[int, int]:
    """Largest even size inside ``box`` with the source's display aspect ratio."""
    disp_w = w * float(sar)
    bw, bh = box
    # Fit by height for landscape, by width for portrait.
    if disp_w >= h:
        s = min(bw / disp_w, bh / h)
    else:
        s = min(bh / disp_w, bw / h)
    tw, th = disp_w * s, h * s
    return int(round(tw / 2)) * 2, int(round(th / 2)) * 2


@dataclass
class Options:
    preset: str = "live-action"
    model_path: Path | None = None
    target: str = "4k"
    faces: bool = True
    face_strength: float = 0.7
    temporal: float = 0.5
    encoder: str = "x265"
    crf: int = 18
    tile: int = 0
    device: str = "auto"
    half: bool = True
    start: float | None = None
    duration: float | None = None
    sharpen: float = 0.0
    grain: float = 0.0
    stats: dict = field(default_factory=dict)


def _resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (img.shape[1], img.shape[0]) == size:
        return img
    down = size[0] < img.shape[1]
    interp = cv2.INTER_AREA if down else cv2.INTER_LANCZOS4
    return cv2.resize(img, size, interpolation=interp)


def _unsharp(img: np.ndarray, amount: float) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


class GrainSynth:
    """Adds luma-weighted film grain back after denoising GAN upscaling."""

    def __init__(self, amount: float, seed: int = 0):
        self.amount = amount
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        noise = self.rng.standard_normal((h // 2, w // 2), dtype=np.float32)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
        luma = img.mean(axis=2, dtype=np.float32) / 255.0
        weight = 4.0 * luma * (1 - luma)  # strongest in mid-tones, like film
        out = img.astype(np.float32) + (self.amount * 6.0 * noise * weight)[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)


def run(src: Path, dst: Path, opt: Options, progress=None) -> dict:
    info = probe(src)
    out_w, out_h = target_size(info.width, info.height, info.sar, TARGETS[opt.target])
    device = models.pick_device(opt.device)

    model_path = opt.model_path or models.fetch(models.PRESETS[opt.preset])
    upscaler = models.Upscaler(model_path, device, tile=opt.tile, half=opt.half)
    # How many SR passes the source needs to reach the target before resizing.
    needed = max(out_w / (info.width * float(info.sar)), out_h / info.height)
    passes = 0 if needed <= 1.0 else max(1, math.ceil(math.log(needed) / math.log(upscaler.scale) - 1e-6))
    passes = min(passes, 2)

    faces = None
    if opt.faces and passes > 0:
        faces = FaceRestorer(models.fetch("gfpgan-v1.4"), models.fetch("yunet"), device,
                             strength=opt.face_strength)
    stabilizer = TemporalStabilizer(strength=opt.temporal)
    grain = GrainSynth(opt.grain) if opt.grain > 0 else None

    reader = FrameReader(src, info, opt.start, opt.duration)
    writer = FrameWriter(dst, out_w, out_h, info.fps, src, opt.encoder, opt.crf,
                         audio_start=opt.start, audio_duration=opt.duration)

    total = info.frames
    if opt.duration:
        total = int(round(opt.duration * float(info.fps)))
    stats = {"frames": 0, "faces": 0, "cuts": 0, "passes": passes,
             "model": Path(model_path).name, "device": str(device),
             "input": f"{info.width}x{info.height}", "output": f"{out_w}x{out_h}"}
    t0 = time.time()
    prev = None
    try:
        for frame in reader:
            if prev is not None and is_scene_cut(prev, frame):
                stats["cuts"] += 1
                stabilizer.reset()
                if faces:
                    faces.reset()
            prev = frame

            up = frame
            for _ in range(passes):
                up = upscaler(up)
            if faces is not None:
                up, n = faces(frame, up)
                stats["faces"] += n
            up = _resize(up, (out_w, out_h))
            up = stabilizer(frame, up)
            if opt.sharpen > 0:
                up = _unsharp(up, opt.sharpen)
            if grain is not None:
                up = grain(up)
            writer.write(up)
            stats["frames"] += 1
            if progress:
                progress(stats["frames"], total)
    finally:
        reader.close()
        code = writer.close()
    stats["seconds"] = round(time.time() - t0, 2)
    stats["fps"] = round(stats["frames"] / max(stats["seconds"], 1e-6), 3)
    if code != 0:
        raise RuntimeError(f"ffmpeg encoder exited with code {code}")
    return stats
