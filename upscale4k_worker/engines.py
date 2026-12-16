"""Upscaling engines the GPU worker can run.

* ``seedvr2``  - SeedVR2 diffusion video restoration (ByteDance-Seed, Apache-2.0),
  run through the standalone CLI of numz/ComfyUI-SeedVR2_VideoUpscaler
  (Apache-2.0). Best for live action. Needs a large NVIDIA GPU.
* ``realesrgan`` - the upscale4k pipeline (Real-ESRGAN + face restoration +
  temporal stabilisation). Best for anime with the ``anime`` preset; also a
  fast live-action fallback.

Each engine writes a video-only intermediate; ``finalize`` then encodes it to
the requested output format and copies the audio and subtitles from the source.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

Progress = Callable[[float, str], None]

SEEDVR2_DIR = Path(os.environ.get("SEEDVR2_DIR", "/opt/seedvr2"))
SEEDVR2_MODEL = os.environ.get("SEEDVR2_MODEL", "seedvr2_ema_7b_fp16.safetensors")
SEEDVR2_BATCH = int(os.environ.get("SEEDVR2_BATCH", "21"))  # must be 4n+1

FORMATS = {
    # name: (extension, ffmpeg video args)
    "mp4-hevc": (".mp4", ["-c:v", "libx265", "-preset", "slow", "-crf", "16",
                          "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"]),
    "mp4-h264": (".mp4", ["-c:v", "libx264", "-preset", "slow", "-crf", "16",
                          "-pix_fmt", "yuv420p"]),
    "mov-prores": (".mov", ["-c:v", "prores_ks", "-profile:v", "3",
                            "-pix_fmt", "yuv422p10le"]),
}

TARGET_SHORT_SIDE = {"4k": 2160, "1440p": 1440, "1080p": 1080}


@dataclass
class JobSpec:
    source: Path
    workdir: Path
    engine: str        # "seedvr2" | "realesrgan"
    preset: str        # realesrgan preset, e.g. "anime" / "live-action"
    target: str        # "4k" | "1440p" | "1080p"
    fmt: str           # key of FORMATS


def available_engines() -> dict[str, bool]:
    return {
        "seedvr2": (SEEDVR2_DIR / "inference_cli.py").exists(),
        "realesrgan": True,
    }


def _ffprobe_frames(path: Path) -> int | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
             "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
            check=True, capture_output=True, text=True).stdout.strip()
        return int(out)
    except (subprocess.CalledProcessError, ValueError):
        return None


def _run_logged(cmd: list[str], log: Path, on_line: Callable[[str], None] | None = None,
                cwd: Path | None = None) -> None:
    with open(log, "a", encoding="utf-8") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, cwd=cwd, errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if on_line:
                on_line(line)
        code = proc.wait()
    if code != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        raise RuntimeError(f"{Path(cmd[1] if cmd[0] == sys.executable else cmd[0]).name} "
                           f"failed (exit {code}):\n" + "\n".join(tail))


def run_seedvr2(job: JobSpec, progress: Progress) -> Path:
    out = job.workdir / "engine_out.mp4"
    frames = _ffprobe_frames(job.source) or 0
    batch_re = re.compile(r"Upscaling batch (\d+)/(\d+)")
    chunk_re = re.compile(r"Chunk (\d+)/(\d+)")
    chunk = [1, 1]

    def on_line(line: str) -> None:
        if m := chunk_re.search(line):
            chunk[:] = [int(m.group(1)), max(1, int(m.group(2)))]
        elif (m := batch_re.search(line)) and int(m.group(2)) > 0:
            within = int(m.group(1)) / int(m.group(2))
            done = (chunk[0] - 1 + within) / chunk[1]
            progress(min(0.95, done), "upscaling")

    cmd = [
        sys.executable, str(SEEDVR2_DIR / "inference_cli.py"), str(job.source),
        "--output", str(out), "--output_format", "mp4",
        "--video_backend", "ffmpeg", "--10bit",
        "--dit_model", SEEDVR2_MODEL,
        "--resolution", str(TARGET_SHORT_SIDE[job.target]),
        "--batch_size", str(SEEDVR2_BATCH), "--uniform_batch_size",
        "--temporal_overlap", "4",
        # Stream long clips through in chunks so RAM stays bounded.
        "--chunk_size", "330" if frames > 400 else "0",
        "--color_correction", "lab",
        "--vae_encode_tiled", "--vae_decode_tiled",
    ]
    _run_logged(cmd, job.workdir / "engine.log", on_line, cwd=SEEDVR2_DIR)
    if not out.exists():
        # Some CLI versions add their own suffix; pick the newest mp4 written.
        cands = sorted(job.workdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        cands = [c for c in cands if c != job.source]
        if not cands:
            raise RuntimeError("SeedVR2 finished but wrote no video")
        out = cands[-1]
    return out


def run_realesrgan(job: JobSpec, progress: Progress) -> Path:
    from upscale4k.pipeline import Options, run

    out = job.workdir / "engine_out.mkv"
    opt = Options(preset=job.preset, target=job.target, encoder="x265", crf=14)

    def cb(done: int, total: int | None) -> None:
        if total:
            progress(min(0.95, done / total), "upscaling")

    run(job.source, out, opt, cb)
    return out


def finalize(job: JobSpec, engine_out: Path, progress: Progress) -> Path:
    """Encode to the requested format and carry over audio/subtitles from the source."""
    ext, vargs = FORMATS[job.fmt]
    final = job.workdir / f"result{ext}"
    progress(0.96, "encoding")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(engine_out), "-i", str(job.source),
           "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]
    if ext == ".mov":
        cmd += ["-c:a", "pcm_s24le"]
    cmd += [*vargs, "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-movflags", "+faststart", str(final)]
    try:
        _run_logged(cmd, job.workdir / "engine.log")
    except RuntimeError:
        # Some audio codecs can't go in MP4 as-is; fall back to AAC.
        cmd = [c if c != "copy" else "aac" for c in cmd]
        _run_logged(cmd, job.workdir / "engine.log")
    return final


def process(job: JobSpec, progress: Progress) -> Path:
    if job.engine == "seedvr2":
        if not available_engines()["seedvr2"]:
            raise RuntimeError(f"SeedVR2 is not installed in {SEEDVR2_DIR}")
        engine_out = run_seedvr2(job, progress)
    elif job.engine == "realesrgan":
        engine_out = run_realesrgan(job, progress)
    else:
        raise ValueError(f"Unknown engine {job.engine}")
    result = finalize(job, engine_out, progress)
    if engine_out != result:
        engine_out.unlink(missing_ok=True)
    return result


def gpu_name() -> str | None:
    if shutil.which("nvidia-smi"):
        try:
            return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  capture_output=True, text=True, check=True).stdout.strip() or None
        except subprocess.CalledProcessError:
            return None
    return None
