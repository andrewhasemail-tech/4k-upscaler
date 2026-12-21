"""FFmpeg-based frame reader and writer (raw RGB over pipes)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    frames: int | None
    duration: float | None
    has_audio: bool
    sar: Fraction


def _ffbin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} not found on PATH. Install FFmpeg first.")
    return path


def probe(path: Path) -> VideoInfo:
    out = subprocess.run(
        [_ffbin("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    fps = Fraction(video.get("avg_frame_rate") or "0/1")
    if fps == 0:
        fps = Fraction(video.get("r_frame_rate") or "30/1")
    frames = int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None
    duration = float(data.get("format", {}).get("duration") or 0) or None
    if frames is None and duration:
        frames = int(round(duration * float(fps)))
    sar_s = video.get("sample_aspect_ratio", "1:1")
    try:
        num, den = (int(v) for v in sar_s.split(":"))
        sar = Fraction(num, den) if num and den else Fraction(1)
    except ValueError:
        sar = Fraction(1)
    return VideoInfo(
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        frames=frames,
        duration=duration,
        has_audio=any(s["codec_type"] == "audio" for s in data["streams"]),
        sar=sar,
    )


class FrameReader:
    """Yields RGB uint8 frames as numpy arrays, at a constant frame rate."""

    def __init__(self, path: Path, info: VideoInfo, start: float | None = None,
                 duration: float | None = None):
        self.w, self.h = info.width, info.height
        cmd = [_ffbin("ffmpeg"), "-v", "error"]
        if start:
            cmd += ["-ss", str(start)]
        cmd += ["-i", str(path)]
        if duration:
            cmd += ["-t", str(duration)]
        cmd += ["-map", "0:v:0", "-vf", f"fps={info.fps}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)

    def __iter__(self):
        size = self.w * self.h * 3
        assert self.proc.stdout is not None
        while True:
            buf = self.proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3).copy()
        self.close()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


ENCODERS = {
    # name: (ffmpeg codec, extra args)
    "x265": ("libx265", ["-preset", "slow", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"]),
    "x264": ("libx264", ["-preset", "slow", "-pix_fmt", "yuv420p"]),
    "av1": ("libsvtav1", ["-preset", "6", "-pix_fmt", "yuv420p10le"]),
    "nvenc-hevc": ("hevc_nvenc", ["-preset", "p6", "-pix_fmt", "p010le", "-tag:v", "hvc1"]),
    "videotoolbox-hevc": ("hevc_videotoolbox", ["-pix_fmt", "p010le", "-tag:v", "hvc1"]),
}


class FrameWriter:
    """Encodes RGB frames and muxes audio/subtitles from the source file."""

    def __init__(self, out_path: Path, width: int, height: int, fps: Fraction,
                 source: Path | None, encoder: str = "x265", crf: int = 18,
                 audio_start: float | None = None, audio_duration: float | None = None):
        codec, extra = ENCODERS[encoder]
        quality = ["-cq", str(crf)] if "nvenc" in codec else (
            ["-q:v", "65"] if "videotoolbox" in codec else ["-crf", str(crf)])
        cmd = [
            _ffbin("ffmpeg"), "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-framerate", str(fps), "-i", "-",
        ]
        if source is not None:
            if audio_start:
                cmd += ["-ss", str(audio_start)]
            if audio_duration:
                cmd += ["-t", str(audio_duration)]
            cmd += ["-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]
            if out_path.suffix.lower() == ".mkv":
                cmd += ["-map", "1:s?", "-c:s", "copy"]
        cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", codec, *extra, *quality,
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-shortest", str(out_path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> int:
        if self.proc.stdin:
            self.proc.stdin.close()
        return self.proc.wait()
