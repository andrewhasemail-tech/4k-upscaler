"""Command line interface: ``upscale4k input.mp4 -o output.mp4``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, models
from .pipeline import TARGETS, Options, run
from .video_io import ENCODERS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="upscale4k",
        description="Upscale any video to 4K with open-source AI models.",
    )
    p.add_argument("input", type=Path, nargs="?")
    p.add_argument("-o", "--output", type=Path, help="Output file (default: <input>_4k.mp4)")
    p.add_argument("--preset", choices=sorted(models.PRESETS), default="live-action",
                   help="Content type; picks the upscaling model")
    p.add_argument("--model-path", type=Path,
                   help="Use any spandrel-compatible .pth/.safetensors model instead of a preset")
    p.add_argument("--target", choices=sorted(TARGETS), default="4k")
    p.add_argument("--no-faces", action="store_true", help="Disable face restoration")
    p.add_argument("--face-strength", type=float, default=0.7, help="0..1 restored-face blend")
    p.add_argument("--temporal", type=float, default=0.5,
                   help="0..0.95 flicker reduction strength (0 disables)")
    p.add_argument("--sharpen", type=float, default=0.0, help="Extra unsharp mask amount, 0..1")
    p.add_argument("--grain", type=float, default=0.0, help="Add film grain back, 0..1")
    p.add_argument("--encoder", choices=sorted(ENCODERS), default="x265")
    p.add_argument("--crf", type=int, default=18, help="Encoder quality (lower is better)")
    p.add_argument("--tile", type=int, default=0, help="Tile size for low-memory GPUs (e.g. 256)")
    p.add_argument("--device", default="auto", help="auto, cuda, mps, cpu")
    p.add_argument("--fp32", action="store_true", help="Disable half precision on CUDA")
    p.add_argument("--start", type=float, help="Start time in seconds (for previews)")
    p.add_argument("--duration", type=float, help="Only process this many seconds")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--version", action="version", version=__version__)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_models:
        for spec in models.REGISTRY.values():
            print(f"{spec.name:24} x{spec.scale} {spec.kind:8} {spec.license:13} {spec.notes}")
        return 0
    if not args.input:
        build_parser().error("input is required")
    out = args.output or args.input.with_name(f"{args.input.stem}_{args.target}.mp4")
    opt = Options(
        preset=args.preset, model_path=args.model_path, target=args.target,
        faces=not args.no_faces, face_strength=args.face_strength, temporal=args.temporal,
        encoder=args.encoder, crf=args.crf, tile=args.tile, device=args.device,
        half=not args.fp32, start=args.start, duration=args.duration,
        sharpen=args.sharpen, grain=args.grain,
    )

    def progress(done: int, total: int | None) -> None:
        tail = f"/{total}" if total else ""
        print(f"\rframe {done}{tail}", end="", file=sys.stderr, flush=True)

    stats = run(args.input, out, opt, progress)
    print(file=sys.stderr)
    print(json.dumps({"output": str(out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
