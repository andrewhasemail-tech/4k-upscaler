"""Stand-in for SeedVR2's inference_cli.py, for tests on machines without a GPU.

Accepts the same arguments the worker passes and upscales with plain ffmpeg.
"""
import argparse
import subprocess

p = argparse.ArgumentParser()
p.add_argument("input")
p.add_argument("--output")
p.add_argument("--resolution", type=int)
p.add_argument("--fail", action="store_true")
args, _ = p.parse_known_args()
for i in range(1, 4):
    print(f"Upscaling batch {i}/3", flush=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", args.input, "-an",
                "-vf", f"scale=-2:{args.resolution}:flags=lanczos", "-c:v", "libx264", args.output],
               check=True)
