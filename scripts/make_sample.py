"""Build a small degraded test clip with a face, camera motion, a scene cut and audio.

Uses public-domain images bundled with scikit-image (NASA astronaut photo, cat photo).
"""
import subprocess, sys
import cv2, numpy as np
from skimage import data

out = sys.argv[1] if len(sys.argv) > 1 else "sample.mp4"
W, H, FPS = 320, 180, 24
frames = []
a = cv2.resize(data.astronaut(), (1024, 1024))
for i in range(36):  # 1.5 s slow pan + zoom on the face
    z = 1.0 + i * 0.006
    cw, ch = int(640 / z), int(360 / z)
    x, y = 150 + i * 2, 20 + i
    frames.append(cv2.resize(a[y:y + ch, x:x + cw], (W, H), interpolation=cv2.INTER_AREA))
c = data.chelsea()
for i in range(24):  # 1 s on a different shot
    crop = c[20 + i:20 + i + 270, 0 + i * 2:480 + i * 2]
    frames.append(cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA))
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
    "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
    "-f", "lavfi", "-i", f"sine=frequency=440:duration={len(frames)/FPS}",
    "-c:v", "libx264", "-b:v", "150k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out],
    stdin=subprocess.PIPE)
for f in frames:
    p.stdin.write(np.ascontiguousarray(f).tobytes())
p.stdin.close(); sys.exit(p.wait())
