"""
Round trip: put the TRACKED camera into the test scene and render it, to compare
with the original clip side by side (the same workflow as with a real Blender set).

  blender -b DIR/scene.blend -P roundtrip.py -- --dir DIR --frames 1 36 72

The CameraTrack empty is placed using only the true frame-1 camera position and
heading (what you would do by hand when lining up a set); everything after
frame 1 comes from the tracker. Renders DIR/roundtrip/track_####.png.
"""
import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--frames", type=int, nargs="+", default=[1])
a = ap.parse_args(argv)

truth = json.load(open(os.path.join(a.dir, "truth.json")))
src = open(os.path.join(a.dir, "track", "blender_import.py")).read()
exec(compile(src, "blender_import.py", "exec"), {"__name__": "__main__"})

scn = bpy.context.scene
root = next(o for o in scn.objects if o.name.startswith("CameraTrack_"))
cam = next(o for o in scn.objects if o.name.startswith("TrackedCamera_"))
cam.data.show_background_images = False
for o in scn.objects:
    if o.name.startswith("TrackPoints_"):
        o.hide_render = True

f0 = truth["frames"][0]
p0 = Vector(f0["position_m"])
R0 = Matrix(f0["rotation_c2w"])
fwd = R0 @ Vector((0, 0, -1))
fwd.z = 0
fwd.normalize()
up = Vector((0, 0, 1))
right = fwd.cross(up)
M = Matrix((
    (right.x, fwd.x, up.x, p0.x),
    (right.y, fwd.y, up.y, p0.y),
    (right.z, fwd.z, up.z, 0.0),
    (0, 0, 0, 1)))
root.matrix_world = M
scn.camera = cam
os.makedirs(os.path.join(a.dir, "roundtrip"), exist_ok=True)
for f in a.frames:
    scn.frame_set(f)
    scn.render.filepath = os.path.join(a.dir, "roundtrip", f"track_{f:04d}.png")
    bpy.ops.render.render(write_still=True)
