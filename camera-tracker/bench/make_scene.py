"""
Render a test clip with a KNOWN camera path, to measure the tracker against the truth.

Run with Blender:
  blender -b -P make_scene.py -- --out DIR --move dolly --textures TEXDIR [--person]
          [--frames 72] [--lens 35] [--res 1280x720] [--samples 12] [--seed 0]

Writes DIR/clip.mp4 (via DIR/frames/*.png) and DIR/truth.json (per-frame camera
position and camera-to-world rotation in Blender world coordinates, plus lens).
Moves: dolly, truck, orbit, handheld, crane, pan.
"""
import argparse
import json
import math
import os
import random
import sys

import bpy
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--move", default="dolly")
ap.add_argument("--textures", required=True)
ap.add_argument("--person", action="store_true")
ap.add_argument("--frames", type=int, default=72)
ap.add_argument("--lens", type=float, default=35.0)
ap.add_argument("--res", default="1280x720")
ap.add_argument("--samples", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--scene", default="yard", choices=["yard", "room"])
ap.add_argument("--no-render", action="store_true", help="only build and save scene.blend")
a = ap.parse_args(argv)
random.seed(a.seed)
os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
W, H = map(int, a.res.split("x"))
scn.render.resolution_x, scn.render.resolution_y = W, H
scn.render.resolution_percentage = 100
scn.render.fps = 24
scn.frame_start, scn.frame_end = 1, a.frames
scn.render.engine = os.environ.get("ENGINE", "BLENDER_EEVEE")
scn.cycles.device = "CPU"
scn.cycles.samples = a.samples
scn.cycles.use_denoising = False
scn.cycles.max_bounces = 1
scn.cycles.diffuse_bounces = 1
scn.cycles.glossy_bounces = 0
scn.cycles.transmission_bounces = 0
scn.render.image_settings.file_format = "PNG"
scn.render.filepath = os.path.join(a.out, "frames", "f_")

tex_files = sorted(f for f in os.listdir(a.textures) if f.endswith(".jpg"))


def material(name, tex, scale=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    img = nt.nodes.new("ShaderNodeTexImage")
    img.image = bpy.data.images.load(os.path.join(a.textures, tex), check_existing=True)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(coord.outputs["UV"], mapn.inputs["Vector"])
    nt.links.new(mapn.outputs["Vector"], img.inputs["Vector"])
    nt.links.new(img.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    return m


def add(obj_op, loc, scale, mat, rot=(0, 0, 0), **kw):
    obj_op(location=loc, rotation=rot, **kw)
    o = bpy.context.active_object
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.cube_project(cube_size=2.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    o.data.materials.append(mat)
    return o


# ---- known camera path ------------------------------------------------------
def path(t):
    """t in [0,1] -> (location, (pitch, roll, yaw) in degrees)."""
    n = lambda f, s: sum(math.sin(2 * math.pi * (k * f * t) + s * k) / k for k in (1, 2.3, 4.1))
    if a.move == "dolly":
        return Vector((0, -2 + 5 * t, 1.6)), (88, 0, 0)
    if a.move == "truck":
        return Vector((-3 + 6 * t, 0, 1.5)), (86, 0, -8 + 4 * t)
    if a.move == "orbit":
        ang = math.radians(-35 + 70 * t)
        c, r = Vector((0, 9, 1.0)), 8
        loc = Vector((c.x + r * math.sin(ang), c.y - r * math.cos(ang), 1.7))
        return loc, (85, 0, math.degrees(ang))
    if a.move == "crane":
        return Vector((0, -1 + 2 * t, 1.2 + 2.3 * t)), (90 - 18 * t, 0, 0)
    if a.move == "pan":  # tiny move, mostly rotation (hard case)
        return Vector((0.3 * t, 0, 1.6)), (88, 0, 25 - 50 * t)
    if a.move == "handheld":
        loc = Vector((0.15 * n(1.3, 0.3), -1 + 3.5 * t + 0.08 * n(2.1, 1.1), 1.6 + 0.05 * n(3.0, 2.2)))
        return loc, (87 + 1.2 * n(1.7, 0.5), 1.0 * n(1.1, 1.9), -12 + 24 * t + 1.5 * n(0.9, 2.7))
    raise SystemExit("unknown move " + a.move)


PATH_XY = [path(t / 50)[0].xy for t in range(51)]


def clear_of_path(x, y, r):
    """True if an object of radius r at (x, y) stays out of the camera's way."""
    return all((Vector((x, y)) - p).length > r + 1.5 for p in PATH_XY)


mats = [material(f"m{i}", t, s) for i, (t, s) in
        enumerate((t, random.choice((1.0, 2.0))) for t in tex_files)]
ground_tex = [t for t in tex_files if any(k in t for k in ("ground", "terrain", "floor", "deck"))]
ground = material("ground", random.choice(ground_tex or tex_files), 1.0)

# Ground 60 x 60 m, textured every ~2.5 m
bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
g = bpy.context.active_object
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.uv.cube_project(cube_size=2.5)
bpy.ops.object.mode_set(mode="OBJECT")
g.data.materials.append(ground)

if a.scene == "room":
    # Interior: 14 x 20 m room, 4 m tall, with furniture-sized boxes
    for (x, y, sx, sy) in ((0, 14, 14, 0.2), (0, -6, 14, 0.2), (-7, 4, 0.2, 20), (7, 4, 0.2, 20)):
        add(bpy.ops.mesh.primitive_cube_add, (x, y, 2), (sx / 2, sy / 2, 2), random.choice(mats))
    add(bpy.ops.mesh.primitive_cube_add, (0, 4, 4.05), (7, 10, 0.05), random.choice(mats))
    for _ in range(14):
        x, y = random.uniform(-6, 6), random.uniform(-3, 13)
        if not clear_of_path(x, y, 1.2):
            continue
        sz = (random.uniform(0.3, 1.2), random.uniform(0.3, 1.2), random.uniform(0.4, 1.0))
        add(bpy.ops.mesh.primitive_cube_add, (x, y, sz[2]), sz, random.choice(mats),
            rot=(0, 0, random.uniform(0, 3.1)))
    bpy.ops.object.light_add(type="AREA", location=(0, 4, 3.9))
    bpy.context.active_object.data.energy = 3000
    bpy.context.active_object.data.size = 6
else:
    # Exterior yard: walls, pillars, rocks and boxes spread out to 30 m
    for _ in range(40):
        x, y = random.uniform(-14, 14), random.uniform(-4, 30)
        if not clear_of_path(x, y, 2.5):
            continue  # keep the camera's way clear
        kind = random.random()
        if kind < 0.35:
            h = random.uniform(2, 6)
            add(bpy.ops.mesh.primitive_cylinder_add, (x, y, h / 2), (0.35, 0.35, h / 2),
                random.choice(mats), vertices=16)
        elif kind < 0.7:
            sz = (random.uniform(0.4, 2.5), random.uniform(0.4, 2.5), random.uniform(0.4, 3))
            add(bpy.ops.mesh.primitive_cube_add, (x, y, sz[2]), sz, random.choice(mats),
                rot=(0, 0, random.uniform(0, 3.1)))
        else:
            r = random.uniform(0.4, 1.4)
            add(bpy.ops.mesh.primitive_ico_sphere_add, (x, y, r * 0.6), (r, r * 1.2, r * 0.8),
                random.choice(mats), subdivisions=2)
    for x in (-15, 15):
        add(bpy.ops.mesh.primitive_cube_add, (x, 13, 2.5), (0.3, 17, 2.5), random.choice(mats))
    add(bpy.ops.mesh.primitive_cube_add, (0, 31, 3), (15, 0.3, 3), random.choice(mats))
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.5
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (math.radians(50), 0, math.radians(30))
    scn.collection.objects.link(so)

world = bpy.data.worlds.new("w")
scn.world = world
world.use_nodes = True
sky_path = os.path.join(a.textures, "sky.hdr")
if os.path.exists(sky_path):
    env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(sky_path)
    world.node_tree.links.new(env.outputs["Color"], world.node_tree.nodes["Background"].inputs["Color"])

# A moving "person" (body + head) walking toward the camera, to test masking
if a.person:
    pm = bpy.data.materials.new("skin")
    pm.diffuse_color = (0.6, 0.45, 0.35, 1)
    pm.use_nodes = True
    pm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.05, 0.05, 0.06, 1)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.22, depth=1.5, location=(0, 0, 0.75))
    body = bpy.context.active_object
    body.data.materials.append(pm)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.13, location=(0, 0, 1.68))
    head = bpy.context.active_object
    hm = bpy.data.materials.new("head")
    hm.use_nodes = True
    hm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.7, 0.5, 0.4, 1)
    head.data.materials.append(hm)
    head.parent = body
    head.location = (0, 0, 0.93)


camd = bpy.data.cameras.new("cam")
camd.lens = a.lens
camd.sensor_width = 36
camd.sensor_fit = "HORIZONTAL"
cam = bpy.data.objects.new("cam", camd)
scn.collection.objects.link(cam)
scn.camera = cam
cam.rotation_mode = "XYZ"

truth = []
for f in range(1, a.frames + 1):
    t = (f - 1) / max(a.frames - 1, 1)
    loc, (pitch, roll, yaw) = path(t)
    cam.location = loc
    cam.rotation_euler = Euler((math.radians(pitch), math.radians(roll), math.radians(yaw)), "XYZ")
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
    if a.person:
        # walks toward the camera from 11 m to 5 m, swaying
        body.location = (0.4 * math.sin(6 * t), 11 - 6 * t, 0.75)
        body.rotation_euler = (0, 0, 0.3 * math.sin(10 * t))
        body.keyframe_insert("location", frame=f)
        body.keyframe_insert("rotation_euler", frame=f)
    scn.frame_set(f)
    mw = cam.matrix_world
    truth.append({"frame": f, "position_m": list(mw.translation),
                  "rotation_c2w": [list(r) for r in mw.to_3x3()]})

with open(os.path.join(a.out, "truth.json"), "w") as fh:
    json.dump({"move": a.move, "lens_mm": a.lens, "sensor_width_mm": 36,
               "resolution": [W, H], "fps": 24, "person": a.person, "scene": a.scene,
               "frames": truth}, fh, indent=1)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(a.out, "scene.blend"))
if not a.no_render:
    bpy.ops.render.render(animation=True)
