"""Change the room's lighting and render from the photo camera (for the lighting agent).
usage: python3 blender_lighting.py params.json
params: {"blend": ..., "out": "x.png", "width": 1360, "samples": 24, "texdir": ..., "save_blend": optional,
  "exposure": 0.0,                     # view exposure in stops
  "world_strength": 1.0,               # sky / HDRI strength (light through the windows)
  "sky_camera_strength": 8.0,          # optional: sky brightness as seen by the camera only (window view)
  "lights": {"WinFill0": {"energy": 150, "color": [r,g,b], "location": [x,y,z], "rotation_deg": [rx,ry,rz]},
             "Sun": {"energy": 3, "rotation_deg": [55, 0, 200]}, ...}}   # any light, any subset of fields
Unreal equivalents: exposure -> post-process exposure compensation; world_strength -> sky light intensity;
area light energy (W) -> rect light intensity; sun energy -> directional light lux (scale, not 1:1).
"""
import bpy, json, os, sys, math
P = json.load(open(sys.argv[-1]))
bpy.ops.wm.open_mainfile(filepath=P['blend'])
td = P.get('texdir')
if td:
    for im in bpy.data.images:
        if im.packed_file is None and im.filepath and not os.path.exists(bpy.path.abspath(im.filepath)):
            p = os.path.join(td, os.path.basename(im.filepath))
            if os.path.exists(p): im.filepath = p; im.reload()
sc = bpy.context.scene; r = sc.render
W = P.get('width', 1360); r.resolution_y = round(W * r.resolution_y / r.resolution_x); r.resolution_x = W; r.resolution_percentage = 100
sc.cycles.device = 'CPU'; sc.cycles.samples = P.get('samples', 24); sc.cycles.use_denoising = True
sc.frame_set(P.get('frame', 1))
if 'exposure' in P: sc.view_settings.exposure = P['exposure']
if 'world_strength' in P and sc.world:
    for n in sc.world.node_tree.nodes:
        if n.type == 'BACKGROUND': n.inputs['Strength'].default_value = P['world_strength']
if 'sky_camera_strength' in P and sc.world:
    # what the camera sees through the windows, independent of how much the sky lights the room
    # (lets exposure come down for the room without the window view going black)
    N = sc.world.node_tree.nodes; Lk = sc.world.node_tree.links
    bg = next(n for n in N if n.type == 'BACKGROUND'); out = next(n for n in N if n.type == 'OUTPUT_WORLD')
    env_col = bg.inputs['Color'].links[0].from_socket if bg.inputs['Color'].is_linked else None
    cam = N.new('ShaderNodeBackground'); cam.inputs['Strength'].default_value = P['sky_camera_strength']
    if env_col: Lk.new(env_col, cam.inputs['Color'])
    lp = N.new('ShaderNodeLightPath'); mix = N.new('ShaderNodeMixShader')
    Lk.new(lp.outputs['Is Camera Ray'], mix.inputs['Fac']); Lk.new(bg.outputs[0], mix.inputs[1]); Lk.new(cam.outputs[0], mix.inputs[2])
    Lk.new(mix.outputs[0], out.inputs['Surface'])
for name, L in P.get('lights', {}).items():
    o = sc.objects[name]
    if 'energy' in L: o.data.energy = L['energy']
    if 'color' in L: o.data.color = L['color']
    if 'location' in L: o.location = L['location']
    if 'rotation_deg' in L: o.rotation_euler = [math.radians(v) for v in L['rotation_deg']]
    if 'size' in L and hasattr(o.data, 'size'): o.data.size = L['size']
    if 'angle_deg' in L and o.data.type == 'SUN': o.data.angle = math.radians(L['angle_deg'])
r.image_settings.file_format = 'PNG'; r.filepath = P['out']
bpy.ops.render.render(write_still=True)
if P.get('save_blend'):
    bpy.ops.wm.save_as_mainfile(filepath=P['save_blend'], compress=True)
