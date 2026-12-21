"""Apply a PBR material to objects and render from the scene camera (optionally only the object's region).
usage: python3 blender_material.py params.json
params: {"blend": ..., "objects": ["Floor"],   (or "materials": [{"objects": [...], "material": {...}}, ...]) "out": "x.png", "width": 1360, "samples": 32,
         "border": [x0, y0, x1, y1] (fractions of the frame, y down) or null, "texdir": folder for missing images,
         "material": {"diffuse": path, "normal": path|null, "rough": path|null, "tile_m": 1.1 (or "tile_xy": [x, y]), "rot_deg": 0,
                      "tint": [r, g, b], "contrast": 0.0, "rough_mul": 1.0, "rough_value": null,
                      "normal_strength": 0.6, "uv": "box"}}
The material is box-mapped in world space (tile sizes in real metres) (works for walls/floors/props without UVs); tile_m is the
size of one texture tile in metres. Same parameters map 1:1 onto an Unreal material instance
(tiling = 1/tile_m, tint multiply, roughness multiply, normal intensity).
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
sc.cycles.device = 'CPU'; sc.cycles.samples = P.get('samples', 32); sc.cycles.use_denoising = True
sc.frame_set(P.get('frame', 1))
def apply(M, objects):
    m = bpy.data.materials.new('photomatch_' + objects[0]); m.use_nodes = True
    N = m.node_tree.nodes; L = m.node_tree.links; b = N['Principled BSDF']
    # world-space position, so tile sizes are real metres whatever the object's scale
    tc = N.new('ShaderNodeNewGeometry'); mp = N.new('ShaderNodeMapping')
    tx, ty = M.get('tile_xy') or (M.get('tile_m', 1.0), M.get('tile_m', 1.0))   # non-square textures: metres per tile in x, y
    mp.inputs['Scale'].default_value = (1.0 / tx, 1.0 / ty, 1.0 / tx)
    mp.inputs['Rotation'].default_value = (0, 0, math.radians(M.get('rot_deg', 0.0)))
    L.new(tc.outputs['Position'], mp.inputs[0])
    def img(path, cs):
        t = N.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(path, check_existing=True)
        t.image.colorspace_settings.name = cs; t.projection = 'BOX'; t.projection_blend = 0.2
        L.new(mp.outputs[0], t.inputs[0]); return t
    d = img(M['diffuse'], 'sRGB')
    bc = N.new('ShaderNodeBrightContrast'); bc.inputs['Contrast'].default_value = M.get('contrast', 0.0)
    L.new(d.outputs[0], bc.inputs['Color'])
    mx = N.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs['Factor'].default_value = 1.0
    L.new(bc.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (*M.get('tint', [1, 1, 1]), 1)
    L.new(mx.outputs[2], b.inputs['Base Color'])
    if M.get('rough') and M.get('rough_value') is None:
        rt = img(M['rough'], 'Non-Color'); rm = N.new('ShaderNodeMath'); rm.operation = 'MULTIPLY'; rm.use_clamp = True
        rm.inputs[1].default_value = M.get('rough_mul', 1.0); L.new(rt.outputs[0], rm.inputs[0]); L.new(rm.outputs[0], b.inputs['Roughness'])
    else:
        b.inputs['Roughness'].default_value = M.get('rough_value') or 0.6
    if M.get('normal'):
        nt = img(M['normal'], 'Non-Color'); nm = N.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = M.get('normal_strength', 0.6)
        L.new(nt.outputs[0], nm.inputs['Color']); L.new(nm.outputs[0], b.inputs['Normal'])
    for name in objects:
        o = sc.objects[name]
        if not o.material_slots: o.data.materials.append(m)
        for sl in o.material_slots: sl.material = m
for item in P.get('materials') or ([{'objects': P['objects'], 'material': P['material']}] if P.get('material') else []):
    apply(item['material'], item['objects'])
if P.get('border'):
    x0, y0, x1, y1 = P['border']
    r.use_border = True; r.use_crop_to_border = False
    r.border_min_x, r.border_max_x = x0, x1; r.border_min_y, r.border_max_y = 1 - y1, 1 - y0
r.image_settings.file_format = 'PNG'; r.filepath = P['out']
bpy.ops.render.render(write_still=True)
if P.get('save_blend'):
    bpy.ops.wm.save_as_mainfile(filepath=P['save_blend'], compress=True)
