"""Object-id + normal maps from the scene camera, with objects grouped by name rules.
usage: python3 render_ids_grouped.py scene.blend out_prefix width groups.json
groups.json: {"1": ["bed_from_sheet"], "21": ["R5_closet*"], ...}  (fnmatch patterns; first match wins)
"""
import bpy, sys, os, json, fnmatch
blend, out, W, gpath = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
groups = json.load(open(gpath))
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene; r = sc.render
r.resolution_y = round(W * r.resolution_y / r.resolution_x); r.resolution_x = W; r.resolution_percentage = 100
sc.cycles.device = 'CPU'; sc.cycles.samples = 1; sc.cycles.use_denoising = False; r.filter_size = 0.01
sc.frame_set(1); sc.world = None
for o in sc.objects:
    o.pass_index = 0
    if o.type == 'LIGHT': o.hide_render = True
    for gid, pats in groups.items():
        if any(fnmatch.fnmatch(o.name, p) for p in pats):
            o.pass_index = int(gid); break
def aov(kind):
    m = bpy.data.materials.new('aov_' + kind); m.use_nodes = True; N = m.node_tree.nodes; L = m.node_tree.links
    for n in list(N): N.remove(n)
    o = N.new('ShaderNodeOutputMaterial'); e = N.new('ShaderNodeEmission'); L.new(e.outputs[0], o.inputs[0])
    if kind == 'id':
        oi = N.new('ShaderNodeObjectInfo'); c = N.new('ShaderNodeCombineXYZ'); L.new(oi.outputs['Object Index'], c.inputs[0]); L.new(c.outputs[0], e.inputs['Color'])
    else:
        g = N.new('ShaderNodeNewGeometry'); L.new(g.outputs['Normal'], e.inputs['Color'])
    return m
r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '32'
for kind in ('id', 'normal'):
    sc.view_layers[0].material_override = aov(kind); r.filepath = f'{out}_{kind}.exr'
    bpy.ops.render.render(write_still=True)
