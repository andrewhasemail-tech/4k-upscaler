import bpy, bmesh, json, os, sys, math
args=sys.argv[sys.argv.index("--")+1:]; src, outdir = args[:2]
TARGET_H=float(args[2]) if len(args)>2 else None
os.makedirs(outdir, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(src))
h=bpy.data.objects["Human"]; rig=bpy.data.objects["Human.rig"]
h.name="Maria_body"; rig.name="Maria_rig"; rig.data.name="Maria_rig"; h.data.name="Maria_body"
vl=bpy.context.view_layer
for o in vl.objects: o.select_set(False)
vl.objects.active=h; h.select_set(True)
bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
# delete helper geometry
bodyg=h.vertex_groups["body"].index
bm=bmesh.new(); bm.from_mesh(h.data); dl=bm.verts.layers.deform.active
kill=[v for v in bm.verts if bodyg not in v[dl]]
bmesh.ops.delete(bm, geom=kill, context='VERTS'); bm.to_mesh(h.data); bm.free()
h.modifiers.remove(h.modifiers["Hide helpers"])
bones=set(b.name for b in rig.data.bones)
keep=bones|{"lips","fingernails","toenails","ears","scalp","nipple"}
for g in list(h.vertex_groups):
    if g.name not in keep: h.vertex_groups.remove(g)
# body part segmentation
def part(b):
    s=b[-2:] if b.endswith((".L",".R")) else ""
    side={".L":"_L",".R":"_R"}.get(s,"")
    if b.startswith(("head","jaw","neck","eye","tongue","orbicularis","levator","oris","special","oculi","risorius","temporalis","cheek","nose","lid","brow","ear","depressor","mylohyoid","platysma")): return "head"
    if b.startswith(("finger","metacarpal","wrist")): return "hand"+side
    if b.startswith("lowerarm"): return "forearm"+side
    if b.startswith(("upperarm","shoulder")): return "upper_arm"+side
    if b.startswith(("upperleg",)): return "thigh"+side
    if b.startswith("lowerleg"): return "shin"+side
    if b.startswith(("foot","toe")): return "foot"+side
    return "torso"
PARTS={"head":(230,200,60),"torso":(200,60,60),"upper_arm_L":(60,120,230),"upper_arm_R":(30,200,200),"forearm_L":(120,60,220),"forearm_R":(60,200,120),"hand_L":(240,120,200),"hand_R":(240,160,60),"thigh_L":(90,90,200),"thigh_R":(150,220,60),"shin_L":(160,100,60),"shin_R":(60,160,90),"foot_L":(220,220,220),"foot_R":(110,110,110)}
gidx={g.index:g.name for g in h.vertex_groups}
col=h.data.color_attributes.new("body_parts",'BYTE_COLOR','POINT')
unassigned=0
for v in h.data.vertices:
    acc={}
    for ge in v.groups:
        n=gidx[ge.group]
        if n in bones: acc[part(n)]=acc.get(part(n),0)+ge.weight
    if not acc: unassigned+=1; p="torso"
    else: p=max(acc,key=acc.get)
    c=PARTS[p]; col.data[v.index].color=(c[0]/255,c[1]/255,c[2]/255,1)
print("UNASSIGNED",unassigned)
# materials
skin=bpy.data.materials.new("Maria_skin"); skin.use_nodes=True
b=skin.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value=(0.78,0.56,0.45,1); b.inputs["Roughness"].default_value=0.55
parts=bpy.data.materials.new("Maria_parts"); parts.use_nodes=True; nt=parts.node_tree
for n in list(nt.nodes):
    if n.type!='OUTPUT_MATERIAL': nt.nodes.remove(n)
a=nt.nodes.new("ShaderNodeVertexColor"); a.layer_name="body_parts"
e=nt.nodes.new("ShaderNodeEmission"); nt.links.new(a.outputs["Color"],e.inputs["Color"])
nt.links.new(e.outputs[0],nt.nodes["Material Output"].inputs["Surface"])
parts.use_fake_user=True
h.data.materials.clear(); h.data.materials.append(skin)
for p in h.data.polygons: p.material_index=0
bpy.ops.object.shade_smooth()
if TARGET_H:
    zs=[(h.matrix_world@v.co).z for v in h.data.vertices]; f=TARGET_H/(max(zs)-min(zs))
    rig.scale=(f,f,f); vl.update()
    for o in vl.objects: o.select_set(o in (h,rig))
    vl.objects.active=rig; bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    print("SCALED",f)
# lock bone lengths
for pb in rig.pose.bones:
    pb.lock_scale=(True,True,True)
    c=pb.constraints.new('LIMIT_SCALE'); c.name="Fixed bone length"
    for ax in "xyz":
        setattr(c,f"use_min_{ax}",True); setattr(c,f"use_max_{ax}",True); setattr(c,f"min_{ax}",1.0); setattr(c,f"max_{ax}",1.0)
    c.owner_space='LOCAL'
rig.data.display_type='STICK'
# metadata + bone lengths
dg=bpy.context.evaluated_depsgraph_get()
zs=[ (h.matrix_world@v.co).z for v in h.data.vertices]; H=max(zs)-min(zs)
W=rig.matrix_world
J=lambda n,t=False: W@(rig.data.bones[n].tail_local if t else rig.data.bones[n].head_local)
seg=lambda a,b,ta=False,tb=False: round((J(a,ta)-J(b,tb)).length,4)
summary={"height_m":round(H,4),
 "shoulder_joint_width":seg("upperarm01.L","upperarm01.R"),"hip_joint_width":seg("upperleg01.L","upperleg01.R"),
 "upper_arm":seg("upperarm01.L","lowerarm01.L"),"forearm":seg("lowerarm01.L","wrist.L"),"hand_wrist_to_middle_tip":seg("wrist.L","finger3-3.L",False,True),
 "thigh":seg("upperleg01.L","lowerleg01.L"),"shin":seg("lowerleg01.L","foot.L"),"foot_ankle_to_toe_tip":seg("foot.L","toe3-3.L",False,True),
 "pelvis_to_neck":seg("spine05","neck01"),"neck":seg("neck01","head"),"head_joint_to_top":seg("head","head",False,True)}
out={"units":"metres","rest_pose":"A-pose, model faces -Y, feet at Z=0","summary":summary,
 "bones":{b.name:{"length":round(b.length,5),"parent":b.parent.name if b.parent else None} for b in rig.data.bones}}
json.dump(out,open(os.path.join(outdir,"maria_bone_lengths.json"),"w"),indent=1)
json.dump({k:list(v) for k,v in PARTS.items()},open(os.path.join(outdir,"body_parts_legend.json"),"w"),indent=1)
rig["maria_height_m"]=round(H,4); rig["maria_bone_lengths_locked"]=True
rig["source"]="MakeHuman/MPFB CC0 base, fitted to Maria character sheet"
for k,v in summary.items(): rig["seg_"+k]=v
print("SUMMARY",json.dumps(summary))
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join(outdir,"maria_body.blend")))
for o in vl.objects: o.select_set(o in (h,rig))
bpy.ops.export_scene.gltf(filepath=os.path.join(outdir,"maria_body.glb"),use_selection=True,export_skins=True,export_animations=False)
bpy.ops.export_scene.fbx(filepath=os.path.join(outdir,"maria_body.fbx"),use_selection=True,add_leaf_bones=False,bake_anim=False)
print("DONE", len(h.data.vertices), len(rig.data.bones))
