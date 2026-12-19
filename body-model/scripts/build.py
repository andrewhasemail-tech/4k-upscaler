import bpy, sys, addon_utils, json, os, math
from mathutils import Vector
if not any(m.endswith('mpfb') for m in sys.modules):
    addon_utils.enable("bl_ext.user_default.mpfb", default_set=True)
P="bl_ext.user_default.mpfb"
import importlib
HS=importlib.import_module(P+".services.humanservice").HumanService
TS=importlib.import_module(P+".services.targetservice").TargetService
LS=importlib.import_module(P+".services.locationservice").LocationService
cfg=json.load(open(sys.argv[sys.argv.index("--")+1]))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
macro=TS.get_default_macro_info_dict()
m=dict(cfg["macro"]); race=m.pop("race",None); macro.update(m)
if race: macro["race"]=race
h=HS.create_human(macro_detail_dict=macro, feet_on_ground=True, scale=0.1)
troot=LS.get_mpfb_data("targets")
for rel,w in cfg.get("targets",{}).items():
    TS.load_target(h, os.path.join(troot, rel+".target.gz"), weight=w)
# measure mesh height (visible body, helpers masked)
dg=bpy.context.evaluated_depsgraph_get()
def body_height():
    e=h.evaluated_get(dg); m=e.to_mesh()
    zs=[ (e.matrix_world@v.co).z for v in m.vertices]; e.to_mesh_clear(); return max(zs)-min(zs)
print("MACRO",macro)
print("HEIGHT_M", body_height())
rig=HS.add_builtin_rig(h, cfg.get("rig","default"))
B={b.name:(rig.matrix_world@b.head_local, rig.matrix_world@b.tail_local) for b in rig.data.bones}
def d(a,b): return (a-b).length
meas={
 "height":body_height(),
 "shoulder_joint_width": d(B["upperarm01.L"][0],B["upperarm01.R"][0]),
 "upper_arm": d(B["upperarm01.L"][0],B["lowerarm01.L"][0]),
 "forearm": d(B["lowerarm01.L"][0],B["wrist.L"][0]),
 "hand": d(B["wrist.L"][0],B["finger3-3.L"][1]),
 "thigh": d(B["upperleg01.L"][0],B["lowerleg01.L"][0]),
 "shin": d(B["lowerleg01.L"][0],B["foot.L"][0]),
 "hip_joint_width": d(B["upperleg01.L"][0],B["upperleg01.R"][0]),
 "shoulder_to_hip_z": B["upperarm01.L"][0].z-B["upperleg01.L"][0].z,
 "head_top_z": None,
}
# head height: top of mesh to chin approx = top - jaw bone? use head bone
print("HEADBONES",[ (n,round(B[n][0].z,3),round(B[n][1].z,3)) for n in B if n in("head","neck01","neck02","neck03","jaw","spine01")])
json.dump({k:v for k,v in meas.items()}, open(cfg["out"]+"_meas.json","w"), indent=1)
print("MEAS", json.dumps(meas))
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(cfg["out"]+".blend"))
