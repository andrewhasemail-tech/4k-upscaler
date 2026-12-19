import bpy, sys, math, json, os
from mathutils import Vector, Matrix
args=sys.argv[sys.argv.index("--")+1:]
blend, outprefix = args[0], args[1]
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend))
sc=bpy.context.scene
rig=[o for o in sc.objects if o.type=='ARMATURE'][0]
h=[o for o in sc.objects if o.type=='MESH'][0]
# arms down, close to sheet pose
bpy.context.view_layer.objects.active=rig
for side,sgn in (("L",1),("R",-1)):
    pb=rig.pose.bones["upperarm01."+side]
    head=rig.matrix_world@pb.bone.head_local
    tail=rig.matrix_world@pb.bone.tail_local
    v=(tail-head); cur=math.atan2(abs(v.x), -v.z)
    ang=(cur-math.radians(9))*sgn
    R=Matrix.Translation(head)@Matrix.Rotation(ang,4,'Y')@Matrix.Translation(-head)
    pb.matrix = rig.matrix_world.inverted()@R@rig.matrix_world@pb.matrix
    bpy.context.view_layer.update()
    pf=rig.pose.bones["lowerarm01."+side]  # slight elbow bend like sheet
    pf.rotation_mode='XYZ'; pf.rotation_euler=(math.radians(float(os.environ.get("ELB","0"))),0,0)
bpy.context.view_layer.update()
# skin-ish material
mat=bpy.data.materials.new("clay"); mat.use_nodes=True
bsdf=mat.node_tree.nodes["Principled BSDF"]; bsdf.inputs["Base Color"].default_value=(0.75,0.55,0.45,1); bsdf.inputs["Roughness"].default_value=0.6
h.data.materials.clear(); h.data.materials.append(mat)
for p in h.data.polygons: p.material_index=0
sc.render.engine='CYCLES'; sc.cycles.device='CPU'; sc.cycles.samples=int(os.environ.get("SAMPLES","24"))
sc.render.resolution_x=int(os.environ.get("RW","800")); sc.render.resolution_y=int(os.environ.get("RH","1200"))
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(0.55,0.55,0.57,1); w.node_tree.nodes["Background"].inputs[1].default_value=0.6
ld=bpy.data.lights.new("key",'AREA'); ld.energy=900; ld.size=2
lo=bpy.data.objects.new("key",ld); sc.collection.objects.link(lo); lo.location=(-1.5,-3,2.5); lo.rotation_euler=(math.radians(55),0,math.radians(-25))
cd=bpy.data.cameras.new("cam"); cd.lens=float(os.environ.get("LENS","85"))
cam=bpy.data.objects.new("cam",cd); sc.collection.objects.link(cam); sc.camera=cam
target=Vector((0,0,float(os.environ.get("AIMZ","1.15"))))
dist=float(os.environ.get("DIST","3.6"))
views=json.loads(os.environ.get("VIEWS",'{"front":0,"threequarter":35,"side":90}'))
for name,az in views.items():
    a=math.radians(az)
    cam.location=target+Vector((math.sin(a)*dist,-math.cos(a)*dist,0.25))
    dirv=target-cam.location; cam.rotation_euler=dirv.to_track_quat('-Z','Y').to_euler()
    sc.render.filepath=os.path.abspath(f"{outprefix}_{name}.png")
    bpy.ops.render.render(write_still=True)
    print("WROTE",sc.render.filepath)
