import bpy, sys, math, json, os
from mathutils import Vector, Matrix
blend, outprefix = sys.argv[sys.argv.index("--")+1:][:2]
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend))
sc=bpy.context.scene; vl=bpy.context.view_layer
rig=[o for o in sc.objects if o.type=='ARMATURE'][0]; h=[o for o in sc.objects if o.type=='MESH'][0]
rest={}
def arms(deg):
    for side,sgn in (("L",1),("R",-1)):
        pb=rig.pose.bones["upperarm01."+side]; pb.matrix_basis=Matrix.Identity(4); vl.update()
        hd=rig.matrix_world@pb.bone.head_local; tl=rig.matrix_world@pb.bone.tail_local
        v=tl-hd; cur=math.atan2(abs(v.x),-v.z); ang=(cur-math.radians(deg))*sgn
        R=Matrix.Translation(hd)@Matrix.Rotation(ang,4,'Y')@Matrix.Translation(-hd)
        pb.matrix=rig.matrix_world.inverted()@R@rig.matrix_world@pb.matrix; vl.update()
mat=bpy.data.materials.new("clay"); mat.use_nodes=True
b=mat.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value=(0.72,0.5,0.4,1); b.inputs["Roughness"].default_value=0.6
h.data.materials.clear(); h.data.materials.append(mat)
for p in h.data.polygons: p.material_index=0
sc.render.engine='CYCLES'; sc.cycles.samples=int(os.environ.get("SAMPLES","10")); sc.render.resolution_x=664; sc.render.resolution_y=1514
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(0.6,0.6,0.62,1); w.node_tree.nodes["Background"].inputs[1].default_value=0.7
ld=bpy.data.lights.new("key",'AREA'); ld.energy=1000; ld.size=3
lo=bpy.data.objects.new("key",ld); sc.collection.objects.link(lo); lo.location=(-1.5,-3.5,2.8); lo.rotation_euler=(math.radians(50),0,math.radians(-25))
cd=bpy.data.cameras.new("cam"); cd.lens=85; cam=bpy.data.objects.new("cam",cd); sc.collection.objects.link(cam); sc.camera=cam
H=max((h.matrix_world@v.co).z for v in h.data.vertices)
VIEWS=[("front",0,9),("front_arms_out",0,24),("threequarter",-35,9),("profile",-90,9),("back",180,9)]
for name,az,arm in VIEWS:
    arms(arm); a=math.radians(az); t=Vector((0,0,H*0.5)); d=H/0.36
    cam.location=t+Vector((math.sin(a)*d,-math.cos(a)*d,0.35)); cam.rotation_euler=(t-cam.location).to_track_quat('-Z','Y').to_euler()
    sc.render.filepath=os.path.abspath(f"{outprefix}_{name}.png"); bpy.ops.render.render(write_still=True)
