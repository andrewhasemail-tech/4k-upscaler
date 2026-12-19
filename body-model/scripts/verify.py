import bpy, math, os, json
from mathutils import Vector, Matrix
bpy.ops.wm.open_mainfile(filepath=os.environ.get("MARIA_BLEND","maria_body.blend"))
sc=bpy.context.scene; rig=bpy.data.objects["Maria_rig"]; h=bpy.data.objects["Maria_body"]
vl=bpy.context.view_layer
def arms_down():
    for side,sgn in (("L",1),("R",-1)):
        pb=rig.pose.bones["upperarm01."+side]
        hd=rig.matrix_world@pb.bone.head_local; tl=rig.matrix_world@pb.bone.tail_local
        v=tl-hd; cur=math.atan2(abs(v.x),-v.z); ang=(cur-math.radians(9))*sgn
        R=Matrix.Translation(hd)@Matrix.Rotation(ang,4,'Y')@Matrix.Translation(-hd)
        pb.matrix=rig.matrix_world.inverted()@R@rig.matrix_world@pb.matrix; vl.update()
arms_down()
# bone length lock test: try to scale a bone
pb=rig.pose.bones["lowerleg01.L"]; pb.scale=(2,2,2); vl.update()
L0=rig.data.bones["lowerleg01.L"].length; L1=(pb.tail-pb.head).length
print("LOCKTEST rest",round(L0,4),"posed after scale=2",round(L1,4))
pb.scale=(1,1,1)
sc.view_settings.view_transform='Standard'; sc.render.engine='CYCLES'; sc.cycles.samples=16; sc.render.resolution_x=640; sc.render.resolution_y=1200
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(0.55,0.55,0.57,1); w.node_tree.nodes["Background"].inputs[1].default_value=0.7
ld=bpy.data.lights.new("key",'AREA'); ld.energy=1200; ld.size=2
lo=bpy.data.objects.new("key",ld); sc.collection.objects.link(lo); lo.location=(-1.5,-3,2.8); lo.rotation_euler=(math.radians(55),0,math.radians(-25))
cd=bpy.data.cameras.new("cam"); cd.lens=60; cam=bpy.data.objects.new("cam",cd); sc.collection.objects.link(cam); sc.camera=cam
def shoot(name,az,mat,target=(0,0,0.88),dist=4.4):
    h.data.materials[0]=bpy.data.materials[mat]; sc.view_settings.view_transform=('Standard' if mat=='Maria_parts' else 'AgX')
    a=math.radians(az); t=Vector(target)
    cam.location=t+Vector((math.sin(a)*dist,-math.cos(a)*dist,0.3)); cam.rotation_euler=(t-cam.location).to_track_quat('-Z','Y').to_euler()
    sc.render.filepath=os.path.abspath(f"vf_{name}.png"); bpy.ops.render.render(write_still=True)
for az in (0,35,90,180):
    shoot(f"skin_{az}",az,"Maria_skin"); 
shoot("parts_0",0,"Maria_parts"); shoot("parts_35",35,"Maria_parts")
# action pose: stride + arm swing + elbow bend, check lengths unchanged
def rot(n,axis,deg):
    p=rig.pose.bones[n]; p.rotation_mode='XYZ'; e=list(p.rotation_euler); e["XYZ".index(axis)]+=math.radians(deg); p.rotation_euler=e
rot("upperleg01.L","X",-30); rot("lowerleg01.L","X",35); rot("upperleg01.R","X",20); rot("lowerleg01.R","X",10)
rot("upperarm02.L","X",25); rot("lowerarm01.L","X",-40); rot("upperarm02.R","X",-25); rot("lowerarm01.R","X",-30)
rot("spine03","Y",8); rot("neck02","Z",-15); rot("finger2-1.R","X",40)
vl.update()
dev=max(abs((p.tail-p.head).length-p.bone.length) for p in rig.pose.bones)
print("MAX_BONE_LENGTH_DEVIATION_M",dev)
shoot("pose_parts",30,"Maria_parts"); shoot("pose_skin",60,"Maria_skin")
