"""python render.py scene.blend OUTDIR [frame_step] [res_scale_percent] [first] [last]"""
import sys, bpy, os
blend, out = sys.argv[1], sys.argv[2]; step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
pct = int(sys.argv[4]) if len(sys.argv) > 4 else 100
bpy.ops.wm.open_mainfile(filepath=blend); sc = bpy.context.scene
a = int(sys.argv[5]) if len(sys.argv) > 5 else sc.frame_start; b = int(sys.argv[6]) if len(sys.argv) > 6 else sc.frame_end
sc.render.resolution_percentage = pct
sc.render.image_settings.file_format = "PNG"; os.makedirs(out, exist_ok=True)
for fr in range(a, b + 1, step):
    sc.frame_set(fr); sc.render.filepath = f"{os.path.abspath(out)}/r{fr:04d}.png"; bpy.ops.render.render(write_still=True)
    print("rendered", fr, flush=True)
