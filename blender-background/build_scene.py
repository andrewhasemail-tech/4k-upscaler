"""Build a Blender background scene from a camera track + per-keyframe depth.

python build_scene.py --track TRACK_DIR --frames SRC_DIR --depth DEPTH_DIR --masks MASK_DIR
                      --keys 1,37,73,109,145 --out scene.blend [--mode switch|single] [--step 2]
Each keyframe becomes a mesh: its DepthPro depth, rescaled to agree with the tracked
3D points, unprojected through the tracked camera, textured with the frame itself.
mode=switch shows the nearest keyframe's mesh on each frame; mode=single uses only the first.
"""
import argparse, os, sys, numpy as np, cv2, bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cams
from mathutils import Matrix, Quaternion
ap = argparse.ArgumentParser()
for a in ("--track", "--frames", "--depth", "--masks", "--out"): ap.add_argument(a, required=True)
ap.add_argument("--keys", default="1"); ap.add_argument("--mode", default="switch")
ap.add_argument("--step", type=int, default=2); ap.add_argument("--tri", type=int, default=1); ap.add_argument("--assign", default="forward"); ap.add_argument("--sigma", type=float, default=40); ap.add_argument("--tex", default=None, help="dir with higher-res keyframe textures tXXXX.png")
A = ap.parse_args()
d, W, H, f, C = cams.load(A.track); X, _ = cams.load_ply(f"{A.track}/points.ply")
keys = [int(k) for k in A.keys.split(",")]
nfr = len(d["frames"])

def aligned_depth(k):
    D = np.load(f"{A.depth}/depth_{k:04d}.npy"); M = cv2.imread(f"{A.masks}/m{k:04d}.png", 0) > 0
    u, v, z = cams.project(X, *C[k], f, W, H); ok = (z > .1) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    u, v, z = u[ok], v[ok], z[ok]; ui, vi = u.astype(int), v.astype(int); keep = ~M[vi, ui]
    u, v, z, ui, vi = u[keep], v[keep], z[keep], ui[keep], vi[keep]
    if A.tri:  # add dense anchors from flow triangulation with the tracked cameras
        import tridepth
        js = [j for j in (k + 24, k + 36, k + 48, k - 24, k - 36, k - 48) if 1 <= j <= nfr][:3]
        zt, ct = tridepth.triangulate(k, js, A.frames, A.track, A.masks)
        gy, gx = np.mgrid[0:H:3, 0:W:3]; okt = ct[gy, gx] > 0
        tu, tv = gx[okt], gy[okt]; print(f"key {k}: {okt.sum()} triangulated anchors from frames {js}")
        u = np.r_[u, tu]; v = np.r_[v, tv]; z = np.r_[z, zt[tv, tu]]; ui = np.r_[ui, tu]; vi = np.r_[vi, tv]
    dm = D[vi, ui]
    sel = np.ones(len(z), bool)
    for _ in range(6):
        Am = np.c_[dm[sel], np.ones(sel.sum())]; s = np.linalg.lstsq(Am, z[sel], rcond=None)[0]
        r = np.abs(dm * s[0] + s[1] - z) / z; sel = r < max(3 * np.median(r[sel]), .01)
    Dl = D * s[0] + s[1]
    # smooth residual correction: splat log(z/Dl) at points, normalised gaussian blur
    lr = np.log(z[sel] / Dl[vi[sel], ui[sel]]); acc = np.zeros((H, W)); wt = np.zeros((H, W))
    np.add.at(acc, (vi[sel], ui[sel]), lr); np.add.at(wt, (vi[sel], ui[sel]), 1)
    sig = A.sigma if not A.tri else min(A.sigma, 12); acc = cv2.GaussianBlur(acc, (0, 0), sig); wt = cv2.GaussianBlur(wt, (0, 0), sig)
    corr = np.where(wt > 1e-4, acc / np.maximum(wt, 1e-9), 0)
    Dc = Dl * np.exp(corr)
    err0 = np.median(np.abs(Dl[vi[sel], ui[sel]] - z[sel]) / z[sel]); err1 = np.median(np.abs(Dc[vi[sel], ui[sel]] - z[sel]) / z[sel])
    print(f"key {k}: scale {s[0]:.3f} shift {s[1]:.3f}  pts {sel.sum()}  depth err {err0*100:.2f}% -> {err1*100:.2f}% after correction")
    return Dc.astype(np.float32), M

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.fps = int(round(d["camera"]["fps"])); sc.frame_start, sc.frame_end = 1, nfr
# camera
cd = bpy.data.cameras.new("TrackedCamera"); cd.lens = d["camera"]["lens_mm"]; cd.sensor_width = d["camera"]["sensor_width_mm"]; cd.sensor_fit = "HORIZONTAL"
cd.clip_start, cd.clip_end = .05, 500
cam = bpy.data.objects.new("TrackedCamera", cd); sc.collection.objects.link(cam); sc.camera = cam
cam.rotation_mode = "QUATERNION"
for fr in d["frames"]:
    cam.location = fr["position_m"]; cam.rotation_quaternion = Quaternion(fr["rotation_quat_wxyz"])
    cam.keyframe_insert("location", frame=fr["frame"]); cam.keyframe_insert("rotation_quaternion", frame=fr["frame"])
# points (as a vertex cloud, hidden from render)
pm = bpy.data.meshes.new("TrackedPoints"); pm.from_pydata(X.tolist(), [], []); po = bpy.data.objects.new("TrackedPoints", pm)
sc.collection.objects.link(po); po.hide_render = True

if A.mode == "single": keys = keys[:1]
ranges = {}
for i, k in enumerate(keys):
    if A.assign == "forward":  # each frame uses the latest keyframe at or before it (push-ins: nothing new enters at the edges)
        lo = 1 if i == 0 else k; hi = nfr if i == len(keys) - 1 else keys[i + 1] - 1
    else:
        lo = 1 if i == 0 else (keys[i - 1] + k) // 2 + 1; hi = nfr if i == len(keys) - 1 else (k + keys[i + 1]) // 2
    ranges[k] = (lo, hi)
for k in keys:
    D, M = aligned_depth(k)
    img = cv2.imread(f"{A.frames}/f{k:04d}.png")
    Mi = cv2.dilate(M.astype(np.uint8), np.ones((9, 9), np.uint8))
    # fill the person region: texture by inpainting, depth from surrounding background
    tex = cv2.inpaint(img, Mi, 9, cv2.INPAINT_TELEA)
    lo_, hi_ = D[~M].min(), D[~M].max(); Dn = ((D - lo_) / (hi_ - lo_) * 65535).astype(np.uint16)
    Dn8 = cv2.inpaint((Dn / 257).astype(np.uint8), Mi, 15, cv2.INPAINT_TELEA).astype(np.float32) * 257
    D = np.where(Mi > 0, Dn8 / 65535 * (hi_ - lo_) + lo_, D)
    texpath = os.path.abspath(f"{os.path.dirname(A.out)}/tex_{k:04d}.png")
    if A.tex and os.path.exists(f"{A.tex}/t{k:04d}.png"):
        big = cv2.imread(f"{A.tex}/t{k:04d}.png"); Mb = cv2.resize(Mi, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST)
        tex = np.where(Mb[..., None] > 0, cv2.resize(tex, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_CUBIC), big)
    cv2.imwrite(texpath, tex)
    s = A.step; xs = np.arange(0, W + 1, s, dtype=np.float32); ys = np.arange(0, H + 1, s, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys); nx, ny = len(xs), len(ys)
    Dg = cv2.remap(D, np.clip(gx, 0, W - 1), np.clip(gy, 0, H - 1), cv2.INTER_LINEAR)
    Cp, R = C[k]
    pc = np.stack([(gx - W / 2) / f * Dg, -(gy - H / 2) / f * Dg, -Dg], -1).reshape(-1, 3)  # Blender camera coords
    pw = pc @ R.T + Cp
    idx = np.arange(nx * ny).reshape(ny, nx)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)  # CCW seen from camera
    me = bpy.data.meshes.new(f"BG_key{k:04d}"); me.vertices.add(len(pw)); me.vertices.foreach_set("co", pw.astype(np.float32).ravel())
    me.loops.add(q.size); me.loops.foreach_set("vertex_index", q.ravel().astype(np.int32))
    me.polygons.add(len(q)); me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype=np.int32))
    uv = np.stack([gx / W, 1 - gy / H], -1).reshape(-1, 2)[q.ravel()]
    me.uv_layers.new(name="UV").data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.update(); me.validate()
    ob = bpy.data.objects.new(f"BG_key{k:04d}", me); sc.collection.objects.link(ob)
    mat = bpy.data.materials.new(f"BG_key{k:04d}"); mat.use_nodes = True; nt = mat.node_tree; nt.nodes.clear()
    ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = bpy.data.images.load(texpath); ti.interpolation = "Cubic"; ti.extension = "EXTEND"
    em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(ti.outputs[0], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs[0]); me.materials.append(mat)
    lo, hi = ranges[k]
    for fr, hide in ((1, not (lo <= 1 <= hi)), (lo, False), (hi + 1, True), (lo - 1, True)):
        if 1 <= fr <= nfr: ob.hide_render = hide; ob.hide_viewport = hide; ob.keyframe_insert("hide_render", frame=fr); ob.keyframe_insert("hide_viewport", frame=fr)
    print(f"  mesh {ob.name}: {len(pw)} verts, frames {lo}-{hi}")
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 8; sc.cycles.use_denoising = False
sc.cycles.max_bounces = 0; sc.world = bpy.data.worlds.new("W"); sc.world.color = (0, 0, 0)
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.render.film_transparent = False
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(A.out))
print("saved", A.out)
