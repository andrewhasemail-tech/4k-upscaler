"""Dense depth for frame k by triangulating optical flow to frame j with the tracked cameras.
Returns depth map (z along the k camera axis) and a confidence mask."""
import numpy as np, cv2, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cams
def rays(C, R, f, W, H, u, v):
    dc = np.stack([(u - W / 2) / f, -(v - H / 2) / f, -np.ones_like(u)], -1)
    dw = dc @ R.T; return dw / np.linalg.norm(dw, axis=-1, keepdims=True)
def flow(a, b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST + 2)  # MEDIUM
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return dis.calc(ga, gb, None), dis.calc(gb, ga, None)
def triangulate(k, js, frames_dir, track, mask_dir, min_angle_deg=0.7):
    d, W, H, f, Cm = cams.load(track); Ck, Rk = Cm[k]
    a = cv2.imread(f"{frames_dir}/f{k:04d}.png"); M = cv2.imread(f"{mask_dir}/m{k:04d}.png", 0) > 0
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    num = np.zeros((H, W)); den = np.zeros((H, W))
    for j in js:
        b = cv2.imread(f"{frames_dir}/f{j:04d}.png"); Cj, Rj = Cm[j]
        fw, bw = flow(a, b)
        u2, v2 = gx + fw[..., 0], gy + fw[..., 1]
        back = cv2.remap(bw, u2, v2, cv2.INTER_LINEAR)
        fb = np.linalg.norm(fw + back, axis=2)
        r1 = rays(Ck, Rk, f, W, H, gx, gy); r2 = rays(Cj, Rj, f, W, H, u2, v2)
        # closest points of the two rays
        w0 = Ck - Cj; a_ = 1.0; b_ = (r1 * r2).sum(-1); c_ = 1.0; d_ = (r1 * w0).sum(-1); e_ = (r2 * w0).sum(-1)
        den_ = a_ * c_ - b_ ** 2; t1 = (b_ * e_ - c_ * d_) / np.maximum(den_, 1e-12)
        P = Ck + r1 * t1[..., None]
        z = -((P - Ck) @ Rk)[..., 2]
        ang = np.degrees(np.arccos(np.clip(b_, -1, 1)))
        Mj = cv2.imread(f"{mask_dir}/m{j:04d}.png", 0)
        inmask = cv2.remap(Mj, u2, v2, cv2.INTER_NEAREST) > 0
        ok = (fb < 0.5) & (ang > min_angle_deg) & (z > 0.3) & (z < 60) & ~M & ~inmask & (u2 > 0) & (u2 < W - 1) & (v2 > 0) & (v2 < H - 1)
        w = np.where(ok, ang, 0)  # weight by parallax angle
        num += w * np.log(np.where(ok, z, 1)); den += w
    zt = np.exp(num / np.maximum(den, 1e-9)); conf = den
    return zt.astype(np.float32), conf.astype(np.float32)
if __name__ == "__main__":
    T, fd, md, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); js = [int(x) for x in sys.argv[5].split(",")]
    z, c = triangulate(k, js, fd, T, md)
    os.makedirs("depth", exist_ok=True); np.save(f"depth/tri_{k:04d}.npy", np.stack([z, c]))
    D = np.load(f"depth/depth_{k:04d}.npy"); ok = c > 0
    print("coverage", ok.mean(), "ratio tri/depthpro by depthpro bin:")
    for lo, hi in [(0, 2.5), (2.5, 3.5), (3.5, 5), (5, 7), (7, 10), (10, 20)]:
        s = ok & (D >= lo) & (D < hi)
        if s.sum() > 50: print(f"  {lo}-{hi} m: n={s.sum()} median ratio {np.median(z[s]/D[s]):.3f}")
    # compare with SfM points
    d, W, H, f, Cm = cams.load(T); X, _ = cams.load_ply(f"{T}/points.ply"); u, v, zz = cams.project(X, *Cm[k], f, W, H)
    g = (zz > .1) & (u >= 0) & (u < W) & (v >= 0) & (v < H); ui, vi = u[g].astype(int), v[g].astype(int); s = ok[vi, ui]
    print("tri vs SfM points: n", s.sum(), "median |rel err|", np.median(np.abs(z[vi, ui][s] / zz[g][s] - 1)))
