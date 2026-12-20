# Map B: two independent depth readings of the same surface (main still, close-up),
# and how far apart they would put each pixel at the end of the orbit and the push-in.
import sys, math, cv2, numpy as np
W, H, F = 3264, 5824, 2782.0
X0, Y0, X1, Y1 = 1860, 1580, 2905, 2205
ds = np.load('depth_still.npy')
dc = np.load('depth_closeup.npy')
Hm = np.load('H_closeup_to_still.npy')
S = np.array([[1, 0, -X0], [0, 1, -Y0], [0, 0, 1.]])
w, h = X1 - X0, Y1 - Y0
dcw = cv2.warpPerspective(dc, S @ Hm, (w, h), flags=cv2.INTER_AREA)
valid = cv2.warpPerspective(np.ones(dc.shape, np.uint8), S @ Hm, (w, h), flags=cv2.INTER_NEAREST)
valid = cv2.erode(valid, np.ones((31, 31), np.uint8)) > 0
d1 = ds[Y0:Y1, X0:X1].astype(np.float64)
d2 = dcw.astype(np.float64)
# test: add a known bump (+5% depth, 120 px wide) to the close-up reading
bump = None
import os; MODE = os.environ.get('MODE', 'scale')
if len(sys.argv) > 1:
    yy, xx = np.mgrid[0:h, 0:w]
    bump = np.exp(-(((xx - 520) ** 2 + (yy - 330) ** 2) / (2 * 60 ** 2)))
    d2 = d2 * (1 + float(sys.argv[1]) * bump)
# the close-up's depth scale is not tied to the main still's: fit one global
# scale and offset in inverse depth (robustly), leave every local difference in
house = valid & (d1 < 60)
i1, i2 = 1 / d1[house], 1 / d2[house]
A = np.c_[i2, np.ones_like(i2)]
wts = np.ones_like(i2)
for _ in range(10):  # iteratively reweighted least squares (Huber-like)
    coef = np.linalg.lstsq(A * wts[:, None], i1 * wts, rcond=None)[0]
    r = np.abs(A @ coef - i1); s = np.median(r) * 1.5 + 1e-9
    wts = np.where(r < s, 1, s / r)
if MODE == 'affine':
    d2a = 1 / np.maximum(coef[0] / np.maximum(d2, 1e-3) + coef[1], 1e-6)
else:  # scale only: both stills read the wall at ~12 m, keep each one's relief as it is
    k = np.median(d1[house] / np.maximum(d2[house], 1e-3)); coef = np.array([k, 0.0]); d2a = d2 * k
rel = (d2a - d1) / d1  # depth disagreement, fraction
# 3D points along the same ray, from each reading
U, V = np.meshgrid(np.arange(X0, X1) + 0.5, np.arange(Y0, Y1) + 0.5)
def pts(d): return np.stack([(U - W / 2) / F * d, -(V - H / 2) / F * d, -d], -1)
P1, P2 = pts(d1), pts(d2a)
# render cameras from render_moves.py (same lens x1.15, 2160 px wide render)
Fr = F * 1.15 * 2160 / W; cx, cy = 1080, 1928
def pt(u, v):
    z = float(np.median(ds[v - 20:v + 20, u - 20:u + 20])); return np.array([(u - W / 2) / F * z, -(v - H / 2) / F * z, -z])
pivot, target = pt(1700, 2600), pt(2446, 1893)
def rotY(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def project(P, R, loc):
    q = (P - loc) @ R  # world -> camera (R columns are camera axes)
    return np.stack([cx + Fr * q[..., 0] / -q[..., 2], cy - Fr * q[..., 1] / -q[..., 2]], -1)
cams = {}
R = rotY(math.radians(6)); cams['orbit_end'] = (R, pivot + R @ (-pivot) + np.array([0, 0.5, 0]))
dv = target / np.linalg.norm(target); r = np.cross(dv, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, dv)
cams['pushin_end'] = (np.stack([r, u, -dv], 1), 0.7 * target)
cams['start'] = (np.eye(3), np.zeros(3))
out = {}
mask = house
for k, (R, loc) in cams.items():
    p1, p2 = project(P1, R, loc), project(P2, R, loc)
    off = np.linalg.norm(p1 - p2, axis=-1)
    inview = (p1[..., 0] >= 0) & (p1[..., 0] < 2160) & (p1[..., 1] >= 0) & (p1[..., 1] < 3856)
    off = np.where(inview, off, np.nan)
    out[k] = off
    v = off[mask & inview]
    print(f'{k:11s} px apart at 4K: median {np.median(v):.1f}  p90 {np.percentile(v,90):.1f}  share>2px {(v>2).mean():.2f}  share>5px {(v>5).mean():.2f}')
v = rel[mask]
print(f'depth disagreement: median {np.median(np.abs(v))*100:.1f}%  p90 {np.percentile(np.abs(v),90)*100:.1f}%  scale fit {coef}')
if bump is not None:
    b = bump > 0.9
    rel0 = np.load(f'shape_rel_{MODE}.npy')
    print(f'TEST bump: change at bump centre {np.nanmedian((rel - rel0)[b & mask])*100:.1f}%, outside {np.nanmedian(np.abs(rel - rel0)[(bump<0.05)&mask])*100:.2f}%')
    print(f'TEST bump: added {float(sys.argv[1])*100:.1f}%, measured at bump {np.median(rel[b & mask])*100:.1f}% (vs {np.median(rel[(bump<0.05)&mask])*100:.1f}% outside)')
else:
    np.save(f'shape_rel_{MODE}.npy', np.where(mask, rel, np.nan).astype(np.float32))
    for k in out: np.save(f'shape_px_{k}_{MODE}.npy', np.where(mask, out[k], np.nan).astype(np.float32))
