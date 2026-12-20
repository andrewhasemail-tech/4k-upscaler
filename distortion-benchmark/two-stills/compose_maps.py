import sys, cv2, numpy as np
sys.path.insert(0, '/home/user/bench'); import viz as V
X0, Y0, X1, Y1 = 1860, 1580, 2905, 2205
house = cv2.imread('/mnt/project-files/house in the water 4k.png'); st = house[Y0:Y1, X0:X1]
W = 1200; rs = lambda im, inter=cv2.INTER_AREA: cv2.resize(im, (W, int(im.shape[0] * W / im.shape[1])), interpolation=inter)
base = (rs(st) * 0.4).astype(np.float32)
def heat(v, lo, hi):  # green -> amber -> red
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    c = np.zeros(v.shape + (3,), np.float32)
    c[..., 1] = np.where(t < 0.5, 200, 200 - (t - 0.5) * 2 * 170); c[..., 2] = np.clip(t * 2, 0, 1) * 235; c[..., 0] = 40
    return c
def paint(v, col):
    v = rs(v.astype(np.float32), cv2.INTER_NEAREST); m = ~np.isnan(v)
    c = col(np.nan_to_num(v))
    out = base.copy(); out[m] = base[m] * 0.35 + c[m] * 0.75
    return out.clip(0, 255).astype(np.uint8)
pl = cv2.resize(np.load('placement_offset.npy'), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA)
rel = np.load('shape_rel_scale.npy') * 100
orb = np.load('shape_px_orbit_end_scale.npy')
def div(v):  # blue = close-up reads it nearer, red = farther; grey near zero
    t = np.clip(v / 15, -1, 1); c = np.full(v.shape + (3,), 150, np.float32)
    c[..., 0] = np.where(t < 0, 150 + (-t) * 105, 150 - t * 110); c[..., 2] = np.where(t > 0, 150 + t * 105, 150 + t * 110); c[..., 1] = 150 - np.abs(t) * 90
    return c
panels = [
    V.label(rs(st), 'The area both stills cover (main still)', 'The red box window, about 12 m from the camera'),
    V.label(paint(pl, lambda v: heat(v, 0.5, 2.0)), '1. Where things are drawn: the stills agree', 'Median 0.2 px apart, 1% of points over 2 px. Black = not comparable (glass, the woman)'),
    V.label(paint(rel, div), '2. How deep things are: the stills disagree', 'Median 5% (about 0.6 m). Blue = close-up says nearer, red = farther, grey = agree'),
    V.label(paint(orb, lambda v: heat(v, 2, 12)), '3. What that means at the end of the orbit', 'Same point lands a median 12 px apart (4K). Green under 2 px, red over 12 px'),
]
cv2.imwrite('two_stills_disagreement.jpg', np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88]); print('ok')
