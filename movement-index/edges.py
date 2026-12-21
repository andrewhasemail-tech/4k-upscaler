"""How a person's outline sits in the shot, frame by frame: the 'cut out of another clip' check.

For points every few pixels around the person's outline it reads the brightness across the edge (along the
outline's normal) and measures:
  width_px     10%-90% edge transition width, in pixels at 2160p (how soft the outline is)
  width_ratio  that width / the width of real scene edges near the person (same frame, same camera):
               a person filmed in the shot has outline edges like the scene's; a pasted one is sharper or softer
  halo         overshoot/undershoot past the edge, as a share of the edge's contrast (bright/dark rims, fringes)
  jitter_px    how much the edge position wanders from point to point after smoothing (stair-steps, pixelation)
  grain_ratio  fine noise inside the person / outside near her (different camera or upscale = different grain)
Each point is labelled with the nearest body part from pose (head/hair, arms, torso, legs, feet).

Usage: python edges.py FRAME_DIR OUT_JSON [--step 3] [--name label] [--max-frames 30]
"""
import argparse, glob, json, os, sys
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument('frames'); ap.add_argument('out')
ap.add_argument('--step', type=int, default=3); ap.add_argument('--name')
ap.add_argument('--max-frames', type=int, default=30)
ap.add_argument('--models', default=os.environ.get('MI_MODELS', '/tmp/models'))
ap.add_argument('--debug')
EA = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0], 'x', 'y', '--models', EA.models]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'describe.py')).read().split('files = sorted')[0])
sys.argv = _argv

PARTS = {'head/hair': range(0, 11), 'arms': range(13, 23), 'torso': [11, 12, 23, 24], 'legs': [25, 26], 'feet': range(27, 33)}


def profile(L, p, n, R, k):
    t = np.arange(-R, R + 0.25, 0.5)
    xs = p[0] + t * n[0]; ys = p[1] + t * n[1]
    v = cv2.remap(L, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
    return t, v


def measure(L, p, n, k, search):
    """One edge crossing. n points outward (or along the gradient for scene edges). Returns dict or None."""
    R = 12 * k
    t, v = profile(L, p, n, R, k)
    g = np.gradient(v)
    win = np.abs(t) <= search
    i0 = int(np.argmax(np.abs(g) * win))
    t0 = t[i0]
    ins = v[(t <= t0 - 4 * k) & (t >= t0 - 8 * k)]; out = v[(t >= t0 + 4 * k) & (t <= t0 + 8 * k)]
    if len(ins) < 3 or len(out) < 3:
        return None
    a, b = float(np.median(ins)), float(np.median(out))
    c = b - a
    if abs(c) < 18:
        return None
    q = (v - a) / c
    # walk out from the steepest point to the 10% and 90% crossings
    lo = i0
    while lo > 0 and q[lo] > 0.1: lo -= 1
    hi = i0
    while hi < len(q) - 1 and q[hi] < 0.9: hi += 1
    if q[lo] > 0.1 or q[hi] < 0.9:
        return None
    w = float(t[hi] - t[lo])
    seg_o = q[(t > t0) & (t <= t0 + 6 * k)]; seg_i = q[(t < t0) & (t >= t0 - 6 * k)]
    halo = max(float(seg_o.max() - 1) if len(seg_o) else 0, float(-seg_i.min()) if len(seg_i) else 0, 0.0)
    # sub-pixel 50% crossing for the jitter measure
    j = np.nonzero((q[:-1] < 0.5) & (q[1:] >= 0.5))[0]
    t50 = float(t[j[np.argmin(np.abs(t[j] - t0))]] + 0.5 * (0.5 - q[j[np.argmin(np.abs(t[j] - t0))]]) /
                max(1e-6, q[j[np.argmin(np.abs(t[j] - t0))] + 1] - q[j[np.argmin(np.abs(t[j] - t0))]])) if len(j) else float(t0)
    return dict(width=w / k, halo=halo, t50=t50 / k, contrast=c)


def grain(L, region):
    lap = cv2.Laplacian(L, cv2.CV_32F, ksize=3)
    gm = cv2.GaussianBlur(np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(L, cv2.CV_32F, 0, 1)), (0, 0), 3)
    flat = region & (gm < np.percentile(gm[region], 40)) if region.sum() > 100 else region
    return float(np.median(np.abs(lap[flat]))) if flat.sum() > 100 else None


def part_of(p, lm):
    if lm is None:
        return 'unknown'
    best, bp = 1e18, 'unknown'
    for name, ids in PARTS.items():
        for i in ids:
            if lm[i, 2] > 0.3:
                d = (lm[i, 0] - p[0]) ** 2 + (lm[i, 1] - p[1]) ** 2
                if d < best: best, bp = d, name
    return bp


def frame(img):
    H, W = img.shape[:2]; k = H / 2160.0
    m, _ = person_mask(img); ps = pose(img)
    m = recover_shoes(img, m, ps)
    lm = ps[0] if ps is not None else None
    B = (m > 128).astype(np.uint8)
    if B.sum() < 0.003 * B.size:
        return None
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    ms = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3 * k)
    gx = cv2.Sobel(ms, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(ms, cv2.CV_32F, 0, 1, ksize=3)
    cs, _ = cv2.findContours(B, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c[:, 0, :] for c in cs if len(c) > 200]
    step = max(2, int(round(6 * k)))
    pts = []
    for c in cs:
        seq = []
        for p in c[::step]:
            x, y = int(p[0]), int(p[1])
            if x < 15 * k or y < 15 * k or x > W - 15 * k or y > H - 15 * k:
                seq.append(None); continue  # frame edge, not an outline
            n = -np.array([gx[y, x], gy[y, x]]); nn = np.linalg.norm(n)
            if nn < 1e-6:
                seq.append(None); continue
            r = measure(L, np.array([x, y], float), n / nn, k, 4 * k)
            if r:
                r['part'] = part_of((x, y), lm); r['xy'] = [x, y]
            seq.append(r)
        # jitter: wander of the edge position along the outline after removing the smooth path
        t50 = np.array([s['t50'] if s else np.nan for s in seq])
        for i, s in enumerate(seq):
            if s is None: continue
            nb = t50[max(0, i - 4):i + 5]; nb = nb[~np.isnan(nb)]
            s['jitter'] = float(abs(s['t50'] - np.median(nb))) if len(nb) >= 5 else None
            pts.append(s)
    # scene edges near the person (similar depth / focus), same measurement
    ring = cv2.dilate(B, np.ones((int(300 * k) | 1, int(300 * k) | 1), np.uint8)) & (1 - cv2.dilate(B, np.ones((int(25 * k) | 1,) * 2, np.uint8)))
    Lg = cv2.GaussianBlur(L, (0, 0), 1.0 * k)
    sx = cv2.Sobel(Lg, cv2.CV_32F, 1, 0, ksize=3); sy = cv2.Sobel(Lg, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(sx, sy)
    cand = np.argwhere((ring > 0) & (mag > np.percentile(mag[ring > 0], 97) if (ring > 0).sum() > 1000 else False))
    rng = np.random.default_rng(0)
    bg = []
    if len(cand):
        for y, x in cand[rng.choice(len(cand), min(500, len(cand)), replace=False)]:
            n = np.array([sx[y, x], sy[y, x]]); n /= np.linalg.norm(n) + 1e-9
            r = measure(L, np.array([x, y], float), n, k, 2 * k)
            if r: bg.append(r)
    inner = cv2.erode(B, np.ones((int(15 * k) | 1,) * 2, np.uint8)) > 0
    near = ring > 0
    gi, go = grain(L, inner), grain(L, near)
    bgw = float(np.median([b['width'] for b in bg])) if len(bg) >= 20 else None
    bgh = float(np.median([b['halo'] for b in bg])) if len(bg) >= 20 else None
    res = dict(n_points=len(pts), scene_edge_width_px=bgw, scene_halo=bgh, n_scene_edges=len(bg),
               grain_inside=gi, grain_outside=go, grain_ratio=(gi / go if gi and go else None))
    by = {}
    for s in pts:
        by.setdefault(s['part'], []).append(s)
    by['all'] = pts
    res['parts'] = {}
    for name, ss in by.items():
        if len(ss) < 8: continue
        w = np.array([s['width'] for s in ss]); h = np.array([s['halo'] for s in ss])
        jt = np.array([s['jitter'] for s in ss if s.get('jitter') is not None])
        res['parts'][name] = dict(n=len(ss), width_px=round(float(np.median(w)), 2),
                                  width_ratio=round(float(np.median(w)) / bgw, 2) if bgw else None,
                                  sharp_share=round(float((w < 1.5).mean()), 3),
                                  halo=round(float(np.median(h)), 3), halo_p90=round(float(np.percentile(h, 90)), 3),
                                  jitter_px=round(float(np.median(jt)), 3) if len(jt) else None)
    res['_pts'] = pts
    return res


files = sorted(glob.glob(os.path.join(EA.frames, 'f_*.jpg')))[::EA.step][:EA.max_frames]
frames = []
for i, f in enumerate(files):
    r = frame(cv2.imread(f))
    if r is None: continue
    pts = r.pop('_pts')
    if EA.debug and i % 5 == 0:
        os.makedirs(EA.debug, exist_ok=True)
        img = cv2.imread(f)
        for s in pts:
            col = (0, 0, 255) if s['width'] < 1.5 else (0, 255, 0) if s['width'] < 4 else (255, 0, 0)
            cv2.circle(img, tuple(s['xy']), max(2, img.shape[0] // 700), col, -1)
        cv2.imwrite(os.path.join(EA.debug, os.path.basename(f)), cv2.resize(img, None, fx=0.5, fy=0.5))
    r['file'] = os.path.basename(f); frames.append(r)
    print(f'{i+1}/{len(files)}', file=sys.stderr, flush=True)


def summ(frames):
    s = {}
    parts = sorted({p for f in frames for p in f['parts']})
    for p in parts:
        rows = [f['parts'][p] for f in frames if p in f['parts']]
        s[p] = {k: (round(float(np.median([r[k] for r in rows if r[k] is not None])), 3) if any(r[k] is not None for r in rows) else None)
                for k in ('width_px', 'width_ratio', 'sharp_share', 'halo', 'halo_p90', 'jitter_px')}
        s[p]['frames'] = len(rows)
    for k in ('scene_edge_width_px', 'scene_halo', 'grain_ratio'):
        v = [f[k] for f in frames if f[k] is not None]
        s[k] = round(float(np.median(v)), 3) if v else None
    return s


out = dict(name=EA.name or os.path.basename(os.path.normpath(EA.frames)), n_frames=len(frames), summary=summ(frames), frames=frames)
json.dump(out, open(EA.out, 'w'), indent=1)
print(json.dumps(out['summary'], indent=1))
