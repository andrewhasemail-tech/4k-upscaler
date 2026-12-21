"""Realism score: does the render read to a viewer as the room in the photo?

Andrew's rule: viewers don't notice exact dimensions or a chair a few centimetres off; they notice
objects that appear or vanish, things out of proportion, and artifacts (jaggies, pixelation, smears).
So this score ignores exact placement and judges:
  presence     every photo object exists in the render, and the render has nothing the photo lacks
  proportion   ratios, not measurements: each object's size relative to the rest of the room (its size
               ratio render/photo divided by the room's median ratio, so a uniformly scaled room is fine)
               and its own width/height ratio, within a generous tolerance. Position is ignored.
  look         per-object colour / texture / gloss / shading from bench_scene, with the silhouette
               (exact outline overlap) group removed
  artifacts    still-image jaggies on hard edges (window bars, frames) and blockiness, vs the photo
  frame        whole-frame colour and DISTS, compared so that shifts of up to ~2.5% of the width
               don't count
Score 0-100; the worst part dominates (0.6 x worst + 0.4 x mean), as in scene_score.py.
usage: python3 scene_real.py config.json scores.json [--missing a,b] [--extra n] [--out res.json]
  scores.json = bench_scene output for the same config (per-object look scores).
"""
import json, os, sys
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import photomatch as pm
from bench_scene import Ctx

ANCHORS = {   # value at which the part scores 95 (good) and 30 (bad)
    'missing_frac': (0.0, 0.25),
    'proportion_log2': (0.1, 0.8),     # area-weighted mean |log2| of size and aspect ratios
    'look': (95.0, 30.0),              # already a 0-100 score
    'jaggies_log2': (0.15, 1.2),       # edge staircase energy, render vs photo
    'block_log2': (0.15, 1.2),         # 8-px block-grid energy, render vs photo
    'tolerant_dE': (0.5, 6.0),
    'tolerant_dists': (0.02, 0.20),   # mean of per-tile best-shift DISTS (tiles score higher than whole frames)
}

def sub(k, v):
    g, b = ANCHORS[k]
    return float(np.clip(95 - 65 * (v - g) / (b - g), 0, 100))

def lum8(u8):
    return (0.2126 * u8[..., 0] + 0.7152 * u8[..., 1] + 0.0722 * u8[..., 2]).astype(np.float32) / 255.0

def jaggies(L):
    """Energy of the finest detail band, measured only along strong straight-ish edges and divided by
    the edge contrast. Anti-aliased edges are smooth along their length; aliased ones step."""
    gx, gy = ndi.sobel(ndi.gaussian_filter(L, 1.0), 1), ndi.sobel(ndi.gaussian_filter(L, 1.0), 0)
    g = np.hypot(gx, gy)
    edge = g > np.percentile(g, 97)
    fine = np.abs(L - ndi.gaussian_filter(L, 0.7))
    # second difference along the edge direction picks up staircase steps
    t = np.arctan2(gy, gx) + np.pi / 2
    dx, dy = np.cos(t), np.sin(t)
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]].astype(np.float32)
    a = ndi.map_coordinates(L, [yy + dy, xx + dx], order=1, mode='nearest')
    b = ndi.map_coordinates(L, [yy - dy, xx - dx], order=1, mode='nearest')
    along = np.abs(a + b - 2 * L)
    return float((along[edge] + 0.5 * fine[edge]).mean() / (g[edge].mean() + 1e-6))

def blockiness(L):
    d = np.abs(np.diff(L, axis=1))
    col = d.mean(0); on = col[7::8].mean(); off = np.delete(col, np.s_[7::8]).mean()
    d2 = np.abs(np.diff(L, axis=0)); row = d2.mean(1); on2 = row[7::8].mean(); off2 = np.delete(row, np.s_[7::8]).mean()
    return float((on / (off + 1e-6) + on2 / (off2 + 1e-6)) / 2)

def tolerant_dE(lp, lr, r=8, step=4):
    """Median over photo pixels of the best colour match within +-r px (at 1/step resolution)."""
    a, b = lp[::step, ::step], lr[::step, ::step]
    H, W = a.shape[:2]; best = np.full((H, W), np.inf, np.float32)
    bp = np.pad(b, ((r, r), (r, r), (0, 0)), mode='edge')
    for dy in range(-r, r + 1, 2):
        for dx in range(-r, r + 1, 2):
            s = bp[r + dy:r + dy + H, r + dx:r + dx + W]
            best = np.minimum(best, pm.skcolor.deltaE_ciede2000(a, s))
    return float(np.median(best))

def tolerant_dists(P, R, rows=4, cols=6, shift=0.025, steps=2, work_w=680):
    """DISTS per tile (rows x cols), each photo tile compared with the best-matching render tile
    shifted by up to `shift` x width, so objects a little off their photo position don't count.
    Returns the mean over tiles (and the per-tile grid)."""
    import torch
    if pm._dists is None:
        pm._dists = pm._make_dists(__import__('piq'))
    from PIL import Image
    h = int(round(P.shape[0] * work_w / P.shape[1]))
    a = np.asarray(Image.fromarray(P).resize((work_w, h), Image.LANCZOS))
    b = np.asarray(Image.fromarray(R).resize((work_w, h), Image.LANCZOS))
    r = int(round(shift * work_w)); bp = np.pad(b, ((r, r), (r, r), (0, 0)), mode='edge')
    th, tw = h // rows, work_w // cols
    offs = [int(round(o)) for o in np.linspace(-r, r, 2 * steps + 1)]
    t = lambda u8: torch.from_numpy(u8.astype(np.float32) / 255).permute(2, 0, 1)
    grid = np.zeros((rows, cols))
    with torch.no_grad():
        for i in range(rows):
            for j in range(cols):
                y, x = i * th, j * tw
                pt = t(a[y:y + th, x:x + tw])
                cand = torch.stack([t(bp[r + y + dy:r + y + dy + th, r + x + dx:r + x + dx + tw]) for dy in offs for dx in offs])
                d = pm._dists(pt[None].expand(len(cand), -1, -1, -1).contiguous(), cand)
                grid[i, j] = float(d.min())
    return float(grid.mean()), grid

def proportion(pmk, rmk):
    def box(m):
        ys, xs = np.nonzero(m)
        return xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, m.sum()
    pw, ph, pa = box(pmk); rw, rh, ra = box(rmk)
    size = 0.5 * np.log2(ra / pa)                 # sqrt-area ratio
    aspect = np.log2((rw / rh) / (pw / ph))
    return float(size), float(aspect)

def realism(cfg_path, scores_path, missing=(), extra_frac=0.0):
    cfg = json.load(open(cfg_path)); ctx = Ctx(cfg, os.path.dirname(os.path.abspath(cfg_path)))
    sc = json.load(open(scores_path))['objects'] if scores_path else {}
    P, R = ctx.photo, ctx.render
    pn, rn = ctx.mask(cfg['neutral']['photo'], 'photo'), ctx.mask(cfg['neutral']['render'], 'render')
    g = pm.neutral_gains(pm.srgb_to_lin(P), pm.srgb_to_lin(R), pn, rn)
    Rn = (pm.lin_to_srgb(pm.srgb_to_lin(R) * g) * 255 + 0.5).astype(np.uint8)
    res = {}
    # presence
    miss = np.zeros(P.shape[:2], bool); per_obj = {}
    for m in missing:
        mk = ctx.mask({'png': m + '.png'}, 'photo'); miss |= mk
    props, looks = [], []
    for name, spec in cfg.get('objects', {}).items():
        pmk = ctx.mask(spec['photo'], 'photo'); rmk = ctx.mask(spec['render'], 'render')
        if pmk.sum() < 100: continue
        if rmk.sum() < 0.1 * pmk.sum():          # effectively gone from the render
            miss |= pmk; per_obj[name] = {'present': False}; continue
        o = {'present': True}
        if spec.get('outline', True):            # proportion only for real objects, not walls/floor
            s, a = proportion(pmk, rmk)
            o.update(size_log2=round(s, 3), aspect_log2=round(a, 3))
            props.append((name, pmk.sum(), s, a))
        r = sc.get(name, {})
        gs = {k: v for k, v in r.get('group_scores', {}).items() if k != 'silhouette'}
        if gs:
            wsum = sum(pm.WEIGHTS[k] for k in gs)
            o['look'] = round(sum(pm.WEIGHTS[k] * v for k, v in gs.items()) / wsum, 1)
            looks.append((pmk.sum(), o['look']))
        per_obj[name] = o
    res['missing_frac'] = round(float(miss.mean()) + extra_frac, 4)
    if props:
        w = np.sqrt([p[1] for p in props]); sz = np.array([p[2] for p in props])
        order = np.argsort(sz); cw = np.cumsum(w[order]); room = float(sz[order][np.searchsorted(cw, cw[-1] / 2)])
        dev = []
        for (name, _, s_, a_) in props:
            rel = s_ - room; per_obj[name]['ratio_to_room_log2'] = round(rel, 3)
            per_obj[name]['ratio_note'] = (f"{2 ** rel:.2f}x its size relative to the room" if abs(rel) > 0.2 else 'in proportion')
            dev.append(abs(rel) + 0.5 * abs(a_))
        res['room_scale_log2'] = round(room, 3)
        res['proportion_log2'] = round(float(np.average(dev, weights=w)), 3)
        res['out_of_proportion'] = {n: per_obj[n]['ratio_note'] for n, *_ in props if abs(per_obj[n]['ratio_to_room_log2']) > 0.2}
    else:
        res['proportion_log2'] = 0.0
    res['look'] = round(float(np.average([l for _, l in looks], weights=[np.sqrt(w) for w, _ in looks])), 1) if looks else 95.0
    # artifacts (photo resized to the render size by Ctx)
    Lp, Lr = lum8(P), lum8(Rn)
    jp, jr = jaggies(Lp), jaggies(Lr); bp, br = blockiness(Lp), blockiness(Lr)
    res['jaggies_log2'] = round(max(0.0, float(np.log2(jr / jp))), 3)
    res['block_log2'] = round(max(0.0, float(np.log2(br / bp))), 3)
    # tolerant frame comparison
    lp, lr = pm.skcolor.rgb2lab(P), pm.skcolor.rgb2lab(Rn)
    res['tolerant_dE'] = round(tolerant_dE(lp, lr), 2)
    td, grid = tolerant_dists(P, Rn)
    res['tolerant_dists'] = round(td, 4); res['tolerant_dists_grid'] = np.round(grid, 3).tolist()
    subs = {k: sub(k, res[k]) for k in ANCHORS}
    res['sub_scores'] = {k: round(v, 1) for k, v in subs.items()}
    res['realism_score'] = round(min(subs.values()) * 0.6 + np.mean(list(subs.values())) * 0.4, 1)
    res['worst_parts'] = sorted(subs, key=subs.get)[:3]
    res['objects'] = per_obj
    return res

if __name__ == '__main__':
    a = sys.argv
    miss = a[a.index('--missing') + 1].split(',') if '--missing' in a else ()
    extra = float(a[a.index('--extra') + 1]) if '--extra' in a else 0.0
    scores = a[2] if len(a) > 2 and not a[2].startswith('--') else None
    r = realism(a[1], scores, miss, extra)
    if '--out' in a: json.dump(r, open(a[a.index('--out') + 1], 'w'), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k not in ('objects', 'tolerant_dists_grid')}, indent=1))
    for n, o in sorted(r['objects'].items(), key=lambda x: x[1].get('look', 100)):
        print(f"  {n:17s} {o}")
