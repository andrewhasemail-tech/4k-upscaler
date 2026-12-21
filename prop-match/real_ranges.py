"""Real-photo ranges for materials: what do real photos of e.g. a hardwood floor or a painted wall measure?

Uses ADE20K (real photos with every object outlined and many tagged with a material, e.g. floor/wood,
floor/carpet). For each matching region it measures the same numbers the photo match scorer uses
(colour, brightness relative to the room's walls, visible texture, detail, gloss, falloff), then
gives the 10th-90th percentile range per material. A render (or the AI reference photo) can then be
checked against "what real photos of this material look like", not only against one picture.

usage:
  python3 real_ranges.py build PARQUET [PARQUET...] --out ranges.json [--scenes bedroom,living_room,...]
  python3 real_ranges.py check ranges.json bench_scores.json      # compare a bench_scene result
Index rows (ranges.json "samples") use the same fields as the footage index: source, id, licence note,
category, measurements, so both can live in one master index.
"""
import io, json, math, sys, os
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photomatch as pm

HOME = ('bedroom', 'living_room', 'dining_room', 'home_office', 'hotel_room', 'attic', 'nursery', 'childs_room', 'playroom')
MATERIALS = {   # key: (object name, accepted attribute words)
    'floor_wood': ('floor', ('wood', 'wooden', 'parquet', 'hardwood')),
    'floor_carpet': ('floor', ('carpet', 'carpeted')),
    'wall': ('wall', None),
    'ceiling': ('ceiling', None),
    'bed': ('bed', None),
}
SIZE = 1360   # same long side the scorer uses

def visible_masks(objs, W, H):
    """Rasterise top-level object polygons far-to-near so nearer objects hide farther ones."""
    lab = np.full((H, W), -1, np.int32)
    order = sorted([i for i, o in enumerate(objs) if o['parts']['part_level'] == 0],
                   key=lambda i: -objs[i]['depth_ordering_rank'])
    for i in order:
        xs, ys = objs[i]['polygon']['x'], objs[i]['polygon']['y']
        if len(xs) < 3: continue
        im = Image.new('L', (W, H), 0); ImageDraw.Draw(im).polygon(list(zip(xs, ys)), fill=1)
        lab[np.asarray(im, bool)] = i
    return lab

def measure(lin, mask, wall_L=None):
    L = pm.lum(lin)
    if mask.sum() < 1500: return None
    inner = pm.binary_erosion(mask, pm.disk(3))
    if inner.sum() < 800: return None
    lab = pm.skcolor.rgb2lab(pm.lin_to_srgb(lin[inner])[None])[0]
    med = np.median(lab, 0)
    t = pm.texture_stats(L, mask)
    gf, gp = pm.gloss_stats(L, mask)
    fx, fy = pm.falloff(L, inner)
    out = {'L': float(med[0]), 'a': float(med[1]), 'b': float(med[2]), 'chroma': float(math.hypot(med[1], med[2])),
           'detail': t['detail'], 'visible_texture': float(np.mean(t['bands_abs'][1:4])),
           'highlight_frac': gf, 'highlight_peak': gp, 'falloff': float(math.hypot(fx, fy)), 'area_frac': float(mask.mean())}
    if wall_L is not None: out['L_minus_wall'] = out['L'] - wall_L
    return out

def build(parquets, out, scenes=HOME, only=None):
    import pyarrow.parquet as pq
    samples = []
    for path in parquets:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=16, columns=['image', 'scene', 'objects', 'filename']):
            for row in batch.to_pylist():
                if not any(s in scenes for s in row['scene']): continue
                if only and not any(o['name'].split(',')[0].strip() in {MATERIALS[m][0] for m in only} for o in row['objects']): continue
                img = Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
                W, H = img.size; objs = row['objects']
                lab = visible_masks(objs, W, H)
                k = SIZE / max(W, H)
                img = img.resize((round(W * k), round(H * k)), Image.LANCZOS)
                lab = np.asarray(Image.fromarray(lab.astype(np.int32)).resize(img.size, Image.NEAREST))
                lin = pm.srgb_to_lin(np.asarray(img))
                def region(name, words):
                    ids = [i for i, o in enumerate(objs) if o['name'].split(',')[0].strip() == name and o['parts']['part_level'] == 0 and
                           (words is None or any(w in (o['attributes'] or '').lower() or w in (o['raw_name'] or '').lower() for w in words))]
                    return np.isin(lab, ids) if ids else None
                wm = region('wall', None)
                wall = measure(lin, wm) if wm is not None else None
                for mat, (name, words) in MATERIALS.items():
                    if only and mat not in only: continue
                    m = region(name, words)
                    if m is None: continue
                    r = measure(lin, m, wall['L'] if wall and mat != 'wall' else None)
                    if r: samples.append({'source': 'ADE20K', 'id': row['filename'], 'licence': 'ADE20K terms (research/benchmark use; not redistributed)',
                                          'category': mat, 'scene': row['scene'][-1], 'image_px': [W, H], **r})
            print(len(samples), 'samples', flush=True)
    ranges = summarize(samples)
    json.dump({'ranges': ranges, 'samples': samples}, open(out, 'w'), indent=1)
    return ranges

def summarize(samples):
    keys = ['L', 'a', 'b', 'chroma', 'L_minus_wall', 'detail', 'visible_texture', 'highlight_frac', 'highlight_peak', 'falloff']
    ranges = {}
    for mat in MATERIALS:
        rows = [s for s in samples if s['category'] == mat]
        if not rows: continue
        ranges[mat] = {'n': len(rows)}
        for k in keys:
            v = np.array([r[k] for r in rows if k in r and r[k] is not None and np.isfinite(r[k])])
            if len(v) >= 5:
                ranges[mat][k] = {'p10': float(np.percentile(v, 10)), 'p50': float(np.median(v)), 'p90': float(np.percentile(v, 90))}
    return ranges

def check(ranges_path, scores_path, mapping=None):
    """Compare bench_scene objects (photo side and render side) to the real ranges."""
    R = json.load(open(ranges_path))['ranges']
    S = json.load(open(scores_path))['objects']
    mapping = mapping or {'floor': 'floor_wood', 'back_wall': 'wall', 'left_wall': 'wall', 'right_wall': 'wall', 'bed': 'bed'}
    rows = []
    for obj, mat in mapping.items():
        if obj not in S or mat not in R or 'error' in S[obj]: continue
        s = S[obj]
        for side in ('photo', 'render'):
            vals = {'L': s[f'{side}_Lab'][0], 'chroma': math.hypot(*s[f'{side}_Lab'][1:]), 'b': s[f'{side}_Lab'][2],
                    'detail': s[f'{side}_detail'], 'visible_texture': s.get(f'{side}_visible_texture'), 'highlight_frac': s[f'{side}_highlight_frac'], 'highlight_peak': s[f'{side}_highlight_peak']}
            out = {}
            for k, v in vals.items():
                if k not in R[mat] or v is None: continue
                lo, hi = R[mat][k]['p10'], R[mat][k]['p90']
                out[k] = (round(v, 3), 'in' if lo <= v <= hi else ('low' if v < lo else 'high'), round(lo, 3), round(hi, 3))
            rows.append((obj, side, out))
    return rows

if __name__ == '__main__':
    if sys.argv[1] == 'build':
        args = sys.argv[2:]; out = args[args.index('--out') + 1]; parq = [a for a in args if a.endswith('.parquet')]
        only = args[args.index('--only') + 1].split(',') if '--only' in args else None
        if only and os.path.exists(out):   # add to an existing index
            old = json.load(open(out))['samples']
        r = build(parq, out, only=only)
        if only and 'old' in locals():
            new = json.load(open(out))['samples']; merged = [x for x in old if x['category'] not in only] + new
            json.dump({'samples': merged}, open(out + '.tmp', 'w'))
            r = summarize(merged); json.dump({'ranges': r, 'samples': merged}, open(out, 'w'), indent=1); os.remove(out + '.tmp')
        for m, d in r.items():
            print(m, d['n'], {k: (round(v['p10'], 3), round(v['p90'], 3)) for k, v in d.items() if k != 'n'})
    else:
        for obj, side, out in check(sys.argv[2], sys.argv[3]):
            print(f'{obj:11s} {side:6s}', '  '.join(f"{k}={v[0]} {v[1]} [{v[2]}..{v[3]}]" for k, v in out.items()))
