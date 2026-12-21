"""Score every object of a scene render against the reference photo, plus lighting across objects.

usage: python3 bench_scene.py config.json out_dir

config.json:
{
  "photo": "photo.jpg", "render": "render.png", "size": [1360, 765],
  "render_ids": "render_id.exr",          # optional: object-id map (R channel = pass index)
  "render_normals": "render_normal.exr",  # optional: world normals, used for the light-direction fit
  "same_view": true,                      # render made from the photo's camera
  "masks_dir": "masks_photo",             # base folder for relative png paths
  "neutral": {"photo": SPEC, "render": SPEC},   # surface used to match exposure / white balance
  "floor":   {"photo": SPEC, "render": SPEC},   # for contact shadows (optional)
  "objects": {"bed": {"photo": SPEC, "render": SPEC}, ...}
}
SPEC = {"png": "bed.png"} | {"ids": [1, 2]} | {"box": [x0, y0, x1, y1]}  (photo pixel coords)
     | {"and": [SPEC, ...]} | {"or": [SPEC, ...]} | {"not": SPEC}
"""
import json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photomatch as pmatch
from report import contact_sheet, write_report

def read_exr_rgb(path):
    import OpenEXR
    with OpenEXR.File(path) as f:
        a = next(iter(f.channels().values())).pixels
    return np.asarray(a, dtype=np.float32)[..., :3]

def resize_nearest(a, size):
    W, H = size
    ys = (np.arange(H) * a.shape[0] / H).astype(int); xs = (np.arange(W) * a.shape[1] / W).astype(int)
    return a[ys][:, xs]

class Ctx:
    def __init__(self, cfg, base):
        self.cfg, self.base = cfg, base
        self.size = tuple(cfg['size'])
        self.photo = pmatch.load_rgb(self.p(cfg['photo']), self.size)
        self.render = pmatch.load_rgb(self.p(cfg['render']), self.size)
        self.ids = None; self.normals = None
        if cfg.get('render_ids'):
            self.ids = np.round(resize_nearest(read_exr_rgb(self.p(cfg['render_ids'])), self.size)[..., 0]).astype(int)
        if cfg.get('render_normals'):
            n = resize_nearest(read_exr_rgb(self.p(cfg['render_normals'])), self.size)
            self.normals = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
        self.photo_size = Image.open(self.p(cfg['photo'])).size

    def p(self, path):
        return path if os.path.isabs(path) else os.path.join(self.base, path)

    def mask(self, spec, which):
        if 'png' in spec:
            d = self.cfg.get('masks_dir', '') if which == 'photo' else self.cfg.get('render_masks_dir', '')
            return pmatch.load_mask(self.p(os.path.join(d, spec['png'])), self.size)
        if 'ids' in spec:
            return np.isin(self.ids, spec['ids'])
        if 'box' in spec:
            x0, y0, x1, y1 = spec['box']; sx = self.size[0] / self.photo_size[0]; sy = self.size[1] / self.photo_size[1]
            m = np.zeros(self.size[::-1], bool); m[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)] = True
            return m
        if 'and' in spec:
            return np.logical_and.reduce([self.mask(s, which) for s in spec['and']])
        if 'or' in spec:
            return np.logical_or.reduce([self.mask(s, which) for s in spec['or']])
        if 'not' in spec:
            return ~self.mask(spec['not'], which)
        raise ValueError(spec)

def run(cfg_path, out_dir, use_dists=True):
    cfg = json.load(open(cfg_path)); ctx = Ctx(cfg, os.path.dirname(os.path.abspath(cfg_path)))
    os.makedirs(out_dir, exist_ok=True)
    same = cfg.get('same_view', True)
    pn = rn = pf = rf = None
    if 'neutral' in cfg:
        pn, rn = ctx.mask(cfg['neutral']['photo'], 'photo'), ctx.mask(cfg['neutral']['render'], 'render')
    if 'floor' in cfg:
        pf, rf = ctx.mask(cfg['floor']['photo'], 'photo'), ctx.mask(cfg['floor']['render'], 'render')
    results, masks = {}, {}
    for name, spec in cfg['objects'].items():
        pm, rm = ctx.mask(spec['photo'], 'photo'), ctx.mask(spec['render'], 'render')
        if pm.sum() < 100 or rm.sum() < 100:
            results[name] = {'error': f'mask too small (photo {int(pm.sum())} px, render {int(rm.sum())} px)'}; continue
        on_floor = spec.get('on_floor', False)
        r = pmatch.score_object(ctx.photo, ctx.render, pm, rm, pn=pn, rn=rn,
                                p_normals=ctx.normals, r_normals=ctx.normals,
                                pfloor=pf if on_floor else None, rfloor=rf if on_floor else None,
                                same_view=same, use_dists=use_dists, outline=spec.get('outline', True))
        masks[name] = (pm, rm, r.pop('_hp'))
        results[name] = r
        print(f"{name:14s} overall {r['overall']:5.1f}  {r['verdict']:10s} dE {r['colour_dE00']:5.2f}  "
              f"detail x{r['detail_ratio']:.2f}  scale x{r['scale_ratio']:.2f}  DISTS {r.get('dists')}  | {'; '.join(r['fixes'])[:150]}")
    light = pmatch.lighting_consistency({k: v for k, v in results.items() if 'error' not in v})
    out = {'config': cfg, 'objects': results, 'lighting_across_objects': light}
    json.dump(out, open(os.path.join(out_dir, 'scores.json'), 'w'), indent=1)
    contact_sheet(ctx, results, masks, pn, rn, os.path.join(out_dir, 'sheet.jpg'))
    write_report(out, os.path.join(out_dir, 'report.md'))
    return out

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], use_dists='--no-dists' not in sys.argv)
