"""One-object match loop: apply material -> render -> score against the photo -> correct -> repeat.

usage: python3 object_loop.py loop.json
loop.json:
{ "scene_config": "config.json",      # bench_scene config (photo, masks, ids, neutral) for a full render
  "object": "floor",                  # key in scene_config.objects
  "blender_objects": ["Floor"],       # objects that get the material
  "blend": "new_room.blend", "texdir": "...", "width": 1360, "samples": 24,
  "candidates": [ {"name": "wooden_floor_02", "diffuse": ..., "normal": ..., "rough": ...,
                   "tile_m": 1.1, "rot_deg": 0, "tint": [1,1,1], "lock": ["contrast"]} , ...],
  "iterations": 5, "out": "loop_out" }
For every candidate texture it runs up to `iterations` correction rounds and keeps the best-scoring
version; the winner's parameters go to out/best.json (ready to copy into Unreal: tiling = 1/tile_m).
Correction rules (all from the score's own numbers):
  colour   tint *= albedo_multiplier^0.8            (linear RGB, after exposure match)
  scale    tile_m /= scale_ratio                    (render pattern too coarse -> smaller tiles)
  detail   contrast += 0.25*log2(1/detail_ratio), clipped to [-0.3, 0.45], for diffuse, normal_strength *= (1/detail_ratio)^0.5
  gloss    rough_mul *= 1.25 if too shiny, /1.25 if too matte
  grain    rot_deg += photo_grain - render_grain
"""
import json, math, os, subprocess, sys, copy, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import photomatch as pmatch
from bench_scene import Ctx
from report import contact_sheet

def render(job, params, out_png, border):
    P = {'blend': job['blend'], 'texdir': job.get('texdir'), 'objects': job['blender_objects'], 'out': out_png,
         'width': job.get('width', 1360), 'samples': job.get('samples', 24), 'border': border, 'material': params}
    pj = out_png + '.json'; json.dump(P, open(pj, 'w'))
    subprocess.run([sys.executable, os.path.join(HERE, 'blender_material.py'), pj], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def update(params, s):
    p = copy.deepcopy(params)
    m = np.clip(np.array(s['albedo_multiplier_rgb']), 0.4, 2.5) ** 0.8
    p['tint'] = [float(x) for x in np.clip(np.array(p.get('tint', [1, 1, 1])) * m, 0.02, 3.0)]
    if s['status'].get('scale_ratio_log2') in ('close', 'fail') or abs(math.log2(s['scale_ratio'])) > 0.15:
        if p.get('tile_xy'):
            p['tile_xy'] = [float(v / s['scale_ratio']) for v in p['tile_xy']]
        else:
            p['tile_m'] = float(p.get('tile_m', 1.0) / s['scale_ratio'])  # pattern too coarse -> smaller tiles
    # texture strength: steer on the visible-texture bands when they disagree, else on overall detail
    k = None
    if s.get('visible_texture_log2', 0) > 0.2:
        k = -s['_mid_sign']
    elif abs(math.log2(s['detail_ratio'])) > 0.15:
        k = math.log2(1 / s['detail_ratio'])
    if k is not None:
        p['contrast'] = float(np.clip(p.get('contrast', 0.0) + 0.25 * k, -0.8, 0.45))
        p['normal_strength'] = float(np.clip(p.get('normal_strength', 0.6) * (1 / s['detail_ratio']) ** 0.5, 0.05, 3))
    if s['status'].get('highlight_peak_log2') in ('close', 'fail') or s['status'].get('highlight_frac_diff') in ('close', 'fail'):
        shiny = s['render_highlight_peak'] > s['photo_highlight_peak']
        p['rough_mul'] = float(np.clip(p.get('rough_mul', 1.0) * (1.25 if shiny else 0.8), 0.2, 3))
    if s.get('grain_dir_deg') and s['grain_dir_deg'] > 10:
        d = (s['photo_grain_deg'] - s['render_grain_deg'] + 90) % 180 - 90
        p['rot_deg'] = float(p.get('rot_deg', 0) + d)
    return p

def main(cfg_path):
    job = json.load(open(cfg_path)); base = os.path.dirname(os.path.abspath(cfg_path))
    out = job.get('out', 'loop_out'); out = out if os.path.isabs(out) else os.path.join(base, out); os.makedirs(out, exist_ok=True)
    scfg_path = job['scene_config'] if os.path.isabs(job['scene_config']) else os.path.join(base, job['scene_config'])
    scfg = json.load(open(scfg_path)); ctx = Ctx(scfg, os.path.dirname(scfg_path))
    spec = scfg['objects'][job['object']]
    pm, rm = ctx.mask(spec['photo'], 'photo'), ctx.mask(spec['render'], 'render')
    pn, rn = ctx.mask(scfg['neutral']['photo'], 'photo'), ctx.mask(scfg['neutral']['render'], 'render')
    # exposure gain from the full baseline render (the object's material barely changes the neutral surface)
    gain = pmatch.neutral_gains(pmatch.srgb_to_lin(ctx.photo), pmatch.srgb_to_lin(ctx.render), pn, rn)
    H, W = rm.shape; y0, y1, x0, x1 = pmatch.bbox(rm, 8)
    border = [x0 / W, y0 / H, x1 / W, y1 / H]
    log = []; best = None
    for cand in job['candidates']:
        lock = cand.get('lock', [])   # parameters the agent wants held fixed
        params = {k: v for k, v in cand.items() if k not in ('name', 'lock')}
        for it in range(job.get('iterations', 5)):
            png = os.path.join(out, f"{cand['name']}_it{it}.png")
            render(job, params, png, border)
            R = pmatch.load_rgb(png, ctx.size)
            # put the gain-corrected neutral back: score with fixed gain by scaling the render
            Rn = (pmatch.lin_to_srgb(pmatch.srgb_to_lin(R) * gain) * 255 + 0.5).astype(np.uint8)
            s = pmatch.score_object(ctx.photo, Rn, pm, rm, p_normals=ctx.normals, r_normals=ctx.normals,
                                    same_view=scfg.get('same_view', True), outline=spec.get('outline', True))
            hp = s.pop('_hp')
            row = {'candidate': cand['name'], 'iteration': it, 'overall': s['overall'], 'verdict': s['verdict'],
                   'dE00': s['colour_dE00'], 'detail_ratio': s['detail_ratio'], 'scale_ratio': s['scale_ratio'],
                   'dists': s.get('dists'), 'fixes': s['fixes'], 'params': params, 'render': png}
            log.append(row)
            print(f"{cand['name']:22s} it{it}  overall {s['overall']:5.1f}  {s['verdict']:10s} dE {s['colour_dE00']:5.2f} "
                  f"detail x{s['detail_ratio']:.2f} scale x{s['scale_ratio']:.2f} DISTS {s.get('dists')}", flush=True)
            if best is None or s['overall'] > best[0]['overall']:
                best = (row, s, hp, Rn)
            if s['verdict'] == 'match':
                break
            new = update(params, s)
            params = {k: (params[k] if k in lock and k in params else v) for k, v in new.items()}
        json.dump(log, open(os.path.join(out, 'log.json'), 'w'), indent=1)
    row, s, hp, Rn = best
    class C: pass
    c = C(); c.photo = ctx.photo; c.render = Rn
    s2 = dict(s); s2['exposure_match_gain_rgb'] = [1, 1, 1]
    contact_sheet(c, {job['object']: s2}, {job['object']: (pm, rm, hp)}, pn, rn, os.path.join(out, 'best_sheet.jpg'))
    json.dump({'object': job['object'], 'candidate': row['candidate'], 'iteration': row['iteration'],
               'params': row['params'], 'scores': s,
               'unreal': {'tiling': 1 / row['params'].get('tile_m', 1.0), 'tint_linear_rgb': row['params'].get('tint'),
                          'roughness_multiplier': row['params'].get('rough_mul', 1.0),
                          'normal_intensity': row['params'].get('normal_strength', 0.6),
                          'rotation_deg': row['params'].get('rot_deg', 0), 'contrast': row['params'].get('contrast', 0)}},
              open(os.path.join(out, 'best.json'), 'w'), indent=1)
    shutil.copy(row['render'], os.path.join(out, 'best_render.png'))
    print('BEST', row['candidate'], 'it', row['iteration'], 'overall', s['overall'], s['verdict'])

if __name__ == '__main__':
    main(sys.argv[1])
