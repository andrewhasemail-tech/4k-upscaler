"""Whole-picture check: does the render look like the reference photo as a whole?

Per-object scores only judge the objects that exist in both images, so a room with the right wall
paint but no rug, desk, armchair or closet can still score in the 70s. This adds:
  missing_frac  share of the photo covered by objects that have no counterpart in the render
  frame_dists   DISTS between the whole photo and the whole render (same camera), 0 = same
  frame_dE      median colour difference over the whole frame, after exposure match on the neutral surface
  scene score   0-100, calibrated so the AI's own empty-room version of the photo (same room, same camera,
                no furniture) scores about 30, and a re-saved copy of the photo about 95.
usage: python3 scene_score.py config.json [--missing rug,desk,...]   (photo masks from masks_dir)
"""
import json, os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import photomatch as pm
from bench_scene import Ctx

def frame_dists(a, b, size=448):
    import torch
    if pm._dists is None:
        pm._dists = pm._make_dists(__import__('piq'))
    def t(u8):
        x = torch.from_numpy(u8.astype(np.float32) / 255).permute(2, 0, 1)[None]
        return torch.nn.functional.interpolate(x, size=(size, int(size * u8.shape[1] / u8.shape[0])), mode='bilinear', antialias=True, align_corners=False)
    with torch.no_grad():
        return float(pm._dists(t(a), t(b))[0])

# calibration anchors (measured, see README): photo vs re-saved photo, photo vs AI empty room
ANCHORS = {'frame_dists': (0.02, 0.22), 'missing_frac': (0.0, 0.25), 'frame_dE': (0.5, 6.0)}

def scene_score(cfg_path, missing=()):
    cfg = json.load(open(cfg_path)); ctx = Ctx(cfg, os.path.dirname(os.path.abspath(cfg_path)))
    P, R = ctx.photo, ctx.render
    pn, rn = ctx.mask(cfg['neutral']['photo'], 'photo'), ctx.mask(cfg['neutral']['render'], 'render')
    g = pm.neutral_gains(pm.srgb_to_lin(P), pm.srgb_to_lin(R), pn, rn)
    Rn = (pm.lin_to_srgb(pm.srgb_to_lin(R) * g) * 255 + 0.5).astype(np.uint8)
    miss = np.zeros(P.shape[:2], bool); per = {}
    for m in missing:
        mk = ctx.mask({'png': m + '.png'}, 'photo'); per[m] = round(float(mk.mean()), 4); miss |= mk
    lab_p = pm.skcolor.rgb2lab(P); lab_r = pm.skcolor.rgb2lab(Rn)
    dE = float(np.median(pm.skcolor.deltaE_ciede2000(lab_p[::4, ::4], lab_r[::4, ::4])))
    res = {'missing_frac': round(float(miss.mean()), 4), 'missing_objects': per,
           'frame_dists': round(frame_dists(P, Rn), 4), 'frame_dE': round(dE, 2)}
    subs = {}
    for k, (good, bad) in ANCHORS.items():
        subs[k] = float(np.clip(95 - 65 * (res[k] - good) / (bad - good), 0, 100))   # good -> 95, bad -> 30
    res['sub_scores'] = {k: round(v, 1) for k, v in subs.items()}
    res['scene_score'] = round(min(subs.values()) * 0.6 + np.mean(list(subs.values())) * 0.4, 1)  # the worst part dominates
    res['verdict'] = 'looks like the photo' if res['scene_score'] >= 75 else ('recognisably the same room' if res['scene_score'] >= 50 else 'does not look like the photo')
    return res

if __name__ == '__main__':
    a = sys.argv; miss = a[a.index('--missing') + 1].split(',') if '--missing' in a else ()
    print(json.dumps(scene_score(a[1], miss), indent=1))
