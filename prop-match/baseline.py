"""Approved baselines: once a render is approved, later rounds are checked against it so a fix to one
thing can't silently undo another (e.g. planks turning sideways while the walls were being fixed).

usage:
  python3 baseline.py approve CONFIG.json NAME [--note "Andrew OK'd walls and floor"]
      copies the config's render + its object masks into baselines/NAME/
  python3 baseline.py check CONFIG.json NAME [--changing floor,back_wall]
      scores the config's (new) render against the approved render, object by object, with the same
      photomatch metrics (colour, visible texture, plank/line orientation, scale, gloss...). Objects
      listed in --changing are the ones this round is meant to change; any other object that moved
      past the pass marks is reported as a regression.
Within a video, the same check works frame to frame: approve frame N, check frame N+1 (camera motion
aside, which the per-frame check in the bedroom thread handles).
"""
import json, os, shutil, sys, datetime
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import photomatch as pm
from bench_scene import Ctx
ROOT = os.environ.get('PHOTOMATCH_BASELINES', os.path.join(HERE, 'baselines'))

def approve(cfg_path, name, note=''):
    cfg = json.load(open(cfg_path)); d = os.path.join(ROOT, name); os.makedirs(d, exist_ok=True)
    shutil.copy(cfg['render'], os.path.join(d, 'render.png'))
    json.dump({'config': cfg, 'approved_at': datetime.datetime.now().isoformat(timespec='seconds'), 'note': note},
              open(os.path.join(d, 'approved.json'), 'w'), indent=1)
    print('approved', name, '->', d)

def check(cfg_path, name, changing=()):
    cfg = json.load(open(cfg_path)); d = os.path.join(ROOT, name)
    ctx = Ctx(cfg, os.path.dirname(os.path.abspath(cfg_path)))
    ref = pm.load_rgb(os.path.join(d, 'render.png'), ctx.size)
    rows = {}
    keys = ['colour_dE00', 'visible_texture_log2', 'scale_ratio_log2', 'orientation_dist', 'highlight_peak_log2', 'highlight_frac_diff']
    for obj, spec in cfg['objects'].items():
        rm = ctx.mask(spec['render'], 'render')
        if rm.sum() < 100: continue
        s = pm.score_object(ref, ctx.render, rm, rm, same_view=True, use_dists=False, outline=False)
        s.pop('_hp', None)
        moved = {k: s[k] for k in keys if s.get(k) is not None and s['status'].get(k) in ('close', 'fail')}
        rows[obj] = {'expected_change': obj in changing, 'moved': moved,
                     'verdict': ('changed (expected)' if obj in changing else 'REGRESSION: changed vs approved') if moved else 'unchanged',
                     'fixes_vs_approved': s['fixes']}
    for o, r in rows.items():
        print(f"{o:12s} {r['verdict']:34s} {r['moved'] if r['moved'] else ''}")
    return rows

if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'approve':
        approve(a[2], a[3], a[a.index('--note') + 1] if '--note' in a else '')
    else:
        ch = a[a.index('--changing') + 1].split(',') if '--changing' in a else ()
        r = check(a[2], a[3], ch)
        if '--out' in a: json.dump(r, open(a[a.index('--out') + 1], 'w'), indent=1)
