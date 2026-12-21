"""Score one object: reference photo vs a render, from boxes or masks.

usage:
  python3 score_pair.py --photo photo.jpg --photo-box x0,y0,x1,y1 [--photo-mask m.png]
                        --render render.png --render-box x0,y0,x1,y1 [--render-mask m.png]
                        [--photo-neutral-box ...] [--render-neutral-box ...]
                        [--same-view] [--out out_dir]
Boxes are in each image's own pixels. With a box and no mask, the object is cut out with SAM
(sam_masks.py; needs transformers + huggingface access). Neutral boxes mark a surface of the same
material in both images (e.g. a patch of white wall or ceiling) to match exposure/white balance
before scoring colour; leave them out and the colour score includes exposure differences.
--same-view: the render comes from the photo's camera (adds outline overlap and light-direction
checks need normals, so they're only in bench_scene.py). Prints JSON; writes sheet.jpg in --out.
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import photomatch as pmatch
from report import contact_sheet

def box(s): return [int(float(v)) for v in s.split(',')]

def sam(img, b, name, tmp):
    subprocess.run([sys.executable, os.path.join(HERE, 'sam_masks.py'), img, json.dumps({name: b}), tmp],
                   check=True, stdout=subprocess.DEVNULL)
    return os.path.join(tmp, name + '.png')

def box_mask(shape, b):
    m = np.zeros(shape[:2], bool); m[b[1]:b[3], b[0]:b[2]] = True; return m

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--photo', required=True); a.add_argument('--photo-box', type=box); a.add_argument('--photo-mask')
    a.add_argument('--render', required=True); a.add_argument('--render-box', type=box); a.add_argument('--render-mask')
    a.add_argument('--photo-neutral-box', type=box); a.add_argument('--render-neutral-box', type=box)
    a.add_argument('--scale', type=float, help='render-to-photo size factor for the texture scale check when views differ (photo px per render px for the same surface); default: from mask areas');
    a.add_argument('--same-view', action='store_true'); a.add_argument('--no-dists', action='store_true')
    a.add_argument('--out', default='photomatch_out'); a.add_argument('--name', default='object')
    o = a.parse_args(); os.makedirs(o.out, exist_ok=True); tmp = tempfile.mkdtemp()
    P = pmatch.load_rgb(o.photo); R = pmatch.load_rgb(o.render)
    if o.same_view and R.shape != P.shape:
        R = pmatch.load_rgb(o.render, (P.shape[1], P.shape[0]))
    pm_path = o.photo_mask or sam(o.photo, o.photo_box, 'photo_' + o.name, tmp)
    rm_path = o.render_mask or sam(o.render, o.render_box, 'render_' + o.name, tmp)
    pm = pmatch.load_mask(pm_path, (P.shape[1], P.shape[0])); rm = pmatch.load_mask(rm_path, (R.shape[1], R.shape[0]))
    pn = box_mask(P.shape, o.photo_neutral_box) if o.photo_neutral_box else None
    rn = box_mask(R.shape, o.render_neutral_box) if o.render_neutral_box else None
    res = pmatch.score_object(P, R, pm, rm, pn=pn, rn=rn, same_view=o.same_view, use_dists=not o.no_dists, scale=o.scale)
    hp = res.pop('_hp')
    class C: pass
    c = C(); c.photo = P; c.render = R
    if not o.same_view:   # contact sheet expects one size per image; crops are taken per image anyway
        pass
    try:
        contact_sheet(c, {o.name: res}, {o.name: (pm, rm, hp)}, pn, rn, os.path.join(o.out, 'sheet.jpg'))
    except Exception as e:
        print('sheet failed:', e, file=sys.stderr)
    json.dump(res, open(os.path.join(o.out, 'scores.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main()
