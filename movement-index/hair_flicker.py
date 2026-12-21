"""Frame-to-frame stability of the head/hair outline: catches hair that vanishes and reappears.

For each frame: person cutout + pose; a box around the head (from ears/nose/shoulders). The head-box cutout
is shifted by the nose movement to line up with the previous frame, then compared:
  change = 1 - IoU(head mask now, head mask before)   (0 = same outline, 1 = completely different)
  area_jump = relative change of head+hair area vs the median of the neighbouring frames
Real footage tells how much a real head outline changes over the same time step.

Usage: python hair_flicker.py FRAME_DIR OUT_JSON [--step 1] [--first N --last M] [--name label] [--debug DIR]
"""
import argparse, glob, json, os, sys
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument('frames'); ap.add_argument('out')
ap.add_argument('--step', type=int, default=1); ap.add_argument('--first', type=int, default=0); ap.add_argument('--last', type=int, default=10 ** 6)
ap.add_argument('--name'); ap.add_argument('--fps', type=float, default=24)
ap.add_argument('--models', default=os.environ.get('MI_MODELS', '/tmp/models')); ap.add_argument('--debug')
HA = ap.parse_args()
_argv = sys.argv
sys.argv = [sys.argv[0], 'x', 'y', '--models', HA.models]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'describe.py')).read().split('files = sorted')[0])
sys.argv = _argv


def head_box(lm, H, W):
    ids = [i for i in (0, 2, 5, 7, 8, 11, 12) if lm[i, 2] > 0.4]
    if 0 not in ids or not ({11, 12} & set(ids)):
        return None
    sh = [lm[i] for i in (11, 12) if lm[i, 2] > 0.4]
    sw = abs(sh[0][0] - sh[1][0]) if len(sh) == 2 else None
    ear = [lm[i] for i in (7, 8) if lm[i, 2] > 0.2]
    s = max(sw or 0, (abs(ear[0][0] - ear[1][0]) * 2.2 if len(ear) == 2 else 0), 0.06 * H)
    cx, cy = lm[0, 0], lm[0, 1]
    sy = min(p[1] for p in sh)
    return [int(max(0, cx - 1.0 * s)), int(max(0, cy - 1.2 * s)), int(min(W, cx + 1.0 * s)), int(min(H, max(sy, cy + 0.5 * s)))], s


files = sorted(glob.glob(os.path.join(HA.frames, 'f_*.jpg')))
files = [f for f in files if HA.first <= int(os.path.basename(f)[2:6]) <= HA.last][::HA.step]
recs = []; prev = None
for f in files:
    img = cv2.imread(f); H, W = img.shape[:2]
    m, _ = person_mask(img); p = pose(img)
    r = dict(file=os.path.basename(f))
    if p is None:
        recs.append(r); prev = None; continue
    hb = head_box(p[0], H, W)
    if hb is None:
        recs.append(r); prev = None; continue
    (x0, y0, x1, y1), s = hb
    M = m > 128
    r['head_area'] = float(M[y0:y1, x0:x1].sum() / (s * s))
    nose = p[0][0, :2]
    if prev is not None:
        dx, dy = (nose - prev['nose']).round().astype(int)
        A_ = prev['M'][max(0, y0 - dy):max(0, y1 - dy), max(0, x0 - dx):max(0, x1 - dx)]
        B_ = M[y0:y1, x0:x1]
        h_, w_ = min(A_.shape[0], B_.shape[0]), min(A_.shape[1], B_.shape[1])
        A_, B_ = A_[:h_, :w_], B_[:h_, :w_]
        u = (A_ | B_).sum()
        r['change'] = float(1 - (A_ & B_).sum() / u) if u else None
        # local flicker: the worst 1/6 x 1/6 tile of the head box (a strand vanishing under the chin is small)
        th, tw = max(1, h_ // 6), max(1, w_ // 6); worst = 0.0
        for yy in range(0, h_ - th + 1, th):
            for xx in range(0, w_ - tw + 1, tw):
                a_, b_ = A_[yy:yy + th, xx:xx + tw], B_[yy:yy + th, xx:xx + tw]
                uu = (a_ | b_).sum()
                if uu > 0.15 * th * tw:
                    worst = max(worst, float((a_ ^ b_).sum() / uu))
        r['local_change'] = worst
        if HA.debug and r['change'] is not None and r['change'] > 0.12:
            os.makedirs(HA.debug, exist_ok=True)
            v = img[y0:y1, x0:x1].copy(); v[:h_, :w_][A_ & ~B_] = (0, 0, 255); v[:h_, :w_][B_ & ~A_] = (0, 255, 0)
            cv2.imwrite(os.path.join(HA.debug, r['file']), v)
    prev = dict(nose=nose, M=M)
    recs.append(r)
    print(r, file=sys.stderr, flush=True)
a = np.array([r.get('head_area', np.nan) for r in recs])
for i, r in enumerate(recs):
    nb = a[max(0, i - 3):i + 4]; nb = nb[~np.isnan(nb)]
    if 'head_area' in r and len(nb) >= 4:
        r['area_jump'] = float(abs(r['head_area'] - np.median(nb)) / np.median(nb))
ch = [r['change'] for r in recs if r.get('change') is not None]
aj = [r['area_jump'] for r in recs if r.get('area_jump') is not None]
lc = [r['local_change'] for r in recs if r.get('local_change') is not None]
summ = dict(local_change_median=round(float(np.median(lc)), 3) if lc else None, local_change_p90=round(float(np.percentile(lc, 90)), 3) if lc else None,
            local_change_max=round(float(np.max(lc)), 3) if lc else None,
            worst_local=[r['file'] for r in sorted([r for r in recs if r.get('local_change') is not None], key=lambda r: -r['local_change'])[:5]],
            n=len(ch), dt_s=HA.step / HA.fps,
            change_median=round(float(np.median(ch)), 3) if ch else None, change_p90=round(float(np.percentile(ch, 90)), 3) if ch else None,
            change_max=round(float(np.max(ch)), 3) if ch else None,
            area_jump_median=round(float(np.median(aj)), 3) if aj else None, area_jump_p90=round(float(np.percentile(aj, 90)), 3) if aj else None,
            worst_frames=[r['file'] for r in sorted([r for r in recs if r.get('change') is not None], key=lambda r: -r['change'])[:5]])
json.dump(dict(name=HA.name or os.path.basename(os.path.normpath(HA.frames)), summary=summ, frames=recs), open(HA.out, 'w'), indent=1)
print(json.dumps(summ))
