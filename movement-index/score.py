"""Build the reference index and score a generated clip against the real footage that matches it.

  python score.py index DESC_DIR INDEX_JSON                      # merge describe.py outputs + sources.json
  python score.py score INDEX_JSON TARGET_DESC OUT_DIR --frames-root ROOT [--target-frames DIR]

Matching: every target frame with a measurable foot is matched to reference frames by how the person is shown
(facing angle to the camera, camera pitch, camera height in foot lengths, stride / foot phase, framing) and how
the scene is lit (soft vs hard light). Shadows are then scored against the matched real feet only.
"""
import argparse, json, os, glob
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = {  # metric: (what it means, tolerance floor)
    'contact_dark': ('how much darker the floor is right at the sole (0-8% of a foot length below it)', 0.05),
    'peak_dark': ('darkest point of the shadow within one foot length below the sole', 0.06),
    'peak_at_feet': ('distance below the sole where the shadow is darkest, in foot lengths', 0.06),
    'gap': ('extra darkness further down than at the sole: a shadow detached from the foot', 0.04),
    'reach_feet': ('how far below the sole the shadow fades to half strength, in foot lengths', 0.08),
}


def frame_key(fr, clip):
    b = fr.get('body') or {}
    cam = clip['summary'].get('camera') or {}
    return dict(facing=b.get('facing_deg', clip['summary'].get('facing_deg_median')),
                pitch=cam.get('pitch_down_deg'), cam_h=cam.get('height_in_foot_lengths'),
                stride=b.get('stride'), framing=b.get('framing', clip['summary'].get('framing')),
                light=clip.get('scene') or (clip.get('source_info') or {}).get('lighting') or clip['summary'].get('lighting'))


def build_index(desc_dir, out):
    src = json.load(open(os.path.join(HERE, 'sources.json')))
    clips = []
    for f in sorted(glob.glob(os.path.join(desc_dir, '*.json'))):
        d = json.load(open(f))
        if not d['name'].startswith('pexels_') and d['name'] not in src:
            continue
        d['source'] = src.get(d['name'])
        d['desc_file'] = os.path.basename(f)
        clips.append(d)
    idx = dict(clips=[dict(id=c['name'], kind='video', category='person_' + (c['summary'].get('action') or 'unknown').split(' ')[0],
                           scene=(c['source'] or {}).get('lighting'), licence=(c['source'] or {}).get('licence'),
                           name=c['name'], source=(c['source'] or {}).get('source'), source_info=c['source'], summary=c['summary'], n_frames=c['n_frames'],
                           tags=tags(c), frames=c['frames']) for c in clips])
    json.dump(idx, open(out, 'w'), indent=1)
    for c in idx['clips']:
        print(c['name'], '|', ', '.join(c['tags']))


def tags(c):
    s = c['summary']; t = [s.get('action') or '?']
    if s.get('framing'): t.append(s['framing'])
    fd = s.get('facing_deg_median')
    if fd is not None:
        a = abs(fd); t.append('facing camera' if a < 35 else 'back to camera' if a > 145 else 'three-quarter front' if a < 70
                              else 'three-quarter back' if a > 110 else 'side on')
    cam = s.get('camera') or {}
    if cam.get('height_in_foot_lengths') is not None:
        h = cam['height_in_foot_lengths']
        t.append('camera at floor level' if h < 1 else 'camera low (knee)' if h < 3 else 'camera at hip/chest' if h < 7 else 'camera high')
    if cam.get('pitch_down_deg') is not None:
        p = cam['pitch_down_deg']; t.append('camera tilted down' if p > 8 else 'camera tilted up' if p < -8 else 'camera level')
    if s.get('lighting'): t.append(s['lighting'])
    return t


def dist(a, b):
    d = 0.0; n = 0
    if a['facing'] is not None and b['facing'] is not None:
        x = abs((a['facing'] - b['facing'] + 180) % 360 - 180); d += (x / 60) ** 2; n += 1
    else:
        d += 0.5
    if a['pitch'] is not None and b['pitch'] is not None:
        d += ((a['pitch'] - b['pitch']) / 15) ** 2
    if a['cam_h'] is not None and b['cam_h'] is not None:
        d += (np.log((abs(a['cam_h']) + 1) / (abs(b['cam_h']) + 1)) / 0.7) ** 2
    if a['stride'] is not None and b['stride'] is not None:
        d += ((a['stride'] - b['stride']) / 0.4) ** 2
    if a['light'] and b['light'] and (('hard' in a['light']) != ('hard' in b['light'])):
        d += 100.0  # never compare soft-light shadows with hard-light ones
    return float(np.sqrt(d))


def on_a_foot(fr, ft):
    """With pose, a sole must sit at a heel/toe/ankle landmark (otherwise it is a hand, a hem, a bed edge...)."""
    b = fr.get('body')
    if not b or 'landmarks_px' not in b:
        return True
    U = ft['unit_px']
    for n in ('l_heel', 'r_heel', 'l_toe', 'r_toe', 'l_ankle', 'r_ankle'):
        x, y, v = b['landmarks_px'][n]
        if v > 0.3 and ft['x0'] - 0.5 * U <= x <= ft['x1'] + 0.5 * U and abs(y - ft['sole_y']) < 0.6 * U:
            return True
    return False


def usable(ft, min_floor=0.25):
    """A foot counts only if its contact was measured and enough floor below the sole is in frame."""
    if ft.get('contact_dark') is None or (isinstance(ft['contact_dark'], float) and np.isnan(ft['contact_dark'])):
        return False
    seen = [f for f, d in zip(ft['profile_feet'], ft['profile_dark']) if d is not None]
    return bool(seen) and max(seen) >= min_floor


def score(index, target, out_dir, frames_root, target_frames, k=12):
    from foot_viz import foot_tile
    os.makedirs(out_dir, exist_ok=True)
    idx = json.load(open(index)); T = json.load(open(target))
    T.setdefault('scene', 'soft indoor daylight')  # the bedroom render is lit by window daylight
    # target lighting is unknown a priori: use the room's light (soft window daylight) if the summary says nothing
    refs = []
    for c in idx['clips']:
        for fr in c['frames']:
            for ft in fr['feet']:
                if usable(ft) and ft.get('planted') and on_a_foot(fr, ft):
                    refs.append((c, fr, ft, frame_key(fr, c)))
    per = []
    for fr in T['frames']:
        for ft in fr['feet']:
            if not usable(ft, 0.12) or not on_a_foot(fr, ft):
                continue
            key = frame_key(fr, T)
            ds = np.array([dist(key, r[3]) for r in refs])
            # at most 3 feet from any one clip, so one clip can't define the benchmark alone
            order, per_clip = [], {}
            for i in np.argsort(ds):
                c_ = refs[i][0]['name']
                if per_clip.get(c_, 0) < 3 and ds[i] < 50:
                    order.append(i); per_clip[c_] = per_clip.get(c_, 0) + 1
                if len(order) == k:
                    break
            order = np.array(order)
            m = [refs[i] for i in order]
            res = dict(frame=fr['file'], t=fr['t'], planted=ft.get('planted'), match_dist=round(float(ds[order].mean()), 2),
                       matched=[dict(clip=r[0]['name'], frame=r[1]['file'], dist=round(float(ds[i]), 2)) for r, i in zip(m, order)])
            sc = {}
            for name, (_, floor) in METRICS.items():
                vals = np.array([r[2][name] for r in m], float)
                med = float(np.median(vals)); iqr = float(np.subtract(*np.percentile(vals, [75, 25])))
                tol = max(floor, iqr)
                v = float(ft[name])
                sc[name] = dict(maria=round(v, 3), real_median=round(med, 3), real_iqr=round(iqr, 3),
                                score=round(100 * float(np.exp(-abs(v - med) / tol / 2)), 1))
            res['metrics'] = sc
            res['score'] = round(float(np.mean([s['score'] for s in sc.values()])), 1)
            res['_ft'] = ft; res['_best'] = m[0]
            per.append(res)
    if not per:
        print('no measurable feet in target'); return
    agg = {}
    for name, (desc, _) in METRICS.items():
        agg[name] = dict(meaning=desc, maria_median=round(float(np.median([p['metrics'][name]['maria'] for p in per])), 3),
                         real_median=round(float(np.median([p['metrics'][name]['real_median'] for p in per])), 3),
                         score=round(float(np.mean([p['metrics'][name]['score'] for p in per])), 1))
    total = round(float(np.mean([p['score'] for p in per])), 1)
    clips_used = {}
    for p in per:
        for mm in p['matched']:
            clips_used[mm['clip']] = clips_used.get(mm['clip'], 0) + 1
    report = dict(target=T['name'], foot_shadow_score=total, n_feet_scored=len(per), metrics=agg,
                  matched_clips=dict(sorted(clips_used.items(), key=lambda x: -x[1])),
                  target_summary=T['summary'],
                  per_foot=[{k_: v for k_, v in p.items() if not k_.startswith('_')} for p in per])
    json.dump(report, open(os.path.join(out_dir, 'foot_shadow_score.json'), 'w'), indent=1)
    # side by side: worst-scoring target feet next to their closest real foot
    tiles = []
    for p in sorted(per, key=lambda p: p['score'])[:6]:
        a = foot_tile(cv2.imread(os.path.join(target_frames, p['frame'])), p['_ft'], label=f"{T['name']} {p['frame']}  score {p['score']:.0f}")
        c, fr, ft, _ = p['_best']
        b = foot_tile(cv2.imread(os.path.join(frames_root, c['name'].replace('pexels_', ''), fr['file'])), ft, label=f"REAL {c['name']} {fr['file']}")
        w = 1000
        row = np.hstack([cv2.resize(a, (w // 2, 300)) if a.shape[1] > w // 2 else np.pad(a, ((0, 0), (0, w // 2 - a.shape[1]), (0, 0)), constant_values=255),
                         cv2.resize(b, (w // 2, 300)) if b.shape[1] > w // 2 else np.pad(b, ((0, 0), (0, w // 2 - b.shape[1]), (0, 0)), constant_values=255)])
        tiles.append(row)
    cv2.imwrite(os.path.join(out_dir, 'maria_vs_real_feet.jpg'), np.vstack(tiles))
    print(json.dumps({k_: v for k_, v in report.items() if k_ != 'per_foot'}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('a'); ap.add_argument('b'); ap.add_argument('c', nargs='?')
    ap.add_argument('--frames-root', default='/tmp/ref/frames'); ap.add_argument('--target-frames')
    A = ap.parse_args()
    if A.cmd == 'index':
        build_index(A.a, A.b)
    else:
        score(A.a, A.b, A.c, A.frames_root, A.target_frames)
