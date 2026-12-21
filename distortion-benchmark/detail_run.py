import sys, json, glob, os, cv2, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import measure as M
P='/mnt/project-files/upscale4k'; D='/home/user/dl/pexels'
clips = {f'real_{i}': (f'{D}/{i}.mp4', 1, 6) for i in ['19120224','8263308','19120253','5732002','7578540','7578547','7578552','19228172','19227399','16641601','10135236','15887293']}
clips.update({
 'ours_house_orbit': (f'{P}/house-3d/house_orbit_4k.mp4', 0, None),
 'ours_house_pushin': (f'{P}/house-3d/house_pushin_4k.mp4', 0, None),
 'ours_house_pushin_two_stills': (f'{P}/house-3d/house_pushin_two_stills_4k.mp4', 0, None),
 'ours_bedroom_v1': (f'{P}/bedroom-3d/bedroom_flythrough_1080p.mp4', 0, 6),
 'ours_bedroom_v2': (f'{P}/bedroom-3d/bedroom_flythrough_v2_modelled_bed.mp4', 0, 6),
 'ours_bedroom_v3_sam3d': (f'{P}/bedroom-3d/sam3d/bedroom_flythrough_v3_3d_furniture.mp4', 0, 6),
 'seedance_kitchen': (f'{P}/facerefine/src/head_turn_test2.mp4', 0, 6),
 'seedance_zoom': (f'{P}/zoomtest/zoom_test_original.mp4', 0, 6),
 'seedance_zoom_upscaled': (f'{P}/zoomtest/zoom_test_4k_v2.mp4', 0, 6),
})
for name, (path, st, du) in clips.items():
    fr, gap, dt = M.load_frames(path, 30, None, 0.5, st, du)
    v = []
    for i, f in enumerate(fr):
        d = M.detail_share(f)
        if d: v.append((i * dt, d['share']))
    r = json.load(open(f'results/{name}.json'))
    t = np.array([x[0] for x in v]); s = np.array([x[1] for x in v])
    r['detail_series'] = v
    r['detail'] = float(np.median(s)); r['detail_start'] = float(np.median(s[:3])); r['detail_end'] = float(np.median(s[-3:]))
    r['detail_min'] = float(s.min())
    r['detail_slope_per_s'] = float(np.polyfit(t, s / np.median(s[:3]), 1)[0]) if len(t) > 3 else None
    json.dump(r, open(f'results/{name}.json', 'w'), indent=1)
    print(f"{name:30s} detail {r['detail']:.3f} start {r['detail_start']:.3f} end {r['detail_end']:.3f} min {r['detail_min']:.3f} slope/s {r['detail_slope_per_s']:+.3f}")
