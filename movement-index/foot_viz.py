"""Draw foot crops with the measured sole line and the shadow profile under it.
Usage: python foot_viz.py DESC_JSON FRAME_DIR OUT_JPG [--max 8] [--planted]
"""
import argparse, json, os
import numpy as np, cv2


def foot_tile(img, ft, h=300, label=''):
    U = ft['unit_px']; a, b = ft['x0'], ft['x1']
    H, W = img.shape[:2]
    y0, y1 = max(0, int(ft['sole_y_min'] - 0.8 * U)), min(H, int(ft['sole_y_max'] + 1.2 * U))
    x0, x1 = max(0, int(a - 0.8 * U)), min(W, int(b + 0.8 * U))
    c = img[y0:y1, x0:x1].copy()
    s = h / max(1, c.shape[0])
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), h))
    cv2.line(c, (int((a - x0) * s), int((ft['sole_y'] - y0) * s)), (int((b - x0) * s), int((ft['sole_y'] - y0) * s)), (0, 255, 0), 1)
    # profile plot: darkening (x) vs distance below sole (y), on the right
    pw = 140
    plot = np.full((h, pw, 3), 255, np.uint8)
    dn, D = ft['profile_feet'], ft['profile_dark']
    pts = [(int(10 + max(-0.2, min(1, d)) * (pw - 20) / 1.0), int((ft['sole_y'] - y0) * s + f * U * s))
           for f, d in zip(dn, D) if d is not None]
    cv2.line(plot, (10, 0), (10, h), (200, 200, 200), 1)
    for p, q in zip(pts[:-1], pts[1:]):
        cv2.line(plot, p, q, (0, 0, 200), 2)
    cv2.line(plot, (0, int((ft['sole_y'] - y0) * s)), (pw, int((ft['sole_y'] - y0) * s)), (0, 160, 0), 1)
    t = np.hstack([c, plot])
    for k, line in enumerate([label, f"contact {ft['contact_dark']:.2f} peak {ft['peak_dark']:.2f}",
                              f"peak at {ft['peak_at_feet']:.2f} ft  gap {ft['gap']:.2f}"]):
        cv2.putText(t, line, (5, 18 + 18 * k), 0, 0.5, (0, 0, 0), 3); cv2.putText(t, line, (5, 18 + 18 * k), 0, 0.5, (255, 255, 255), 1)
    return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('desc'); ap.add_argument('frames'); ap.add_argument('out')
    ap.add_argument('--max', type=int, default=8); ap.add_argument('--planted', action='store_true')
    A = ap.parse_args()
    d = json.load(open(A.desc))
    items = [(f, ft) for f in d['frames'] for ft in f['feet'] if (ft.get('planted') or not A.planted)]
    items = [items[i] for i in np.linspace(0, len(items) - 1, min(A.max, len(items))).astype(int)] if items else []
    tiles = [foot_tile(cv2.imread(os.path.join(A.frames, f['file'])), ft, label=f"{d['name']} {f['file']}") for f, ft in items]
    if tiles:
        rows = []
        for i in range(0, len(tiles), 4):
            r = tiles[i:i + 4]; wmax = 4 * max(t.shape[1] for t in tiles)
            r = np.hstack(r); r = np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0)), constant_values=255)
            rows.append(r)
        cv2.imwrite(A.out, np.vstack(rows))
