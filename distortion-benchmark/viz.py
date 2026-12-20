#!/usr/bin/env python3
"""Pictures that explain each measurement for one clip at one moment.
viz.py OUTPREFIX PATH TIME_S GAP_S [LABEL]"""
import sys, cv2, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure as M

GREEN, AMBER, RED = (80, 200, 60), (0, 170, 255), (40, 40, 230)


def col(v, a, b):
    return GREEN if v <= a else AMBER if v <= b else RED


def grab(path, t, gap_s):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, a = cap.read()
    for _ in range(max(1, int(round(gap_s * fps))) - 1):
        cap.read()
    ok2, b = cap.read()
    return M.to4k(a), M.to4k(b)


def label(img, text, sub=None):
    h = 64 if sub else 44
    bar = np.full((h, img.shape[1], 3), 25, np.uint8)
    cv2.putText(bar, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def shape_panel(a, b, W=1280):
    p, d = M.shape_error(a, b, want=True)
    s = W / max(a.shape[:2])
    im = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    im = (im * 0.55).astype(np.uint8)
    for (x, y), e in sorted(zip(p, d), key=lambda z: z[1]):
        cv2.circle(im, (int(x * s), int(y * s)), 3, col(e, 0.5, 1.5), -1, cv2.LINE_AA)
    return im, float(np.median(d))


def bend_panel(a, b, W=1280, exaggerate=15):
    lines = M.bend_error(a, b, want=[])
    s = W / max(b.shape[:2])
    im = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    im = (im * 0.55).astype(np.uint8)
    vals = []
    for qs, c, u, n, r, rms in sorted(lines, key=lambda z: z[-1]):
        t = (qs - c) @ u
        # straight fitted line, and the tracked edge with its sideways error x25
        p0 = c + t.min() * u; p1 = c + t.max() * u
        cv2.line(im, tuple(int(v) for v in p0 * s), tuple(int(v) for v in p1 * s), (255, 255, 255), 1, cv2.LINE_AA)
        pts = c + t[:, None] * u + (r * exaggerate)[:, None] * n
        cv2.polylines(im, [np.int32(pts * s)], False, col(rms, 0.5, 1.5), 2, cv2.LINE_AA)
        vals.append(rms)
    return im, float(np.median(vals)) if vals else float('nan')


def edge_crop(a, size=(240, 150), zoom=3):
    """Crop at 4K 1:1 around the strongest clean step edge near the centre."""
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    mag = cv2.GaussianBlur(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 6)
    m = np.zeros_like(mag); m[H // 5:4 * H // 5, W // 5:4 * W // 5] = 1
    y, x = np.unravel_index(np.argmax(mag * m), mag.shape)
    cw, ch = size
    x0 = int(np.clip(x - cw // 2, 0, W - cw)); y0 = int(np.clip(y - ch // 2, 0, H - ch))
    c = a[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)


if __name__ == '__main__':
    out, path, t, gap = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    a, b = grab(path, t, gap)
    sp, sv = shape_panel(a, b)
    bp, bv = bend_panel(a, b)
    ew = M.edge_width(a)
    cv2.imwrite(out + '_shape.jpg', sp)
    cv2.imwrite(out + '_bend.jpg', bp)
    cv2.imwrite(out + '_edge.jpg', edge_crop(a))
    print(out, 'shape', round(sv, 3), 'bend', round(bv, 3), 'edge', round(ew['p25'], 2) if ew else None)
