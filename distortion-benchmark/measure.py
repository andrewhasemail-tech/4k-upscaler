#!/usr/bin/env python3
"""Distortion benchmark: three measurements that run the same way on any clip.

All pixel numbers are reported in "4K pixels": the frame is treated as if its
long side were 3840 px, so a 720p clip and a 4K clip are on the same scale.

1. shape_px   - 3D consistency. Features are matched between frames ~0.5 s
                apart; a single rigid scene seen by a moving camera must obey
                one epipolar geometry (fundamental matrix). We report the
                median distance (Sampson) of matched points from that geometry.
                Real rigid footage: well under 1 px. Warping/boiling: more.
2. bend_px    - Straight lines stay straight. Long straight edges are found in
                frame A, followed into frame B (~0.5 s later) with optical flow
                and snapped to the edge there, then a straight line is fitted.
                We report the RMS distance of the edge from straight.
3. edge_px    - Fine detail. Width (10%..90% rise) of strong edges measured at
                4K. A crisp 4K edge is ~2 px; a 1080p frame upscaled to 4K is
                ~4 px; a soft stretched texture is 6+ px. Reported per frame,
                so the change across the move ("detail loss") is visible.

Usage: measure.py NAME PATH [--fps F] [--max-frames N] [--gap-s 0.5] [--out out.json]
PATH is a video file or a folder of photos taken in sequence (gap = 1 photo).
"""
import argparse, glob, json, os, sys
import cv2
import numpy as np

LONG = 3840


def load_frames(path, max_frames, fps_override=None, gap_s=0.5, start_s=0.0, dur_s=None):
    """Return list of BGR frames at 4K long-side, the gap (in returned frames)
    to use for pair measurements, and the time step between returned frames."""
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, '*'))
                       if f.lower().endswith(('.jpg', '.jpeg', '.png')))[:max_frames]
        frames = [cv2.imread(f) for f in files]
        return [to4k(f) for f in frames], 1, 1.0
    cap = cv2.VideoCapture(path)
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 24
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(round(start_s * fps))
    last = n if dur_s is None else min(n, first + int(round(dur_s * fps)))
    span = last - first
    # sample step so that we keep <= max_frames, and gap ~ gap_s seconds
    step = max(1, int(np.ceil(span / max_frames)))
    gap_frames = max(1, int(round(gap_s * fps)))
    step = min(step, gap_frames)
    gap = max(1, int(round(gap_frames / step)))
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    i = first
    while i < last:
        ok, f = cap.read()
        if not ok:
            break
        if (i - first) % step == 0:
            frames.append(to4k(f))
        i += 1
    return frames, gap, step / fps


def to4k(f):
    h, w = f.shape[:2]
    s = LONG / max(h, w)
    if abs(s - 1) < 1e-3:
        return f
    return cv2.resize(f, (int(round(w * s)), int(round(h * s))),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


def gray_small(f, long=1920):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    s = long / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


# ---------------------------------------------------------------- 1. shape
_sift = cv2.SIFT_create(nfeatures=6000)


def sampson(F, p1, p2):
    x1 = np.c_[p1, np.ones(len(p1))]
    x2 = np.c_[p2, np.ones(len(p2))]
    Fx1 = x1 @ F.T
    Ftx2 = x2 @ F
    num = np.sum(x2 * Fx1, 1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def shape_error(fa, fb, want=False):
    ga, s = gray_small(fa)
    gb, _ = gray_small(fb)
    ka, da = _sift.detectAndCompute(ga, None)
    kb, db = _sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 50 or len(kb) < 50:
        return None
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 40:
        return None
    p1 = np.float64([ka[g.queryIdx].pt for g in good])
    p2 = np.float64([kb[g.trainIdx].pt for g in good])
    motion = np.median(np.linalg.norm(p1 - p2, axis=1)) / s
    F, inl = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 2.0, 0.999, 5000)
    if F is None or F.shape != (3, 3):
        return None
    inl = inl.ravel().astype(bool)
    # refit on inliers (least squares) so the error is not set by RANSAC
    F2, _ = cv2.findFundamentalMat(p1[inl], p2[inl], cv2.FM_8POINT)
    if F2 is not None and F2.shape == (3, 3):
        F = F2
    d = sampson(F, p1[inl], p2[inl]) / s  # to 4K px
    if want:
        return p1[inl] / s, d
    return dict(median=float(np.median(d)), p90=float(np.percentile(d, 90)),
                inlier_frac=float(inl.mean()), n=int(inl.sum()), motion_px=float(motion))


# ---------------------------------------------------------------- 2. bend
_lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
_dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def edge_snap(g, pts, normal, r=4):
    """Move each point along the normal to the gradient-magnitude peak."""
    offs = np.linspace(-r, r, 4 * r + 1)
    xs = pts[:, 0:1] + offs[None] * normal[0]
    ys = pts[:, 1:2] + offs[None] * normal[1]
    prof = cv2.remap(g, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
    grad = np.abs(np.gradient(prof, axis=1))
    k = np.argmax(grad, 1)
    ok = (k > 0) & (k < len(offs) - 1)
    kk = np.clip(k, 1, len(offs) - 2)
    a = grad[np.arange(len(k)), kk - 1]; b = grad[np.arange(len(k)), kk]; c = grad[np.arange(len(k)), kk + 1]
    sub = 0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) < 1e-9, 1e-9, a - 2 * b + c)
    o = offs[kk] + np.clip(sub, -1, 1) * (offs[1] - offs[0])
    strength = b
    return pts + o[:, None] * normal[None], ok, strength


def bend_error(fa, fb, want=False):
    ga, s = gray_small(fa)
    gb, _ = gray_small(fb)
    flow = _dis.calc(ga, gb, None)
    back = _dis.calc(gb, ga, None)
    segs = _lsd.detect(ga)[0]
    if segs is None:
        return None
    segs = segs.reshape(-1, 4)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    segs = segs[L > 0.06 * max(ga.shape)]
    gbf = cv2.GaussianBlur(gb.astype(np.float32), (0, 0), 0.8)
    h, w = ga.shape
    res = []
    for x1, y1, x2, y2 in segs:
        t = np.linspace(0.1, 0.9, 17)
        p = np.c_[x1 + t * (x2 - x1), y1 + t * (y2 - y1)]
        xi = np.clip(p[:, 0].round().astype(int), 0, w - 1)
        yi = np.clip(p[:, 1].round().astype(int), 0, h - 1)
        q = p + flow[yi, xi]
        # forward-backward check: drop points that do not track reliably
        qi = np.clip(q.round().astype(int), [0, 0], [w - 1, h - 1])
        fb = np.linalg.norm(q + back[qi[:, 1], qi[:, 0]] - p, axis=1)
        if (fb < 1.0).mean() < 0.8 or np.any((q < 5) | (q > [w - 6, h - 6])):
            continue
        d = q[-1] - q[0]
        if np.linalg.norm(d) < 0.04 * max(w, h):
            continue
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        qs, ok, st = edge_snap(gbf, q, n)
        if ok.mean() < 0.9 or np.median(st) < 6:
            continue
        qs = qs[ok]
        c = qs.mean(0)
        _, _, vt = np.linalg.svd(qs - c)
        r = (qs - c) @ vt[1]
        res.append(np.sqrt(np.mean(r ** 2)) / s)
        if isinstance(want, list):
            want.append((qs / s, c / s, vt[0], vt[1], r / s, res[-1]))
    if isinstance(want, list):
        return want
    if len(res) < 5:
        return None
    res = np.array(res)
    return dict(median=float(np.median(res)), p90=float(np.percentile(res, 90)), n=len(res))


# ---------------------------------------------------------------- 3. edge
def edge_width(f, nsamp=3000, rng=np.random.default_rng(0)):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    # strong, isolated step edges: Canny on a downsampled copy keeps big edges
    e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.0).astype(np.uint8), 60, 140)
    ys, xs = np.nonzero(e)
    m = (xs > 20) & (xs < g.shape[1] - 21) & (ys > 20) & (ys < g.shape[0] - 21)
    ys, xs = ys[m], xs[m]
    if len(xs) < 100:
        return None
    sel = rng.choice(len(xs), min(nsamp, len(xs)), replace=False)
    ys, xs = ys[sel], xs[sel]
    nx = gx[ys, xs] / (mag[ys, xs] + 1e-6)
    ny = gy[ys, xs] / (mag[ys, xs] + 1e-6)
    offs = np.linspace(-12, 12, 97)
    px = (xs[:, None] + offs[None] * nx[:, None]).astype(np.float32)
    py = (ys[:, None] + offs[None] * ny[:, None]).astype(np.float32)
    prof = cv2.remap(g, px, py, cv2.INTER_LINEAR)
    lo = prof[:, :12].mean(1); hi = prof[:, -12:].mean(1)
    amp = hi - lo
    keep = amp > 40  # clear step of at least 40 grey levels
    prof, lo, amp = prof[keep], lo[keep], amp[keep]
    if len(prof) < 50:
        return None
    nrm = (prof - lo[:, None]) / amp[:, None]
    # require roughly monotonic step (reject lines/texture, keep edges)
    mono = np.mean(np.diff(nrm, axis=1) >= -0.02, 1) > 0.85
    nrm = nrm[mono]
    if len(nrm) < 50:
        return None
    def cross(level):
        idx = np.argmax(nrm >= level, 1)
        idx = np.clip(idx, 1, nrm.shape[1] - 1)
        a = nrm[np.arange(len(idx)), idx - 1]; b = nrm[np.arange(len(idx)), idx]
        fr = (level - a) / np.maximum(b - a, 1e-6)
        return offs[idx - 1] + fr * (offs[1] - offs[0])
    wdt = cross(0.9) - cross(0.1)
    wdt = wdt[(wdt > 0.3) & (wdt < 20)]
    if len(wdt) < 50:
        return None
    # 25th percentile: the crispest quarter of edges shows what the frame can
    # resolve (many real edges are legitimately soft: depth of field, shading)
    return dict(p25=float(np.percentile(wdt, 25)), median=float(np.median(wdt)), n=int(len(wdt)))


def summarise(name, frames, gap, dt, src):
    per = []
    n = len(frames)
    pairs = list(range(0, n - gap, max(1, (n - gap) // 25)))
    shape = [shape_error(frames[i], frames[i + gap]) for i in pairs]
    bend = [bend_error(frames[i], frames[i + gap]) for i in pairs]
    estep = max(1, n // 25)
    edges = [(i, edge_width(frames[i])) for i in range(0, n, estep)]
    sh = [x for x in shape if x]; be = [x for x in bend if x]; ed = [(i, x) for i, x in edges if x]
    ew = np.array([x['p25'] for _, x in ed]) if ed else np.array([np.nan])
    out = dict(
        name=name, source=src, frames=n, gap_frames=gap, dt_s=dt,
        shape_px=float(np.median([x['median'] for x in sh])) if sh else None,
        shape_p90_px=float(np.median([x['p90'] for x in sh])) if sh else None,
        shape_inliers=float(np.median([x['inlier_frac'] for x in sh])) if sh else None,
        motion_px=float(np.median([x['motion_px'] for x in sh])) if sh else None,
        bend_px=float(np.median([x['median'] for x in be])) if be else None,
        bend_p90_px=float(np.median([x['p90'] for x in be])) if be else None,
        lines=int(np.sum([x['n'] for x in be])) if be else 0,
        edge_px_best=float(np.nanmin(ew)), edge_px_median=float(np.nanmedian(ew)),
        edge_px_worst=float(np.nanmax(ew)),
        per_pair=[dict(i=i, shape=s_, bend=b_) for i, s_, b_ in zip(pairs, shape, bend)],
        per_frame_edge=[dict(i=i, t=i * dt, **x) for i, x in ed],
    )
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('path')
    ap.add_argument('--fps', type=float); ap.add_argument('--max-frames', type=int, default=60)
    ap.add_argument('--gap-s', type=float, default=0.5)
    ap.add_argument('--start-s', type=float, default=0.0); ap.add_argument('--dur-s', type=float)
    ap.add_argument('--out')
    a = ap.parse_args()
    fr, gap, dt = load_frames(a.path, a.max_frames, a.fps, a.gap_s, a.start_s, a.dur_s)
    r = summarise(a.name, fr, gap, dt, a.path)
    out = a.out or f'results/{a.name}.json'
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    json.dump(r, open(out, 'w'), indent=1)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                      if k not in ('per_pair', 'per_frame_edge')}))


# ---------------------------------------------------------------- 4. texture detail
def detail_share(f, tile=128):
    """Share of fine texture that lives at true-4K scale.
    E2 = energy lost by a round trip through 1920 px (detail finer than 1080p)
    E4 = energy lost by a round trip through 960 px  (detail finer than 540p)
    share = E2 / E4 over textured tiles. A 1080p picture shown at 4K has ~0."""
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    b1 = cv2.GaussianBlur(g, (0, 0), 1.0)
    b3 = cv2.GaussianBlur(g, (0, 0), 3.0)
    e2 = (g - b1) ** 2   # finest band: only true 4K-level detail lives here
    e4 = (b1 - b3) ** 2  # coarser band: detail a 1080p picture also has
    th, tw = H // tile, W // tile
    E2 = e2[:th * tile, :tw * tile].reshape(th, tile, tw, tile).mean((1, 3))
    E4 = e4[:th * tile, :tw * tile].reshape(th, tile, tw, tile).mean((1, 3))
    tex = E4 > 4.0  # tile has visible texture (not flat sky or wall)
    if tex.sum() < 8:
        return None
    r = E2[tex] / E4[tex]
    return dict(share=float(np.median(r)), tiles=int(tex.sum()), map=(E2 / np.maximum(E4, 1e-6)) * tex)
