"""
Estimate the lens (focal length) of a clip from straight lines in the picture.

Man-made scenes (rooms, streets, furniture) have lines along three square-on
directions. Only the right focal length makes the lines' vanishing points
mutually perpendicular, so we try a range of focal lengths and keep the one
under which the most line segments fit a perpendicular set of directions.

This works without camera motion, which matters because a camera that only
pushes forward (common in AI clips) gives the motion solver no handle on focal
length at all. It does not work in scenes with no straight edges (forests).
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def detect_lines(img: np.ndarray, min_len_frac: float = 0.03) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(g)[0]
    if lines is None:
        return np.zeros((0, 4))
    lines = lines.reshape(-1, 4)
    L = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    lines = lines[L > min_len_frac * max(g.shape)]
    L = L[L > min_len_frac * max(g.shape)]
    order = np.argsort(-L)[:400]
    return lines[order]


def _vp_inliers(vp, mids, dirs, thr):
    # direction from each segment's midpoint towards the (homogeneous) vanishing point
    d = vp[None, :2] - mids * vp[2]
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return np.abs(d[:, 0] * dirs[:, 1] - d[:, 1] * dirs[:, 0]) < thr  # |sin(angle)|


def find_vps(lines: np.ndarray, rng, n_vp: int = 4, iters: int = 1500, thr_deg: float = 1.5,
             min_support: int = 8):
    """Sequential RANSAC for vanishing points. Returns list of (vp_h, weight, mask)."""
    p1 = np.c_[lines[:, :2], np.ones(len(lines))]
    p2 = np.c_[lines[:, 2:], np.ones(len(lines))]
    hl = np.cross(p1, p2)
    hl /= np.linalg.norm(hl[:, :2], axis=1, keepdims=True)
    mids = (lines[:, :2] + lines[:, 2:]) / 2
    dirs = lines[:, 2:] - lines[:, :2]
    L = np.linalg.norm(dirs, axis=1)
    dirs = dirs / L[:, None]
    thr = math.sin(math.radians(thr_deg))
    active = np.ones(len(lines), bool)
    out = []
    for _ in range(n_vp):
        idx = np.flatnonzero(active)
        if len(idx) < min_support:
            break
        best = (0.0, None, None)
        prob = L[idx] / L[idx].sum()
        for _ in range(iters):
            i, j = rng.choice(idx, 2, replace=False, p=prob)
            vp = np.cross(hl[i], hl[j])
            if not np.isfinite(vp).all() or np.linalg.norm(vp) < 1e-12:
                continue
            vp /= np.linalg.norm(vp)
            inl = _vp_inliers(vp, mids, dirs, thr) & active
            sc = L[inl].sum()
            if sc > best[0]:
                best = (sc, vp, inl)
        if best[1] is None or best[2].sum() < min_support:
            break
        # least-squares refine: vp = smallest singular vector of inlier lines
        A = hl[best[2]] * L[best[2], None]
        vp = np.linalg.svd(A)[2][-1]
        inl = _vp_inliers(vp, mids, dirs, thr) & active
        out.append((vp, float(L[inl].sum()), inl))
        active &= ~inl
    return out


def focal_from_vps(vps, w, h, fov_range=(15, 120)):
    """Focal from each pair of finite, orthogonal-compatible vanishing points."""
    c = np.array([w / 2, h / 2])
    fmin = w / (2 * math.tan(math.radians(fov_range[1]) / 2))
    fmax = w / (2 * math.tan(math.radians(fov_range[0]) / 2))
    cands = []
    for a in range(len(vps)):
        for b in range(a + 1, len(vps)):
            va, wa, _ = vps[a]
            vb, wb, _ = vps[b]
            if abs(va[2]) < 1e-9 or abs(vb[2]) < 1e-9:
                continue
            pa, pb = va[:2] / va[2] - c, vb[:2] / vb[2] - c
            f2 = -(pa @ pb)
            if f2 <= 0:
                continue
            f = math.sqrt(f2)
            # VPs too far out (> 8 f from centre) make the estimate unstable
            if not (fmin <= f <= fmax) or max(np.linalg.norm(pa), np.linalg.norm(pb)) > 8 * f:
                continue
            cands.append((f, min(wa, wb)))
    return cands


def estimate_focal(images: list[np.ndarray], seed: int = 0) -> dict:
    """Returns {'focal_px', 'hfov_deg', 'confidence', 'per_image': [...] }."""
    rng = np.random.default_rng(seed)
    fs, ws, per = [], [], []
    w = images[0].shape[1]
    for img in images:
        h, w = img.shape[:2]
        lines = detect_lines(img)
        if len(lines) < 20:
            continue
        vps = find_vps(lines, rng)
        cands = focal_from_vps(vps, w, h)
        if not cands:
            continue
        f, wt = max(cands, key=lambda c: c[1])
        fs.append(f)
        ws.append(wt)
        per.append(round(math.degrees(2 * math.atan(w / (2 * f))), 2))
    if not fs:
        return {"focal_px": None, "hfov_deg": None, "confidence": 0.0, "per_image": []}
    fs, ws = np.array(fs), np.array(ws)
    # weighted median, robust to the odd bad frame
    o = np.argsort(fs)
    cw = np.cumsum(ws[o]) / ws.sum()
    f = float(fs[o][np.searchsorted(cw, 0.5)])
    rel = np.abs(fs / f - 1)
    agree = float(ws[rel < 0.06].sum() / ws.sum())
    frac = len(fs) / len(images)
    conf = round(agree * min(1.0, frac * 1.25) * min(1.0, len(fs) / 4), 3)
    return {"focal_px": f, "hfov_deg": math.degrees(2 * math.atan(w / (2 * f))),
            "confidence": conf, "per_image": per,
            "frames_with_estimate": int(len(fs)), "agreement": round(agree, 3)}


if __name__ == "__main__":
    import sys
    imgs = [cv2.imread(p) for p in sys.argv[1:]]
    r = estimate_focal(imgs)
    print(r)
    if r["focal_px"]:
        print("lens at 36 mm sensor:", round(r["focal_px"] / imgs[0].shape[1] * 36, 2), "mm")
