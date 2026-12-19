"""
Fallback for shots whose camera does not travel: locked-off, pan, tilt or zoom.

Structure from motion needs the camera to move through space (parallax). When it
doesn't, the background in every frame is related to the first frame by a
homography, which for a camera turning and zooming on the spot decomposes into a
rotation and a focal length:  H ~ K_i R_i K_0^-1.

Returns, per frame, the camera rotation (camera-to-world, OpenCV axes: x right,
y down, z forward, world = frame-1 camera) and focal length in pixels.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def _features(sift, img, mask):
    return sift.detectAndCompute(img, mask)


def _match(d0, d1, ratio=0.75):
    if d0 is None or d1 is None or len(d0) < 2 or len(d1) < 2:
        return []
    m = cv2.BFMatcher().knnMatch(d0, d1, k=2)
    return [a for a, *b in m if b and a.distance < ratio * b[0].distance]


def solve_ptz(frames_dir: Path, names: list[str], mask_dir: Path | None, f0: float,
              min_inliers: int = 40, log=print):
    sift = cv2.SIFT_create(4000)
    first = cv2.imread(str(frames_dir / names[0]), cv2.IMREAD_GRAYSCALE)
    h, w = first.shape
    T = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1.0]])
    Ti = np.linalg.inv(T)
    feats = []
    for n in names:
        img = cv2.imread(str(frames_dir / n), cv2.IMREAD_GRAYSCALE)
        m = None
        if mask_dir is not None and (mask_dir / f"{n}.png").exists():
            m = cv2.imread(str(mask_dir / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        feats.append(_features(sift, img, m))

    # Homography of every frame to frame 0. Each frame is matched to the most
    # recent good keyframe (less drift than chaining every pair).
    H0 = [np.eye(3)] + [None] * (len(names) - 1)
    resid = [0.0] + [None] * (len(names) - 1)
    inl_n = [len(feats[0][0])] + [0] * (len(names) - 1)
    key = 0
    for i in range(1, len(names)):
        best = None
        for ref in dict.fromkeys([key, i - 1]):
            if H0[ref] is None:
                continue
            k0, d0 = feats[ref]
            k1, d1 = feats[i]
            g = _match(d0, d1)
            if len(g) < min_inliers:
                continue
            p0 = np.float32([k0[a.queryIdx].pt for a in g])
            p1 = np.float32([k1[a.trainIdx].pt for a in g])
            H, ms = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
            if H is None or ms.sum() < min_inliers:
                continue
            e = np.linalg.norm(cv2.perspectiveTransform(p0[None], H)[0] - p1, axis=1)[ms.ravel() > 0]
            cand = (int(ms.sum()), H @ H0[ref], float(np.median(e)), ref)
            if best is None or cand[0] > best[0]:
                best = cand
        if best is None:
            continue
        inl_n[i], H0[i], resid[i], ref = best
        # move the keyframe on when overlap with it gets weak
        if ref == key and inl_n[i] < 0.5 * inl_n[key]:
            key = i
        elif ref != key:
            key = i

    Ks = np.diag([f0, f0, 1.0])
    out = []
    for i, H in enumerate(H0):
        if H is None:
            out.append(None)
            continue
        Hc = Ti @ H @ T                       # centred pixel coordinates
        B = Hc @ Ks                           # ~ diag(f_i, f_i, 1) R_i
        s3 = np.linalg.norm(B[2])
        fi = (np.linalg.norm(B[0]) + np.linalg.norm(B[1])) / (2 * s3)
        R = np.diag([1 / fi, 1 / fi, 1.0]) @ B / s3
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R = -R
        out.append({"R_c2w": R.T, "focal_px": float(fi), "inliers": inl_n[i],
                    "residual_px": resid[i]})
    ok = sum(o is not None for o in out)
    log(f"fixed-position solve: {ok} of {len(names)} frames matched to the background")
    return out, (w, h)


def rotation_spread_deg(Rs):
    z = np.array([R[:, 2] for R in Rs])
    return float(math.degrees(math.acos(np.clip((z @ z.T).min(), -1, 1))))


def homography_consistency(frames_dir: Path, names: list[str], mask_dir: Path | None,
                           samples: int = 6):
    """How well a single homography to frame 1 explains the background in frames
    spread across the clip. A camera that travels produces parallax, which a
    homography cannot fit. Returns (lowest inlier ratio, highest median residual px,
    frames compared); (0, inf, 0) when nothing could be compared."""
    sift = cv2.SIFT_create(4000)

    def feat(n):
        img = cv2.imread(str(frames_dir / n), cv2.IMREAD_GRAYSCALE)
        m = None
        if mask_dir is not None and (mask_dir / f"{n}.png").exists():
            m = cv2.imread(str(mask_dir / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
        return sift.detectAndCompute(img, m)

    k0, d0 = feat(names[0])
    ratios, resids = [], []
    for i in np.linspace(0, len(names) - 1, samples + 1).astype(int)[1:]:
        k1, d1 = feat(names[i])
        g = _match(d0, d1)
        if len(g) < 60:
            continue
        p0 = np.float32([k0[a.queryIdx].pt for a in g])
        p1 = np.float32([k1[a.trainIdx].pt for a in g])
        H, ms = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
        if H is None:
            continue
        ok = ms.ravel() > 0
        e = np.linalg.norm(cv2.perspectiveTransform(p0[None], H)[0] - p1, axis=1)[ok]
        ratios.append(float(ok.mean()))
        resids.append(float(np.median(e)))
    if not ratios:
        return 0.0, float("inf"), 0
    return min(ratios), max(resids), len(ratios)
