"""Describe what a person is doing in a clip, frame by frame, so clips can be matched and scored.

For each sampled frame it records:
  body     : per-body-part state from pose (feet planted/lifted, knee bend, torso lean, arm swing, head turn),
             facing angle of the body to the camera, framing (full body / legs / feet)
  camera   : horizon row, pitch and focal from vanishing points of straight lines in the room
             (same line-segment + RANSAC method as house-3d/scripts/vp.py), and the camera's height
             on the person (where the horizon crosses her body)
  feet     : for each foot touching the bottom of the person mask: the shadow profile straight below the sole
             (how much darker the floor is at each distance from the sole, relative to clean floor nearby),
             contact darkness, where the shadow is darkest, any gap between sole and shadow, shadow reach,
             and the direction the shadow falls (light direction)

Usage: python describe.py FRAME_DIR OUT_JSON [--fps 6] [--step 1] [--name label]
FRAME_DIR holds f_0001.jpg ... at full resolution.
"""
import argparse, glob, json, os, sys
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument('frames'); ap.add_argument('out')
ap.add_argument('--fps', type=float, default=6.0, help='frame rate of the frames in FRAME_DIR after --step')
ap.add_argument('--step', type=int, default=1)
ap.add_argument('--name', default=None)
ap.add_argument('--models', default=os.environ.get('MI_MODELS', '/tmp/models'))
ap.add_argument('--debug', default=None, help='folder for per-frame overlay images')
A = ap.parse_args()

from rembg import new_session, remove
from PIL import Image
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

SEG = new_session('u2net_human_seg')
POSE = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(A.models, 'pose_landmarker_heavy.task')),
    num_poses=2, min_pose_detection_confidence=0.4))
LSD = cv2.createLineSegmentDetector()


def person_mask(img):
    """Two passes of u2net_human_seg: whole frame, then a crop around the lower body for a sharp sole edge."""
    H, W = img.shape[:2]
    small = cv2.resize(img, (W * 1024 // max(H, W), H * 1024 // max(H, W)), interpolation=cv2.INTER_AREA)
    m = np.array(remove(Image.fromarray(small[:, :, ::-1]), session=SEG, only_mask=True))
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(m > 128)
    if len(ys) < 200:
        return m, None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h = y1 - y0
    # lower body crop: bottom 30% of the person (or 60% for partial views), padded below for the floor
    cy0 = int(y1 - (0.3 if h > 0.5 * H and y0 > 0.02 * H else 0.6) * h)
    side = max(int((x1 - x0) * 1.3), int((y1 - cy0) * 1.6), 256)
    cx = (x0 + x1) // 2
    bx0, bx1 = max(0, cx - side // 2), min(W, cx + side // 2)
    by0, by1 = max(0, cy0 - side // 8), min(H, y1 + side // 3)
    crop = img[by0:by1, bx0:bx1]
    mc = np.array(remove(Image.fromarray(crop[:, :, ::-1]), session=SEG, only_mask=True))
    m2 = m.copy()
    # union: the crop pass gives the sharp sole edge, the whole-frame pass sometimes keeps dark shoes the crop pass drops
    m2[by0:by1, bx0:bx1] = np.maximum(mc, m[by0:by1, bx0:bx1])
    return m2, (bx0, by0, bx1, by1)


def recover_shoes(img, m, p):
    """The cutout model often drops dark shoes on a dark floor. Where pose puts a heel/toe below the mask,
    re-cut that foot with GrabCut seeded by the landmarks (ankle->heel->toe line = shoe, far box edge = floor)."""
    if p is None:
        return m
    im = p[0]; H, W = m.shape
    m = m.copy()
    for an, he, toe in ((27, 29, 31), (28, 30, 32)):
        if min(im[an, 2], im[he, 2], im[toe, 2]) < 0.5:
            continue
        P = im[[an, he, toe], :2]
        fl = float(np.linalg.norm(P[1] - P[2]))  # heel-toe length in px
        if fl < 12:
            continue
        hx, hy = int(P[1, 0]), int(P[1, 1]); tx, ty = int(P[2, 0]), int(P[2, 1])
        if hy >= H or ty >= H or hx < 0 or tx < 0 or hx >= W or tx >= W:
            continue
        if m[min(hy, H - 1), hx] > 128 and m[min(ty, H - 1), tx] > 128:
            continue  # shoe already in the mask
        pad = int(0.6 * fl)
        x0, x1 = max(0, int(P[:, 0].min()) - pad), min(W, int(P[:, 0].max()) + pad)
        y0, y1 = max(0, int(P[:, 1].min()) - pad), min(H, int(P[:, 1].max()) + pad)
        crop = img[y0:y1, x0:x1]
        gm = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)
        gm[m[y0:y1, x0:x1] > 128] = cv2.GC_PR_FGD
        line = np.zeros(crop.shape[:2], np.uint8)
        pts = (P - [x0, y0]).astype(int)
        # shrink the seed line toward the shoe's middle so it does not reach the floor at the sole
        mid = pts.mean(0)
        seed = ((pts - mid) * 0.7 + mid).astype(int)
        cv2.polylines(line, [seed.reshape(-1, 1, 2)], False, 1, max(2, int(0.05 * fl)))
        gm[line > 0] = cv2.GC_FGD
        b = max(2, int(0.05 * fl)); gm[:b] = cv2.GC_BGD; gm[-b:] = cv2.GC_BGD; gm[:, :b] = cv2.GC_BGD; gm[:, -b:] = cv2.GC_BGD
        try:
            cv2.grabCut(crop, gm, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            continue
        fg = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
        keep = set(lab[line > 0].ravel()) - {0}
        fg = np.isin(lab, list(keep))
        m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], (fg * 255).astype(np.uint8))
        # dark shoe on a lighter floor: pixels far darker than the floor (a contact shadow is never this dark
        # in soft light) that touch the leg/shoe mask are shoe
        Lc = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 0]
        mc = m[y0:y1, x0:x1] > 128
        if (~mc).sum() > 50:
            fl_L = float(np.median(Lc[~mc]))
            dark = (Lc < 0.4 * fl_L).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab = cv2.connectedComponents(dark | mc.astype(np.uint8))
            keep = set(lab[mc].ravel()) - {0}
            add = np.isin(lab, list(keep)) & (dark > 0)
            m[y0:y1, x0:x1][add] = 255
    return m


def pose(img):
    H, W = img.shape[:2]
    s = 1280 / max(H, W)
    small = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    r = POSE.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small[:, :, ::-1])))
    if not r.pose_landmarks:
        return None
    # largest person
    k = int(np.argmax([np.ptp([l.y for l in p]) for p in r.pose_landmarks]))
    im = np.array([[l.x * W, l.y * H, l.visibility] for l in r.pose_landmarks[k]])
    wd = np.array([[l.x, l.y, l.z] for l in r.pose_world_landmarks[k]])
    return im, wd


def ang(a, b, c):
    v1, v2 = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))


def body_parts(p, img_shape):
    """Per body part description from pose landmarks (MediaPipe numbering)."""
    if p is None:
        return None
    im, wd = p
    H, W = img_shape[:2]
    vis = lambda i: im[i, 2] > 0.5 and 0 <= im[i, 0] < W and 0 <= im[i, 1] < H
    d = {}
    seen = {k: all(vis(i) for i in ids) for k, ids in dict(head=[0], shoulders=[11, 12], hips=[23, 24],
                                                              knees=[25, 26], ankles=[27, 28], feet=[29, 30, 31, 32]).items()}
    d['visible'] = seen
    d['framing'] = ('full body' if seen['head'] and seen['ankles'] else 'body no feet' if seen['head']
                    else 'hips down' if seen['hips'] else 'legs' if seen['knees'] else 'feet' if seen['ankles'] else 'partial')
    # facing: shoulder line in world coords. 0 = facing camera, 180 = back to camera, +-90 = side on
    a = wd[11] - wd[12]
    if seen['shoulders'] or seen['hips']:
        if not seen['shoulders']:
            a = wd[23] - wd[24]
        yaw = float(np.degrees(np.arctan2(-a[2], a[0])))
        d['facing_deg'] = yaw
        d['facing'] = ('toward camera' if abs(yaw) < 35 else 'away from camera' if abs(yaw) > 145
                       else 'three-quarter toward' if abs(yaw) < 70 else 'three-quarter away' if abs(yaw) > 110 else 'side on')
    for side, (h, k, an, he, toe) in dict(left=(23, 25, 27, 29, 31), right=(24, 26, 28, 30, 32)).items():
        d[f'{side}_knee_bend_deg'] = round(180 - ang(wd[h], wd[k], wd[an]), 1)
        d[f'{side}_foot_pitch_deg'] = round(float(np.degrees(np.arctan2(-(wd[toe][1] - wd[he][1]), np.hypot(*(wd[toe][[0, 2]] - wd[he][[0, 2]]))))), 1)
    sh = (wd[11] + wd[12]) / 2; hp = (wd[23] + wd[24]) / 2
    t = sh - hp
    d['torso_lean_deg'] = round(float(np.degrees(np.arctan2(np.hypot(t[0], t[2]), -t[1]))), 1)
    leg = np.linalg.norm(wd[23] - wd[27]) + 1e-6
    d['stride'] = round(float(np.linalg.norm((wd[27] - wd[28])[[0, 2]]) / leg), 3)
    for side, (s_, w_) in dict(left=(11, 15), right=(12, 16)).items():
        arm = wd[w_] - wd[s_]
        d[f'{side}_arm_swing_deg'] = round(float(np.degrees(np.arctan2(-arm[2], arm[1]))), 1)
    if seen['head'] and seen['shoulders']:
        d['head_turn'] = round(float((im[0, 0] - (im[11, 0] + im[12, 0]) / 2) / (abs(im[11, 0] - im[12, 0]) + 1e-6)), 2)
    d['landmarks_px'] = {n: [round(float(im[i, 0]), 1), round(float(im[i, 1]), 1), round(float(im[i, 2]), 2)]
                         for n, i in dict(nose=0, l_shoulder=11, r_shoulder=12, l_hip=23, r_hip=24, l_knee=25, r_knee=26,
                                          l_ankle=27, r_ankle=28, l_heel=29, r_heel=30, l_toe=31, r_toe=32).items()}
    return d


def vanishing(img, mask):
    """Horizon and focal from vanishing points (LSD segments + RANSAC), person masked out."""
    H, W = img.shape[:2]
    s = 1280 / max(H, W)
    g = cv2.cvtColor(cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    mk = cv2.resize(mask, (g.shape[1], g.shape[0])) > 60
    mk = cv2.dilate(mk.astype(np.uint8), np.ones((15, 15))) > 0
    segs = LSD.detect(g)[0]
    if segs is None:
        return None
    segs = segs.reshape(-1, 4) / s
    mid = ((segs[:, :2] + segs[:, 2:]) / 2 * s).astype(int)
    off = ~mk[np.clip(mid[:, 1], 0, g.shape[0] - 1), np.clip(mid[:, 0], 0, g.shape[1] - 1)]
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = off & (L > 0.03 * max(H, W))
    segs, L = segs[keep], L[keep]
    if len(segs) < 8:
        return None
    hom = np.c_[segs[:, :2], np.ones(len(segs))]; hom2 = np.c_[segs[:, 2:], np.ones(len(segs))]
    lines = np.cross(hom, hom2); lines /= np.linalg.norm(lines[:, :2], axis=1)[:, None]

    def resid(vp, sg):
        m = (sg[:, :2] + sg[:, 2:]) / 2; a = sg[:, 2:] - sg[:, :2]
        v = vp[:2] / vp[2] - m if abs(vp[2]) > 1e-9 else np.tile(vp[:2], (len(m), 1))
        c = np.abs((a * v).sum(1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
        return np.degrees(np.arccos(np.clip(c, 0, 1)))
    rng = np.random.default_rng(1); rem = np.ones(len(segs), bool); vps = []
    for _ in range(3):
        idx = np.nonzero(rem)[0]
        if len(idx) < 4:
            break
        best = None
        for _ in range(1500):
            i, j = rng.choice(idx, 2, replace=False); vp = np.cross(lines[i], lines[j])
            if np.linalg.norm(vp) < 1e-12:
                continue
            vp /= np.linalg.norm(vp)
            sc = (L[idx] * (resid(vp, segs[idx]) < 1.5)).sum()
            if best is None or sc > best[0]:
                best = (sc, vp)
        if best is None:
            break
        inl = rem & (resid(best[1], segs) < 1.5)
        if inl.sum() < 4:
            break
        _, _, vt = np.linalg.svd(lines[inl] * L[inl, None]); vp = vt[-1]
        inl = rem & (resid(vp, segs) < 1.5)
        ang_ = np.degrees(np.arctan2(np.abs(segs[inl, 3] - segs[inl, 1]), np.abs(segs[inl, 2] - segs[inl, 0])))
        vps.append(dict(vp=vp, n=int(inl.sum()), w=float(L[inl].sum()), vertical=float(np.median(ang_)) > 60))
        rem &= ~inl
    c = np.array([W / 2, H / 2])
    vert = [v for v in vps if v['vertical']]
    horz = [v for v in vps if not v['vertical'] and abs(v['vp'][2]) > 1e-9]
    f = None
    pts = [v['vp'][:2] / v['vp'][2] for v in horz]
    if len(pts) >= 2:
        prod = -((pts[0] - c) @ (pts[1] - c))
        if prod > 0:
            f = float(np.sqrt(prod))
    V = None
    if vert:
        vv = vert[0]['vp']
        V = vv[:2] / vv[2] if abs(vv[2]) > 1e-9 else None
        vdir = vv[:2] / np.linalg.norm(vv[:2]) if abs(vv[2]) <= 1e-9 else (V - c) / np.linalg.norm(V - c)
        if f is None and len(pts) == 1 and V is not None:
            prod = -((pts[0] - c) @ (V - c))
            if prod > 0:
                f = float(np.sqrt(prod))
    fsrc = 'vanishing points' if f else 'assumed 60 deg lens'
    if f is None or not (0.3 * W < f < 6 * W):
        f = W / 2 / np.tan(np.radians(30)); fsrc = 'assumed 60 deg lens'
    hy = None; roll = 0.0
    if len(pts) >= 2:
        p0, p1 = pts[0], pts[1]
        hy = float(p0[1] + (p1[1] - p0[1]) * (c[0] - p0[0]) / (p1[0] - p0[0] + 1e-9))
        roll = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))
        if roll > 90: roll -= 180
        if roll < -90: roll += 180
    elif vert:
        # horizon is perpendicular to the direction of the vertical VP, f^2/|V-c| from the centre on the other side
        if V is not None:
            dist = f * f / np.linalg.norm(V - c)
            hp = c - vdir * dist
        else:
            hp = c  # verticals parallel in the image: level camera, horizon through the centre
        hy = float(hp[1]); roll = float(np.degrees(np.arctan2(vdir[0], vdir[1]))) * -1
        if len(pts) == 1:
            hy = float(pts[0][1])
    elif len(pts) == 1:
        hy = float(pts[0][1])
    if hy is None:
        return dict(found=False, n_lines=int(len(segs)))
    pitch = float(np.degrees(np.arctan2(c[1] - hy, f)))  # + = camera tilted down
    return dict(found=True, horizon_y=round(hy, 1), horizon_y_frac=round(hy / H, 3), pitch_down_deg=round(pitch, 1),
                roll_deg=round(roll, 1), focal_px=round(f, 1), hfov_deg=round(float(np.degrees(2 * np.arctan(W / 2 / f))), 1),
                focal_from=fsrc, n_lines=int(len(segs)), n_vps=len(vps))


def feet_and_shadows(img, mask, p=None):
    """Find soles along the bottom edge of the person mask and measure the floor darkening below each one."""
    H, W = img.shape[:2]
    M = mask > 128
    if M.sum() < 0.003 * M.size:
        return []
    # keep the person: the largest blob and any blob at least 20% of its size (the other leg, a separated foot)
    n, lab, st, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8))
    if n > 2:
        big = st[1:, 4].max()
        M = np.isin(lab, [k for k in range(1, n) if st[k, 4] >= 0.2 * big])
    Lum = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    has = M.any(0)
    ybot = np.where(has, H - 1 - np.argmax(M[::-1], 0), -1).astype(np.int32)
    ys = np.nonzero(M.any(1))[0]; ph = ys.max() - ys.min()
    cols = np.nonzero(has)[0]
    win = max(8, int(0.04 * W))
    ext = np.full(W, -1)
    for x in cols:
        lo, hi = max(0, x - win), min(W, x + win + 1)
        ext[x] = ybot[lo:hi].max()
    tol = max(3, int(0.012 * ph))
    sole = has & (ybot >= ext - tol) & (ybot < H - 3)
    # group contiguous sole columns (allow 2px breaks)
    groups = []; start = None
    for x in range(W + 1):
        on = x < W and sole[x]
        if on and start is None:
            start = x
        if not on and start is not None:
            if x - start >= 6:
                groups.append((start, x))
            start = None
    out = []
    widths = [b - a for a, b in groups]
    if not widths:
        return []
    U_full = 0.15 * ph if (ys.min() > 0.01 * H and ph > 0.45 * H) else None
    for (a, b) in sorted(groups, key=lambda g: -(g[1] - g[0]))[:4]:
        w = b - a
        if w < 0.25 * max(widths):
            continue
        U = float(U_full or max(w, 0.5 * max(widths)))  # foot-scale unit in px (~ one foot length)
        xs_ = np.arange(a, b)
        yb = ybot[xs_]
        # cross-check with pose: if the heel/toe landmarks sit well below the mask bottom, the mask lost the shoe
        flag = None
        if p is not None:
            im_ = p[0]
            for he, toe in ((29, 31), (30, 32)):
                if im_[he, 2] > 0.5 and im_[toe, 2] > 0.5:
                    fx = (im_[he, 0] + im_[toe, 0]) / 2
                    if a - 0.5 * U <= fx <= b + 0.5 * U:
                        if max(im_[he, 1], im_[toe, 1]) > float(np.median(yb)) + 0.25 * U:
                            flag = 'mask missed the shoe'
        if flag:
            continue
        dmax = int(1.6 * U); skip = max(1, int(round(0.02 * U)))
        notM = ~M
        # floor reference row by row: same image rows, beside the foot on both sides (brighter side wins,
        # so a cast shadow running sideways does not count as clean floor). Handles rugs / board changes by row.
        sides = [(max(0, int(a - 2.4 * U)), max(0, int(a - 1.2 * U))), (min(W, int(b + 1.2 * U)), min(W, int(b + 2.4 * U)))]
        prof, refrow = [], []
        for dd in range(0, dmax):
            yy = yb + skip + dd
            ok = (yy < H)
            if ok.sum() < 3:
                prof.append(np.nan); refrow.append(np.nan); continue
            vals = Lum[yy[ok], xs_[ok]].astype(np.float32)
            vals = vals[notM[yy[ok], xs_[ok]]]
            prof.append(float(np.median(vals)) if len(vals) >= 3 else np.nan)
            yr = int(np.median(yy[ok])); rr = []
            for x0, x1 in sides:
                if x1 - x0 > 4:
                    rs = Lum[max(0, yr - 2):yr + 3, x0:x1][notM[max(0, yr - 2):yr + 3, x0:x1]]
                    if len(rs) > 10:
                        rr.append(float(np.median(rs)))
            refrow.append(max(rr) if rr else np.nan)
        prof, refrow = np.array(prof), np.array(refrow)
        if np.isnan(refrow).all() or np.isnan(prof).all():
            continue
        # smooth the reference along the profile (floor texture), fall back to its median where missing
        rf = np.where(np.isnan(refrow), np.nanmedian(refrow), refrow)
        k = max(3, int(0.1 * U) | 1)
        rf = np.convolve(np.pad(rf, k // 2, mode='edge'), np.ones(k) / k, mode='valid')[:len(rf)]
        Lref = float(np.nanmedian(refrow))
        D = 1 - prof / np.maximum(rf, 1)          # floor darkening below the sole, 0 = clean floor
        dn = (np.arange(len(D)) + skip) / U  # distance below the sole in foot lengths
        valid = ~np.isnan(D)
        near = valid & (dn <= 0.08)
        contact = float(np.nanmean(D[near])) if near.any() else np.nan
        within = valid & (dn <= 1.0)
        if not within.any():
            continue
        ipk = int(np.nanargmax(np.where(within, D, -9)))
        peak, peak_at = float(D[ipk]), float(dn[ipk])
        after = np.nonzero(valid & (np.arange(len(D)) > ipk) & (D < 0.5 * peak))[0]
        reach = float(dn[after[0]]) if len(after) and peak > 0.03 else float(dn[ipk])
        gap = float(max(0.0, peak - contact)) if (peak_at > 0.1 and not np.isnan(contact)) else 0.0
        # 2D darkening around the foot: direction the shadow falls (towards = away from the light)
        r0, r1 = max(0, int(yb.min() - 0.6 * U)), min(H, int(yb.max() + 1.6 * U))
        c0, c1 = max(0, int(a - 1.2 * U)), min(W, int(b + 1.2 * U))
        reg = Lum[r0:r1, c0:c1].astype(np.float32); rm = ~cv2.dilate(M[r0:r1, c0:c1].astype(np.uint8), np.ones((5, 5))).astype(bool)
        dark = np.clip(1 - reg / max(Lref, 1), 0, 1) * rm
        dark[dark < 0.06] = 0
        sdir = None
        if dark.sum() > 5:
            yy_, xx_ = np.mgrid[r0:r1, c0:c1]
            cy_ = float((yy_ * dark).sum() / dark.sum()); cx_ = float((xx_ * dark).sum() / dark.sum())
            sdir = dict(dx_feet=round((cx_ - (a + b) / 2) / U, 3), dy_feet=round((cy_ - float(yb.mean())) / U, 3),
                        area_feet2=round(float((dark > 0.1).sum()) / U / U, 3))
        out.append(dict(x0=int(a), x1=int(b), sole_y=float(np.median(yb)), sole_y_min=int(yb.min()), sole_y_max=int(yb.max()),
                        unit_px=round(U, 1), unit_from='0.15 x person height' if U_full else 'sole width',
                        floor_ref_L=round(Lref, 1), contact_dark=round(contact, 3), peak_dark=round(peak, 3),
                        peak_at_feet=round(peak_at, 3), gap=round(gap, 3), reach_feet=round(reach, 3),
                        profile_feet=[round(float(v), 3) for v in dn[::max(1, len(dn) // 40)]],
                        profile_dark=[None if np.isnan(v) else round(float(v), 3) for v in D[::max(1, len(dn) // 40)]],
                        shadow_centroid=sdir))
    return out


def bg_shift(prev, cur, mprev, mcur):
    """Camera motion between frames (background translation in px), person masked."""
    s = 640 / max(cur.shape[:2])
    def prep(im, m):
        g = cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        mm = cv2.resize(m, (g.shape[1], g.shape[0])) > 60
        g[mm] = g[~mm].mean() if (~mm).any() else 0
        return g
    (dx, dy), _ = cv2.phaseCorrelate(prep(prev, mprev), prep(cur, mcur))
    return dx / s, dy / s


files = sorted(glob.glob(os.path.join(A.frames, 'f_*.jpg')) + glob.glob(os.path.join(A.frames, 'f_*.png')))[::A.step]
frames = []
prev = None
if A.debug:
    os.makedirs(A.debug, exist_ok=True)
for i, f in enumerate(files):
    img = cv2.imread(f)
    m, box = person_mask(img)
    p = pose(img)
    m = recover_shoes(img, m, p)
    rec = dict(i=i, file=os.path.basename(f), t=round(i / A.fps, 3), size=[img.shape[1], img.shape[0]])
    ys, xs = np.nonzero(m > 128)
    rec['person'] = None if len(ys) < 500 else dict(top=int(ys.min()), bottom=int(ys.max()), left=int(xs.min()), right=int(xs.max()),
                                                     area_frac=round(len(ys) / m.size, 4))
    rec['body'] = body_parts(p, img.shape)
    rec['camera'] = vanishing(img, m) if i % 3 == 0 else None
    rec['feet'] = feet_and_shadows(img, m, p)
    if prev is not None:
        rec['bg_shift'] = [round(v, 1) for v in bg_shift(prev[0], img, prev[1], m)]
    prev = (img, m)
    frames.append(rec)
    if A.debug:
        v = img.copy(); v[m > 128] = (v[m > 128] * 0.6 + np.array([0, 0, 255]) * 0.4).astype(np.uint8)
        for ft in rec['feet']:
            cv2.rectangle(v, (ft['x0'], ft['sole_y_min']), (ft['x1'], int(ft['sole_y_max'] + ft['unit_px'])), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(A.debug, os.path.basename(f)[:-4] + '.jpg'), cv2.resize(v, None, fx=0.25, fy=0.25))
    print(f'{i+1}/{len(files)}', file=sys.stderr, flush=True)


# --- planted feet: a sole that stays put on the floor (after removing camera motion) between frames
def link(frames):
    for k in range(1, len(frames)):
        a, b = frames[k - 1], frames[k]
        sx, sy = b.get('bg_shift', [0, 0])
        for ft in b['feet']:
            cxb = (ft['x0'] + ft['x1']) / 2
            best = None
            for fa in a['feet']:
                d = np.hypot((fa['x0'] + fa['x1']) / 2 + sx - cxb, fa['sole_y'] + sy - ft['sole_y'])
                if best is None or d < best:
                    best = d
            ft['moved_feet_per_s'] = None if best is None else round(float(best / ft['unit_px'] * A.fps), 3)
    for fr in frames:
        mv = [ft.get('moved_feet_per_s') for ft in fr['feet']]
        for ft in fr['feet']:
            m_ = ft.get('moved_feet_per_s')
            ft['planted'] = bool(m_ is not None and m_ < 0.6 and m_ <= min(x for x in mv if x is not None) + 1e-9) if m_ is not None else None


link(frames)


# --- clip summary: action, camera, lighting
def summary(frames):
    s = {}
    fac = [f['body']['facing_deg'] for f in frames if f['body'] and 'facing_deg' in f['body']]
    s['facing_deg_median'] = round(float(np.median(fac)), 1) if fac else None
    fr = [f['body']['framing'] for f in frames if f['body']]
    s['framing'] = max(set(fr), key=fr.count) if fr else ('feet/legs (no pose)' if any(f['feet'] for f in frames) else None)
    cams = [f['camera'] for f in frames if f['camera'] and f['camera'].get('found')]
    if cams:
        s['camera'] = {k: round(float(np.median([c[k] for c in cams])), 2) for k in ('horizon_y_frac', 'pitch_down_deg', 'roll_deg', 'hfov_deg')}
        s['camera']['frames_with_horizon'] = len(cams)
        # camera height on the person: where the horizon crosses the body (0 = floor, 1 = top of head)
        hs = []
        for f in frames:
            if f['person'] and f['body'] and f['body']['framing'] == 'full body':
                hy = s['camera']['horizon_y_frac'] * f['size'][1]
                hs.append((f['person']['bottom'] - hy) / max(1, f['person']['bottom'] - f['person']['top']))
        s['camera']['height_on_person'] = round(float(np.median(hs)), 2) if hs else None
        hf = []
        for f in frames:
            for ft in f['feet']:
                hf.append((ft['sole_y'] - s['camera']['horizon_y_frac'] * f['size'][1]) / ft['unit_px'])
        s['camera']['height_in_foot_lengths'] = round(float(np.median(hf)), 2) if hf else None
    else:
        s['camera'] = None
    pl = [ft for f in frames for ft in f['feet'] if ft.get('planted')]
    allf = [ft for f in frames for ft in f['feet']]
    use = pl if len(pl) >= 3 else allf
    if use:
        g = lambda k: [ft[k] for ft in use if ft[k] is not None and not (isinstance(ft[k], float) and np.isnan(ft[k]))]
        s['foot_shadow'] = dict(n_feet=len(use), n_planted=len(pl),
                                contact_dark=round(float(np.median(g('contact_dark'))), 3),
                                peak_dark=round(float(np.median(g('peak_dark'))), 3),
                                peak_at_feet=round(float(np.median(g('peak_at_feet'))), 3),
                                gap=round(float(np.median(g('gap'))), 3),
                                reach_feet=round(float(np.median(g('reach_feet'))), 3))
        dirs = [ft['shadow_centroid'] for ft in use if ft['shadow_centroid']]
        if dirs:
            dx = float(np.median([d['dx_feet'] for d in dirs])); dy = float(np.median([d['dy_feet'] for d in dirs]))
            ar = float(np.median([d['area_feet2'] for d in dirs]))
            s['foot_shadow']['falls_dx_dy_feet'] = [round(dx, 2), round(dy, 2)]
            s['foot_shadow']['area_feet2'] = round(ar, 2)
            pk = s['foot_shadow']['peak_dark']
            s['lighting'] = ('hard light, long cast shadow' if (pk > 0.35 and ar > 0.8) else
                             'hard-ish light' if pk > 0.3 else 'soft light, short contact shadow')
    # action
    mv = [ft['moved_feet_per_s'] for f in frames for ft in f['feet'] if ft.get('moved_feet_per_s') is not None]
    strides = [f['body']['stride'] for f in frames if f['body']]
    sw = float(np.percentile(mv, 90)) if mv else 0
    s['action'] = 'walking' if (sw > 1.0 or (strides and np.ptp(strides) > 0.25)) else 'standing / small steps'
    return s


res = dict(name=A.name or os.path.basename(os.path.normpath(A.frames)), fps=A.fps, n_frames=len(frames),
           summary=summary(frames), frames=frames)
json.dump(res, open(A.out, 'w'), indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o)
print(json.dumps(res['summary'], indent=1))
