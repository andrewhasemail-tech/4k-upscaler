#!/usr/bin/env python3
"""
Compare a camtrack result with the known camera path of a rendered test clip.

  python evaluate.py truth.json camera_path.json [--json out.json]

Two kinds of error are reported:
  * "as delivered": the track exactly as it would be imported into Blender
    (ground at Z=0, frame-1 camera above the origin facing +Y, scaled from the
    camera height), compared with the truth expressed the same way. This is
    what matters for matching a Blender set.
  * "shape only": after the best similarity fit (position, rotation, scale),
    which isolates errors in the path's shape from errors in placing it.
"""
import argparse
import json
import math
import sys

import numpy as np


def frame_from_first(pos, rot):
    """Express a path in the camtrack world: origin under cam0 on Z=0, Y = cam0 heading."""
    up = np.array([0.0, 0.0, 1.0])
    fwd = rot[0] @ np.array([0.0, 0.0, -1.0])
    fwd = fwd - (fwd @ up) * up
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    Rw = np.stack([right, fwd, up])
    origin = np.array([pos[0][0], pos[0][1], 0.0])
    return (pos - origin) @ Rw.T, np.einsum("ij,njk->nik", Rw, rot)


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (s0 ** 2).sum() / len(src)
    c = np.trace(np.diag(S) @ D) / var if var > 0 else 1.0
    t = mu_d - c * R @ mu_s
    return c, R, t


def fit_similarity(ep, er, tp, tr):
    """Best similarity est->truth: rotation from the camera orientations (well defined
    even for straight paths), then scale and offset from the positions."""
    M = np.einsum("nij,nkj->ik", tr, er)
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    e0, t0 = ep - ep.mean(0), tp - tp.mean(0)
    re = e0 @ R.T
    c = float((re * t0).sum() / max((re ** 2).sum(), 1e-12))
    t = tp.mean(0) - c * R @ ep.mean(0)
    return c, R, t


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def pixel_error(tp, tr, ep, er, lens_t, lens_e, sensor, W, H, depth, out_w=3840):
    """On-screen error at out_w pixels wide: points the true camera sees at `depth` m,
    re-projected through the estimated camera. Returns per-frame mean error."""
    s = out_w / W
    w, h = W * s, H * s
    ft, fe = lens_t / sensor * w, lens_e / sensor * w
    us, vs = np.meshgrid(np.linspace(0.1, 0.9, 8) * w, np.linspace(0.1, 0.9, 5) * h)
    us, vs = us.ravel(), vs.ravel()
    rays = np.stack([(us - w / 2) / ft, -(vs - h / 2) / ft, -np.ones_like(us)], 1)
    rays /= -rays[:, 2:3]
    errs = []
    for i in range(len(tp)):
        X = tp[i] + depth * (rays @ tr[i].T)
        Xc = (X - ep[i]) @ er[i]
        z = -Xc[:, 2]
        ue = w / 2 + fe * Xc[:, 0] / z
        ve = h / 2 - fe * Xc[:, 1] / z
        e = np.hypot(ue - us, ve - vs)
        e[z <= 0] = np.nan
        errs.append(np.nanmean(e))
    return np.array(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth")
    ap.add_argument("track")
    ap.add_argument("--json")
    a = ap.parse_args()
    T = json.load(open(a.truth))
    E = json.load(open(a.track))
    tf = {f["frame"]: f for f in T["frames"]}
    ef = {f["frame"]: f for f in E["frames"]}
    common = sorted(set(tf) & set(ef))
    from scipy.spatial.transform import Rotation
    tp = np.array([tf[k]["position_m"] for k in common])
    tr = np.array([tf[k]["rotation_c2w"] for k in common])
    ep = np.array([ef[k]["position_m"] for k in common])
    q = np.array([ef[k]["rotation_quat_wxyz"] for k in common])
    er = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    solved = np.array([ef[k]["solved"] for k in common])

    tp_a, tr_a = frame_from_first(tp, tr)
    path_len = float(np.linalg.norm(np.diff(tp, axis=0), axis=1).sum())
    pos_err = np.linalg.norm(ep - tp_a, axis=1)
    rot_err = np.array([rot_err_deg(er[i], tr_a[i]) for i in range(len(common))])

    c, R, t = fit_similarity(ep, er, tp_a, tr_a)
    ep_s = (c * (R @ ep.T)).T + t
    shape_err = np.linalg.norm(ep_s - tp_a, axis=1)
    # rotation relative to frame 1 (independent of how the world is placed)
    er_s = np.einsum("ij,njk->nik", R, er)
    rel_e = np.einsum("ji,njk->nik", er[0], er)
    rel_t = np.einsum("ji,njk->nik", tr_a[0], tr_a)
    rot_err_s = np.array([rot_err_deg(rel_e[i], rel_t[i]) for i in range(len(common))])

    lens_true = T["lens_mm"]
    W, H = T["resolution"]
    lens_e0 = E["camera"]["lens_mm"]
    px = {}
    for d in (5, 20):
        px[f"px4k_delivered_{d}m"] = pixel_error(tp_a, tr_a, ep, er, lens_true, lens_e0, 36, W, H, d)
        px[f"px4k_fitted_{d}m"] = pixel_error(tp_a, tr_a, ep_s, er_s, lens_true, lens_e0, 36, W, H, d)
        # jitter: frame-to-frame change of the error (what reads as wobble on screen)
        px[f"px4k_wobble_{d}m"] = np.abs(np.diff(px[f"px4k_fitted_{d}m"]))
    lens_est = E["camera"]["lens_mm"]
    res = {
        "move": T["move"], "scene": T.get("scene"), "person": T["person"],
        "frames": len(common), "solved_fraction": float(solved.mean()),
        "true_path_length_m": round(path_len, 3),
        "lens_true_mm": lens_true, "lens_est_mm": round(lens_est, 2),
        "lens_error_pct": round(100 * (lens_est - lens_true) / lens_true, 2),
        "delivered_pos_rmse_m": round(float(np.sqrt((pos_err ** 2).mean())), 4),
        "delivered_pos_max_m": round(float(pos_err.max()), 4),
        "delivered_rot_rmse_deg": round(float(np.sqrt((rot_err ** 2).mean())), 3),
        "delivered_rot_max_deg": round(float(rot_err.max()), 3),
        "scale_error_pct": round(100 * (1 / c - 1), 2),
        "shape_pos_rmse_m": round(float(np.sqrt((shape_err ** 2).mean())), 4),
        "shape_pos_rmse_pct_of_path": round(100 * float(np.sqrt((shape_err ** 2).mean())) / max(path_len, 1e-9), 2),
        "relative_rot_rmse_deg": round(float(np.sqrt((rot_err_s ** 2).mean())), 3),
        "up_tilt_error_deg": round(float(np.degrees(np.arccos(np.clip((er[0] @ [0, 1, 0]) @ (tr_a[0] @ [0, 1, 0]), -1, 1)))), 3),
        **{k + "_mean": round(float(np.nanmean(v)), 2) for k, v in px.items()},
        **{k + "_max": round(float(np.nanmax(v)), 2) for k, v in px.items()},
        "track_verdict": E["summary"]["verdict"],
        "track_reproj_px": E["summary"]["mean_reprojection_error_px"],
    }
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
