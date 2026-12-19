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


def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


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

    c, R, t = umeyama(ep, tp_a)
    ep_s = (c * (R @ ep.T)).T + t
    shape_err = np.linalg.norm(ep_s - tp_a, axis=1)
    # rotation relative to frame 1 (independent of how the world is placed)
    rel_e = np.einsum("ji,njk->nik", er[0], er)
    rel_t = np.einsum("ji,njk->nik", tr_a[0], tr_a)
    rot_err_s = np.array([rot_err_deg(rel_e[i], rel_t[i]) for i in range(len(common))])

    lens_true = T["lens_mm"]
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
        "track_verdict": E["summary"]["verdict"],
        "track_reproj_px": E["summary"]["mean_reprojection_error_px"],
    }
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
