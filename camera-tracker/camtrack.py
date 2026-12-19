#!/usr/bin/env python3
"""
camtrack.py - recover the camera position and movement path from a video clip.

It runs structure-from-motion (COLMAP, through pycolmap) on the frames of the
clip, ignoring people and other moving things, and writes:

  camera_path.json        every frame: position, rotation, focal length, quality
  camera_path.csv         the same, as a spreadsheet
  blender_import.py       run inside Blender to create the tracked camera
  points.ply              the background points the camera was solved against
  check_overlay.mp4       the clip with a ground grid and the solved points drawn
                          on it; if they stay glued to the scene, the solve is good
  path_preview.png        top and side view of the path
  report.md / report.json how accurate the solve is, in plain numbers

Usage:
  python camtrack.py clip.mp4 --out tracked/clip
  python camtrack.py clip.mp4 --out tracked/clip --camera-height 1.7 --mask yolo

Coordinates follow Blender: metres, Z up, the camera at frame 1 looks along +Y
and stands above the origin. The scale comes from --camera-height (the height of
the lens above the ground at frame 1), because a single video cannot know the
real size of a scene.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

try:
    import pycolmap
except ImportError:  # pragma: no cover
    sys.exit("pycolmap is missing: pip install -r requirements.txt")

# COCO classes treated as moving and masked out of the solve.
DYNAMIC_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
}


def log(msg: str) -> None:
    print(f"[camtrack] {msg}", flush=True)


# --------------------------------------------------------------------------
# 1. Frames
# --------------------------------------------------------------------------
def probe(video: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate", "-of", "json", str(video)],
        check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return {"width": int(s["width"]), "height": int(s["height"]),
            "fps": float(num) / float(den)}


def extract_frames(video: Path, frames_dir: Path, step: int, max_size: int) -> list[str]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    vf = [f"select='not(mod(n\\,{step}))'"] if step > 1 else []
    vf.append(f"scale='min({max_size},iw)':-2")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", ",".join(vf),
         "-vsync", "0", "-start_number", "0", str(frames_dir / "%05d.png")],
        check=True)
    names = sorted(p.name for p in frames_dir.glob("*.png"))
    if not names:
        sys.exit("no frames could be read from the video")
    return names


# --------------------------------------------------------------------------
# 2. Masks for moving objects
# --------------------------------------------------------------------------
def make_masks(frames_dir: Path, names: list[str], mask_dir: Path, mode: str,
               dilate_px: int) -> str:
    """Writes COLMAP masks (black = ignore). Returns the method actually used."""
    if mode == "none":
        return "none"
    try:
        from ultralytics import YOLO  # noqa: WPS433
    except ImportError:
        if mode == "yolo":
            sys.exit("--mask yolo needs ultralytics: pip install ultralytics")
        log("ultralytics not installed, so people are not masked. "
            "Install it for better solves on clips with a person in frame.")
        return "none"

    cache = Path.home() / ".cache" / "camtrack"
    cache.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(cache / "yolov8x-seg.pt"))   # downloaded once into the cache
    mask_dir.mkdir(parents=True, exist_ok=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    covered = []
    for name in names:
        img = cv2.imread(str(frames_dir / name))
        h, w = img.shape[:2]
        keep = np.full((h, w), 255, np.uint8)
        res = model.predict(img, verbose=False, conf=0.2, retina_masks=True,
                            classes=list(DYNAMIC_CLASSES))[0]
        if res.masks is not None:
            m = res.masks.data.cpu().numpy() > 0.5
            dyn = np.any(m, axis=0).astype(np.uint8)
            if dyn.shape != (h, w):
                dyn = cv2.resize(dyn, (w, h), interpolation=cv2.INTER_NEAREST)
            dyn = cv2.dilate(dyn, kernel)
            keep[dyn > 0] = 0
        covered.append(float((keep == 0).mean()))
        cv2.imwrite(str(mask_dir / f"{name}.png"), keep)
    log(f"masked moving objects: average {100*np.mean(covered):.0f}% of the frame, "
        f"max {100*np.max(covered):.0f}%")
    return "yolov8x-seg"


# --------------------------------------------------------------------------
# 3. Structure from motion
# --------------------------------------------------------------------------
def _extract_and_match(db, frames_dir, reader, ext, overlap, threads):
    log("finding features")
    pycolmap.extract_features(db, frames_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=ext)
    log("matching neighbouring frames")
    pair = pycolmap.SequentialPairingOptions()
    pair.overlap = overlap
    pair.quadratic_overlap = True
    pair.loop_detection = False
    match = pycolmap.FeatureMatchingOptions()
    match.num_threads = threads
    match.guided_matching = True
    pycolmap.match_sequential(db, matching_options=match, pairing_options=pair)


def set_camera_focal(db_path: Path, f: float, w: int, h: int) -> None:
    db = pycolmap.Database.open(str(db_path))
    for cam in db.read_all_cameras():
        params = list(cam.params)
        params[0] = f
        cam.params = params
        cam.has_prior_focal_length = True
        db.update_camera(cam)
    db.close()


def run_sfm(work: Path, frames_dir: Path, mask_dir: Path | None, camera_model: str,
            overlap: int, max_features: int, threads: int, mapper: str,
            reuse: bool = False, focal_px: float | None = None, fix_focal: bool = False,
            image_size: tuple[int, int] | None = None, prior_px: float | None = None):
    db = work / "database.db"
    done_flag = work / "matches.done"
    if reuse and not done_flag.exists():
        reuse = False   # an earlier run stopped before matching finished
    if reuse and db.exists():
        log("reusing features and matches from the last run")
    else:
        for f in work.glob("database.db*"):
            f.unlink()
    sparse = work / "sparse"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    if mask_dir is not None:
        reader.mask_path = str(mask_dir)
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads = threads
    ext.sift.max_num_features = max_features
    ext.sift.estimate_affine_shape = False
    ext.sift.domain_size_pooling = True  # helps on soft, AI-rendered texture

    if not (reuse and db.exists()):
        done_flag.unlink(missing_ok=True)
        _extract_and_match(db, frames_dir, reader, ext, overlap, threads)
        done_flag.write_text("ok")


    if focal_px is not None:
        set_camera_focal(db, focal_px, *image_size)
    elif prior_px is not None:
        # the global solver needs a starting lens; it still refines it freely
        set_camera_focal(db, prior_px, *image_size)
    n_images = len(list(frames_dir.glob("*.png")))
    if mapper == "auto":
        # incremental is the most accurate but slows down sharply on long clips
        order = ["incremental", "global"] if n_images <= 100 else ["global", "incremental"]
    else:
        order = [mapper]
    tried = []
    for m in order:
        log(f"solving camera and scene ({m} solver"
            + (f", lens fixed at {focal_px:.0f} px" if fix_focal else "") + ")")
        out = sparse / m
        out.mkdir(parents=True, exist_ok=True)
        recs = _map(m, db, frames_dir, out, threads, fix_focal)
        if not recs:
            continue
        best = max(recs.values(), key=lambda r: r.num_reg_images())
        frac = best.num_reg_images() / max(n_images, 1)
        err = best.compute_mean_reprojection_error()
        jump, weak = path_health(best)
        broken = jump > 6 or weak < 80
        # rank: no breaks first, then most frames, fewest pieces, lowest error
        tried.append(((not broken), round(frac, 2), -len(recs), -err, m, best, len(recs)))
        if frac >= 0.97 and len(recs) == 1 and err < 1.5 and not broken:
            break  # clean solve, no need for a second opinion
        log(f"{m} solve is not clean ({frac:.0%} of frames, {len(recs)} pieces, "
            f"{err:.2f} px, biggest jump {jump:.0f}x, weakest frame {weak} points)"
            + ("; trying the other solver" if m != order[-1] else ""))
    if not tried:
        return None, 0
    *_, m, best, n = max(tried, key=lambda t: t[:4])
    if len(tried) > 1:
        log(f"using the {m} solve")
    best.extract_colors_for_all_images(str(frames_dir))
    return best, n


def path_health(rec):
    """(largest frame-to-frame jump relative to the median step, fewest points in a frame)."""
    imgs = sorted((rec.images[i] for i in rec.reg_image_ids()), key=lambda im: im.name)
    if len(imgs) < 3:
        return 0.0, 0
    C = np.array([im.projection_center() for im in imgs])
    st = np.linalg.norm(np.diff(C, axis=0), axis=1)
    med = np.median(st)
    jump = float(st.max() / med) if med > 1e-9 else 0.0
    if st.max() < 0.02 * max(st.sum(), 1e-9):
        jump = min(jump, 6.0)   # tiny absolute jumps on a nearly static camera don't count
    weak = int(min(im.num_points3D for im in imgs))
    return jump, weak


def _map(m, db, frames_dir, out, threads, fix_focal):
    if m == "global":
        opts = pycolmap.GlobalPipelineOptions()
        opts.num_threads = threads
        opts.multiple_models = True
        opts.min_model_size = 5
        opts.mapper.bundle_adjustment.refine_focal_length = not fix_focal
        return pycolmap.global_mapping(db, frames_dir, out, opts)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = threads
    opts.multiple_models = True
    opts.min_model_size = 5
    opts.extract_colors = True
    opts.ba_refine_focal_length = not fix_focal
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = True
    opts.mapper.init_min_tri_angle = 4.0
    opts.max_runtime_seconds = 1200
    opts.ba_global_frames_ratio = 1.3   # fewer full re-optimisations: faster on video
    opts.ba_global_points_ratio = 1.3
    return pycolmap.incremental_mapping(db, frames_dir, out, opts)


# --------------------------------------------------------------------------
# 4. Geometry helpers
# --------------------------------------------------------------------------
def cam_from_world(img):
    pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    return pose.rotation.matrix(), np.asarray(pose.translation)


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def fit_ground(points: np.ndarray, centres: np.ndarray, up0: np.ndarray, iters=4000,
               max_tilt_deg: float = 12.0):
    """Find the ground: the lowest well-supported plane under the cameras whose
    normal is close to the cameras' average 'up'. Returns (normal, point, inliers, candidates)."""
    rel = (points - centres.mean(0)) @ up0
    cand = points[rel < 0]
    if len(cand) < 40:
        return None
    rng = np.random.default_rng(0)
    scale = np.median(np.linalg.norm(cand - centres.mean(0), axis=1))
    thr = 0.012 * scale
    cos_max = math.cos(math.radians(max_tilt_deg))
    planes = []
    for _ in range(iters):
        p = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if n @ up0 < 0:
            n = -n
        if n @ up0 < cos_max:
            continue
        inl = np.abs((cand - p[0]) @ n) < thr
        planes.append((int(inl.sum()), n, p[0]))
    if not planes:
        return None
    best_n = max(c for c, _, _ in planes)
    if best_n < 25:
        return None
    # among strong planes, the ground is the lowest one
    strong = [pl for pl in planes if pl[0] >= 0.5 * best_n]
    c, n, p0 = min(strong, key=lambda pl: (pl[2] - centres.mean(0)) @ up0)
    inl = cand[np.abs((cand - p0) @ n) < thr]
    for _ in range(3):  # least-squares refine
        ctr = inl.mean(0)
        n = np.linalg.svd(inl - ctr)[2][-1]
        if n @ up0 < 0:
            n = -n
        inl = cand[np.abs((cand - ctr) @ n) < thr]
    return n, inl.mean(0), len(inl), len(cand)


def vertical_from_lines(images, R_wcs, K, up0, max_dev_deg=15.0, thr_deg=0.6):
    """World 'up' from near-vertical line segments seen across several frames.
    Returns (up, n_inlier_segments) or None when there are too few verticals."""
    from focal_vp import detect_lines
    Kinv = np.linalg.inv(K)
    normals, weights = [], []
    for img, R in zip(images, R_wcs):
        if img is None:
            continue
        L = detect_lines(img)
        if len(L) == 0:
            continue
        p1 = np.c_[L[:, :2], np.ones(len(L))] @ Kinv.T
        p2 = np.c_[L[:, 2:], np.ones(len(L))] @ Kinv.T
        n = np.cross(p1, p2)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        n_w = n @ R                       # camera -> world (R is world->camera)
        normals.append(n_w)
        weights.append(np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]))
    if not normals:
        return None
    n = np.vstack(normals)
    w = np.concatenate(weights)
    # only segments that could be vertical: their plane must contain a near-up direction
    cand = np.abs(n @ up0) < math.sin(math.radians(max_dev_deg))
    n, w = n[cand], w[cand]
    if len(n) < 15:
        return None
    rng = np.random.default_rng(1)
    thr = math.sin(math.radians(thr_deg))
    best = (0.0, None)
    for _ in range(2000):
        i, j = rng.choice(len(n), 2, replace=False)
        v = np.cross(n[i], n[j])
        if np.linalg.norm(v) < 1e-6:
            continue
        v /= np.linalg.norm(v)
        if v @ up0 < 0:
            v = -v
        if v @ up0 < math.cos(math.radians(max_dev_deg)):
            continue
        sc = w[np.abs(n @ v) < thr].sum()
        if sc > best[0]:
            best = (sc, v)
    if best[1] is None:
        return None
    inl = np.abs(n @ best[1]) < thr
    if inl.sum() < 12:
        return None
    v = np.linalg.svd(n[inl] * w[inl, None])[2][-1]
    if v @ up0 < 0:
        v = -v
    return v, int(inl.sum())


def ground_height(points, centres, up, min_frac=0.35):
    """Height (along 'up') of the ground: the lowest strong layer of points under the cameras."""
    h = points @ up
    cam_h = centres @ up
    below = h[h < cam_h.min()]
    if len(below) < 30:
        return None
    span = cam_h.mean() - np.percentile(below, 2)
    bw = max(span * 0.01, 1e-9)
    bins = np.arange(np.percentile(below, 0.5), cam_h.min() + bw, bw)
    if len(bins) < 3:
        return None
    hist, edges = np.histogram(below, bins)
    hist = np.convolve(hist, [1, 2, 1], "same") / 4
    k = int(np.argmax(hist >= min_frac * hist.max()))   # lowest strong bin
    # walk up to the local peak of that layer
    while k + 1 < len(hist) and hist[k + 1] >= hist[k]:
        k += 1
    hk = (edges[k] + edges[k + 1]) / 2
    layer = below[np.abs(below - hk) < 2 * bw]
    return float(np.median(layer)), int(len(layer))


def travel_ratio(rec) -> float:
    """Largest distance between any two camera positions / median scene depth."""
    ids = list(rec.reg_image_ids())
    C = np.array([rec.images[i].projection_center() for i in ids])
    span = float(np.linalg.norm(C.max(0) - C.min(0)))
    R, t = cam_from_world(rec.images[ids[0]])
    pts = np.array([p.xyz for p in rec.points3D.values()])
    if len(pts) == 0:
        return 0.0
    depth = float(np.median((pts @ R.T + t)[:, 2]))
    return span / max(depth, 1e-9)


def viewing_spread_deg(rec) -> float:
    """Largest angle between the viewing directions of any two solved frames."""
    dirs = []
    for i in rec.reg_image_ids():
        R, _ = cam_from_world(rec.images[i])
        dirs.append(R[2])
    d = np.array(dirs)
    cosm = np.clip(d @ d.T, -1, 1).min()
    return float(math.degrees(math.acos(cosm)))


def focal_from_motion(rec, w: int, starts=(1.0, 1.5, 0.7), tol=0.03):
    """Re-run bundle adjustment with the focal length free, starting from several
    different lenses. If the starts converge to the same focal length the camera
    move determines the lens; if they wander apart it doesn't.
    Returns (focal_px or None, best reconstruction, converged focals)."""
    cid = next(iter(rec.cameras))
    f0 = float(rec.cameras[cid].params[0])
    fmin = w / (2 * math.tan(math.radians(120) / 2))
    fmax = w / (2 * math.tan(math.radians(12) / 2))
    results = []
    for fac in starts:
        r = pycolmap.Reconstruction(rec)
        cam = r.cameras[cid]
        prm = list(cam.params)
        prm[0] = f0 * fac
        cam.params = prm
        o = pycolmap.BundleAdjustmentOptions()
        o.refine_focal_length = False
        o.refine_extra_params = False
        o.ceres.solver_options.max_num_iterations = 30
        pycolmap.bundle_adjustment(r, o)     # let poses settle for this lens
        o.refine_focal_length = True
        o.ceres.solver_options.max_num_iterations = 100
        pycolmap.bundle_adjustment(r, o)
        f = float(r.cameras[cid].params[0])
        err = r.compute_mean_reprojection_error()
        if math.isfinite(err) and err < 5 and fmin < f < fmax:
            results.append((f, err, r))
    log("lens test: " + ", ".join(f"{f / w * 36:.1f} mm ({e:.3f} px)" for f, e, _ in results))
    if len(results) < 2:
        return None, None, []
    results.sort(key=lambda x: x[1])
    f_best = results[0][0]
    e_best = results[0][1]
    agree = [f for f, _, _ in results if abs(f / f_best - 1) < tol]
    # a start that ends at a different lens with (almost) the same error means the
    # error surface is flat along the lens: the move does not determine it
    flat = any(abs(f / f_best - 1) >= tol and e < e_best * 1.01 for f, e, _ in results)
    if len(agree) < 2 or len(agree) < len(results) - 1 or flat:
        return None, None, []
    return f_best, results[0][2], agree


def fallback_focal(args, frames_dir: Path, names: list[str], w: int):
    """Focal length (px) when motion can't give it: learned estimate, lines, or default."""
    pick = [names[i] for i in np.linspace(0, len(names) - 1, min(8, len(names))).astype(int)]
    imgs = [cv2.imread(str(frames_dir / n)) for n in pick]
    try:
        from fov_ml import estimate_hfov
        hfov = estimate_hfov(imgs)
        if hfov:
            f = w / (2 * math.tan(math.radians(hfov) / 2))
            return f, f"estimated from the picture by DepthPro ({f / w * args.sensor_width:.1f} mm)"
    except Exception as e:  # optional dependency
        log(f"learned lens estimate unavailable ({type(e).__name__}: {e})")
    from focal_vp import estimate_focal
    vp = estimate_focal(imgs)
    if vp["focal_px"] and vp["confidence"] >= 0.5:
        f = vp["focal_px"] * w / imgs[0].shape[1]
        return f, f"estimated from straight lines ({f / w * args.sensor_width:.1f} mm)"
    f = args.default_lens / args.sensor_width * w
    return f, f"ASSUMED to be {args.default_lens} mm; pass --lens if you know it"


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--step", type=int, default=1,
                    help="use every Nth frame for the solve (default 1 = every frame)")
    ap.add_argument("--max-size", type=int, default=1280,
                    help="longest side of frames used for the solve")
    ap.add_argument("--mask", choices=["auto", "yolo", "none"], default="auto",
                    help="mask people/animals/vehicles out of the solve (needs ultralytics)")
    ap.add_argument("--mask-dilate", type=int, default=12)
    ap.add_argument("--camera-model", default="SIMPLE_PINHOLE",
                    help="COLMAP camera model; SIMPLE_PINHOLE matches a Blender camera")
    ap.add_argument("--camera-height", type=float, default=None,
                    help="lens height above the ground at frame 1, in metres; sets the scale")
    ap.add_argument("--sensor-width", type=float, default=None,
                    help="sensor width in mm used to express the focal length")
    ap.add_argument("--lens", type=float, default=None,
                    help="lens in mm (at --sensor-width) if known; fixes the focal length")
    ap.add_argument("--default-lens", type=float, default=35.0,
                    help="lens (mm) assumed when it cannot be measured from motion or lines")
    ap.add_argument("--min-travel", type=float, default=0.03,
                    help="below this camera travel / scene depth, track as a fixed-position camera")
    ap.add_argument("--overlap", type=int, default=12)
    ap.add_argument("--max-features", type=int, default=8192)
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="Gaussian smoothing of the path in frames (0 = off)")
    ap.add_argument("--mapper", choices=["auto", "incremental", "global"], default="auto",
                    help="auto: incremental (most accurate), and global too if that isn't clean")
    ap.add_argument("--reuse-matches", action="store_true",
                    help="skip feature finding and matching if a previous run's database exists")
    ap.add_argument("--reuse-solve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=-1)
    ap.add_argument("--no-overlay", action="store_true")
    args = ap.parse_args()
    if args.reuse_solve:
        args.reuse_matches = True

    t0 = time.time()
    video = args.video.resolve()
    apply_sidecar(args, video)
    out = (args.out or Path("tracked") / video.stem).resolve()
    work = out / "work"
    frames_dir, mask_dir = work / "frames", work / "masks"
    if not args.reuse_matches:
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(mask_dir, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    info = probe(video)
    if args.reuse_matches and any(frames_dir.glob("*.png")):
        names = sorted(p.name for p in frames_dir.glob("*.png"))
    else:
        names = extract_frames(video, frames_dir, args.step, args.max_size)
    n_frames = len(names)
    solve_w, solve_h = cv2.imread(str(frames_dir / names[0])).shape[1::-1]
    log(f"{n_frames} frames at {solve_w}x{solve_h} from {video.name}")

    if args.reuse_matches and any(mask_dir.glob("*.png")):
        mask_method = "reused"
    else:
        mask_method = make_masks(frames_dir, names, mask_dir, args.mask, args.mask_dilate)
    focal_fixed = None
    lens_source = "solved from camera motion"
    # Without a given lens the first solve lets the lens float (holding a wrong
    # lens fixed distorts the whole solve); the test below then checks whether
    # the motion really pinned it down.
    f_start = args.default_lens / args.sensor_width * solve_w
    if args.lens:
        focal_fixed = args.lens / args.sensor_width * solve_w
        lens_source = f"given ({args.lens} mm)"
    sparse_dirs = sorted((work / "sparse").glob("**/images.bin")) if args.reuse_solve else []
    if sparse_dirs:
        log("reusing the last solve")
        recs = [pycolmap.Reconstruction(str(p.parent)) for p in sparse_dirs]
        rec, n_models = max(recs, key=lambda r: r.num_reg_images()), len(recs)
        rec.extract_colors_for_all_images(str(frames_dir))
        mask_method = "reused"
    else:
        rec, n_models = run_sfm(work, frames_dir,
                                mask_dir if mask_method not in ("none",) else None,
                                args.camera_model, args.overlap, args.max_features,
                                args.threads, args.mapper, args.reuse_matches,
                                focal_fixed, focal_fixed is not None, (solve_w, solve_h),
                                f_start)
    if rec is None or rec.num_reg_images() < 3:
        log("no 3D solve: the camera does not travel enough for parallax; "
            "solving it as a fixed-position camera (pan, tilt, zoom)")
        if fixed_position_track(args, out, video, info, frames_dir, names,
                                mask_dir if any(mask_dir.glob("*.png")) else None,
                                solve_w, solve_h, t0):
            return
        write_failure(out, video, n_frames)
        sys.exit("the camera could not be solved; see report.md")

    # ---- does the camera travel at all? --------------------------------------
    # Little travel in the 3D solve, or a background that one flat warp explains
    # across the whole clip, means a fixed-position camera (locked off, pan, tilt,
    # zoom). Tracking it as such is far steadier than a 3D solve with no parallax.
    tr = travel_ratio(rec)
    fixed = tr < args.min_travel
    if not fixed and tr < 0.15:
        from ptz import homography_consistency
        ratio, resid_h, n_cmp = homography_consistency(
            frames_dir, names, mask_dir if any(mask_dir.glob("*.png")) else None)
        fixed = n_cmp >= 3 and ratio >= 0.9 and resid_h <= 0.5
        log(f"background vs a flat warp: {ratio:.0%} of matches fit, {resid_h:.2f} px"
            + (" (no parallax)" if fixed else " (parallax present)"))
    if fixed:
        log(f"the camera travels only {tr:.3f} of the scene depth: treating "
            "it as a fixed-position camera (pan, tilt, zoom), which is steadier")
        if fixed_position_track(args, out, video, info, frames_dir, names,
                                mask_dir if any(mask_dir.glob("*.png")) else None,
                                solve_w, solve_h, t0):
            return

    # ---- is the lens measurable from this camera move? ---------------------
    # A camera that only translates (a straight push-in or slide) gives the
    # solver no handle on focal length: any lens fits, with the scene stretched
    # in depth. Turning the camera is what pins it down.
    rot_spread = viewing_spread_deg(rec)
    lens_note = None
    if focal_fixed is None and not args.reuse_solve:
        log("testing whether the camera move pins down the lens")
        f_obs, rec_obs, starts = focal_from_motion(rec, solve_w)
        if f_obs is not None:
            rec = rec_obs
            lens_source = (f"solved from camera motion ({len(starts)} independent starts "
                           f"agree within {max(abs(x / f_obs - 1) for x in starts) * 100:.1f}%)")
        else:
            f_est, lens_source = fallback_focal(args, frames_dir, names, solve_w)
            lens_note = (f"this camera move (turning {rot_spread:.1f} deg) does not pin down "
                         f"the lens; lens {lens_source}")
            focal_fixed = f_est
            rec2, n2 = None, 0
            if True:
                log(lens_note + "; solving again with it fixed")
                rec2, n2 = run_sfm(work, frames_dir, None, args.camera_model, args.overlap,
                               args.max_features, args.threads, args.mapper, True, focal_fixed,
                               True, (solve_w, solve_h))
            if rec2 is not None and rec2.num_reg_images() >= 0.8 * rec.num_reg_images():
                rec, n_models = rec2, n2
            else:
                lens_note += "; that solve failed, so the free-lens solve is kept"
                lens_source = "solved from camera motion (unreliable)"

    # ---- collect raw poses ------------------------------------------------
    cam = next(iter(rec.cameras.values()))
    f_px = float(cam.params[0])
    by_name = {rec.images[i].name: rec.images[i] for i in rec.reg_image_ids()}
    # A frame that sees very few solved points AND sits off the path (a jump) is
    # unreliable: treat it as unsolved (interpolated) rather than trust it.
    order_n = [n for n in names if n in by_name]
    if len(order_n) >= 5:
        cnt = np.array([by_name[n].num_points3D for n in order_n])
        Cs = np.array([by_name[n].projection_center() for n in order_n])
        st = np.linalg.norm(np.diff(Cs, axis=0), axis=1)
        med = max(float(np.median(st)), 1e-9)
        nb = np.r_[st[0], np.maximum(st[:-1], st[1:]), st[-1]]   # biggest step touching each frame
        floor = max(40, 0.1 * float(np.median(cnt)))
        bad = (cnt < floor) & (nb > 4 * med) & (nb > 0.01 * max(st.sum(), 1e-9))
        if 0 < bad.sum() < 0.3 * len(order_n):
            log(f"ignoring {int(bad.sum())} weakly tracked frame(s) that jump off the path; "
                "they are interpolated")
            for n in np.array(order_n)[bad]:
                del by_name[n]
    reg = np.array([n in by_name for n in names])
    idx_reg = np.flatnonzero(reg)

    R_wc = {}   # world->camera rotation, COLMAP convention (x right, y down, z fwd)
    C = {}      # camera centre in COLMAP world
    per_err, per_obs = {}, {}
    for k in idx_reg:
        img = by_name[names[k]]
        R, t = cam_from_world(img)
        R_wc[k], C[k] = R, -R.T @ t
        errs = [rec.points3D[p.point3D_id].error for p in img.points2D if p.has_point3D()]
        per_obs[k] = len(errs)
        per_err[k] = float(np.mean(errs)) if errs else float("nan")

    pts = np.array([p.xyz for p in rec.points3D.values()])
    cols = np.array([p.color for p in rec.points3D.values()], dtype=np.uint8)
    track_len = np.array([p.track.length() for p in rec.points3D.values()])
    centres = np.array([C[k] for k in idx_reg])

    # ---- align to a Blender-friendly world --------------------------------
    up0 = -np.mean([R_wc[k][1] for k in idx_reg], axis=0)   # camera "up" averaged
    up0 /= np.linalg.norm(up0)
    k0 = idx_reg[0]
    sub = idx_reg[np.linspace(0, len(idx_reg) - 1, min(12, len(idx_reg))).astype(int)]
    K = cam.calibration_matrix()
    vert = vertical_from_lines([cv2.imread(str(frames_dir / names[k])) for k in sub],
                               [R_wc[k] for k in sub], K, up0)
    ground = fit_ground(pts[track_len >= 3], centres, up0)
    up_source = "camera average"
    up = up0
    if vert is not None:
        up, up_source = vert[0], f"vertical lines ({vert[1]} segments)"
    elif ground is not None:
        up, up_source = ground[0], "ground plane"
    gh = ground_height(pts[track_len >= 3], centres, up)
    h0 = None
    if gh is not None:
        h0 = float(C[k0] @ up - gh[0])
        if h0 <= 0:
            h0 = None
    fwd = R_wc[k0][2]
    fwd = fwd - (fwd @ up) * up
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    Rw = np.stack([right, fwd, up])        # rows = new X, Y, Z in COLMAP world
    if h0 is not None:
        scale = args.camera_height / h0
        origin = C[k0] - h0 * up
        scale_note = (f"ground found ({gh[1]} points); scaled so the lens is "
                      f"{args.camera_height} m above it at frame 1; up from {up_source}")
    else:
        depth = np.median((pts - C[k0]) @ R_wc[k0][2])
        scale = 10.0 / max(depth, 1e-9)
        origin = C[k0] - (args.camera_height / scale) * up
        scale_note = ("no ground found; scale is a guess (median scene depth at "
                      f"frame 1 set to 10 m); up from {up_source}")

    def to_world(p):
        return scale * (np.asarray(p) - origin) @ Rw.T

    flip = np.diag([1.0, -1.0, -1.0])  # COLMAP camera -> Blender camera axes
    pos = np.full((n_frames, 3), np.nan)
    rot = np.full((n_frames, 3, 3), np.nan)
    for k in idx_reg:
        pos[k] = to_world(C[k])
        rot[k] = Rw @ R_wc[k].T @ flip

    # ---- fill gaps and optional smoothing ---------------------------------
    from scipy.spatial.transform import Rotation, Slerp
    rots_reg = Rotation.from_matrix(rot[idx_reg])
    slerp = Slerp(idx_reg, rots_reg)
    all_idx = np.arange(n_frames)
    clamped = np.clip(all_idx, idx_reg[0], idx_reg[-1])
    rot_all = slerp(clamped).as_matrix()
    pos_all = np.stack([np.interp(all_idx, idx_reg, pos[idx_reg, d]) for d in range(3)], 1)
    if args.smooth > 0:
        from scipy.ndimage import gaussian_filter1d
        pos_all = gaussian_filter1d(pos_all, args.smooth, axis=0, mode="nearest")
        q = Rotation.from_matrix(rot_all).as_quat()
        for i in range(1, len(q)):
            if q[i] @ q[i - 1] < 0:
                q[i] = -q[i]
        q = gaussian_filter1d(q, args.smooth, axis=0, mode="nearest")
        rot_all = Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()

    lens_mm = f_px / solve_w * args.sensor_width
    hfov = math.degrees(2 * math.atan(solve_w / (2 * f_px)))

    frames_out = []
    for i in range(n_frames):
        src_frame = i * args.step
        e = Rotation.from_matrix(rot_all[i]).as_euler("XYZ", degrees=True)
        frames_out.append({
            "frame": src_frame + 1,
            "time_s": round(src_frame / info["fps"], 4),
            "position_m": [round(float(v), 5) for v in pos_all[i]],
            "rotation_quat_wxyz": [round(float(v), 6) for v in rot_to_quat_wxyz(rot_all[i])],
            "rotation_euler_xyz_deg": [round(float(v), 3) for v in e],
            "solved": bool(reg[i]),
            "points_seen": int(per_obs.get(i, 0)),
            "reprojection_error_px": (round(per_err[i], 3) if i in per_err else None),
        })

    # ---- quality ----------------------------------------------------------
    steps = np.linalg.norm(np.diff(pos_all, axis=0), axis=1)
    path_len = float(steps.sum())
    jerk = np.linalg.norm(np.diff(pos_all, 2, axis=0), axis=1) if n_frames > 2 else np.zeros(1)
    jitter = float(np.sqrt(np.mean(jerk ** 2)) / max(np.mean(steps), 1e-9)) if path_len > 0 else 0.0
    ang = [math.degrees(Rotation.from_matrix(rot_all[i].T @ rot_all[i + 1]).magnitude())
           for i in range(n_frames - 1)]
    disp = pos_all[-1] - pos_all[0]
    depth0 = np.median((pts - C[k0]) @ R_wc[k0][2]) * scale
    baseline_ratio = float(np.linalg.norm(centres[-1] - centres[0]) * scale / max(depth0, 1e-9))
    mean_err = float(rec.compute_mean_reprojection_error())
    obs = np.array([per_obs[k] for k in idx_reg])
    solved_frac = float(reg.mean())
    longest_gap = int(max_gap(reg))

    verdict, reasons = grade(solved_frac, mean_err, int(obs.min()), baseline_ratio,
                             n_models, longest_gap, h0 is not None)
    med_step = float(np.median(steps)) if len(steps) else 0.0
    jump = float(steps.max() / med_step) if med_step > 1e-6 else 0.0
    if jump > 6 and steps.max() > 0.02 * max(path_len, 1e-9):
        k_j = int(np.argmax(steps))
        reasons = [r for r in reasons if r != "all checks passed"] + [
            f"the path jumps between frames {k_j * args.step + 1} and "
            f"{(k_j + 1) * args.step + 1} ({jump:.0f}x the usual step); the solve is "
            "probably broken there"]
        verdict = "poor"
    if lens_note:
        reasons = [r for r in reasons if r != "all checks passed"] + [lens_note]
        if "ASSUMED" in lens_note and verdict == "good":
            verdict = "usable"


    summary = {
        "video": video.name,
        "source": info,
        "frames_used": n_frames,
        "frame_step": args.step,
        "solve_resolution": [solve_w, solve_h],
        "mask": mask_method,
        "mapper": args.mapper,
        "verdict": verdict,
        "reasons": reasons,
        "solved_frames": int(reg.sum()),
        "solved_fraction": round(solved_frac, 3),
        "longest_unsolved_gap_frames": longest_gap,
        "separate_models": n_models,
        "mean_reprojection_error_px": round(mean_err, 3),
        "worst_frame_reprojection_error_px": round(float(np.nanmax(list(per_err.values()))), 3),
        "points_3d": int(len(pts)),
        "mean_track_length_frames": round(float(track_len.mean()), 1),
        "min_points_seen_in_a_frame": int(obs.min()),
        "median_points_seen_per_frame": int(np.median(obs)),
        "focal_length_px": round(f_px, 1),
        "lens_mm_at_sensor_width": round(lens_mm, 2),
        "lens_source": lens_source,
        "camera_turn_deg": round(rot_spread, 2),
        "sensor_width_mm": args.sensor_width,
        "horizontal_fov_deg": round(hfov, 2),
        "camera_height_m": args.camera_height,
        "scale_note": scale_note,
        "path_length_m": round(path_len, 3),
        "net_move_m_xyz": [round(float(v), 3) for v in disp],
        "total_rotation_deg": round(float(np.sum(ang)), 2),
        "max_rotation_per_frame_deg": round(float(np.max(ang)) if ang else 0.0, 3),
        "parallax_ratio": round(baseline_ratio, 3),
        "path_jitter": round(jitter, 3),
        "max_step_ratio": round(jump, 2),
        "smoothing_frames": args.smooth,
        "runtime_s": round(time.time() - t0, 1),
    }

    # ---- write outputs ----------------------------------------------------
    pts_w = to_world(pts)
    (out / "camera_path.json").write_text(json.dumps(
        {"summary": summary,
         "conventions": {
             "units": "metres", "up": "+Z", "frame_1_camera_faces": "+Y",
             "rotation": "camera-to-world, Blender camera axes (looks down its -Z, +Y up)",
             "frame": "1-based frame number of the source video"},
         "camera": {"lens_mm": round(lens_mm, 3), "sensor_width_mm": args.sensor_width,
                    "resolution": [info["width"], info["height"]], "fps": info["fps"]},
         "frames": frames_out}, indent=1))
    write_csv(out / "camera_path.csv", frames_out)
    write_ply(out / "points.ply", pts_w, cols)
    write_blender(out / "blender_import.py", summary, info, lens_mm, args.sensor_width,
                  frames_out, pts_w[track_len >= 3], cols[track_len >= 3], video)
    draw_preview(out / "path_preview.png", pos_all, rot_all, pts_w, reg)
    if not args.no_overlay:
        log("drawing check overlay")
        draw_overlay(out / "check_overlay.mp4", frames_dir, names, rec, by_name, cam,
                     Rw, origin, scale, info["fps"] / args.step)
    write_report(out / "report.md", summary)
    (out / "report.json").write_text(json.dumps(summary, indent=1))
    log(f"done in {summary['runtime_s']} s: {verdict}. Results in {out}")


def fixed_position_track(args, out, video, info, frames_dir, names, mask_dir,
                         solve_w, solve_h, t0) -> bool:
    """Track a camera that turns and zooms but does not travel (see ptz.py)."""
    from scipy.spatial.transform import Rotation, Slerp
    from ptz import solve_ptz, rotation_spread_deg
    if args.lens:
        f0, lens_source = args.lens / args.sensor_width * solve_w, f"given ({args.lens} mm)"
    else:
        f0, lens_source = fallback_focal(args, frames_dir, names, solve_w)
    res, _ = solve_ptz(frames_dir, names, mask_dir, f0, log=log)
    good = [i for i, r in enumerate(res) if r is not None]
    if len(good) < 3:
        return False
    n = len(names)
    R_c2w = np.array([res[i]["R_c2w"] for i in good])
    fs = np.array([res[i]["focal_px"] for i in good])
    # world 'up' from vertical lines if possible, else frame-1 camera's up
    up0 = np.array([0.0, -1.0, 0.0])
    sub = [good[k] for k in np.linspace(0, len(good) - 1, min(12, len(good))).astype(int)]
    K = np.array([[f0, 0, solve_w / 2], [0, f0, solve_h / 2], [0, 0, 1.0]])
    vert = vertical_from_lines([cv2.imread(str(frames_dir / names[i])) for i in sub],
                               [res[i]["R_c2w"].T for i in sub], K, up0)
    up, up_source = (vert[0], "vertical lines") if vert is not None else (up0, "frame 1 camera")
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    Rw = np.stack([np.cross(fwd, up), fwd, up])
    flip = np.diag([1.0, -1.0, -1.0])
    rots = np.array([Rw @ R @ flip for R in R_c2w])
    all_idx = np.arange(n)
    rot_all = Slerp(good, Rotation.from_matrix(rots))(np.clip(all_idx, good[0], good[-1])).as_matrix()
    f_all = np.interp(all_idx, good, fs)
    pos = [0.0, 0.0, args.camera_height]
    frames_out = []
    for i in range(n):
        src = i * args.step
        r = res[i]
        frames_out.append({
            "frame": src + 1, "time_s": round(src / info["fps"], 4),
            "position_m": pos,
            "rotation_quat_wxyz": [round(float(v), 6) for v in rot_to_quat_wxyz(rot_all[i])],
            "rotation_euler_xyz_deg": [round(float(v), 3) for v in
                                       Rotation.from_matrix(rot_all[i]).as_euler("XYZ", degrees=True)],
            "lens_mm": round(float(f_all[i] / solve_w * args.sensor_width), 3),
            "solved": r is not None,
            "points_seen": int(r["inliers"]) if r else 0,
            "reprojection_error_px": round(r["residual_px"], 3) if r else None,
        })
    spread = rotation_spread_deg(R_c2w)
    zoom = float(fs.max() / fs.min() - 1)
    resid = float(np.median([res[i]["residual_px"] for i in good[1:]])) if len(good) > 1 else 0.0
    static = spread < 0.15 and zoom < 0.006
    kind = ("locked off (static)" if static else
            "zooming" if zoom > 0.02 and spread < 1 else "panning/tilting on the spot")
    reasons = [f"the camera does not travel; it is {kind}",
               f"position is fixed at {args.camera_height} m; rotation and zoom are tracked"]
    if resid > 1.0:
        reasons.append(f"background fit is loose ({resid:.2f} px): the camera may be moving "
                       "slightly or the clip's background is shifting")
    if "ASSUMED" in lens_source:
        reasons.append(f"lens {lens_source}")
    solved_frac = len(good) / n
    if solved_frac < 1:
        reasons.append(f"{solved_frac:.0%} of frames matched the background; the rest are "
                       "interpolated (usually where the subject fills the frame)")
    verdict = "good" if resid <= 1.0 and solved_frac >= 0.9 else "usable"
    lens_mm = float(f0 / solve_w * args.sensor_width)
    summary = {"video": video.name, "source": info, "mode": "fixed position", "verdict": verdict,
               "reasons": reasons, "frames_used": n, "solved_fraction": round(solved_frac, 3),
               "camera_motion": kind, "rotation_range_deg": round(spread, 3),
               "zoom_range_pct": round(100 * zoom, 2), "background_fit_px": round(resid, 3),
               "lens_mm_at_frame_1": round(lens_mm, 2), "lens_source": lens_source,
               "up_source": up_source, "runtime_s": round(time.time() - t0, 1)}
    (out / "camera_path.json").write_text(json.dumps(
        {"summary": summary,
         "conventions": {"units": "metres", "up": "+Z", "frame_1_camera_faces": "+Y",
                         "rotation": "camera-to-world, Blender camera axes",
                         "frame": "1-based frame number of the source video"},
         "camera": {"lens_mm": round(lens_mm, 3), "sensor_width_mm": args.sensor_width,
                    "resolution": [info["width"], info["height"]], "fps": info["fps"]},
         "frames": frames_out}, indent=1))
    write_csv(out / "camera_path.csv", frames_out)
    write_blender(out / "blender_import.py", summary, info, lens_mm, args.sensor_width,
                  frames_out, np.zeros((0, 3)), np.zeros((0, 3), np.uint8), video)
    (out / "report.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text("\n".join([
        f"# Camera track: {video.name}", "",
        f"**Verdict: {verdict}.** " + " ".join(r[0].upper() + r[1:] + "." for r in reasons), "",
        "| | |", "|---|---|",
        f"| Camera motion | {kind} |",
        f"| Rotation range | {spread:.2f} deg |",
        f"| Zoom range | {100 * zoom:.1f}% |",
        f"| Background fit | {resid:.2f} px median |",
        f"| Frames matched | {len(good)} of {n} |",
        f"| Lens at frame 1 | {lens_mm:.1f} mm ({lens_source}) |",
        f"| Runtime | {summary['runtime_s']} s |", ""]))
    log(f"done: {verdict}, camera {kind}. Results in {out}")
    return True


def apply_sidecar(args, video: Path) -> None:
    """Camera settings saved next to the clip (for example by Story Creator):
    <clip>.camera.json or <clip name without extension>.camera.json, e.g.
    {"lens_mm": 35, "sensor_width_mm": 36, "camera_height_m": 1.6}.
    Command-line options win over the file."""
    for cand in (video.with_name(video.name + ".camera.json"),
                 video.with_name(video.stem + ".camera.json")):
        if cand.exists():
            try:
                d = json.loads(cand.read_text())
            except (OSError, ValueError) as e:
                log(f"could not read {cand.name}: {e}")
                break
            if args.lens is None and d.get("lens_mm"):
                args.lens = float(d["lens_mm"])
            if args.sensor_width is None and d.get("sensor_width_mm"):
                args.sensor_width = float(d["sensor_width_mm"])
            if args.camera_height is None and d.get("camera_height_m"):
                args.camera_height = float(d["camera_height_m"])
            log(f"camera settings from {cand.name}: lens {args.lens} mm")
            break
    if args.sensor_width is None:
        args.sensor_width = 36.0
    if args.camera_height is None:
        args.camera_height = 1.6


def max_gap(reg: np.ndarray) -> int:
    best = cur = 0
    for r in reg:
        cur = 0 if r else cur + 1
        best = max(best, cur)
    return best


def grade(solved, err, min_obs, parallax, models, gap, ground):
    reasons = []
    score = 0
    if solved < 0.9:
        reasons.append(f"only {solved:.0%} of frames solved; the rest are interpolated")
        score += 2
    elif solved < 1.0:
        reasons.append(f"{solved:.0%} of frames solved; gaps are interpolated")
        score += 1 if gap > 3 else 0
    if err > 1.5:
        reasons.append(f"high reprojection error ({err:.2f} px): the clip is not "
                       "geometrically consistent, so the path is approximate")
        score += 2
    elif err > 0.9:
        reasons.append(f"moderate reprojection error ({err:.2f} px)")
        score += 1
    if min_obs < 60:
        reasons.append(f"some frames see very few background points ({min_obs})")
        score += 1
    if parallax < 0.02:
        reasons.append("the camera barely moves relative to scene depth, so the "
                       "position (not the rotation) is weakly determined")
        score += 1
    if models > 1:
        reasons.append(f"the solve broke into {models} pieces; only the largest is used")
        score += 1
    if not ground:
        reasons.append("no ground plane found, so scale and height are guesses")
        score += 1
    verdict = "good" if score == 0 else "usable" if score <= 2 else "poor"
    if not reasons:
        reasons.append("all checks passed")
    return verdict, reasons


def write_failure(out: Path, video: Path, n: int) -> None:
    (out / "report.md").write_text(
        f"# Camera track: {video.name}\n\n**Failed.** No camera solve could be made "
        f"from {n} frames. Usual causes: the camera does not move (pure pan or "
        "static shot with no parallax), the background is hidden by the subject, "
        "or the clip's background changes shape between frames.\n")


def write_csv(path: Path, frames: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz",
                    "rx_deg", "ry_deg", "rz_deg", "solved", "points_seen",
                    "reprojection_error_px"])
        for f in frames:
            w.writerow([f["frame"], f["time_s"], *f["position_m"], *f["rotation_quat_wxyz"],
                        *f["rotation_euler_xyz_deg"], int(f["solved"]), f["points_seen"],
                        "" if f["reprojection_error_px"] is None else f["reprojection_error_px"]])


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    with path.open("w") as fh:
        fh.write("ply\nformat ascii 1.0\n"
                 f"element vertex {len(pts)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\n"
                 "property uchar blue\nend_header\n")
        for p, c in zip(pts, cols):
            fh.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")


BLENDER_TEMPLATE = r'''# Generated by camtrack.py. In Blender: Scripting tab > Open this file > Run Script.
# Creates "TrackedCamera" (keyframed on every frame) under an empty "CameraTrack".
# Move, rotate or scale the "CameraTrack" empty to line the shot up with your set.
import bpy, json, os
from mathutils import Quaternion

DATA = json.loads(r"""__DATA__""")
VIDEO = r"""__VIDEO__"""

scn = bpy.context.scene
cam_info = DATA["camera"]
scn.render.resolution_x, scn.render.resolution_y = cam_info["resolution"]
fps = cam_info["fps"]
scn.render.fps = round(fps)
scn.render.fps_base = round(fps) / fps
frames = DATA["frames"]
scn.frame_start = frames[0]["frame"]
scn.frame_end = frames[-1]["frame"]

name = DATA["name"]
root = bpy.data.objects.new(f"CameraTrack_{name}", None)
root.empty_display_type = "ARROWS"
scn.collection.objects.link(root)

cd = bpy.data.cameras.new(f"TrackedCamera_{name}")
cd.lens = cam_info["lens_mm"]
cd.sensor_width = cam_info["sensor_width_mm"]
cd.sensor_fit = "HORIZONTAL"
cd.clip_start, cd.clip_end = 0.05, 2000
cam = bpy.data.objects.new(f"TrackedCamera_{name}", cd)
cam.parent = root
cam.rotation_mode = "QUATERNION"
scn.collection.objects.link(cam)
scn.camera = cam

prev = None
for f in frames:
    cam.location = f["position_m"]
    q = Quaternion(f["rotation_quat_wxyz"])
    if prev is not None and q.dot(prev) < 0:
        q.negate()
    prev = q
    cam.rotation_quaternion = q
    cam.keyframe_insert("location", frame=f["frame"])
    cam.keyframe_insert("rotation_quaternion", frame=f["frame"])
    if "lens_mm" in f:
        cd.lens = f["lens_mm"]
        cd.keyframe_insert("lens", frame=f["frame"])
ad = cam.animation_data.action
curves = getattr(ad, "fcurves", None)
if curves is None:  # Blender 4.4+ layered actions
    curves = [c for l in ad.layers for s in l.strips for b in s.channelbags for c in b.fcurves]
for fc in curves:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"

# Background points the camera was solved against (for lining up your set).
pts = DATA["points"]
me = bpy.data.meshes.new(f"TrackPoints_{name}")
me.from_pydata([tuple(p) for p in pts], [], [])
pobj = bpy.data.objects.new(f"TrackPoints_{name}", me)
pobj.parent = root
scn.collection.objects.link(pobj)

# Show the original clip behind the camera view, to check the match.
if os.path.exists(VIDEO):
    clip = bpy.data.movieclips.load(VIDEO)
    cd.show_background_images = True
    bg = cd.background_images.new()
    bg.source = "MOVIE_CLIP"
    bg.clip = clip
    bg.alpha = 0.6
    bg.frame_method = "FIT"
print("CameraTrack created:", DATA["summary"]["verdict"], DATA["summary"]["reasons"])
'''


def write_blender(path, summary, info, lens_mm, sensor_w, frames, pts, cols, video):
    if len(pts) > 40000:
        sel = np.random.default_rng(0).choice(len(pts), 40000, replace=False)
        pts = pts[sel]
    data = {
        "name": Path(summary["video"]).stem[:40],
        "summary": {"verdict": summary["verdict"], "reasons": summary["reasons"]},
        "camera": {"lens_mm": round(lens_mm, 3), "sensor_width_mm": sensor_w,
                   "resolution": [info["width"], info["height"]], "fps": info["fps"]},
        "frames": [{k: f[k] for k in ("frame", "position_m", "rotation_quat_wxyz", "lens_mm")
                    if k in f} for f in frames],
        "points": [[round(float(v), 3) for v in p] for p in pts],
    }
    txt = BLENDER_TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    txt = txt.replace("__VIDEO__", str(video))
    path.write_text(txt)


def draw_preview(path, pos, rot, pts, reg):
    """Top view (X/Y) and side view (Y/Z) of the camera path with scene points."""
    size, pad = 700, 40
    panels = []
    for axes, title in (((0, 1), "top view (X right, Y forward)"),
                        ((1, 2), "side view (Y forward, Z up)")):
        a, b = axes
        img = np.full((size, size, 3), 255, np.uint8)
        allp = np.vstack([pos[:, axes]])
        lo, hi = allp.min(0), allp.max(0)
        span = max(float((hi - lo).max()), 1e-3) * 1.6 + 0.5
        mid = (lo + hi) / 2

        def px(p):
            q = (np.asarray(p)[..., [a, b]] - mid) / span * (size - 2 * pad)
            return np.stack([size / 2 + q[..., 0], size / 2 - q[..., 1]], -1).astype(int)

        sp = px(pts)
        ok = (sp >= 0).all(1) & (sp < size).all(1)
        for x, y in sp[ok][::max(1, ok.sum() // 6000)]:
            img[y, x] = (180, 180, 180)
        cp = px(pos)
        for i in range(len(cp) - 1):
            cv2.line(img, tuple(cp[i]), tuple(cp[i + 1]),
                     (40, 120, 230) if reg[i] and reg[i + 1] else (0, 0, 220), 2)
        for i in range(0, len(cp), max(1, len(cp) // 12)):
            d = rot[i] @ np.array([0, 0, -1.0])  # viewing direction
            tip = px(pos[i] + d * span * 0.08)
            cv2.arrowedLine(img, tuple(cp[i]), tuple(tip), (30, 160, 30), 1, tipLength=0.3)
        cv2.circle(img, tuple(cp[0]), 6, (0, 170, 0), -1)
        cv2.circle(img, tuple(cp[-1]), 6, (0, 0, 200), -1)
        cv2.putText(img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        bar = 10 ** math.floor(math.log10(span / 4))
        blen = int(bar / span * (size - 2 * pad))
        cv2.line(img, (10, size - 15), (10 + blen, size - 15), (0, 0, 0), 2)
        cv2.putText(img, f"{bar:g} m", (14 + blen, size - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1)
        panels.append(img)
    cv2.imwrite(str(path), np.hstack(panels))


def draw_overlay(path, frames_dir, names, rec, by_name, cam, Rw, origin, scale, fps):
    """Ground grid + solved points drawn on each frame. Grid should stick to the floor."""
    # 1 m grid, 20 m x 40 m, in the aligned world, mapped back to COLMAP world
    lines = []
    for x in np.arange(-10, 10.01, 1.0):
        lines.append(np.linspace([x, -5, 0], [x, 35, 0], 80))
    for y in np.arange(-5, 35.01, 1.0):
        lines.append(np.linspace([-10, y, 0], [10, y, 0], 40))
    lines = [(l / scale) @ Rw + origin for l in lines]
    first = cv2.imread(str(frames_dir / names[0]))
    h, w = first.shape[:2]
    tmp = path.with_suffix(".avi")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    K = cam.calibration_matrix()
    for name in names:
        img = cv2.imread(str(frames_dir / name))
        im = by_name.get(name)
        if im is None:
            cv2.putText(img, "NOT SOLVED (interpolated)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        else:
            R, t = cam_from_world(im)
            for l in lines:
                pc = l @ R.T + t
                okz = pc[:, 2] > 0.05
                uv = (pc @ K.T)
                uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9)
                for i in range(len(l) - 1):
                    if okz[i] and okz[i + 1] and np.all(np.abs(uv[i:i + 2]) < 4 * max(w, h)):
                        cv2.line(img, tuple(uv[i].astype(int)), tuple(uv[i + 1].astype(int)),
                                 (255, 200, 0), 1, cv2.LINE_AA)
            for p in im.points2D:
                if p.has_point3D():
                    X = rec.points3D[p.point3D_id].xyz
                    pc = R @ X + t
                    u = K @ pc
                    u = (u[:2] / u[2]).astype(int)
                    cv2.circle(img, tuple(u), 2, (0, 255, 0), -1)
        vw.write(img)
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", str(path)], check=True)
    tmp.unlink()


def write_report(path: Path, s: dict) -> None:
    lines = [
        f"# Camera track: {s['video']}",
        "",
        f"**Verdict: {s['verdict']}.** " + " ".join(r[0].upper() + r[1:] + "." for r in s["reasons"]),
        "",
        "| | |", "|---|---|",
        f"| Frames solved | {s['solved_frames']} of {s['frames_used']} ({s['solved_fraction']:.0%}), longest gap {s['longest_unsolved_gap_frames']} |",
        f"| Mean reprojection error | {s['mean_reprojection_error_px']} px (worst frame {s['worst_frame_reprojection_error_px']} px) at {s['solve_resolution'][0]}x{s['solve_resolution'][1]} |",
        f"| Background points | {s['points_3d']}, each seen in {s['mean_track_length_frames']} frames on average |",
        f"| Points per frame | median {s['median_points_seen_per_frame']}, fewest {s['min_points_seen_in_a_frame']} |",
        f"| Lens | {s['lens_mm_at_sensor_width']} mm on a {s['sensor_width_mm']} mm sensor ({s['horizontal_fov_deg']} deg horizontal), {s['lens_source']} |",
        f"| Path length | {s['path_length_m']} m, net move X/Y/Z {s['net_move_m_xyz']} m |",
        f"| Rotation | {s['total_rotation_deg']} deg in total, at most {s['max_rotation_per_frame_deg']} deg per frame |",
        f"| Parallax ratio | {s['parallax_ratio']} (camera move / scene depth; under 0.02 means position is weak) |",
        f"| Path jitter | {s['path_jitter']} (frame-to-frame wobble relative to speed; lower is steadier) |",
        f"| Scale | {s['scale_note']} |",
        f"| Moving objects masked | {s['mask']} |",
        f"| Runtime | {s['runtime_s']} s |",
        "",
        "Check `check_overlay.mp4`: the blue 1 m ground grid and green points should stay",
        "glued to the scene. Where they slide, the clip's background is changing shape",
        "and the path there is approximate.",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
