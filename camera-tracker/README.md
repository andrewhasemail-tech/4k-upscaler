# Camera tracker

Recovers where the camera is and how it moves in a video clip (for example a
Seedance shot), and hands that camera to Blender, so a high-resolution Blender
set can be rendered from the same viewpoint, frame by frame, and compared with
or used to upscale the clip.

```
pip install -r requirements.txt
python camtrack.py shot.mp4 --out tracked/shot --camera-height 1.6
```

Then in Blender: **Scripting > Open > `tracked/shot/blender_import.py` > Run Script**.
That creates `TrackedCamera_<shot>` keyframed on every frame, with the clip shown
behind it, plus the solved background points, all parented to an empty
`CameraTrack_<shot>`. Move, rotate or scale that empty to line the track up with
your set; the camera's motion stays intact.

## What you get

| File | What it is |
|---|---|
| `camera_path.json` / `.csv` | Per frame: position (m), rotation (quaternion and Euler), whether the frame was solved, points seen, error |
| `blender_import.py` | Creates the camera, lens, frame range, frame rate and resolution in Blender |
| `points.ply` | The background points the camera was solved against, in the same coordinates |
| `check_overlay.mp4` | The clip with a 1 m ground grid and the solved points drawn on it. If they stay glued to the scene, the track is right |
| `path_preview.png` | Top and side view of the path |
| `report.md` / `.json` | Accuracy numbers and a plain verdict: good, usable or poor |

Coordinates match Blender: metres, Z up, ground at Z = 0, the camera at frame 1
standing above the origin and facing +Y.

## Options that matter

* `--camera-height` (m): lens height above the ground at frame 1. A single clip
  can't know real-world size, so this sets the scale. Default 1.6.
* `--lens` (mm, 36 mm sensor): give it if you know it (for example from the prompt).
  When the camera turns at least `--min-turn` degrees (default 6) the lens is
  measured from the motion. A camera that only slides or pushes straight in
  gives no handle on the lens, so the tracker then estimates it from the picture
  (DepthPro, if `torch` and `transformers` are installed), from straight lines,
  or assumes `--default-lens` (35 mm) and says so in the report.
* `--mask auto|yolo|none`: people, animals and vehicles are masked out of the
  solve with YOLOv8 segmentation when `ultralytics` is installed.
* `--mapper incremental|global`: incremental (default) is the most accurate;
  global is faster on long clips.
* `--smooth N`: optional Gaussian smoothing of the path, in frames.

## How it works

1. Frames are extracted with ffmpeg; moving objects are masked.
2. SIFT features are matched between neighbouring frames and COLMAP solves the
   camera for every frame and the 3D background points (structure from motion).
3. The world is aligned: "up" from vertical lines in the scene (or the ground
   plane), ground height from the lowest layer of points, scale from
   `--camera-height`.
4. Unsolved frames, if any, are interpolated and flagged.

## Measuring accuracy (`bench/`)

`bench/run_bench.sh TEXTURES OUT` renders test clips in Blender with a known
camera path (dolly, truck, orbit, handheld, crane, pan; outdoor yard and indoor
room, some with a walking figure), tracks them, and scores the result against
the truth with `bench/evaluate.py`. Needs `blender` and `xvfb-run`; textures can
be any few diffuse .jpg files (we used Poly Haven CC0 textures).

## Limits

* AI clips are not perfectly 3D-consistent. The reprojection error in the
  report measures how far the clip departs from a real camera; above about
  1.5 px the path is approximate.
* Scale and placement come from the ground and `--camera-height`; expect to
  nudge the `CameraTrack` empty to fit your set.
* A pure pan (camera turning on the spot) fixes rotation and lens well but not
  position, because there is no parallax; the report flags this.
