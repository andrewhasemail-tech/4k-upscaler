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

## Camera settings file (for Story Creator)

If a file named `<clip>.camera.json` (or `<clip name without extension>.camera.json`)
sits next to the clip, the tracker reads it, so the app that made the shot can pass
the lens it chose:

```json
{"lens_mm": 35, "sensor_width_mm": 36, "camera_height_m": 1.6}
```

All keys are optional; command-line options win over the file.

## Options that matter

* `--camera-height` (m): lens height above the ground at frame 1. A single clip
  can't know real-world size, so this sets the scale. Default 1.6.
* `--lens` (mm, 36 mm sensor): give it if you know it (for example from the prompt).
  It is the single biggest factor in on-screen accuracy. Otherwise the tracker
  re-solves from several starting lenses; if they agree, the camera move has
  measured the lens. If they don't (straight push-ins, some slides), it estimates
  the lens from the picture with DepthPro (if `torch` and `transformers` are
  installed; roughly ±15%), then from straight lines, then assumes
  `--default-lens` (35 mm), and says which in the report.
* `--mask auto|yolo|none`: people, animals and vehicles are masked out of the
  solve with YOLOv8 segmentation when `ultralytics` is installed.
* `--mapper auto|incremental|global`: auto (default) runs one solver and falls
  back to the other if the solve isn't clean (split, jumps, weak frames, high error).
* `--min-travel` (default 0.03): if the camera moves less than this fraction of
  the scene depth, it is tracked as a fixed-position camera (locked off, pan,
  tilt, zoom) from background homographies, which is steadier than a 3D solve.
  Many AI clips are like this.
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

## Measured accuracy

On Blender test clips with a known camera path (960x540 renders, 72 frames):

| Test shot | Lens error | Position error | Rotation error | On-screen error at 4K (after lining up once) | Frame-to-frame wobble at 4K |
|---|---|---|---|---|---|
| Push-in, outdoor, walking figure | +0.0% | 0.5 cm | 0.03° | 0.2 px | 0.10 px |
| Sideways slide, outdoor | -3.6% | 4.2 cm | 0.17° | 39.5 px | 0.02 px |
| Orbit, outdoor, walking figure | +0.2% | 2.1 cm | 0.04° | 2.3 px | 0.02 px |
| Handheld walk, outdoor, walking figure | +0.3% | 0.8 cm | 0.04° | 3.6 px | 0.10 px |
| Crane up, outdoor | +0.4% | 2.1 cm | 0.05° | 5.0 px | 0.12 px |
| Pan on the spot, outdoor | +1.7% | 54.9 cm | 1.00° | 35.5 px | 1.24 px |
| Handheld walk, indoor, walking figure | +0.0% | 0.3 cm | 0.03° | 0.2 px | 0.05 px |
| Sideways slide, indoor | -6.5% | 7.3 cm | 0.22° | 71.2 px | 0.03 px |

Position and rotation are tracked to millimetres and hundredths of a degree on
every move except a pan on the spot. The on-screen error is dominated by the lens:
the slides measured it 3.6% and 6.5% off, which shifts image edges by 40 to 70 px
at 4K. The push-in's lens could not be measured and the 35 mm default happened to
be right. Give `--lens` when you know it.

## Limits

* AI clips are not perfectly 3D-consistent. The reprojection error in the
  report measures how far the clip departs from a real camera; above about
  1.5 px the path is approximate.
* Scale and placement come from the ground and `--camera-height`; expect to
  nudge the `CameraTrack` empty to fit your set.
* A pure pan (camera turning on the spot) fixes rotation and lens well but not
  position, because there is no parallax; the report flags this.
