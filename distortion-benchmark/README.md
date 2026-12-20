# Distortion benchmark: real 4K footage vs our renders

Three measurements that run the same way on any clip (real footage, a Blender
render, or an AI-generated video), so we can say how far our shots are from a
real camera. All pixel numbers are "4K pixels": every clip is scaled so its
long side is 3840 px before measuring.

## The target range (12 real 4K clips)

| Measurement | What it asks | Real footage, typical (10th to 90th percentile) | Real, worst clip |
|---|---|---|---|
| **3D wobble** (px) | Do all points move like one solid 3D world? | 0.13 to 0.38 | 0.63 |
| **Line bend** (px) | Do straight edges stay straight over half a second? | 0.25 to 0.56 | 0.99 (wide-angle lens, walking) |
| **Detail change** (% per second) | Does fine texture survive the camera move? | -1% to +2% | -3.4% |

## Our clips against it

| Clip | 3D wobble | Line bend | Detail change per s | Detail at end vs start |
|---|---|---|---|---|
| House orbit | 0.10 ✅ | 0.81 ⚠️ | -1% ✅ | 99% |
| House push-in | 0.16 ✅ | 0.88 ⚠️ | **-32%** ❌ | 29% |
| House push-in, two stills | 0.18 ✅ | 0.78 ⚠️ | **-29%** ❌ | 34% |
| Bedroom v1 (1080p) | 0.27 ✅ | 0.37 ✅ | -5% ❌ (mild) | 80% |
| Bedroom v2, modelled bed | 0.26 ✅ | 0.36 ✅ | -5% ❌ (mild) | 80% |
| Bedroom v3, 3D furniture | 0.28 ✅ | 0.32 ✅ | -5% ❌ (mild) | 81% |
| Seedance kitchen (720p) | 0.35 ✅ | 0.49 ✅ | -2% ⚠️ | 91% |
| Seedance zoom (720p) | 0.58 ⚠️ | 0.62 ⚠️ | -8% ❌ | 62% |
| Seedance zoom, our 4K upscale | 0.44 ⚠️ | 0.69 ⚠️ | -16% ❌ | 26% |

✅ inside the typical real range, ⚠️ between typical and the worst real clip,
❌ outside anything real footage did.

What it says:

* **Detail is the big gap.** Real footage keeps its fine texture as the camera
  moves (new detail appears as you get closer). Our house push-ins lose about a
  third of it every second, ending at 29-34% of the starting detail. A second
  still only helped a little (34% vs 29%). See `images/chart_detail_over_time.png`
  and `images/2_detail_real_vs_ours.jpg`.
* **Lines bend about 2.5x more on the house than on real house footage**
  (0.78-0.88 px vs 0.31-0.34 px for the real drone shots of houses). This is the
  "wavy lines" fault. The bedroom is already inside the real range.
* **3D wobble is fine for our renders by construction**: a Blender render is a
  real 3D scene, so it always scores as solid. This number is for judging AI
  video: Seedance sits at the top of the real range, and its zoom clip is
  beyond the typical range.

Cross-check: real camera photo sequences (Mip-NeRF 360 room, kitchen, counter,
garden) gave 3D wobble 0.22-0.33 and line bend 0.27-0.69, consistent with the
video clips.

## How each number is measured (`measure.py`)

1. **3D wobble.** SIFT features are matched between frames 0.5 s apart. A rigid
   scene seen by a moving camera has to obey one epipolar geometry (a fundamental
   matrix). We fit it and report the median distance (Sampson error) of matched
   points from it. Lens distortion and rolling shutter put real footage at
   0.1-0.6 px; a non-rigid "boiling" or warping picture goes higher.
2. **Line bend.** Long straight edges (LSD) are found in one frame, followed
   0.5 s forward with optical flow (forward-backward checked), snapped to the
   edge in the new frame, and a straight line is fitted. We report the RMS
   sideways distance of the edge from straight.
3. **Detail change.** For each frame, the share of texture energy in the finest
   band (true 4K detail, below a 1 px blur) compared with the next band down
   (detail a 1080p picture would also have), over textured 128 px tiles. We
   report how this changes per second relative to the first frames.

Checks that the measurements respond to faults (a real clip distorted on purpose):

| Fault added to a real clip | 3D wobble | Line bend |
|---|---|---|
| none | 0.17 | 0.33 |
| 2 px ripple, 100-300 px wavelength, drifting | 0.64 | 0.72 |
| 4 px slow warp, 1600 px wavelength | 0.83 | 0.38 |
| Softened to 960 px wide and back | 0.24 | 0.34 |

## Footage

Free 4K clips from Pexels (Pexels licence, free to use), seconds 1-7 of each:
house exteriors 19120224, 19120253, 8263308, 5732002; interiors 7578540,
7578547, 7578552, 19228172, 19227399, 16641601, 10135236, 15887293
(`https://www.pexels.com/video/<id>/`). Photo sequences from Mip-NeRF 360
(Google Research).

## Running it

```
python3 measure.py NAME clip.mp4 --dur-s 6       # writes results/NAME.json
python3 detail_run.py                            # adds the detail-over-time series
python3 viz.py out/prefix clip.mp4 TIME_S 0.5     # pictures for one moment
```

Needs `opencv-python-headless`, `numpy`, `matplotlib`. The clip paths in
`run_all.sh` and `detail_run.py` point at the project files folder.
