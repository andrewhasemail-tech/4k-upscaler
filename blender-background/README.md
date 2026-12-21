# Blender background from a camera track

Stage two of the pipeline: turn a tracked Seedance clip (from `camera-tracker`) into a Blender
scene that renders the clip's background from the tracked camera, then measure how well the
render lines up with the original.

```
uv venv -p 3.11 venv && . venv/bin/activate && uv pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1           # only if cas-server.xethub.hf.co is blocked
ffmpeg -i shot.mp4 src/f%04d.png
python masks.py src masks                              # people/animals, per frame
python depth.py src depth 1,25,49,73,97,121,145        # DepthPro, ~1.5 min a frame on CPU
python build_scene.py --track TRACK_DIR --frames src --depth depth --masks masks \
       --keys 1,25,49,73,97,121,145 --assign forward --out out/shot_bg.blend
python render.py out/shot_bg.blend out/r               # Cycles CPU, emission only
python compare.py out/r src masks out/cmp              # per-frame shift (px) and PSNR
python video.py out/r src out/original_vs_blender.mp4
```

`TRACK_DIR` is a `camera-tracker` output folder (`camera_path.json`, `points.ply`).

## How it works
1. Each keyframe's DepthPro depth is rescaled to the tracked geometry: the solve's 3D points plus
   dense depths triangulated from optical flow to frames 24-48 later (`tridepth.py`), with a robust
   linear fit and then a smooth per-pixel correction.
2. The corrected depth is unprojected through the tracked camera into a mesh, textured with the
   frame (emission shader), people cut out and inpainted.
3. `--assign forward` shows each mesh from its keyframe until the next (right for push-ins, where
   nothing new enters at the edges); `--assign nearest` uses the closest keyframe.
4. `compare.py` measures the leftover motion between render and original with DIS optical flow,
   outside people.

First result (Seedance kitchen push-in, 35 mm track): median shift 0.25 px, 90th percentile
1.95 px on average, worst frame 4.65 px, at 1280x720.
