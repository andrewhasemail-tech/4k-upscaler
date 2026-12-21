# Reference index (real 4K footage) — first case: foot contact shadows

Builds a searchable index of real 4K clips, described the same way as our generated shots, so a generated
clip can be matched to real footage shot from a similar angle doing a similar thing, and scored against it.

## Pieces
- `sources.json` — every indexed clip: source page, file URL, licence, title, lighting (checked by eye).
- `describe.py` — per frame: person mask (rembg u2net_human_seg, two passes), pose (MediaPipe pose landmarker heavy)
  turned into body-part states (knee bend, foot pitch, torso lean, arm swing, head turn, stride, facing angle),
  camera from vanishing points (LSD segments + RANSAC, same method as `house-3d/scripts/vp.py`: horizon, pitch, roll,
  focal, camera height on the person), and foot contact shadows (floor darkening profile under each sole, measured
  against clean floor in the same rows beside the foot).
- `score.py index` — merges the descriptions into one index with tags (action, framing, facing, camera height/tilt, lighting).
- `score.py score` — matches each target foot to real planted feet with similar facing, camera pitch, camera height,
  stride and the same kind of light (soft vs hard never mixed), then scores contact darkness, darkest point,
  where the darkest point sits, detachment gap and shadow reach. Writes a JSON score and a side-by-side image.
- `foot_viz.py` — foot crops with the sole line and the measured shadow profile, for checking by eye.

## Run
```
pip install "rembg[cpu]" mediapipe opencv-python scipy   # mediapipe also needs libegl1 libgles2
# models: pose_landmarker_heavy.task from storage.googleapis.com/mediapipe-models (MI_MODELS dir)
ffmpeg -i clip.mp4 -t 30 -vf fps=4 -q:v 2 frames/ID/f_%04d.jpg
python describe.py frames/ID desc/ID.json --fps 4 --name pexels_ID
python score.py index desc index.json
python score.py score index.json desc/maria_v7.json out/ --frames-root frames --target-frames frames/maria_v7
```

## Known limits (v1)
- Sole finding uses the bottom of the person mask; with dark shoes on darker floor the mask can drop the shoe,
  and with no pose it can take a hand or hem for a foot. With pose, soles must sit at a heel/toe/ankle landmark.
- Feet at the very bottom of frame leave little floor to measure; those feet are skipped.
- Facing angle and framing come from pose and are rough when only legs are in shot.
