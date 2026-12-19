# Character body models (stage three: anatomy correction)

Rigged, fixed-proportion 3D bodies for recurring AI characters. A model is placed in Blender with the
tracked camera and the tracked skeleton motion of a shot, rendered, and compared frame by frame with the
generated video, so only body parts that disagree (stretched limbs, wrong hands) get redrawn.
The model enforces anatomy only; the character's look still comes from the character sheet.

## Maria (`maria/`)

| File | What it is |
|---|---|
| `model/maria_body.blend` | Mesh `Maria_body` + armature `Maria_rig` (163 bones, MakeHuman default rig: spine, neck, head, face, fingers, toes). Opens in Blender 4.2+ (built with 5.3). |
| `model/maria_body.glb`, `model/maria_body.fbx` | Same body and rig for other tools. |
| `model/maria_bone_lengths.json` | Every bone's length and parent, plus the main segment lengths in metres. |
| `model/body_parts_legend.json` | Colour of each of the 14 body parts in the `body_parts` colour attribute. |
| `maria_params.json` | The fitted shape settings; rebuilds the model exactly. |
| `checks/fullbody_vs_model.jpg` | Full body shorts sheet over model renders from the same four angles. |
| `checks/fullbody_photo_measurements.json`, `checks/fit_result.json` | Per-view photo measurements and the final comparison. |
| `checks/turnaround.jpg` | Front, three-quarter, side, back, part colours, and a posed test. |

### Key measurements (v2, fitted to the full body sheets)

Height 1.69 m. Shoulder joints 36.0 cm apart, hip joints 20.0 cm.
Upper arm 31.1 cm, forearm 26.3 cm, hand 18.2 cm (wrist to middle fingertip).
Thigh 39.1 cm, shin 38.0 cm, foot 17.7 cm.

### How it was fitted

1. References: the 12 full body views in `upscale4k/reference/maria/views/fullbody_{a,b,c}_*`
   (dress with sandals, dress with flats, top and shorts with trainers; front, three-quarter, profile, back)
   and the two hands-beside-face views (`handsfaces_a_04/05`).
2. Google MediaPipe pose landmarks on every full body view. Each length is divided by the nose-to-heel
   height, so photo scale drops out. Knee positions only count from the shorts sheet, where knees are visible.
3. Hands: hand length divided by the distance between the eyes, from the views where her open hands are
   beside her face (2.97 on the photos, 2.94 on the model). On the full body views hands are too small to measure well.
4. Loop: build the body from MakeHuman's young adult female template (CC0), render it from the same five angles,
   run the same detector, compare, adjust. Six rounds.

| Length ÷ nose-to-heel | Photos (median of views, spread) | Model | Difference |
|---|---|---|---|
| Head (eye to mouth) | 0.0440 (±4.3%) | 0.0441 | +0.2% |
| Shoulder width | 0.2205 (±2.1%) | 0.2221 | +0.7% |
| Hip width | 0.1191 (±3.6%) | 0.1195 | +0.4% |
| Shoulder to hip | 0.3264 (±2.6%) | 0.3190 | -2.3% |
| Hip to heel | 0.5428 (±2.0%) | 0.5343 | -1.6% |
| Upper arm | 0.1924 (±4.5%) | 0.1827 | -5.0% |
| Forearm | 0.1629 (±5.5%) | 0.1659 | +1.8% |
| Thigh (shorts views) | 0.2682 (±2.8%) | 0.2659 | -0.9% |
| Shin (shorts views) | 0.2405 (±2.3%) | 0.2448 | +1.8% |
| Foot (profiles) | 0.1214 (±5.5%) | 0.1249 | +2.9% |

Every difference is inside the spread between her own photos. Upper arm swings between about -5% and +2%
on renders of an unchanged model, so it is at the detector's limit.

Compared with v1 (fitted to the upper-body sheet only): shoulders are wider, torso and arms are longer, the head is
slightly larger, legs are slightly shorter, hips slightly wider and hands about 6% larger. The upper-body sheet
alone had made her shoulders look narrow, because its only scale was her face.

### Remaining assumptions

- **Height.** Still no absolute scale in any image. 1.69 m gives her an average adult eye spacing (6.2 cm),
  so it is a reasonable anchor. Scale `Maria_rig` uniformly if she has a canon height.
- **Shoes.** Every full body view has shoes, which lift the heel 1 to 3 cm. That makes her legs read up to
  about 1% long on the photos. It is small and was not corrected.
- **One side only.** All full body profiles show the same side, so the model is symmetric.
- **Hair, eyes, clothes.** Not modelled. The model only checks anatomy.

### Using it in a shot

- Bone lengths are locked: every pose bone has its scale locked and a "Fixed bone length" Limit Scale
  constraint, so retargeted motion can only rotate joints. Tested: forcing a bone's scale to 2 left its length unchanged;
  a walking pose deviated from rest lengths by under 0.0001 mm.
- Rest pose is an A-pose, facing -Y, feet on Z=0.
- For per-part comparison masks, swap the mesh material to `Maria_parts` (kept in the file). It renders
  each of 14 parts (head, torso, upper arms, forearms, hands, thighs, shins, feet, left and right) in a
  flat colour with Standard view transform.

## Rebuilding / making another character

```
pip install bpy                       # Blender as a Python module
git clone --depth 1 https://github.com/makehumancommunity/mpfb2
(cd mpfb2/src && zip -qr /tmp/mpfb.zip mpfb) && python scripts/install_mpfb.py
python scripts/build.py -- maria/maria_params.json   # add "out": "v" to the json
python scripts/finalize.py -- v.blend out/ 1.69
```
`scripts/fbiter.sh <name> <params.json>` runs one build, render and measure round against the full body photos.
It needs `pip install mediapipe opencv-python-headless` and the MediaPipe `pose_landmarker_heavy.task` and `hand_landmarker.task`
models (paths in `POSE_MODEL`, `HAND_MODEL`). `finalize.py` takes the target height as a third argument.

Licences: MakeHuman/MPFB assets (mesh, targets, rig) are CC0. MPFB code (GPL) is only used at build time and not shipped.
