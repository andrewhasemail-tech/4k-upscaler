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
| `checks/sheet_vs_model.jpg` | Sheet views over model renders from matching angles. |
| `checks/turnaround.jpg` | Front, three-quarter, side, back, part colours, and a posed test. |

### Key measurements

Height 1.69 m (assumed, see below). Shoulder joints 30.3 cm apart, hip joints 20.3 cm.
Upper arm 26.2 cm, forearm 24.7 cm, hand 18.0 cm. Thigh 42.1 cm, shin 41.3 cm, foot 18.7 cm.

### How it was fitted

1. Google MediaPipe pose landmarks were detected on each view of the sheet (three-quarter, side, front).
   Lengths were divided by the eye-to-mouth distance so they don't depend on photo scale.
2. The body starts from MakeHuman's young adult female template (CC0), slim build.
3. Loop: build, render from the sheet's angles, detect the same landmarks on the render, compare
   ratios, adjust. Four rounds.

| Ratio (÷ eye-to-mouth) | Sheet | Model |
|---|---|---|
| Shoulder width (front) | 4.98 | 4.99 |
| Shoulder to hip, vertical (3/4) | 7.07 | 7.12 |
| Upper arm (avg of 3/4 and side) | 4.49 | 4.52 |
| Forearm (3/4) | 3.83 | 3.88 |

Repeat measurements of the same model move by about 3 to 5%, so this is as close as one sheet can pin it.
The main change from the template: narrower shoulders, a shorter torso, a longer, thinner neck and slimmer arms.

### What the sheet does not show

- **Height.** One image has no absolute scale. 1.69 m is a typical value. It doesn't affect comparisons,
  because a tracked camera from a single video is scale-free anyway: scale the rig uniformly to match
  a shot. If Maria has a canon height, set it with a uniform scale on `Maria_rig`.
- **Legs and feet.** Not visible (sheet stops at the hips). They come from MakeHuman's statistical
  female proportions for this height and build: average leg length and shape.
- **Hands.** Not visible. Average adult female hand (18 cm wrist to middle fingertip), fully rigged
  with three joints per finger.
- **Hair, eyes, clothes.** Not modelled. The model only checks anatomy.

A full-body reference (standing straight, front and side, hands open and visible, in fitted clothes)
would firm up leg length, hip width, and hand size. Legs matter most: they are where
"stretched leg" errors show up, and right now they are average rather than Maria's.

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
python scripts/finalize.py -- v.blend out/
```
`scripts/iter.sh` runs one build + render + measure round (needs `pip install mediapipe opencv-python-headless`
and the `pose_landmarker_heavy.task` model, path in `POSE_MODEL`).

Licences: MakeHuman/MPFB assets (mesh, targets, rig) are CC0. MPFB code (GPL) is only used at build time and not shipped.
