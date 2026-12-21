# Photo match benchmark and per-object agent loop

Answers "is this rendered object actually like the same object in the reference photo?" with numbers,
side-by-side crops and concrete fixes, and runs a loop where one agent per object picks a texture,
builds the material, renders it from the photo's camera, scores it and corrects it, with an
independent checker agent at the end.

## Files
| File | What it does |
|---|---|
| `photomatch.py` | The scorer for one object (colour, texture, gloss, shading, contact shadow, outline, exposure) and the lighting-across-objects check |
| `bench_scene.py` | Scores every object of a room render against the photo; writes `scores.json`, `report.md`, `sheet.jpg` |
| `score_pair.py` | One object, any two images (render can come from a different camera); masks from SAM boxes or PNGs |
| `sam_masks.py` | Cuts objects out of the photo from boxes (SAM ViT-L) |
| `blender_material.py` | Applies box-mapped PBR materials and renders from the scene camera (full frame or the object's region) |
| `render_passes.py` | Beauty + object-id + world-normal maps from the photo camera (masks and normals for the render) |
| `object_loop.py` | The per-object loop: candidates x correction rounds, keeps the best, writes Unreal-ready values |
| `polyhaven.py` | Search and download CC0 texture sets (Poly Haven) |
| `OBJECT_AGENT.md`, `CHECKER_AGENT.md` | Briefs for the object agents and the checker agent |

Setup: `pip install bpy==5.3.1 torch torchvision piq transformers OpenEXR scikit-image opencv-python-headless`.
In the cloud sessions set `HF_HUB_DISABLE_XET=1`; DISTS loads VGG16 from the Hugging Face copy when
download.pytorch.org is blocked.

## What is measured (per object)
Before colour is compared, the render's exposure and white balance are matched to the photo on a
neutral surface (the ceiling). The size of that correction is itself scored (`exposure_stops`,
`white_balance_cast`), so an over-exposed render is reported as a lighting problem, not hidden.

| Group | Metric | Pass / close |
|---|---|---|
| Colour | median CIEDE2000 (dE00), colour distribution distance | 3 / 6 |
| Texture | detail contrast ratio (shading removed), texture scale ratio, band profile, grain direction, DISTS | x1.27 / x1.74, x1.23 / x1.62, ..., 15 / 35 deg, 0.22 / 0.32 |
| Gloss | share of the object in highlights (>1.6x its median), highlight peak | 0.02 / 0.06, x1.27 |
| Shading | light direction from normals (1st-order SH fit), shading contrast, brightness falloff across the object, exposure, colour cast | 25 / 45 deg, ..., 0.25 / 0.6 stops |
| Shadow | contact shadow depth on the floor next to the object | 0.06 / 0.15 |
| Outline | 1 - IoU of the masks (same camera only) | 0.10 / 0.25 |

Overall 0-100 = weighted mean (colour 30, texture 30, shading 15, gloss 10, outline 10, shadow 5);
each metric scores 70 at its pass mark. Verdict "match" = no fails and at most two "close".

**Lighting across objects** (`lighting_across_objects` in scores.json): each object's brightness
relative to the rest of the room (photo vs render, in L units), the key-light direction averaged over
objects with curved surfaces (photo vs render, fail over 30 deg), falloff and contact shadows. This
uses the known camera and geometry: normals come from the render made from the photo's camera.

**Calibration.** The pass marks were checked on two AI renders of the same room (furnished vs empty
photo): the walls score 90-95 "match" there, so a render that scores like that is as close as the
same material drawn twice. The floor scores 60 there because the AI really redrew it.

## Demo: the Blender twin of the Unreal room
`/mnt/project-files/upscale4k/prop-match/demo_room/`. Object agents re-did the floor and the walls
from Poly Haven candidates; a checker agent then re-scored the room independently.

| Object | Before | After | Notes |
|---|---|---|---|
| Back wall | 48 | 70 | colour now dE 0.8 (was 12.5); painted_plaster_wall, smooth |
| Right wall | 48 | 64 | colour dE 2.9 (was 7.9) |
| Left wall | 50 | 50 | colour better (dE 4.0 vs 8.9), texture scale/detail worse |
| Floor | 48 | 42 | laminate_floor_02; colour fine, but too smooth (detail x0.25) and too glossy: still open |
| Bed (not touched) | 45 | 50 | moved only because the room's light changed |
| Whole render | | | over-exposed 0.78 stops, warm cast; key light 32 deg off the photo's |

What the checker caught, and what changed because of it:
1. The first loop made colour worse after round 1: the texture-scale correction ran backwards and the
   contrast step was too big (found by the floor agent). Fixed.
2. Shading at the edges of wall masks (trim, pillar sides) counted as texture. Masks are now eroded
   by 2.5% of the object size before measuring texture.
3. The gloss check read a broad, smeared floor reflection as "too matte". It now measures highlight
   area against the object's own median, and the matte/shiny advice follows one rule.
4. Exposure was cancelled before scoring and so never showed. It is now its own scored metric.

Settled by Andrew: the wall grain in the after render is fine. The walls are accepted as they are,
so treat the scorer's remaining "too flat" note on walls at this level as within tolerance.

## Round 2: lighting agent, floor from the photo, blur check
- `blender_lighting.py` + `LIGHTING_AGENT.md`: a lighting agent changed exposure, light colour,
  window/sun/sky strength and aim over 11 rounds. Exposure and colour cast now pass (render was too cool,
  not too warm) and the key light is 20 deg off the photo's (was 32-33).
- Bug found by the floor agent and fixed: `blender_material.py` mapped textures in object space, so tile
  sizes were multiplied by each object's scale (the floor cube is scaled 5.6 x 7.0). Mapping is now in
  world space and tile sizes are real metres. Earlier wall/floor `best.json` files used object units.
- Floor now uses the texture rectified from the photo (`unreal/tex/photo_floor_albedo.jpg` in bed-loop,
  2 mm/px, so `tile_xy` [2.048, 4.096] m), sharpened: colour dE 1.7, scale x0.97 (both pass).
- Blur / bokeh: `blur_sigma` estimates edge blur per object (re-blur method; checked by blurring the
  photo by 1-4 px, read back as 0.9-3.8 px). If the photo is softer than the render by > 0.6 px it is
  reported as intentional defocus ("add matching depth of field") and texture is compared against an
  equally blurred render, so bokeh is not scored as "texture too flat". The reference photo is sharp
  everywhere (0.4-0.7 px), so it changes nothing for this room yet.

| Object | Round 1 | Round 2 |
|---|---|---|
| Floor | 42 | 62 (colour and scale pass; contrast x0.49, seams soft, swirl at bottom right) |
| Back / left / right wall | 70 / 50 / 64 | 76 / 69 / 73 (each about 5 L too dark) |
| Bed (other thread's) | 50 | 48 (10 L too dark, too yellow: material) |

Checker round 2 found two things the benchmark does not yet score: the windows (black after the
exposure drop; in the photo they are the brightest thing) and plank seams / warped texture on the floor.

## Round 3-4: what Andrew saw, now measured
- **Visible texture** (`visible_texture_log2`): energy in the 1.4-5.6 px bands only. The finest band is
  mostly noise and the coarsest mostly shading, which is why the overall "detail" number said the walls
  were fine while they looked grainy. Round 2 walls: 2.1-2.5x the photo's visible texture (fail); the
  furnished-vs-empty calibration: 0.86-1.21 (pass).
- **Plank / line direction** (`orientation_dist`): compares histograms of local line directions instead of
  one averaged angle. Front-to-back planks in perspective fan out around vertical; sideways planks sit near
  horizontal. Round 2-3 floor: 0.70 (fail, planks had turned sideways); round 4: 0.25-0.26.
- **Approved baselines** (`baseline.py`): `approve` a render; `check` a later round against it per object
  with the same metrics, listing which objects were meant to change. Anything else that moved is flagged
  as a regression (e.g. the bed's colour shifted 4 dE00 from the walls' bounce light).
- **Windows**: `sky_camera_strength` in `blender_lighting.py` makes the view through the windows bright
  without re-lighting the room; windows are now a scored object (28 -> 49; still about 22 L darker than the
  photo's blown-out windows).
- **Real-photo ranges** (`real_ranges.py`, `ranges.json`): 867 measured regions from ADE20K real room
  photos (81 wood floors, 129 carpets, 302 walls, 201 ceilings, 154 beds); p10-p90 per material.
  `real_ranges.py check ranges.json scores.json` puts both the reference photo and the render in range.
  Finding: our floor is smoother and less glossy than real wood floors (detail 0.046 vs 0.10-0.41,
  highlight peak 1.7 vs 1.8-16); our walls and the AI reference photo's walls are both smoother than
  most real walls. Caveat: ADE20K photos are lower resolution and JPEG, which adds fine noise.

## Whole-picture check (why per-object scores in the 70s still looked fake)
`scene_score.py`: share of the photo covered by objects missing from the render, whole-frame DISTS, and
whole-frame colour, calibrated so a re-saved copy of the photo scores 92 and the AI's empty-room
version of the same room scores 38. Round 4: **33, "does not look like the photo"** (the original
Blender twin: 9). Per-object scores only judge what is in both images, so they can't see this.
`where_different.py` draws where the frames differ most (DISTS per tile).
What makes round 4 unlike the photo, biggest first:
1. 24% of the photo is missing from the render: closet 10.7%, rug 7.1%, armchair, nightstand, desk,
   office chair, drawer unit, side table, three lamps.
2. Room shell differs even from the AI's empty-room photo: no closet wall on the left (worst tiles,
   0.39-0.41), no pillar between the windows, windows are a different style (photo: slim white
   double-hung with blinds; render: chunky grid with heavy trim).
3. The bed is a different design and colour (worst single tile, 0.55).
4. Floor: soft, few dark seams; real wood floors measure 2x more texture.

## Human verdicts (ground truth for calibrating the scorer)
- 2026-12-21: walls in round 3 still slightly too grainy; floor planks must run front-to-back.
- 2026-12-21 (latest Unreal render): floor, baseboards and window sills look fine; window cross frames look
  slightly pixelated (aliasing); foot shadows still look unusual (foot-shadow benchmark thread).

## Agent workflow
1. Baseline: `render_passes.py` (photo camera) + `bench_scene.py` -> sheet and fixes for every object.
2. One object agent per object (`OBJECT_AGENT.md`): describe the material from the photo crop, pick
   3-4 Poly Haven candidates, `object_loop.py` (about 20 s per round, region-only render), look at
   `best_sheet.jpg`, hand back `best.json` (includes Unreal values: tiling, tint, roughness multiplier,
   normal intensity, rotation).
3. A lighting agent owns lights and exposure (fixes marked "lighting", key light, exposure, falloff).
4. A checker agent (`CHECKER_AGENT.md`) re-runs the benchmark on the full render, compares by eye,
   and sends each problem back to the right agent.

## Realism score (scene_real.py), the main whole-picture target

Andrew's rule (21 Dec): viewers don't notice exact dimensions or a chair slightly off its spot. They notice
objects that appear or vanish, things out of proportion, and artifacts. scene_score.py punishes every
placement error, so the target score is now `scene_real.py`. It scores:
- presence: photo objects missing from the render, plus `--extra` for render objects that the photo lacks
- proportion: ratios, not measurements. Each object's size relative to the rest of the room (render/photo size ratio divided by the room median) and its width/height ratio; position is ignored. Lists out-of-proportion objects (more than 15% off)
- look: the per-object colour/texture/gloss/shading scores from bench_scene, without the outline-overlap group
- artifacts: edge jaggies (staircasing along hard edges) and 8-px block grid, render vs photo
- frame: colour dE and DISTS, both taking the best match within about 2.5% of the width (DISTS per tile, 4x6)

`python3 scene_real.py config.json out/scores.json [--missing a,b] [--extra 0.03] --out out/real.json`
(run bench_scene.py first; tile DISTS takes about 30 s on CPU)

Calibration (1360x765):
| case | realism | strict scene_score |
|---|---|---|
| photo re-saved at JPEG 85 | 92.7 | ~92 |
| photo shifted 20/12 px | 85.8 | |
| photo pixelated 3x | 68.9 (jaggies 72, tile DISTS 57) | |
| AI empty room | 38.3 | ~38 |
| Unreal r5 | 45.2 | 44.3 |
| Unreal r6 | 49.2 | 46.5 |

Target: 80. Where r6 falls short: tile DISTS 0.20 (sub-score 30); most tiles outside the ceiling look
different up close, which means surface realism (texture, shading, soft shadows), not position.
Then per-object look 60 (side table 17, armchair 38, lamps and rug about 45), and colour 2.5 dE even with shift tolerance.
Proportion is mostly fine. The desk lamp is 45% too small and the desk, floor lamp and side table about 25% small.
