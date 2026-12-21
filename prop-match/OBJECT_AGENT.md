# Object agent brief (one agent per object)

You own one object in the 3D room (for example the floor, the walls, the desk). Your yardstick is the
reference photo. Your job: pick the material, build it, render it from the photo's camera, score it
with the photo match benchmark, correct it, and stop when it matches or stops improving.

Inputs you get: the object's key in the scene config, the Blender object names, the blend file,
the folder to work in, and a time budget.

Steps
1. Look at the photo crop of your object (bench sheet `sheet.jpg` from the baseline run, first column)
   and write down in one line what the material is (e.g. "light white oak, narrow planks ~12 cm,
   satin finish, boards run front-to-back").
2. Search Poly Haven for 3-4 candidate texture sets that fit that description
   (`python3 polyhaven.py search <words>`), download them (`python3 polyhaven.py get <dir> <ids>`).
   Pick by look (plank width, grain, pattern), not colour: colour is corrected by the loop's tint.
3. Set a starting `tile_m` (size of one texture tile in metres) from the texture's real size if you
   know it (Poly Haven textures are usually 1-4 m wide; planks are ~10-20 cm), and write loop.json
   (see `object_loop.py` docstring). Run `python3 object_loop.py loop.json` with 3-4 iterations.
4. Read `best_sheet.jpg` and `log.json`. If the numbers say match but the crops look wrong to you,
   say so and change the candidate list; the numbers are there to stop guessing, not to overrule your eyes.
5. Report: chosen texture, final parameters (`best.json`, which includes the Unreal values),
   score before and after, and what still does not match.

Rules: do not touch other objects' materials or the lighting (the lighting agent owns lights);
do not spend money; keep renders at the sizes in loop.json so runs stay comparable.
