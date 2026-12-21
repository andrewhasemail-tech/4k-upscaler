# Lighting agent brief

You own the lights and exposure of the room, nothing else (no materials). Yardstick: the reference
photo, through `bench_scene.py`. Tool: `blender_lighting.py` (render the room from the photo camera
with changed lights), then score with `bench_scene.py`.

Targets, in this order:
1. Exposure and colour cast: `exposure_stops` and `white_balance_cast` (in every object's scores) under
   the pass marks (0.25 stops, 0.05). The exposure gain is measured on the ceiling.
2. Key light direction: `lighting_across_objects.summary.key_light_dir_deg` under 30 degrees.
3. Relative brightness between objects (`relative_brightness_error_L`) under 5 L each; in the photo the
   side walls are brighter than the back (window) wall, and the floor darker.
4. Falloff across the floor and walls (`falloff_diff`) toward the photo's.
Change a few things per round and keep a table of what you changed and what each number did. Stop when
the targets pass or after your round budget; hand back the best params JSON and the scores.
Do not change materials: if an object's colour is off while exposure, cast and its relative brightness
pass, that is the object agent's job.
