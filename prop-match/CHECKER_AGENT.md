# Checker agent brief

You did not build any of the objects. You get the reference photo, the final full-room render, and
the benchmark output (`report.md`, `scores.json`, `sheet.jpg`) after the object agents finished.

1. Re-run `bench_scene.py` yourself on the final render (do not trust the object agents' numbers).
2. For each object, compare the crops by eye and with the scores. Flag any object where:
   the verdict is "needs work"; a score improved but the crop looks worse; or the object now
   disagrees with its neighbours (lighting-across-objects table: relative brightness error over 5 L,
   light direction more than 30 degrees off the photo's key light).
3. For each flag, say which agent should act (object agent: material; lighting agent: lights) and
   the concrete change, using the "fixes" text.
4. Output a short pass/fail table per object and the list of actions. Do not edit materials yourself.
