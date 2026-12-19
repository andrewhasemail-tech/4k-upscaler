#!/usr/bin/env bash
# Render test clips with known camera paths, track them, and score the tracker.
# Renders with EEVEE (noise-free) under xvfb; set ENGINE=CYCLES in make_scene for Cycles.
#   bench/run_bench.sh TEXTURE_DIR OUT_DIR [render|track|all] [extra camtrack args...]
# TEXTURE_DIR holds a few diffuse .jpg textures (and optionally sky.hdr), e.g. from
# Poly Haven. Needs blender on PATH.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TEX="$1"; OUT="$2"; STAGE="${3:-all}"; shift 3 || shift $#
RES="${RES:-960x540}"; SAMPLES="${SAMPLES:-10}"; FRAMES="${FRAMES:-72}"

# name  scene  move      lens person seed
CASES=(
  "yard_dolly_p    yard dolly    35 1 1"
  "yard_truck      yard truck    28 0 2"
  "yard_orbit_p    yard orbit    50 1 3"
  "yard_handheld_p yard handheld 24 1 4"
  "yard_crane      yard crane    35 0 5"
  "yard_pan        yard pan      35 0 6"
  "room_handheld_p room handheld 28 1 7"
  "room_truck      room truck    35 0 8"
)
mkdir -p "$OUT"
for c in "${CASES[@]}"; do
  read -r name scene move lens person seed <<<"$c"
  d="$OUT/$name"
  mkdir -p "$d"
  if [[ "$STAGE" == render || "$STAGE" == all ]] && [[ ! -f "$d/clip.mp4" ]]; then
    p=(); [[ "$person" == 1 ]] && p=(--person)
    xvfb-run -a -s "-screen 0 1280x720x24" blender -b -P "$HERE/make_scene.py" -- --out "$d" --textures "$TEX" --scene "$scene" --move "$move" \
      --lens "$lens" --seed "$seed" --frames "$FRAMES" --res "$RES" --samples "$SAMPLES" "${p[@]}" \
      >"$d.render.log" 2>&1
    ffmpeg -v error -y -framerate 24 -i "$d/frames/f_%04d.png" -c:v libx264 -crf 16 \
      -pix_fmt yuv420p "$d/clip.mp4"
  fi
  if [[ "$STAGE" == track || "$STAGE" == all ]]; then
    h=$(python3 -c "import json;print(json.load(open('$d/truth.json'))['frames'][0]['position_m'][2])")
    python3 "$HERE/../camtrack.py" "$d/clip.mp4" --out "$d/track" --camera-height "$h" \
      --no-overlay "$@" >"$d.track.log" 2>&1 || echo "$name: track failed"
    [[ -f "$d/track/camera_path.json" ]] && \
      python3 "$HERE/evaluate.py" "$d/truth.json" "$d/track/camera_path.json" --json "$d/score.json" >/dev/null
  fi
done
python3 - "$OUT" <<'EOF'
import json, sys, pathlib
rows = []
for p in sorted(pathlib.Path(sys.argv[1]).glob("*/score.json")):
    s = json.load(open(p)); rows.append((p.parent.name, s))
cols = ["solved_fraction", "lens_error_pct", "delivered_pos_rmse_m", "delivered_rot_rmse_deg", "relative_rot_rmse_deg",
        "scale_error_pct", "shape_pos_rmse_pct_of_path", "track_reproj_px", "track_verdict"]
print("case".ljust(18) + "".join(c[:14].rjust(16) for c in cols))
for n, s in rows:
    print(n.ljust(18) + "".join(str(s[c]).rjust(16) for c in cols))
EOF
