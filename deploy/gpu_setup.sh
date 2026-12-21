#!/usr/bin/env bash
# One-time setup of the upscale4k GPU worker on a rented Linux GPU machine
# (tested layout: RunPod / Vast.ai PyTorch images with a /workspace volume).
#
#   1. Copy this repository to /workspace/upscale4k on the machine.
#   2. Run:  UPSCALE4K_TOKEN=<pick a long random password> bash /workspace/upscale4k/deploy/gpu_setup.sh
#   3. Put the same token in the tray app's Settings.
#
# Everything lives under /workspace so it survives the GPU being stopped.
set -euo pipefail

WS=${WORKSPACE:-/workspace}
APP=$WS/upscale4k
SEED=$WS/seedvr2
VENV=$WS/venv
SEEDVR2_REF=${SEEDVR2_REF:-main}

: "${UPSCALE4K_TOKEN:?Set UPSCALE4K_TOKEN to a long random password first}"

if ! command -v ffmpeg >/dev/null; then
  apt-get update -q && apt-get install -y -q ffmpeg git
fi

if [ ! -d "$VENV" ]; then
  python3 -m venv --system-site-packages "$VENV"   # reuse the image's CUDA torch
fi
# shellcheck disable=SC1091
. "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q -e "$APP[worker]"

if [ ! -d "$SEED" ]; then
  git clone --depth 1 --branch "$SEEDVR2_REF" https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git "$SEED"
fi
pip install -q -r "$SEED/requirements.txt"

cat > "$WS/upscale4k.env" <<ENV
UPSCALE4K_TOKEN=$UPSCALE4K_TOKEN
UPSCALE4K_DATA=$WS/upscale4k-jobs
UPSCALE4K_MODELS=$WS/models/upscale4k
SEEDVR2_DIR=$SEED
SEEDVR2_MODEL=${SEEDVR2_MODEL:-seedvr2_ema_7b_fp16.safetensors}
SEEDVR2_BATCH=${SEEDVR2_BATCH:-21}
PORT=8000
ENV
chmod 600 "$WS/upscale4k.env"

cat > "$WS/start_upscale4k.sh" <<'START'
#!/usr/bin/env bash
# Start command for the pod/instance, so the worker comes back after a restart.
set -a; . /workspace/upscale4k.env; set +a
. /workspace/venv/bin/activate
cd /workspace
exec python -m upscale4k_worker >> /workspace/upscale4k-worker.log 2>&1
START
chmod +x "$WS/start_upscale4k.sh"

echo
echo "Setup done. Start the worker now with:  nohup $WS/start_upscale4k.sh &"
echo "Then set the machine's start command to: bash $WS/start_upscale4k.sh"
echo "The first SeedVR2 job downloads its model (~16 GB for 7B fp16) into $SEED/models."
