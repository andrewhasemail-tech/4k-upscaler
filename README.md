# Upscale4K

Drop video clips into a folder on your Windows laptop. They are upscaled to 4K
on a cloud GPU you rent, and the finished files download into another folder
on their own. The GPU shuts itself down when the queue is empty, so you only
pay while it is working.

Upscale4K is built only from open-source models and tools. It does not use,
copy or decompile any part of Topaz Video AI.

| Footage | Engine | Why |
| --- | --- | --- |
| Live action | [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) (Apache-2.0) through the [numz SeedVR2 CLI](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) (Apache-2.0) | A video diffusion model that rebuilds real detail (skin, hair, fabric) with temporal consistency across frames. This is the closest open option to Topaz's generative models. |
| Anime / cartoon | Real-ESRGAN `realesr-animevideov3` (BSD-3) + temporal stabiliser | Fast and clean on line art. |
| Live action, fast / offline | Real-ESRGAN x4plus + GFPGAN v1.4 face restoration + flow-guided temporal stabiliser | Runs on any GPU, or slowly on a CPU, with the `upscale4k` command line tool. |

![Upscale4K main window](docs/screenshots/main-dark.png)

## How it works

```
Laptop (Windows)                          Rented GPU (Linux)
┌────────────────────────────┐            ┌──────────────────────────────┐
│ Upscale In\  ──watch──►    │  upload    │ upscale4k_worker (HTTP API)  │
│   tray app queue           │ ────────►  │   job queue, one at a time   │
│   progress, notifications  │            │   SeedVR2 / Real-ESRGAN      │
│ Upscale Out\ ◄──download── │ ◄────────  │   ffmpeg: format + audio     │
│ start / stop GPU via API   │            └──────────────────────────────┘
└────────────────────────────┘
```

* **Tray app** (`upscale4k_tray`): a modern window (follows Windows light or
  dark mode) with a drag-and-drop area, one-click choices for footage type,
  resolution and format, and a card per clip with progress and time left.
  It also watches *Upscale In*, waits until a file has
  finished copying, uploads it, shows each clip's progress, downloads the
  result into *Upscale Out* (resuming if the connection drops), moves the
  original to *Upscale In\Done*, and shows a Windows notification. The queue
  survives restarts. Settings pick the footage type, resolution (4K, 1440p,
  1080p), format (H.265 MP4, H.264 MP4, ProRes MOV), the GPU provider, and the
  idle time before shutdown.
* **GPU providers** (`upscale4k_tray/providers.py`): *My own server* (you start
  and stop it), **RunPod** (a fresh GPU rented for each batch and deleted
  afterwards, so nothing bills in between) and **Vast.ai** (a fixed instance
  started and stopped through its API). Adding another provider is one small class.
* **Worker** (`upscale4k_worker`): a token-protected HTTP API that runs jobs
  one at a time, copies the source's audio and subtitles into the result, and
  deletes files once the laptop has downloaded them.

## Setup

### 1. RunPod: nothing to set up

With RunPod, all the app needs is a RunPod API key with read/write access to
pods. When clips are waiting it rents an `upscale4k-app` pod on the first free
48 GB GPU (L40S, RTX 6000 Ada, L40, RTX A6000, A40) with a one-off password.
The pod downloads `workers/upscale-pod/start.sh` from
[video-editer](https://github.com/andrewhasemail-tech/video-editer) (the same
worker Story Creator's *Upscale to 4K* rents) and sets itself up, which takes
about 5 to 15 minutes. When the queue has been empty for the idle time in
Settings the app deletes the pod. As safety nets the pod deletes itself after
20 idle minutes, RunPod stops it after 12 hours, and the app deletes a pod that
hasn't answered within 40 minutes and pauses the queue.

### 1b. Vast.ai or your own server: set up the GPU (once)

Pick a machine with a large NVIDIA GPU. For the 7B SeedVR2 model at 4K an
80 GB card (A100 80GB or H100) is the safe choice. On a smaller card, use the
3B model (`SEEDVR2_MODEL=seedvr2_ema_3b_fp16.safetensors`) and test a short
clip first. Give it a
persistent volume of at least 100 GB at `/workspace`, and expose port 8000.

On the machine:

```bash
# copy this repository to /workspace/upscale4k first, then:
UPSCALE4K_TOKEN='a-long-random-password' bash /workspace/upscale4k/deploy/gpu_setup.sh
nohup /workspace/start_upscale4k.sh &
```

Set the pod's start command to `bash /workspace/start_upscale4k.sh` so the
worker comes back each time the app starts the GPU.

### 2. Install the tray app on Windows

Download `Upscale4K.exe` from the latest CI run (Actions → *ci* →
*Upscale4K-windows*), or build it with `deploy\build_windows.bat`. Run it;
the Settings window opens the first time. Fill in:

* **Provider**: RunPod, Vast.ai, or *My own server*.
* **Server token** (Vast.ai or your own server): the password you used in step 1b.
* **Provider API key** (RunPod or Vast.ai), and for Vast.ai the **instance
  ID**, so the app can start and stop the GPU. RunPod needs nothing else. For RunPod the server URL is filled in from
  the pod ID; for Vast.ai and your own server, enter the URL (`http://IP:PORT`).

Press **Test connection**, then **Save**. Drop clips into *Upscale In*.

## Command line (no cloud needed)

```bash
pip install -e ".[engine]"
upscale4k input.mp4 -o output_4k.mp4                    # live action + faces
upscale4k cartoon.mkv --preset anime
upscale4k input.mp4 --model-path 4x_SomeModel.pth       # any spandrel model, e.g. from Upscale-Hub
upscale4k input.mp4 --start 30 --duration 5             # quick preview
```

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q tests
```

The end-to-end tests start a real worker over HTTP and run the tray app's
queue against it, using a stand-in for SeedVR2 (`tests/fake_seedvr2_cli.py`)
so they work without a GPU.
