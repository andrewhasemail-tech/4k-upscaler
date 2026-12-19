"""
Optional: estimate a clip's horizontal field of view from single frames with
Apple's DepthPro (through Hugging Face transformers). Used only when the camera
move can't reveal the lens (straight push-ins and slides).

Needs: pip install torch transformers   (weights download once, ~1.9 GB)
Disable with CAMTRACK_NO_ML=1.
"""
from __future__ import annotations

import math
import os

import numpy as np

_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        import torch
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        proc = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
        model = DepthProForDepthEstimation.from_pretrained(
            "apple/DepthPro-hf", use_fov_model=True).to(dev).eval()
        _MODEL = (proc, model, dev)
    return _MODEL


def estimate_hfov(images_bgr: list[np.ndarray]) -> float | None:
    """Median horizontal FOV in degrees over the given frames, or None."""
    if os.environ.get("CAMTRACK_NO_ML"):
        return None
    import torch
    from PIL import Image
    proc, model, dev = _load()
    fovs = []
    for img in images_bgr:
        if img is None:
            continue
        h, w = img.shape[:2]
        pil = Image.fromarray(img[:, :, ::-1].copy())
        inputs = proc(images=pil, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**inputs)
        post = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
        f = float(post["focal_length"])      # pixels, at the target size
        fovs.append(math.degrees(2 * math.atan(w / (2 * f))))
    return float(np.median(fovs)) if fovs else None
