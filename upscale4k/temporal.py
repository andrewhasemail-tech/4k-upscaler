"""Temporal stabilisation.

Per-frame GAN upscalers invent slightly different texture on every frame,
which shows up as shimmer on static detail (skin, foliage, film grain). We
estimate optical flow on the *source* frames (cheap, and not fooled by the
invented detail), warp the previous stabilised output onto the current frame,
and blend it in where the source says the motion estimate is reliable.
Scene cuts reset the history so nothing bleeds across shots.
"""

from __future__ import annotations

import cv2
import numpy as np


def is_scene_cut(prev: np.ndarray, cur: np.ndarray, threshold: float = 0.35) -> bool:
    """Histogram distance between two RGB frames; large distance means a cut."""
    def hist(img):
        small = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        return cv2.normalize(h, h).flatten()

    d = cv2.compareHist(hist(prev), hist(cur), cv2.HISTCMP_BHATTACHARYYA)
    return d > threshold


class TemporalStabilizer:
    def __init__(self, strength: float = 0.5, sigma: float = 6.0):
        self.strength = float(np.clip(strength, 0.0, 0.95))
        self.sigma = sigma
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.prev_src: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.prev_out: np.ndarray | None = None

    def reset(self) -> None:
        self.prev_src = self.prev_gray = self.prev_out = None

    def __call__(self, src: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Return the stabilised output. Call ``reset()`` at scene cuts."""
        gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        if self.strength <= 0 or self.prev_out is None or self.prev_out.shape != out.shape:
            self._remember(src, gray, out)
            return out

        h, w = gray.shape
        # Backward flow: for each pixel of the current frame, where it was before.
        flow = self.dis.calc(gray, self.prev_gray, None)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = gx + flow[..., 0], gy + flow[..., 1]
        warped_src = cv2.remap(self.prev_src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = np.abs(warped_src.astype(np.float32) - src.astype(np.float32)).mean(axis=2)
        conf = np.exp(-((err / self.sigma) ** 2))
        # Pixels sampled from outside the previous frame are not reliable.
        conf[(mx < 0) | (mx > w - 1) | (my < 0) | (my > h - 1)] = 0.0

        H, W = out.shape[:2]
        sx, sy = W / w, H / h
        flow_up = cv2.resize(flow, (W, H), interpolation=cv2.INTER_LINEAR)
        conf_up = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
        GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        MX = GX + flow_up[..., 0] * sx
        MY = GY + flow_up[..., 1] * sy
        warped_out = cv2.remap(self.prev_out, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        a = (self.strength * conf_up)[..., None]
        cur = out.astype(np.float32)
        result = cur + a * (warped_out.astype(np.float32) - cur)
        result = np.clip(result + 0.5, 0, 255).astype(np.uint8)
        self._remember(src, gray, result)
        return result

    def _remember(self, src, gray, out) -> None:
        self.prev_src, self.prev_gray, self.prev_out = src, gray, out
