"""Face restoration: detect faces on the source frame, restore them with
GFPGAN on the upscaled frame, and paste them back with a feathered mask.

Landmarks are smoothed across frames so the aligned crop does not jitter,
which is the main source of face flicker in per-frame restoration.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .models import load_spandrel

# FFHQ 5-point template for 512x512 crops (eyes, nose, mouth corners).
FFHQ_TEMPLATE = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)
CROP = 512


class FaceDetector:
    def __init__(self, onnx_path: Path, score: float = 0.7):
        self.det = cv2.FaceDetectorYN.create(str(onnx_path), "", (320, 320), score, 0.3, 5000)

    def __call__(self, rgb: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        h, w = rgb.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if faces is None:
            return []
        out = []
        for f in faces:
            box = f[:4].astype(np.float32)
            lms = f[4:14].reshape(5, 2).astype(np.float32)
            out.append((box, lms))
        return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix = max(0.0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    iy = max(0.0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class LandmarkSmoother:
    """Matches faces between frames by box IoU and smooths their landmarks."""

    def __init__(self, alpha: float = 0.6):
        self.alpha = alpha
        self.tracks: list[tuple[np.ndarray, np.ndarray]] = []

    def reset(self) -> None:
        self.tracks = []

    def __call__(self, faces):
        new_tracks = []
        for box, lms in faces:
            best, best_iou = None, 0.3
            for tbox, tlms in self.tracks:
                v = _iou(box, tbox)
                if v > best_iou:
                    best, best_iou = tlms, v
            if best is not None:
                # Larger motion -> trust the new detection more.
                move = float(np.abs(lms - best).mean()) / max(box[2], 1.0)
                a = self.alpha if move < 0.05 else 0.0
                lms = a * best + (1 - a) * lms
            new_tracks.append((box, lms))
        self.tracks = new_tracks
        return new_tracks


class FaceRestorer:
    def __init__(self, gfpgan_path: Path, detector_path: Path, device: torch.device,
                 strength: float = 0.7, min_face: int = 12):
        self.device = device
        self.desc, _ = load_spandrel(gfpgan_path, device, half=False)
        self.detector = FaceDetector(detector_path)
        self.smoother = LandmarkSmoother()
        self.strength = strength
        self.min_face = min_face
        mask = np.zeros((CROP, CROP), np.float32)
        cv2.rectangle(mask, (40, 40), (CROP - 40, CROP - 40), 1.0, -1)
        self.mask = cv2.GaussianBlur(mask, (0, 0), 20)

    def reset(self) -> None:
        self.smoother.reset()

    @torch.inference_mode()
    def _restore(self, crop: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(crop).to(self.device).permute(2, 0, 1).unsqueeze(0).float()
        x = (x / 255.0 - 0.5) / 0.5
        y = self.desc(x)
        y = ((y.clamp(-1, 1) + 1) * 127.5).round().byte()
        return y[0].permute(1, 2, 0).cpu().numpy()

    def __call__(self, src: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, int]:
        """Restore faces found in ``src`` on its upscaled version ``up``."""
        scale_x = up.shape[1] / src.shape[1]
        scale_y = up.shape[0] / src.shape[0]
        faces = [f for f in self.detector(src) if min(f[0][2], f[0][3]) >= self.min_face]
        faces = self.smoother(faces)
        if not faces:
            return up, 0
        out = up.astype(np.float32)
        H, W = up.shape[:2]
        for _, lms in faces:
            pts = lms * np.array([scale_x, scale_y], np.float32)
            M, _ = cv2.estimateAffinePartial2D(pts, FFHQ_TEMPLATE, method=cv2.LMEDS)
            if M is None:
                continue
            crop = cv2.warpAffine(up, M, (CROP, CROP), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT101)
            restored = self._restore(crop).astype(np.float32)
            restored = self.strength * restored + (1 - self.strength) * crop.astype(np.float32)
            Minv = cv2.invertAffineTransform(M)
            # Only touch the region the face crop maps back onto.
            corners = np.array([[0, 0, 1], [CROP, 0, 1], [0, CROP, 1], [CROP, CROP, 1]], np.float32)
            mapped = corners @ Minv.T
            x0 = int(max(0, np.floor(mapped[:, 0].min())))
            y0 = int(max(0, np.floor(mapped[:, 1].min())))
            x1 = int(min(W, np.ceil(mapped[:, 0].max())))
            y1 = int(min(H, np.ceil(mapped[:, 1].max())))
            if x1 <= x0 or y1 <= y0:
                continue
            Mroi = Minv.copy()
            Mroi[0, 2] -= x0
            Mroi[1, 2] -= y0
            size = (x1 - x0, y1 - y0)
            back = cv2.warpAffine(restored, Mroi, size, flags=cv2.INTER_LANCZOS4)
            m = cv2.warpAffine(self.mask, Mroi, size, flags=cv2.INTER_LINEAR)[..., None]
            roi = out[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = roi * (1 - m) + back * m
        return np.clip(out, 0, 255).astype(np.uint8), len(faces)
