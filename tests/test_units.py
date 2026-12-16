from fractions import Fraction

import numpy as np

from upscale4k.pipeline import target_size
from upscale4k.temporal import TemporalStabilizer, is_scene_cut


def test_target_size_landscape_and_portrait():
    assert target_size(640, 360, Fraction(1), (3840, 2160)) == (3840, 2160)
    assert target_size(720, 480, Fraction(32, 27), (3840, 2160)) == (3840, 2160)  # anamorphic 16:9 DVD
    assert target_size(640, 480, Fraction(1), (3840, 2160)) == (2880, 2160)       # 4:3 pillarbox size
    assert target_size(360, 640, Fraction(1), (3840, 2160)) == (2160, 3840)       # vertical phone video


def test_scene_cut_detection():
    a = np.zeros((90, 160, 3), np.uint8)
    a[:, :80] = (200, 30, 30)
    b = np.full((90, 160, 3), (20, 180, 40), np.uint8)
    assert not is_scene_cut(a, a.copy())
    assert is_scene_cut(a, b)


def test_temporal_reduces_flicker_on_static_scene():
    rng = np.random.default_rng(0)
    src = np.full((45, 80, 3), 128, np.uint8)
    stab = TemporalStabilizer(strength=0.6)
    raw, out = [], []
    for _ in range(8):
        # Simulated GAN shimmer: same scene, different invented texture each frame.
        frame = np.clip(128 + rng.normal(0, 12, (180, 320, 3)), 0, 255).astype(np.uint8)
        raw.append(frame.astype(np.float32))
        out.append(stab(src, frame).astype(np.float32))
    flicker = lambda seq: np.mean([np.abs(b - a).mean() for a, b in zip(seq, seq[1:])])  # noqa: E731
    assert flicker(out) < 0.6 * flicker(raw)
