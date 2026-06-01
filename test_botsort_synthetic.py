"""
Synthetic tests for BoT-SORT (no detector, dataset or GPU). They isolate
the size-aware Kalman plus association under occlusion, the GMC affine
estimate, and the appearance histogram.
"""

import numpy as np
import cv2

from detectors.base_detector import Detection
from trackers.botsort_tracker import (
    BoTSORTTracker, GMC, appearance_feature, cosine_distance)


def _det(cx, cy, w=40, h=80, conf=0.9, cls=1):
    return Detection(bb_left=cx - w / 2, bb_top=cy - h / 2,
                     bb_width=w, bb_height=h, confidence=conf, class_id=cls)


def test_occlusion():
    # constant-velocity object, 5-frame gap, ID must persist (image=None
    # disables GMC/appearance, isolating the Kalman/association core)
    tracker = BoTSORTTracker(min_hits=3, max_age=30)
    x, y, vx = 100.0, 200.0, 8.0
    seen_id = None
    for _ in range(6):
        out = tracker.update([_det(x, y)])
        x += vx
        if out:
            seen_id = out[0].track_id
    assert seen_id is not None, "track was never confirmed"
    for _ in range(5):
        tracker.update([])
        x += vx
    out = None
    for _ in range(3):
        out = tracker.update([_det(x, y)])
        x += vx
    assert out, "track did not recover after occlusion"
    assert out[0].track_id == seen_id, (
        f"ID switched after occlusion: {seen_id} -> {out[0].track_id}")
    print("  [A] occlusion: ID preserved through 5-frame gap")


def _textured_image(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((300, 400, 3), 120, np.uint8)
    for _ in range(250):
        c = (int(rng.integers(0, 400)), int(rng.integers(0, 300)))
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(img, c, int(rng.integers(2, 6)), col, -1)
    return img


def test_gmc():
    # GMC must recover a known translation (downscale=1 to compare in pixels)
    gmc = GMC(downscale=1)
    prev = _textured_image(seed=1)
    tx, ty = 12.0, -8.0
    M_gt = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]])
    curr = cv2.warpAffine(prev, M_gt, (prev.shape[1], prev.shape[0]))
    gmc.estimate(prev)
    M = gmc.estimate(curr)
    assert abs(M[0, 2] - tx) < 1.5 and abs(M[1, 2] - ty) < 1.5, (
        f"GMC translation wrong: got ({M[0,2]:.2f},{M[1,2]:.2f}), expected ({tx},{ty})")
    assert abs(M[0, 0] - 1.0) < 0.05 and abs(M[1, 1] - 1.0) < 0.05, (
        "GMC reported spurious scale/rotation on a pure translation")
    print(f"  [B] GMC: recovered translation ({M[0,2]:.1f},{M[1,2]:.1f})")


def test_appearance():
    # different colours far in cosine distance, equal colours close
    red = np.zeros((80, 40, 3), np.uint8);  red[:, :, 2] = 220
    blue = np.zeros((80, 40, 3), np.uint8); blue[:, :, 0] = 220
    box = [0, 0, 40, 80]
    f_red = appearance_feature(red, box)
    f_red2 = appearance_feature(red, box)
    f_blue = appearance_feature(blue, box)
    assert f_red is not None and f_blue is not None
    d_same = cosine_distance([f_red], [f_red2])[0, 0]
    d_diff = cosine_distance([f_red], [f_blue])[0, 0]
    assert d_same < 0.05, f"same colour should match, got d={d_same:.3f}"
    assert d_diff > 0.5, f"different colours should differ, got d={d_diff:.3f}"
    print(f"  [C] appearance: d(red,red)={d_same:.2f} d(red,blue)={d_diff:.2f}")


if __name__ == "__main__":
    print("BoT-SORT synthetic tests")
    test_occlusion()
    test_gmc()
    test_appearance()
    print("all tests passed")
