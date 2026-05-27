"""
Synthetic test of the SORT tracker (no YOLO, no dataset needed).

We simulate two objects moving on linear trajectories, inject a couple
of detection misses (occlusion), and verify that:

  * Both objects get a stable track id.
  * The id survives a short occlusion (gap of 5 frames).
  * No id switch happens just because two boxes get close.
"""

import sys
from pathlib import Path

# Make the package importable when run from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from detectors.base_detector import Detection
from trackers.sort_tracker import SORTTracker


def make_det(cx, cy, w, h, conf=0.9, cls=1):
    """Convenience: detection from center coords."""
    return Detection(bb_left=cx - w/2, bb_top=cy - h/2,
                     bb_width=w, bb_height=h,
                     confidence=conf, class_id=cls)


def simulate():
    """Two objects, 40 frames, an occlusion gap from frame 15 to 19 on object A."""
    frames = []
    for t in range(40):
        dets = []
        # Object A: moves right at constant velocity. Hidden during [15, 19].
        if not (15 <= t <= 19):
            dets.append(make_det(cx=100 + 10*t, cy=200, w=40, h=80, cls=1))
        # Object B: moves down at constant velocity. Always visible.
        dets.append(make_det(cx=300, cy=50 + 8*t, w=40, h=80, cls=1))
        frames.append(dets)
    return frames


def main():
    tracker = SORTTracker(max_age=10, min_hits=3, iou_threshold=0.3)
    history: dict[int, list[tuple[int, float, float]]] = {}  # id -> [(frame, cx, cy)]

    for t, dets in enumerate(simulate(), start=1):
        tracks = tracker.update(dets)
        for trk in tracks:
            cx = trk.bb_left + trk.bb_width / 2
            cy = trk.bb_top + trk.bb_height / 2
            history.setdefault(trk.track_id, []).append((t, cx, cy))

    print(f"Distinct track ids observed: {sorted(history.keys())}")
    for tid, pts in history.items():
        frames = [p[0] for p in pts]
        print(f"  id={tid}: {len(pts)} detections, "
              f"frames {min(frames)}..{max(frames)}")

    # Assertions: we expect exactly 2 ids, and each should cover most frames.
    assert len(history) == 2, (
        f"Expected 2 stable ids, got {len(history)}: occlusion broke ID continuity"
    )

    for tid, pts in history.items():
        n_frames = max(p[0] for p in pts) - min(p[0] for p in pts) + 1
        assert n_frames >= 30, f"id {tid} did not survive long enough"

    print("\n✅ SORT preserves IDs across a 5-frame occlusion and a near-miss.")


if __name__ == "__main__":
    main()
