"""
Synthetic test of ByteTrack — designed to demonstrate the exact
scenario that motivates the algorithm:

  An object is fully detected with high confidence in frames 1..10 and
  20..30. In the middle (frames 11..19) it's partially occluded — the
  detector still finds it but with LOW confidence (0.3).

  - SORT (with conf>=0.6 filtering) would lose the track on frame 11
    and start a new id on frame 20. -> 1 id switch, big IDF1 hit.
  - ByteTrack uses the low-conf detections in its second pass and
    keeps the same id throughout. -> 0 id switches.

This is the canonical ByteTrack win and the right thing to show
in the slides.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectors.base_detector import Detection
from trackers.bytetrack_tracker import ByteTracker
from trackers.sort_tracker import SORTTracker


def make_det(cx, cy, w, h, conf, cls=1):
    return Detection(bb_left=cx - w/2, bb_top=cy - h/2,
                     bb_width=w, bb_height=h,
                     confidence=conf, class_id=cls)


def simulate():
    """Object moves right at constant velocity, frames 1..30.
    Confidence dips to 0.3 during frames 11..19 (simulated occlusion)."""
    frames = []
    for t in range(1, 31):
        if 11 <= t <= 19:
            conf = 0.3   # low — what ByteTrack rescues but SORT discards
        else:
            conf = 0.9   # high — both trackers accept
        frames.append([make_det(cx=100 + 10*t, cy=200, w=40, h=80, conf=conf)])
    return frames


def run(tracker, frames):
    """Run a tracker over the simulated frames; return id history."""
    history: dict[int, list[int]] = {}  # id -> list of frame indices
    for t, dets in enumerate(frames, start=1):
        for tr in tracker.update(dets):
            history.setdefault(tr.track_id, []).append(t)
    return history


def main():
    frames = simulate()

    # ---- SORT with default conf filter (won't see low-conf detections) ----
    # Note: our SORT implementation doesn't filter by conf internally,
    # but in a realistic pipeline the DETECTOR would filter at conf=0.5
    # before passing to SORT. Simulate that by stripping low-conf dets.
    sort_frames = [[d for d in dets if d.confidence >= 0.5] for dets in frames]
    sort = SORTTracker(max_age=5, min_hits=2, iou_threshold=0.3)
    sort_hist = run(sort, sort_frames)
    print("=== SORT (with conf>=0.5 detector filter, as in Method 1) ===")
    for tid, fs in sort_hist.items():
        print(f"  id={tid}: frames {fs[0]}..{fs[-1]} ({len(fs)} detections)")

    # ---- ByteTrack with low conf threshold (gets to see everything) ----
    byte = ByteTracker(track_thresh=0.6, new_track_thresh=0.7,
                       match_thresh1=0.2, match_thresh2=0.5,
                       max_age=5, min_hits=2)
    byte_hist = run(byte, frames)
    print("\n=== ByteTrack (sees all detections, splits by conf internally) ===")
    for tid, fs in byte_hist.items():
        print(f"  id={tid}: frames {fs[0]}..{fs[-1]} ({len(fs)} detections)")

    # ---- Assertions ----
    # SORT should have split into 2 ids (one for frames 1..10, one for 20..30)
    # because it loses the track during the low-conf period.
    sort_ids = len(sort_hist)
    byte_ids = len(byte_hist)

    print(f"\nSORT distinct ids:      {sort_ids}")
    print(f"ByteTrack distinct ids: {byte_ids}")

    assert byte_ids == 1, (
        f"ByteTrack should keep a single id through the occlusion; got {byte_ids}"
    )
    assert sort_ids >= 2, (
        f"SORT should fragment the track; got only {sort_ids} ids"
    )

    print("\n✅ ByteTrack survives the low-conf gap that fragments SORT.")
    print("   This is the canonical ByteTrack advantage to show in slides.")


if __name__ == "__main__":
    main()
