"""
End-to-end smoke test of the full pipeline, using a FAKE detector
(no YOLO, no images) so it runs in seconds and proves the wiring is
correct: Detection -> Tracker -> MOT file -> Evaluator.

This is the test you can run on any machine before touching the
real dataset.
"""

import sys
import tempfile
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectors.base_detector import BaseDetector, Detection
from trackers.sort_tracker import SORTTracker
from utils.mot_io import write_mot_file
from evaluation.evaluator import evaluate_all


class FakeDetector(BaseDetector):
    """A detector that ignores the image and emits a hard-coded
    trajectory of 2 objects. Useful for plumbing tests."""

    def __init__(self):
        super().__init__()
        self.frame = 0

    def detect(self, image):
        self.frame += 1
        dets = []
        # Object A — pedestrian moving right
        dets.append(Detection(bb_left=100 + 5*self.frame, bb_top=200,
                              bb_width=40, bb_height=80,
                              confidence=0.9, class_id=1))
        # Object B — car moving down
        dets.append(Detection(bb_left=300, bb_top=50 + 4*self.frame,
                              bb_width=60, bb_height=40,
                              confidence=0.85, class_id=4))
        return self.filter_classes(dets)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mot_e2e_"))
    gt_dir = tmp / "gt"
    res_dir = tmp / "res"
    gt_dir.mkdir()
    res_dir.mkdir()

    # 1. Build GT identical to what the FakeDetector would produce.
    #    (This makes a clean run yield MOTA = 1.0.)
    gt_rows = []
    for f in range(1, 21):
        gt_rows.append({"frame": f, "id": 1,
                        "bb_left": 100 + 5*f, "bb_top": 200,
                        "bb_width": 40, "bb_height": 80,
                        "conf": 1, "class": 1})
        gt_rows.append({"frame": f, "id": 2,
                        "bb_left": 300, "bb_top": 50 + 4*f,
                        "bb_width": 60, "bb_height": 40,
                        "conf": 1, "class": 4})
    write_mot_file(gt_dir / "seq_test.txt", gt_rows)

    # 2. Run detector -> tracker for 20 "frames"
    detector = FakeDetector()
    tracker = SORTTracker(max_age=30, min_hits=3, iou_threshold=0.3)

    res_rows = []
    import numpy as np
    fake_image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for f in range(1, 21):
        dets = detector.detect(fake_image)
        tracks = tracker.update(dets)
        for t in tracks:
            res_rows.append({
                "frame": f, "id": t.track_id,
                "bb_left": t.bb_left, "bb_top": t.bb_top,
                "bb_width": t.bb_width, "bb_height": t.bb_height,
                "conf": t.confidence, "class": t.class_id,
            })

    write_mot_file(res_dir / "seq_test.txt", res_rows)

    # 3. Evaluate
    summary = evaluate_all(gt_dir, res_dir, iou_threshold=0.5)
    overall = summary.loc["OVERALL"]
    print(summary[["MOTA", "IDF1", "IDS", "FP", "FN"]].to_string())

    # With a clean detector that matches GT, MOTA should be very close to 1
    # and there should be no ID switches. SORT's `min_hits=3` warmup may
    # cause 2 misses per object on frames 1-2 — that's fine, just check
    # MOTA is high.
    assert overall["MOTA"] > 0.85, f"MOTA too low: {overall['MOTA']}"
    assert int(overall["IDS"]) == 0, f"unexpected ID switches: {overall['IDS']}"
    print("\n✅ Full pipeline (detector -> SORT -> MOT file -> evaluator) works end-to-end.")

    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
