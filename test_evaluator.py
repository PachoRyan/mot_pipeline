"""
End-to-end smoke test that exercises the I/O + evaluator on synthetic
MOT files: build a fake GT, build a fake (slightly worse) prediction,
and confirm the metrics come back in sensible ranges.
"""

import sys
from pathlib import Path
import shutil
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.mot_io import write_mot_file
from evaluation.evaluator import evaluate_all


def fake_gt():
    """20 frames, 2 ground-truth objects, both class 1 (pedestrian)."""
    rows = []
    for f in range(1, 21):
        rows.append({"frame": f, "id": 1, "bb_left": 100 + 5*f, "bb_top": 200,
                     "bb_width": 40, "bb_height": 80, "conf": 1, "class": 1})
        rows.append({"frame": f, "id": 2, "bb_left": 300, "bb_top": 50 + 4*f,
                     "bb_width": 40, "bb_height": 80, "conf": 1, "class": 1})
    return rows


def fake_predictions():
    """Same as GT but: (a) object 2 missing on frames 5-7 (FN),
    (b) one spurious extra detection on frame 10 (FP),
    (c) object 1 gets a new id from frame 15 onwards (ID switch)."""
    rows = []
    for f in range(1, 21):
        # object 1 — id changes at frame 15
        oid = 1 if f < 15 else 99
        rows.append({"frame": f, "id": oid, "bb_left": 100 + 5*f, "bb_top": 200,
                     "bb_width": 40, "bb_height": 80, "conf": 0.9, "class": 1})
        # object 2 — missing on frames 5..7
        if not (5 <= f <= 7):
            rows.append({"frame": f, "id": 2, "bb_left": 300, "bb_top": 50 + 4*f,
                         "bb_width": 40, "bb_height": 80, "conf": 0.9, "class": 1})
    # spurious extra detection on frame 10
    rows.append({"frame": 10, "id": 77, "bb_left": 500, "bb_top": 500,
                 "bb_width": 30, "bb_height": 60, "conf": 0.5, "class": 1})
    return rows


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mot_eval_test_"))
    gt_dir = tmp / "gt"
    res_dir = tmp / "res"
    gt_dir.mkdir()
    res_dir.mkdir()

    write_mot_file(gt_dir / "seq_test.txt", fake_gt())
    write_mot_file(res_dir / "seq_test.txt", fake_predictions())

    summary = evaluate_all(gt_dir, res_dir, iou_threshold=0.5)
    print(summary[["MOTA", "IDF1", "IDS", "FP", "FN"]].to_string())

    overall = summary.loc["OVERALL"]
    # We injected: 3 FN (object 2 missing 3 frames), 1 FP (frame 10), 1 IDS.
    assert int(overall["FN"]) == 3, f"expected 3 FN, got {overall['FN']}"
    assert int(overall["FP"]) == 1, f"expected 1 FP, got {overall['FP']}"
    assert int(overall["IDS"]) == 1, f"expected 1 IDS, got {overall['IDS']}"
    print("\n✅ Evaluator counts FP / FN / IDS exactly as expected.")

    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
