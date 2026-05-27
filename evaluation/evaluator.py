"""
MOT evaluator: turns a folder of result files and a folder of GT files
into the metrics required by the assignment (MOTA, IDF1, IDS, plus FPS
which is measured upstream in the pipeline).
"""

from pathlib import Path
import motmetrics as mm
import numpy as np
import pandas as pd

from utils.mot_io import read_mot_file, filter_gt_for_eval


def _df_to_mm_format(df: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Group a MOT dataframe by frame and return, for each frame, a tuple
    (ids, boxes_xywh). This is the shape motmetrics expects."""
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for frame, group in df.groupby("frame"):
        ids = group["id"].values.astype(int)
        boxes = group[["bb_left", "bb_top", "bb_width", "bb_height"]].values
        out[int(frame)] = (ids, boxes)
    return out


def evaluate_sequence(gt_path: str | Path,
                      result_path: str | Path,
                      iou_threshold: float = 0.5) -> mm.MOTAccumulator:
    """Evaluate one sequence and return its motmetrics accumulator."""
    gt = filter_gt_for_eval(read_mot_file(gt_path))
    res = read_mot_file(result_path)

    gt_grouped = _df_to_mm_format(gt)
    res_grouped = _df_to_mm_format(res)

    acc = mm.MOTAccumulator(auto_id=False)
    all_frames = sorted(set(gt_grouped.keys()) | set(res_grouped.keys()))

    for frame in all_frames:
        gt_ids, gt_boxes = gt_grouped.get(frame, (np.array([]), np.empty((0, 4))))
        res_ids, res_boxes = res_grouped.get(frame, (np.array([]), np.empty((0, 4))))

        # `iou_matrix` returns *distances* (1 - IoU), masking anything below
        # the threshold to NaN so the LAP solver won't pair them.
        dist = mm.distances.iou_matrix(gt_boxes, res_boxes, max_iou=1 - iou_threshold)
        acc.update(gt_ids.tolist(), res_ids.tolist(), dist, frameid=frame)

    return acc


def evaluate_all(gt_dir: str | Path,
                 result_dir: str | Path,
                 iou_threshold: float = 0.5) -> pd.DataFrame:
    """Evaluate every result file that has a matching GT file.

    The output is a per-sequence + OVERALL summary with the columns the
    assignment cares about (MOTA, IDF1, IDS), plus a few standard ones
    that are useful in the slides (FP, FN, MOTP)."""
    gt_dir, result_dir = Path(gt_dir), Path(result_dir)

    accs: list[mm.MOTAccumulator] = []
    names: list[str] = []

    for result_file in sorted(result_dir.glob("*.txt")):
        gt_file = gt_dir / result_file.name
        if not gt_file.exists():
            print(f"[warn] no GT for {result_file.name}, skipping")
            continue
        acc = evaluate_sequence(gt_file, result_file, iou_threshold)
        accs.append(acc)
        names.append(result_file.stem)

    if not accs:
        raise RuntimeError("No sequences evaluated. Check folder paths.")

    mh = mm.metrics.create()
    summary = mh.compute_many(
        accs,
        metrics=["mota", "idf1", "num_switches", "num_false_positives",
                 "num_misses", "motp", "num_objects", "mostly_tracked",
                 "mostly_lost"],
        names=names,
        generate_overall=True,
    )
    # motmetrics' default names are concise; rename to match the report.
    summary = summary.rename(columns={
        "mota": "MOTA",
        "idf1": "IDF1",
        "num_switches": "IDS",
        "num_false_positives": "FP",
        "num_misses": "FN",
        "motp": "MOTP",
        "num_objects": "GT",
        "mostly_tracked": "MT",
        "mostly_lost": "ML",
    })
    return summary
