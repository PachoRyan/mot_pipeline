"""Compute MOT metrics for a folder of results vs. a folder of GT files."""

import argparse
from pathlib import Path

from evaluation.evaluator import evaluate_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True,
                    help="VisDrone .../annotations/ folder")
    ap.add_argument("--result-dir", required=True,
                    help="Folder produced by run_method1.py")
    ap.add_argument("--iou", type=float, default=0.5,
                    help="IoU threshold for matching GT and predictions")
    ap.add_argument("--csv", default=None,
                    help="If set, also write the summary as CSV")
    args = ap.parse_args()

    summary = evaluate_all(args.gt_dir, args.result_dir, args.iou)

    cols = ["MOTA", "IDF1", "IDS", "FP", "FN", "MOTP", "GT", "MT", "ML"]
    # Pretty-print percentages
    pretty = summary.copy()
    for c in ["MOTA", "IDF1", "MOTP"]:
        if c in pretty.columns:
            pretty[c] = (pretty[c] * 100).round(2)

    print("\n=== Per-sequence and overall metrics ===")
    print(pretty[cols].to_string())

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.csv)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
