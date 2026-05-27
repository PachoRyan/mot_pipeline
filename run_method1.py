"""
End-to-end MOT pipeline: read frames -> detect -> track -> write MOT file.

This is the script you actually run. Each method (1-4) is just a
different (detector, tracker) pair plugged into the same loop.

Method 1 baseline: YOLOv11 + SORT.
"""

import argparse
import time
from pathlib import Path

import cv2
from tqdm import tqdm

from detectors.yolov11_detector import YOLOv11Detector
from trackers.sort_tracker import SORTTracker
from utils.mot_io import write_mot_file


def run_sequence(sequence_dir: Path,
                 output_file: Path,
                 detector,
                 tracker) -> dict:
    """Run the pipeline on one VisDrone sequence.

    Returns a small stats dict for reporting (frames, time, fps).
    """
    tracker.reset()

    # VisDrone sequences are folders of 0000001.jpg, 0000002.jpg, ...
    frame_files = sorted(sequence_dir.glob("*.jpg"))
    if not frame_files:
        raise FileNotFoundError(f"No JPGs found in {sequence_dir}")

    rows: list[dict] = []

    # Time only inference + association — file I/O and decoding aren't
    # what we're benchmarking.
    inference_time = 0.0

    for frame_idx, frame_file in enumerate(tqdm(frame_files,
                                                desc=sequence_dir.name,
                                                leave=False), start=1):
        image = cv2.imread(str(frame_file))
        if image is None:
            print(f"[warn] could not read {frame_file}")
            continue

        t0 = time.perf_counter()
        detections = detector.detect(image)
        tracks = tracker.update(detections)
        inference_time += time.perf_counter() - t0

        for trk in tracks:
            rows.append({
                "frame": frame_idx,
                "id": trk.track_id,
                "bb_left": trk.bb_left,
                "bb_top": trk.bb_top,
                "bb_width": trk.bb_width,
                "bb_height": trk.bb_height,
                "conf": trk.confidence,
                "class": trk.class_id,
            })

    write_mot_file(output_file, rows)
    n = len(frame_files)
    return {
        "sequence": sequence_dir.name,
        "frames": n,
        "time_s": inference_time,
        "fps": n / inference_time if inference_time > 0 else float("inf"),
    }


def main():
    ap = argparse.ArgumentParser(description="Method 1: YOLOv11 + SORT")
    ap.add_argument("--sequences-dir", required=True,
                    help="VisDrone .../sequences/ folder")
    ap.add_argument("--output-dir", required=True,
                    help="Folder where per-sequence .txt results will be written")
    ap.add_argument("--model", default="yolo11n.pt",
                    help="YOLO weights (yolo11n.pt, yolo11s.pt, ...). "
                         "For VisDrone, ideally fine-tune yourself.")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-nms", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="YOLO input size. 1280 helps on aerial small objects.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sort-max-age", type=int, default=30)
    ap.add_argument("--sort-min-hits", type=int, default=3)
    ap.add_argument("--sort-iou", type=float, default=0.3)
    args = ap.parse_args()

    sequences_dir = Path(args.sequences_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Initializing detector...")
    detector = YOLOv11Detector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou_nms,
        device=args.device,
        imgsz=args.imgsz,
    )
    tracker = SORTTracker(
        max_age=args.sort_max_age,
        min_hits=args.sort_min_hits,
        iou_threshold=args.sort_iou,
    )

    sequences = sorted([p for p in sequences_dir.iterdir() if p.is_dir()])
    print(f"Found {len(sequences)} sequences in {sequences_dir}")

    all_stats = []
    total_t0 = time.perf_counter()
    for seq in sequences:
        out_file = output_dir / f"{seq.name}.txt"
        stats = run_sequence(seq, out_file, detector, tracker)
        all_stats.append(stats)
        print(f"  {stats['sequence']:40s} "
              f"{stats['frames']:5d} frames | "
              f"{stats['fps']:6.2f} FPS")
    total_time = time.perf_counter() - total_t0

    total_frames = sum(s["frames"] for s in all_stats)
    total_inf = sum(s["time_s"] for s in all_stats)
    print("\n=== Summary ===")
    print(f"Sequences:        {len(all_stats)}")
    print(f"Frames:           {total_frames}")
    print(f"Inference time:   {total_inf:.1f} s")
    print(f"Wall-clock time:  {total_time:.1f} s")
    print(f"Average FPS:      {total_frames / total_inf:.2f}")


if __name__ == "__main__":
    main()

'''
=== Summary ===
Sequences:        7
Frames:           2846
Inference time:   114.4 s
Wall-clock time:  194.7 s
Average FPS:      24.88
'''