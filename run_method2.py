"""
Method 2: YOLO26 + ByteTrack.

Compare to run_method1.py: the only difference is the detector and
tracker classes. The loop is identical. That's the modular design
the assignment asks for.
"""

import argparse
import time
from pathlib import Path

import cv2
from tqdm import tqdm

from detectors.yolo26_detector import YOLO26Detector
from trackers.bytetrack_tracker import ByteTracker
from utils.mot_io import write_mot_file


def run_sequence(sequence_dir: Path,
                 output_file: Path,
                 detector,
                 tracker) -> dict:
    """Same pipeline shape as Method 1 — only the components differ."""
    tracker.reset()

    frame_files = sorted(sequence_dir.glob("*.jpg"))
    if not frame_files:
        raise FileNotFoundError(f"No JPGs found in {sequence_dir}")

    rows: list[dict] = []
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
    ap = argparse.ArgumentParser(description="Method 2: YOLO26 + ByteTrack")
    ap.add_argument("--sequences-dir", required=True,
                    help="VisDrone .../sequences/ folder")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="yolo26s.pt",
                    help="YOLO26 weights (yolo26n/s/m/l/x.pt)")
    # IMPORTANT: low conf threshold so ByteTrack receives both high and
    # low conf detections. Don't filter at the detector — let the tracker
    # do its two-stage thing.
    ap.add_argument("--conf", type=float, default=0.1,
                    help="LOW conf threshold (default 0.1) so ByteTrack can "
                         "use low-conf detections in its 2nd pass.")
    ap.add_argument("--iou-nms", type=float, default=0.5,
                    help="(Note: YOLO26 is NMS-free natively; this is only "
                         "used as a fallback when the model was exported "
                         "with NMS.)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="cuda")
    # ByteTrack thresholds
    ap.add_argument("--track-thresh", type=float, default=0.6,
                    help="Split high vs low conf detections at this value")
    ap.add_argument("--new-track-thresh", type=float, default=0.7,
                    help="Min conf to spawn a brand-new track")
    ap.add_argument("--match-thresh1", type=float, default=0.2,
                    help="IoU floor for the first (high-conf) association pass")
    ap.add_argument("--match-thresh2", type=float, default=0.5,
                    help="IoU floor for the second (low-conf) association pass")
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--min-hits", type=int, default=3)
    args = ap.parse_args()

    sequences_dir = Path(args.sequences_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Initializing detector...")
    detector = YOLO26Detector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou_nms,
        device=args.device,
        imgsz=args.imgsz,
    )
    tracker = ByteTracker(
        track_thresh=args.track_thresh,
        new_track_thresh=args.new_track_thresh,
        match_thresh1=args.match_thresh1,
        match_thresh2=args.match_thresh2,
        max_age=args.max_age,
        min_hits=args.min_hits,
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
