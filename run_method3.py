"""
Method 3 pipeline: RT-DETR + BoT-SORT. Same loop as Methods 1 and 2; the
only difference is that BoT-SORT receives the frame (for GMC and appearance)
through tracker.update(detections, image). The --no-gmc / --no-appearance
flags drive the ablation.
"""

import argparse
import time
from pathlib import Path

import cv2
from tqdm import tqdm

from detectors.rtdetr_detector import RTDETRDetector
from trackers.botsort_tracker import BoTSORTTracker
from utils.mot_io import write_mot_file


def run_sequence(sequence_dir: Path, output_file: Path, detector, tracker) -> dict:
    tracker.reset()
    frame_files = sorted(sequence_dir.glob("*.jpg"))
    if not frame_files:
        raise FileNotFoundError(f"No JPGs found in {sequence_dir}")

    rows = []
    inference_time = 0.0
    for frame_idx, frame_file in enumerate(tqdm(frame_files, desc=sequence_dir.name,
                                                leave=False), start=1):
        image = cv2.imread(str(frame_file))
        if image is None:
            print(f"[warn] could not read {frame_file}")
            continue
        t0 = time.perf_counter()
        detections = detector.detect(image)
        tracks = tracker.update(detections, image)
        inference_time += time.perf_counter() - t0
        for trk in tracks:
            rows.append({
                "frame": frame_idx, "id": trk.track_id,
                "bb_left": trk.bb_left, "bb_top": trk.bb_top,
                "bb_width": trk.bb_width, "bb_height": trk.bb_height,
                "conf": trk.confidence, "class": trk.class_id})

    write_mot_file(output_file, rows)
    n = len(frame_files)
    return {"sequence": sequence_dir.name, "frames": n, "time_s": inference_time,
            "fps": n / inference_time if inference_time > 0 else float("inf")}


def main():
    ap = argparse.ArgumentParser(description="Method 3: RT-DETR + BoT-SORT")
    ap.add_argument("--sequences-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="rtdetr-l.pt")
    ap.add_argument("--conf", type=float, default=0.1)        # low for the 2nd pass
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--track-thresh", type=float, default=0.5)
    ap.add_argument("--new-track-thresh", type=float, default=0.6)
    ap.add_argument("--match-thresh1", type=float, default=0.2)
    ap.add_argument("--match-thresh2", type=float, default=0.5)
    ap.add_argument("--proximity-thresh", type=float, default=0.5)
    ap.add_argument("--appearance-thresh", type=float, default=0.25)
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--no-gmc", action="store_true")          # ablation
    ap.add_argument("--no-appearance", action="store_true")   # ablation
    args = ap.parse_args()

    sequences_dir = Path(args.sequences_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Initializing RT-DETR detector...")
    detector = RTDETRDetector(model_path=args.model, conf_threshold=args.conf,
                              device=args.device, imgsz=args.imgsz)
    tracker = BoTSORTTracker(
        track_thresh=args.track_thresh, new_track_thresh=args.new_track_thresh,
        match_thresh1=args.match_thresh1, match_thresh2=args.match_thresh2,
        proximity_thresh=args.proximity_thresh, appearance_thresh=args.appearance_thresh,
        max_age=args.max_age, min_hits=args.min_hits,
        use_gmc=not args.no_gmc, use_appearance=not args.no_appearance)

    sequences = sorted([p for p in sequences_dir.iterdir() if p.is_dir()])
    print(f"Found {len(sequences)} sequences in {sequences_dir}")

    all_stats = []
    total_t0 = time.perf_counter()
    for seq in sequences:
        stats = run_sequence(seq, output_dir / f"{seq.name}.txt", detector, tracker)
        all_stats.append(stats)
        print(f"  {stats['sequence']:40s} {stats['frames']:5d} frames | {stats['fps']:6.2f} FPS")
    total_time = time.perf_counter() - total_t0

    total_frames = sum(s["frames"] for s in all_stats)
    total_inf = sum(s["time_s"] for s in all_stats)
    print("\nSummary")
    print(f"Sequences:       {len(all_stats)}")
    print(f"Frames:          {total_frames}")
    print(f"Inference time:  {total_inf:.1f} s")
    print(f"Wall-clock time: {total_time:.1f} s")
    print(f"Average FPS:     {total_frames / total_inf:.2f}")


if __name__ == "__main__":
    main()
