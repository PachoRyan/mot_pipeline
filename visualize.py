"""
Render a tracking-result file as an annotated MP4. Useful for the
'Visual demos showing success cases and failures' deliverable.

Each track id gets a deterministic color (based on a hash) so the same
object keeps the same color across the video — making ID switches
visually obvious.

Usage:
    python visualize.py \
        --sequence-dir .../sequences/uav0000086_00000_v \
        --result-file results/method1/uav0000086_00000_v.txt \
        --output demo.mp4
"""

import argparse
import colorsys
from pathlib import Path

import cv2

from utils.mot_io import read_mot_file


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic, well-spread BGR color from a track id.

    Uses the golden ratio in HSV hue to keep consecutive ids visually distinct.
    """
    golden = 0.61803398875
    hue = (track_id * golden) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)  # OpenCV is BGR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence-dir", required=True,
                    help="Folder containing the JPG frames")
    ap.add_argument("--result-file", required=True,
                    help="MOT-format result file for this sequence")
    ap.add_argument("--output", required=True, help="Output .mp4 path")
    ap.add_argument("--fps", type=float, default=25.0,
                    help="Output video FPS (VisDrone was captured at ~25)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Optionally cap the number of frames rendered")
    args = ap.parse_args()

    seq_dir = Path(args.sequence_dir)
    frames = sorted(seq_dir.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No JPGs in {seq_dir}")
    if args.max_frames is not None:
        frames = frames[:args.max_frames]

    df = read_mot_file(args.result_file)
    # Index by frame for O(1) lookup during rendering.
    by_frame = {int(f): g for f, g in df.groupby("frame")}

    first = cv2.imread(str(frames[0]))
    h, w = first.shape[:2]

    # mp4v is widely supported and writes valid .mp4 files without any
    # platform-specific codec dance.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, args.fps, (w, h))

    for frame_idx, frame_path in enumerate(frames, start=1):
        img = cv2.imread(str(frame_path))
        rows = by_frame.get(frame_idx)
        if rows is not None:
            for _, r in rows.iterrows():
                x = int(r["bb_left"])
                y = int(r["bb_top"])
                bw = int(r["bb_width"])
                bh = int(r["bb_height"])
                tid = int(r["id"])
                cls = int(r["class"])
                color = color_for_id(tid)
                cv2.rectangle(img, (x, y), (x + bw, y + bh), color, 2)

                label = f"#{tid} {'ped' if cls == 1 else 'car'}"
                # Filled background behind the label for legibility against
                # busy aerial backgrounds.
                (tw, th), _ = cv2.getTextSize(label,
                                              cv2.FONT_HERSHEY_SIMPLEX,
                                              0.5, 1)
                cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y),
                              color, -1)
                cv2.putText(img, label, (x + 2, y - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                            cv2.LINE_AA)

        # Frame counter — handy when narrating a failure in the slides.
        cv2.putText(img, f"frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
        writer.write(img)

    writer.release()
    print(f"Wrote {args.output} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
