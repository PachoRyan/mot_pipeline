"""
Download VisDrone2019-MOT from Kaggle and locate the `sequences/` and
`annotations/` folders inside the downloaded payload.

Why this is not just a one-liner:
    kagglehub returns the *root* of a cache directory, but the dataset
    uploader may have wrapped the official VisDrone folder structure
    in one or more extra subdirectories (e.g. `visdrone2019-mot/
    VisDrone2019-MOT-val/sequences/`). This script searches recursively
    for the canonical folder names so the pipeline always finds them.

Usage:
    python download_dataset.py
    python download_dataset.py --split val   # default
    python download_dataset.py --split train

Output:
    Prints the absolute paths to use as --sequences-dir and --gt-dir
    when running run_method1.py / evaluate.py.
"""

import argparse
from pathlib import Path


def find_visdrone_split(root: Path, split: str) -> tuple[Path, Path]:
    """Locate (sequences_dir, annotations_dir) for the requested split.

    Strategy:
        1. Look for a folder whose name contains both 'visdrone' and the
           split keyword (val / train / test) — case-insensitive.
        2. Inside that folder, find children named exactly 'sequences'
           and 'annotations'.
        3. Fall back to a global recursive search if step 1 fails.
    """
    split = split.lower()
    root = root.resolve()

    # Step 1+2: prefer a 'VisDrone*-{split}' container.
    candidates = [
        p for p in root.rglob("*")
        if p.is_dir()
        and "visdrone" in p.name.lower()
        and split in p.name.lower()
    ]
    for cand in candidates:
        seq = cand / "sequences"
        ann = cand / "annotations"
        if seq.is_dir() and ann.is_dir():
            return seq, ann

    # Step 3: fallback — any sibling pair (sequences, annotations) anywhere.
    for seq in root.rglob("sequences"):
        if not seq.is_dir():
            continue
        ann = seq.parent / "annotations"
        if ann.is_dir():
            # If the user asked for 'val', skip a 'train' sibling and vice versa.
            parent_name = seq.parent.name.lower()
            if split in parent_name or "visdrone" not in parent_name:
                return seq, ann

    raise FileNotFoundError(
        f"Could not locate VisDrone {split} sequences/annotations under {root}.\n"
        f"List the directory tree manually to inspect what was downloaded."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "train", "test"],
                    help="Which split to use (default: val, as the assignment requires)")
    ap.add_argument("--dataset", default="foryolotrain1/visdrone2019-mot",
                    help="Kaggle dataset slug")
    args = ap.parse_args()

    print(f"Downloading {args.dataset} (this may take a while; ~few GB)...")
    import kagglehub
    root = Path(kagglehub.dataset_download(args.dataset))
    print(f"Downloaded to: {root}")

    print(f"\nLocating '{args.split}' split...")
    seq_dir, ann_dir = find_visdrone_split(root, args.split)

    print("\n=== Use these paths ===")
    print(f"--sequences-dir {seq_dir}")
    print(f"--gt-dir        {ann_dir}")

    # Sanity stats
    seqs = sorted(p for p in seq_dir.iterdir() if p.is_dir())
    anns = sorted(ann_dir.glob("*.txt"))
    print(f"\nSequences found: {len(seqs)}")
    print(f"GT files found:  {len(anns)}")
    if seqs:
        first = seqs[0]
        n_jpg = len(list(first.glob("*.jpg")))
        print(f"First sequence:  {first.name} ({n_jpg} frames)")


if __name__ == "__main__":
    main()
