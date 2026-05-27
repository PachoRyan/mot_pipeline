"""
Read/write helpers for the MOT Challenge annotation format used by
VisDrone:

    frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, vis

Notes:
    - VisDrone GT lines also include a `vis` (visibility / truncation)
      field. We keep it when reading, set it to -1 when writing results.
    - The assignment requires us to keep only class 1 (pedestrian) and
      class 4 (car) in our submission. Filtering happens at write time.
"""

from pathlib import Path
import pandas as pd

ALLOWED_CLASSES = {1, 4}

COLUMNS = ["frame", "id", "bb_left", "bb_top", "bb_width", "bb_height",
           "conf", "class", "vis"]


def read_mot_file(path: str | Path) -> pd.DataFrame:
    """Read a MOT-format CSV. Missing trailing columns are tolerated
    (some VisDrone GT files have 10 columns instead of 9)."""
    path = Path(path)
    # `header=None` because MOT files are header-less. We over-allocate
    # column names and trim afterwards so we tolerate VisDrone's extra cols.
    df = pd.read_csv(path, header=None)
    n_cols = df.shape[1]
    base_cols = COLUMNS[:min(n_cols, len(COLUMNS))]
    extra = [f"extra_{i}" for i in range(n_cols - len(base_cols))]
    df.columns = base_cols + extra
    # Coerce numeric types — some sequences have stringly-typed ids.
    for c in ["frame", "id", "class"]:
        if c in df.columns:
            df[c] = df[c].astype(int)
    for c in ["bb_left", "bb_top", "bb_width", "bb_height", "conf"]:
        if c in df.columns:
            df[c] = df[c].astype(float)
    return df


def write_mot_file(path: str | Path, rows: list[dict]) -> None:
    """Write tracking results in MOT format, applying class filtering."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            if r["class"] not in ALLOWED_CLASSES:
                continue
            # MOT integer columns; everything else gets 2-decimal precision.
            line = (f"{int(r['frame'])},{int(r['id'])},"
                    f"{r['bb_left']:.2f},{r['bb_top']:.2f},"
                    f"{r['bb_width']:.2f},{r['bb_height']:.2f},"
                    f"{r['conf']:.4f},{int(r['class'])},-1\n")
            f.write(line)


def filter_gt_for_eval(gt_df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the classes the assignment evaluates on.

    VisDrone GT uses class 0 for `ignored regions` and 11 for `others` —
    neither should be scored. We also drop rows whose `conf` is 0,
    which in VisDrone GT marks objects to be ignored for evaluation.
    """
    df = gt_df[gt_df["class"].isin(ALLOWED_CLASSES)].copy()
    if "conf" in df.columns:
        df = df[df["conf"] > 0]
    return df
