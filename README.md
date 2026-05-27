# Method 1 — YOLOv11 + SORT on VisDrone2019-MOT

Baseline implementation for the assignment: a modular MOT pipeline
that **decouples detection from association** (the assignment forbids
`model.track()`-style one-shot calls).

## Repo layout

```
mot_pipeline/
├── detectors/
│   ├── base_detector.py     # abstract Detection + BaseDetector
│   └── yolov11_detector.py  # Ultralytics YOLOv11 wrapper
├── trackers/
│   ├── base_tracker.py      # abstract Track + BaseTracker
│   └── sort_tracker.py      # from-scratch SORT (Kalman + Hungarian)
├── utils/
│   └── mot_io.py            # read/write MOT Challenge format
├── evaluation/
│   └── evaluator.py         # motmetrics wrapper: MOTA / IDF1 / IDS / ...
├── download_dataset.py      # Kaggle download + auto-locate sequences/annotations
├── run_method1.py           # end-to-end pipeline (Method 1)
├── evaluate.py              # standalone metric calculation
├── visualize.py             # render an annotated MP4 from a result file
├── test_sort_synthetic.py   # unit test: SORT survives 5-frame occlusion
├── test_evaluator.py        # unit test: metrics match injected errors
└── requirements.txt
```

## Why this design

The assignment requires four methods with **swappable** detectors and
trackers. Every detector returns the same `Detection` dataclass; every
tracker consumes `list[Detection]` and emits `list[Track]`. Adding
Method 2 (YOLO26 + ByteTrack) means writing `byte_tracker.py` and
`yolo26_detector.py` — the loop in `run_method1.py` stays the same.

## Setup

```bash
pip install -r requirements.txt
# IMPORTANT: motmetrics 1.x is incompatible with NumPy 2.x
# (uses removed np.asfarray). Pin numpy<2 until they release a fix.
pip install "numpy<2"
```

You also need a Kaggle API token (`~/.kaggle/kaggle.json`) for the
download step. Get one from https://www.kaggle.com/settings/account
under "API > Create New Token".

## End-to-end run

```bash
# 1. Download the dataset and locate paths
python download_dataset.py --split val
# -> prints the absolute paths for --sequences-dir and --gt-dir

# 2. Run the pipeline
python run_method1.py \
    --sequences-dir <path printed above> \
    --output-dir results/method1 \
    --model yolo11s.pt \
    --imgsz 1280 \
    --conf 0.25 \
    --device cuda

# 3. Compute metrics
python evaluate.py \
    --gt-dir <path printed above> \
    --result-dir results/method1 \
    --csv results/method1_metrics.csv

# 4. (Optional) Build a demo video for one sequence
python visualize.py \
    --sequence-dir <sequences-dir>/uav0000086_00000_v \
    --result-file results/method1/uav0000086_00000_v.txt \
    --output demo.mp4
```

## Sanity tests (no GPU / no dataset needed)

```bash
python test_sort_synthetic.py    # checks ID preservation under occlusion
python test_evaluator.py         # checks FP/FN/IDS counting
```

Both should print a ✅. They exercise everything except YOLO.

---

## VisDrone2019-MOT annotation format

The dataset uses the same MOT-Challenge-like format as the assignment:

```
<frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <score>, <object_category>, <truncation>, <occlusion>
```

- `<score>` in GT is 1 (consider) or 0 (ignore region); `filter_gt_for_eval`
  drops the 0s.
- `<object_category>`: 0=ignored, **1=pedestrian**, 2=people, 3=bicycle,
  **4=car**, 5=van, 6=truck, 7=tricycle, 8=awning-tricycle, 9=bus,
  10=motor, 11=others. The assignment scores only on classes 1 and 4.

---

## Talking points for the slides

### Why this is the **baseline**
- SORT uses **only motion** (Kalman filter on box state) — no
  appearance features. This is the foothold from which BoT-SORT
  (Method 3) layers on appearance embeddings and Global Motion
  Compensation.
- Hungarian matching on IoU is **O(n³)** but `n` per frame is small
  enough that the whole tracker is sub-millisecond. The bottleneck
  is the detector.

### Known weak spots (good failure-case material)
- **Camera motion**: a sudden drone pan moves every box outside
  its Kalman prediction — IoU drops to zero — every track gets
  reinitialised → ID switch burst. BoT-SORT addresses this with GMC.
- **Small objects**: YOLO at 640×640 misses cars that occupy
  ~15 px. We mitigate with `imgsz=1280`; SAHI (Method 4) does this
  properly with overlapping slices.
- **Dense crowds**: IoU association picks the wrong neighbour when
  two pedestrians cross — ByteTrack's two-stage association
  (high-conf first, then low-conf) helps here.

### YOLO ↔ VisDrone class mapping
Out-of-the-box YOLOv11 is COCO-trained, so we remap:
- COCO 0 (person) → VisDrone 1 (pedestrian)
- COCO 2 (car) → VisDrone 4 (car)

For real numbers you should fine-tune on VisDrone-DET-train. The
ranking between methods will hold, but absolute MOTA will be higher.

### What the SORT parameters do
| param | default | effect |
|---|---|---|
| `max_age` | 30 | frames a track can miss before deletion. Larger = more tolerant to occlusion, but more ghost tracks. |
| `min_hits` | 3 | matches needed before a track is reported. Larger = fewer false positives at sequence start, but late onset. |
| `iou_threshold` | 0.3 | gating threshold for valid Hungarian matches. Drone motion warrants a lower value than the 0.5 used on MOT17. |
