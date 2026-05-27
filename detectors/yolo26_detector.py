"""
YOLO26 detector via Ultralytics.

Architectural notes (relevant for the slides):

  - YOLO26 was released by Ultralytics in January 2026 as the successor
    to YOLOv11. Its headline feature is **native end-to-end inference**:
    the model outputs the final boxes directly, with no NMS step.
  - Concretely, YOLO26 removes the Distribution Focal Loss (DFL) head
    and integrates NMS-free inference inside the network. Result: faster
    CPU/edge inference at comparable accuracy to YOLO11.
  - Additional improvements: ProgLoss (Progressive Loss Balancing) and
    STAL (Small-Target-Aware Label Assignment), both of which help on
    small objects — a known weakness in aerial footage.

Why this matters for Method 2:
    The assignment asks us to analyze the **latency impact of removing
    NMS**. Because the rest of our pipeline (tracker, IO, evaluator)
    is unchanged, the FPS delta between Method 1 and Method 2 isolates
    exactly the contribution of NMS removal.

The Ultralytics API is identical to YOLO11's, so this detector class
is essentially a one-line variant. The clean separation of detector
vs tracker pays off here — that's the modular design at work.
"""

import numpy as np
from .base_detector import BaseDetector, Detection


# Same COCO -> VisDrone remapping as Method 1. See yolov11_detector.py
# for the rationale.
COCO_TO_VISDRONE = {
    0: 1,   # person -> pedestrian
    2: 4,   # car -> car
}


class YOLO26Detector(BaseDetector):
    def __init__(self, model_path: str = "yolo26s.pt",
                 conf_threshold: float = 0.1,
                 iou_threshold: float = 0.5,
                 device: str = "cuda",
                 imgsz: int = 1280):
        """
        Args:
            conf_threshold: keep this LOW (e.g. 0.1) for ByteTrack to work.
                ByteTrack's whole trick is using low-confidence detections in
                a second association pass — if we filter aggressively here
                we throw away exactly what it needs.
        """
        super().__init__(conf_threshold, iou_threshold)
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.device = device
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> list[Detection]:
        # Note: YOLO26 may print a one-time message about end-to-end mode.
        # That's expected and not an error.
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        if results.boxes is None or len(results.boxes) == 0:
            return detections

        xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        clses = results.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clses):
            if cls not in COCO_TO_VISDRONE:
                continue
            visdrone_cls = COCO_TO_VISDRONE[cls]
            detections.append(Detection(
                bb_left=float(x1),
                bb_top=float(y1),
                bb_width=float(x2 - x1),
                bb_height=float(y2 - y1),
                confidence=float(conf),
                class_id=visdrone_cls,
            ))

        return self.filter_classes(detections)
