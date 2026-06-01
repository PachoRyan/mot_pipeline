"""
RT-DETR detector (Ultralytics). Transformer detector with global attention
and no NMS; the accuracy detector of Method 3. Same Detection interface and
COCO->VisDrone remap as the YOLO detectors.
"""

import numpy as np
from .base_detector import BaseDetector, Detection


COCO_TO_VISDRONE = {0: 1, 2: 4}     # person -> pedestrian, car -> car


class RTDETRDetector(BaseDetector):
    def __init__(self, model_path: str = "rtdetr-l.pt",
                 conf_threshold: float = 0.1,
                 iou_threshold: float = 0.5,
                 device: str = "cuda",
                 imgsz: int = 1280):
        # low conf so BoT-SORT's second pass keeps weak detections;
        # imgsz 1280 upsamples the drone frames (RT-DETR trains at 640)
        super().__init__(conf_threshold, iou_threshold)
        from ultralytics import RTDETR
        self.model = RTDETR(model_path)
        self.device = device
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=image, conf=self.conf_threshold, imgsz=self.imgsz,
            device=self.device, verbose=False)[0]

        detections: list[Detection] = []
        if results.boxes is None or len(results.boxes) == 0:
            return detections

        xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        clses = results.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clses):
            if cls not in COCO_TO_VISDRONE:
                continue
            detections.append(Detection(
                bb_left=float(x1), bb_top=float(y1),
                bb_width=float(x2 - x1), bb_height=float(y2 - y1),
                confidence=float(conf), class_id=COCO_TO_VISDRONE[cls]))
        return self.filter_classes(detections)
