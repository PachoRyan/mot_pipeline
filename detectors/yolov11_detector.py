"""
YOLOv11 detector via Ultralytics.

Note on class mapping:
    VisDrone uses a custom 10-class taxonomy: 1=pedestrian, 2=people,
    3=bicycle, 4=car, 5=van, 6=truck, 7=tricycle, 8=awning-tricycle,
    9=bus, 10=motor (and 0 = ignored regions).

    COCO-trained YOLOv11 uses: 0=person, 2=car, ...

    To submit results compatible with VisDrone GT, we remap COCO -> VisDrone:
        COCO 0 (person)  -> VisDrone 1 (pedestrian)
        COCO 2 (car)     -> VisDrone 4 (car)

    For production work you SHOULD fine-tune YOLO on VisDrone (the
    assignment hints at this); this mapping is the pragmatic baseline.
"""

import numpy as np
from .base_detector import BaseDetector, Detection


# COCO class id -> VisDrone class id
COCO_TO_VISDRONE = {
    0: 1,   # person -> pedestrian
    2: 4,   # car -> car
}


class YOLOv11Detector(BaseDetector):
    def __init__(self, model_path: str = "yolo11n.pt",
                 conf_threshold: float = 0.25,
                 iou_threshold: float = 0.5,
                 device: str = "cuda",
                 imgsz: int = 1280):
        super().__init__(conf_threshold, iou_threshold)
        # Lazy import so the module can be inspected without ultralytics installed.
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.device = device
        # Drone footage benefits from higher input resolution; 1280 is a good
        # compromise between the default 640 and SAHI-style slicing.
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> list[Detection]:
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

        # xyxy: (N, 4), conf: (N,), cls: (N,)
        xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        clses = results.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clses):
            # Remap COCO ids to VisDrone ids. Anything not in the map is dropped.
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
