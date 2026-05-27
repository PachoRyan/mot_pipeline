"""
Base detector class.

This abstract class defines a uniform interface for all detectors
(YOLOv11, YOLO26, RT-DETR, SAHI-wrapped, etc.). The tracker only
talks to this interface, so swapping detectors is trivial.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class Detection:
    """A single detection on a single frame.

    Coordinates follow the MOT convention: top-left corner (x, y) and
    width/height in pixels. `class_id` follows the VisDrone taxonomy
    (1 = pedestrian, 4 = car, etc.).
    """
    bb_left: float
    bb_top: float
    bb_width: float
    bb_height: float
    confidence: float
    class_id: int

    @property
    def xyxy(self) -> np.ndarray:
        """[x1, y1, x2, y2] form, useful for IoU computation."""
        return np.array([
            self.bb_left,
            self.bb_top,
            self.bb_left + self.bb_width,
            self.bb_top + self.bb_height,
        ], dtype=np.float32)

    @property
    def xywh(self) -> np.ndarray:
        """[x_center, y_center, w, h], useful for Kalman state init."""
        return np.array([
            self.bb_left + self.bb_width / 2.0,
            self.bb_top + self.bb_height / 2.0,
            self.bb_width,
            self.bb_height,
        ], dtype=np.float32)


class BaseDetector(ABC):
    """All detectors must implement `detect(image) -> list[Detection]`."""

    # Classes we keep, per the assignment: pedestrian (1) and car (4).
    ALLOWED_CLASSES = {1, 4}

    def __init__(self, conf_threshold: float = 0.25, iou_threshold: float = 0.5,
                 allowed_classes: set | None = None):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        if allowed_classes is not None:
            self.ALLOWED_CLASSES = allowed_classes

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[Detection]:
        """Run inference on a single frame (H, W, 3) BGR image."""
        raise NotImplementedError

    def filter_classes(self, detections: list[Detection]) -> list[Detection]:
        """Apply the class restriction required by the assignment."""
        return [d for d in detections if d.class_id in self.ALLOWED_CLASSES]
