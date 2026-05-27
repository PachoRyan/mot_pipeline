"""
Base tracker class.

All trackers (SORT, ByteTrack, BoT-SORT, ...) implement the same
interface: update(detections) -> list[Track]. This is what makes the
pipeline modular and what the assignment is asking for.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
from detectors.base_detector import Detection


@dataclass
class Track:
    """A confirmed track at a given frame."""
    track_id: int
    bb_left: float
    bb_top: float
    bb_width: float
    bb_height: float
    confidence: float
    class_id: int

    @property
    def xyxy(self) -> np.ndarray:
        return np.array([
            self.bb_left,
            self.bb_top,
            self.bb_left + self.bb_width,
            self.bb_top + self.bb_height,
        ], dtype=np.float32)


class BaseTracker(ABC):
    @abstractmethod
    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance one frame: receive detections, return confirmed tracks."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Reset state — call this between video sequences."""
        raise NotImplementedError
