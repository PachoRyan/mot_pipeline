"""
SORT — Simple Online and Realtime Tracking (Bewley et al., 2016).

A from-scratch implementation that follows the original paper:

  1. Predict each existing track's bounding box at the new frame using a
     constant-velocity Kalman filter on the [x_center, y_center, area,
     aspect_ratio] state.
  2. Associate predictions with new detections using the Hungarian
     algorithm on an IoU cost matrix. Discard matches whose IoU is below
     `iou_threshold`.
  3. Update matched tracks with the detection (Kalman correction).
     Unmatched detections become new tentative tracks; unmatched tracks
     age and are deleted after `max_age` misses. New tracks must hit
     `min_hits` consecutive frames before being reported (this is what
     suppresses the bursts of false positives at sequence start).

The state vector x ∈ R^7 is:
    [u, v, s, r, du/dt, dv/dt, ds/dt]
where (u, v) is the box center, s = w*h (area), and r = w/h
(aspect ratio, assumed constant — that's the textbook simplification).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

from detectors.base_detector import Detection
from .base_tracker import BaseTracker, Track


# --------------------------- geometry helpers -------------------------- #

def iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute IoU between every pair of boxes in (Na, 4) and (Nb, 4),
    boxes in xyxy. Returns (Na, Nb)."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    a = np.expand_dims(boxes_a, 1)  # (Na, 1, 4)
    b = np.expand_dims(boxes_b, 0)  # (1, Nb, 4)

    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])

    w = np.clip(xx2 - xx1, 0, None)
    h = np.clip(yy2 - yy1, 0, None)
    inter = w * h

    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def xyxy_to_z(bbox: np.ndarray) -> np.ndarray:
    """[x1,y1,x2,y2] -> measurement [u, v, s, r]."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    u = bbox[0] + w / 2.0
    v = bbox[1] + h / 2.0
    s = w * h
    r = w / h if h > 0 else 1.0
    return np.array([u, v, s, r]).reshape(4, 1)


def x_to_xyxy(x: np.ndarray) -> np.ndarray:
    """Kalman state [u,v,s,r,...] -> [x1,y1,x2,y2]."""
    u, v, s, r = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
    s = max(s, 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    return np.array([u - w / 2.0, v - h / 2.0, u + w / 2.0, v + h / 2.0])


# ------------------------------- track --------------------------------- #

class KalmanBoxTracker:
    """Single-target Kalman filter (constant velocity in u, v, s)."""

    _count = 0

    def __init__(self, detection: Detection):
        # 7 state vars, 4 measurement vars. Matrices follow the original SORT.
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=np.float32)

        # Same noise tuning as the original SORT — gives unobservable
        # velocity components high initial variance.
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = xyxy_to_z(detection.xyxy)

        KalmanBoxTracker._count += 1
        self.id = KalmanBoxTracker._count

        # bookkeeping
        self.time_since_update = 0
        self.hits = 1            # total matches over the track's lifetime
        self.hit_streak = 1      # consecutive matches (needed for confirmation)
        self.age = 0
        self.class_id = detection.class_id
        self.confidence = detection.confidence

    def predict(self) -> np.ndarray:
        """Advance state one frame and return the predicted xyxy box."""
        # Original SORT clamps area velocity when current state would
        # produce a non-positive area; we keep that safety net.
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return x_to_xyxy(self.kf.x)

    def update(self, detection: Detection) -> None:
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.confidence = detection.confidence
        self.class_id = detection.class_id  # in case the class flipped
        self.kf.update(xyxy_to_z(detection.xyxy))

    def get_state_xyxy(self) -> np.ndarray:
        return x_to_xyxy(self.kf.x)


# ---------------------------- association ------------------------------ #

def associate(detections_xyxy: np.ndarray,
              tracks_xyxy: np.ndarray,
              iou_threshold: float):
    """Hungarian assignment on an IoU cost matrix.

    Returns:
        matches:           (M, 2) array of (det_idx, trk_idx)
        unmatched_dets:    (Ud,) indices into detections
        unmatched_trks:    (Ut,) indices into tracks
    """
    if tracks_xyxy.shape[0] == 0:
        return (np.empty((0, 2), dtype=int),
                np.arange(detections_xyxy.shape[0]),
                np.empty(0, dtype=int))
    if detections_xyxy.shape[0] == 0:
        return (np.empty((0, 2), dtype=int),
                np.empty(0, dtype=int),
                np.arange(tracks_xyxy.shape[0]))

    iou = iou_batch(detections_xyxy, tracks_xyxy)
    # linear_sum_assignment minimises; we want to maximise IoU, hence -iou.
    det_idx, trk_idx = linear_sum_assignment(-iou)

    matches = []
    matched_dets, matched_trks = set(), set()
    for d, t in zip(det_idx, trk_idx):
        if iou[d, t] >= iou_threshold:
            matches.append((d, t))
            matched_dets.add(d)
            matched_trks.add(t)

    unmatched_dets = np.array(
        [d for d in range(detections_xyxy.shape[0]) if d not in matched_dets],
        dtype=int,
    )
    unmatched_trks = np.array(
        [t for t in range(tracks_xyxy.shape[0]) if t not in matched_trks],
        dtype=int,
    )
    matches_arr = (np.array(matches, dtype=int)
                   if matches else np.empty((0, 2), dtype=int))
    return matches_arr, unmatched_dets, unmatched_trks


# ------------------------------ tracker -------------------------------- #

class SORTTracker(BaseTracker):
    """SORT tracker with the standard hysteresis parameters."""

    def __init__(self,
                 max_age: int = 30,
                 min_hits: int = 3,
                 iou_threshold: float = 0.3):
        self.max_age = max_age          # frames a track can miss before deletion
        self.min_hits = min_hits        # frames needed before reporting a track
        self.iou_threshold = iou_threshold
        self.tracks: list[KalmanBoxTracker] = []
        self.frame_count = 0

    def reset(self) -> None:
        self.tracks = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0

    def update(self, detections: list[Detection]) -> list[Track]:
        self.frame_count += 1

        # 1. Predict all existing tracks forward by one frame.
        predicted = []
        to_remove = []
        for i, trk in enumerate(self.tracks):
            pred = trk.predict()
            if np.any(np.isnan(pred)):
                to_remove.append(i)
            else:
                predicted.append(pred)
        for i in reversed(to_remove):
            self.tracks.pop(i)
        predicted = np.array(predicted) if predicted else np.empty((0, 4))

        # 2. Hungarian match on IoU.
        det_xyxy = np.array([d.xyxy for d in detections]) if detections else np.empty((0, 4))
        matches, unmatched_dets, unmatched_trks = associate(
            det_xyxy, predicted, self.iou_threshold
        )

        # 3. Update matched tracks.
        for det_idx, trk_idx in matches:
            self.tracks[trk_idx].update(detections[det_idx])

        # 4. Spawn new tracks for unmatched detections.
        for det_idx in unmatched_dets:
            self.tracks.append(KalmanBoxTracker(detections[det_idx]))

        # 5. Build the output: report only tracks that are "confirmed".
        outputs: list[Track] = []
        for trk in self.tracks:
            # The SORT paper requires either min_hits consecutive matches OR
            # being in the warmup window of the first min_hits frames.
            is_recently_seen = trk.time_since_update < 1
            is_confirmed = trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            if is_recently_seen and is_confirmed:
                xyxy = trk.get_state_xyxy()
                outputs.append(Track(
                    track_id=trk.id,
                    bb_left=float(xyxy[0]),
                    bb_top=float(xyxy[1]),
                    bb_width=float(xyxy[2] - xyxy[0]),
                    bb_height=float(xyxy[3] - xyxy[1]),
                    confidence=float(trk.confidence),
                    class_id=trk.class_id,
                ))

        # 6. Garbage-collect dead tracks.
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return outputs
