"""
ByteTrack — Zhang et al. 2022 (ECCV).

Core insight in one sentence:
    SORT throws away low-confidence detections; ByteTrack uses them in
    a **second association pass** to rescue partially occluded objects.

Why this fixes the FN>>FP problem we saw on the Method 1 baseline:
    YOLO often DOES "see" a partially occluded pedestrian, but assigns
    it a low confidence (say 0.3). SORT, with conf_threshold=0.6,
    discards it. ByteTrack instead uses it for a second matching
    attempt — if it falls near a track that the high-conf pass left
    unmatched, that's almost certainly the same object.

Algorithm (per frame):

  1. Split detections by confidence:
        D_high = {d : d.conf >= track_thresh}     (default 0.6)
        D_low  = {d : 0.1 <= d.conf < track_thresh}

  2. Predict every existing track forward with Kalman (same as SORT).

  3. FIRST association: D_high vs ALL tracks, Hungarian on IoU.
     -> matches1, unmatched_tracks1, unmatched_D_high.

  4. SECOND association: D_low vs unmatched_tracks1 only, Hungarian on IoU.
     -> matches2, unmatched_tracks2, unmatched_D_low (discarded).

  5. Update matched tracks with their detection (Kalman correction).

  6. For unmatched_D_high above an "init" threshold (default 0.7),
     create new tracks. Low-confidence unmatched detections are NEVER
     used to start new tracks (they'd be false-positive spam).

  7. Tracks unmatched for `max_age` frames are deleted.

Note: this implementation reuses the Kalman box tracker from sort_tracker.py
verbatim. The two trackers differ only in the association strategy.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from detectors.base_detector import Detection
from .base_tracker import BaseTracker, Track
# We reuse SORT's KalmanBoxTracker and iou_batch — those are pure
# building blocks, identical for both trackers.
from .sort_tracker import KalmanBoxTracker, iou_batch, x_to_xyxy


def associate_iou(detections_xyxy: np.ndarray,
                  tracks_xyxy: np.ndarray,
                  iou_threshold: float):
    """Hungarian assignment on IoU. Same as SORT's, but extracted as a
    standalone function so we can call it twice (once per pass)."""
    if tracks_xyxy.shape[0] == 0:
        return (np.empty((0, 2), dtype=int),
                np.arange(detections_xyxy.shape[0]),
                np.empty(0, dtype=int))
    if detections_xyxy.shape[0] == 0:
        return (np.empty((0, 2), dtype=int),
                np.empty(0, dtype=int),
                np.arange(tracks_xyxy.shape[0]))

    iou = iou_batch(detections_xyxy, tracks_xyxy)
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


class ByteTracker(BaseTracker):
    """Two-stage association tracker.

    Thresholds follow the original ByteTrack paper (tuned for MOT17):
        track_thresh  = 0.6   # high vs low detection split
        new_track_thresh = 0.7  # confidence needed to spawn a new track
        match_thresh1 = 0.2   # IoU floor for first (high-conf) pass
        match_thresh2 = 0.5   # IoU floor for second (low-conf) pass
                              # *higher* because low-conf dets are noisier;
                              # we want a tighter spatial match.

    These defaults are exposed as constructor args so we can tune for
    drone-aerial footage (where camera motion lowers IoU between frames).
    """

    def __init__(self,
                 track_thresh: float = 0.6,
                 new_track_thresh: float = 0.7,
                 match_thresh1: float = 0.2,
                 match_thresh2: float = 0.5,
                 max_age: int = 30,
                 min_hits: int = 3):
        self.track_thresh = track_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh1 = match_thresh1
        self.match_thresh2 = match_thresh2
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[KalmanBoxTracker] = []
        self.frame_count = 0

    def reset(self) -> None:
        self.tracks = []
        self.frame_count = 0
        # KalmanBoxTracker._count is a class-level counter for ids.
        # We reset it so each sequence starts at id=1.
        KalmanBoxTracker._count = 0

    def update(self, detections: list[Detection]) -> list[Track]:
        self.frame_count += 1

        # ---------- 1. Split detections by confidence ----------
        high_dets = [d for d in detections if d.confidence >= self.track_thresh]
        low_dets = [d for d in detections
                    if 0.1 <= d.confidence < self.track_thresh]

        # ---------- 2. Predict all tracks ----------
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

        # ---------- 3. FIRST association: high-conf dets vs all tracks ----------
        high_xyxy = (np.array([d.xyxy for d in high_dets])
                     if high_dets else np.empty((0, 4)))
        m1, u_high, u_trk1 = associate_iou(high_xyxy, predicted,
                                           self.match_thresh1)
        for det_idx, trk_idx in m1:
            self.tracks[trk_idx].update(high_dets[det_idx])

        # ---------- 4. SECOND association: low-conf dets vs leftover tracks ----------
        # u_trk1 contains indices into `self.tracks`, but only those that
        # weren't matched in step 3. We need a parallel array of their
        # predicted boxes for the IoU computation.
        if u_trk1.size > 0 and low_dets:
            leftover_xyxy = predicted[u_trk1]
            low_xyxy = np.array([d.xyxy for d in low_dets])
            m2, u_low, u_trk2_rel = associate_iou(low_xyxy, leftover_xyxy,
                                                  self.match_thresh2)
            for det_idx, rel_trk_idx in m2:
                # Map back from "index in u_trk1" to "index in self.tracks".
                abs_trk_idx = int(u_trk1[rel_trk_idx])
                self.tracks[abs_trk_idx].update(low_dets[det_idx])

        # ---------- 5. Spawn new tracks ----------
        # ONLY from high-confidence unmatched detections, and ONLY those
        # above the (stricter) new_track_thresh. This is what prevents
        # ByteTrack from drowning in false-positive tracks despite using
        # low-conf detections.
        for det_idx in u_high:
            if high_dets[det_idx].confidence >= self.new_track_thresh:
                self.tracks.append(KalmanBoxTracker(high_dets[det_idx]))

        # ---------- 6. Build output (same confirmation logic as SORT) ----------
        outputs: list[Track] = []
        for trk in self.tracks:
            is_recently_seen = trk.time_since_update < 1
            is_confirmed = (trk.hit_streak >= self.min_hits
                            or self.frame_count <= self.min_hits)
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

        # ---------- 7. Garbage-collect dead tracks ----------
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return outputs
