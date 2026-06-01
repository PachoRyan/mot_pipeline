"""
BoT-SORT (Aharon et al., 2022): ByteTrack two-stage association with a
size-aware Kalman filter on [cx, cy, w, h], global motion compensation
(GMC) and gated appearance fusion. Handcrafted, using an HS colour
histogram instead of a ReID network. update(detections, image) uses GMC
and appearance when an image is given; without it, motion only.
"""

import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

from detectors.base_detector import Detection
from .base_tracker import BaseTracker, Track
from .sort_tracker import iou_batch


class KalmanFilterWH:
    """Constant-velocity Kalman filter on [cx, cy, w, h] with size-scaled noise."""

    def __init__(self):
        ndim = 4
        self._F = np.eye(2 * ndim)
        for i in range(ndim):
            self._F[i, ndim + i] = 1.0          # position += velocity
        self._H = np.eye(ndim, 2 * ndim)        # measurement observes position only
        self._std_pos = 1.0 / 20.0              # DeepSORT/BoT-SORT noise weights
        self._std_vel = 1.0 / 160.0

    def initiate(self, meas):
        mean = np.zeros(8)
        mean[:4] = meas
        w, h = meas[2], meas[3]
        std = np.array([
            2 * self._std_pos * w, 2 * self._std_pos * h,
            2 * self._std_pos * w, 2 * self._std_pos * h,
            10 * self._std_vel * w, 10 * self._std_vel * h,
            10 * self._std_vel * w, 10 * self._std_vel * h,
        ])
        return mean, np.diag(std ** 2)

    def predict(self, mean, cov):
        w, h = mean[2], mean[3]
        std = np.array([
            self._std_pos * w, self._std_pos * h,
            self._std_pos * w, self._std_pos * h,
            self._std_vel * w, self._std_vel * h,
            self._std_vel * w, self._std_vel * h,
        ])
        Q = np.diag(std ** 2)
        mean = self._F @ mean
        cov = self._F @ cov @ self._F.T + Q
        return mean, cov

    def project(self, mean, cov):
        w, h = mean[2], mean[3]
        std = np.array([
            self._std_pos * w, self._std_pos * h,
            self._std_pos * w, self._std_pos * h,
        ])
        R = np.diag(std ** 2)
        return self._H @ mean, self._H @ cov @ self._H.T + R

    def update(self, mean, cov, meas):
        mean_p, cov_p = self.project(mean, cov)
        K = (cov @ self._H.T) @ np.linalg.inv(cov_p)    # Kalman gain
        mean = mean + K @ (meas - mean_p)
        cov = (np.eye(8) - K @ self._H) @ cov
        return mean, cov


class GMC:
    """Inter-frame 2-D affine motion from sparse optical flow (Shi-Tomasi
    corners, pyramidal LK, RANSAC partial-affine fit)."""

    def __init__(self, downscale: int = 2):
        self.downscale = max(1, downscale)
        self.prev_gray = None

    def reset(self):
        self.prev_gray = None

    def estimate(self, frame_bgr) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.downscale > 1:
            gray = cv2.resize(gray, (gray.shape[1] // self.downscale,
                                     gray.shape[0] // self.downscale))
        M = np.eye(2, 3, dtype=np.float64)      # identity on the first frame
        if self.prev_gray is None:
            self.prev_gray = gray
            return M
        p0 = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=1000, qualityLevel=0.01,
            minDistance=8, blockSize=3)
        if p0 is not None and len(p0) >= 4:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None)
            st = st.reshape(-1).astype(bool)
            good0, good1 = p0[st], p1[st]
            if len(good0) >= 4:
                A, _ = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC)
                if A is not None:
                    A[0, 2] *= self.downscale   # translation back to full-res pixels
                    A[1, 2] *= self.downscale
                    M = A
        self.prev_gray = gray
        return M

    @staticmethod
    def to_state_transform(M):
        # 8-D embedding of the image affine: mean <- G@mean + b, cov <- G@cov@G.T
        R = M[:2, :2]
        t = M[:2, 2]
        s = float(np.sqrt(abs(np.linalg.det(R))))   # uniform scale for w, h
        G = np.eye(8)
        G[0:2, 0:2] = R         # centre position
        G[4:6, 4:6] = R         # centre velocity
        G[2, 2] = s; G[3, 3] = s
        G[6, 6] = s; G[7, 7] = s
        b = np.zeros(8)
        b[0:2] = t              # translation affects the centre only
        return G, b


def appearance_feature(image, xyxy, bins=(8, 8)):
    """L2-normalised Hue-Saturation histogram of the box crop (brightness dropped)."""
    h_img, w_img = image.shape[:2]
    x1 = max(0, int(xyxy[0])); y1 = max(0, int(xyxy[1]))
    x2 = min(w_img, int(xyxy[2])); y2 = min(h_img, int(xyxy[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
    hist = hist.flatten().astype(np.float64)
    norm = np.linalg.norm(hist)
    if norm < 1e-6:
        return None
    return hist / norm


def cosine_distance(feats_a, feats_b):
    if len(feats_a) == 0 or len(feats_b) == 0:
        return np.zeros((len(feats_a), len(feats_b)))
    A = np.stack(feats_a)
    B = np.stack(feats_b)
    return 1.0 - A @ B.T


class BoTTrack:
    _count = 0

    def __init__(self, kf: KalmanFilterWH, detection: Detection, feature):
        cx, cy, w, h = detection.xywh
        self.mean, self.cov = kf.initiate(np.array([cx, cy, w, h]))
        BoTTrack._count += 1
        self.id = BoTTrack._count
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.class_id = detection.class_id
        self.confidence = detection.confidence
        self.feature = feature      # EMA-smoothed appearance descriptor
        self.alpha = 0.9

    def predict(self, kf):
        self.mean, self.cov = kf.predict(self.mean, self.cov)
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

    def apply_gmc(self, G, b):
        self.mean = G @ self.mean + b
        self.cov = G @ self.cov @ G.T

    def update(self, kf, detection: Detection, feature):
        cx, cy, w, h = detection.xywh
        self.mean, self.cov = kf.update(self.mean, self.cov, np.array([cx, cy, w, h]))
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.confidence = detection.confidence
        self.class_id = detection.class_id
        if feature is not None:
            if self.feature is None:
                self.feature = feature
            else:                   # exponential moving average, renormalised
                f = self.alpha * self.feature + (1 - self.alpha) * feature
                self.feature = f / (np.linalg.norm(f) + 1e-6)

    @property
    def xyxy(self):
        cx, cy, w, h = self.mean[:4]
        w = max(w, 1e-3); h = max(h, 1e-3)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def associate(det_xyxy, det_feat, trk_xyxy, trk_feat,
              iou_floor, proximity, app_thresh, use_appearance):
    # Hungarian on IoU distance, fused with a gated appearance distance:
    # appearance counts only when IoU >= proximity and cosine <= app_thresh;
    # cost = min(d_iou, d_app); pairs below iou_floor are forbidden.
    Nd, Nt = len(det_xyxy), len(trk_xyxy)
    if Nd == 0 or Nt == 0:
        return (np.empty((0, 2), int), np.arange(Nd), np.arange(Nt))

    iou = iou_batch(np.asarray(det_xyxy), np.asarray(trk_xyxy))
    d_iou = 1.0 - iou

    use_app = (use_appearance and det_feat is not None and trk_feat is not None
               and all(f is not None for f in det_feat)
               and all(f is not None for f in trk_feat))
    if use_app:
        d_app = cosine_distance(det_feat, trk_feat)
        gate = (iou >= proximity) & (d_app <= app_thresh)
        d_app = np.where(gate, d_app, 1.0)
        cost = np.minimum(d_iou, d_app)
    else:
        cost = d_iou

    cost[iou < iou_floor] = 1.0 + 1e-3      # forbidden pairs

    rows, cols = linear_sum_assignment(cost)
    matches, md, mt = [], set(), set()
    for r, c in zip(rows, cols):
        if iou[r, c] >= iou_floor:
            matches.append((r, c)); md.add(r); mt.add(c)

    um_d = np.array([d for d in range(Nd) if d not in md], int)
    um_t = np.array([t for t in range(Nt) if t not in mt], int)
    matches = np.array(matches, int) if matches else np.empty((0, 2), int)
    return matches, um_d, um_t


class BoTSORTTracker(BaseTracker):
    """ByteTrack two-stage association with size-aware Kalman, GMC and appearance fusion."""

    def __init__(self,
                 track_thresh: float = 0.5,
                 new_track_thresh: float = 0.6,
                 match_thresh1: float = 0.2,   # IoU floor, high-conf pass
                 match_thresh2: float = 0.5,   # IoU floor, low-conf pass
                 proximity_thresh: float = 0.5,
                 appearance_thresh: float = 0.25,
                 max_age: int = 30,
                 min_hits: int = 3,
                 use_gmc: bool = True,
                 use_appearance: bool = True):
        self.track_thresh = track_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh1 = match_thresh1
        self.match_thresh2 = match_thresh2
        self.proximity_thresh = proximity_thresh
        self.appearance_thresh = appearance_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.use_gmc = use_gmc
        self.use_appearance = use_appearance
        self.kf = KalmanFilterWH()
        self.gmc = GMC(downscale=2)
        self.tracks: list[BoTTrack] = []
        self.frame_count = 0

    def reset(self):
        self.tracks = []
        self.frame_count = 0
        self.gmc.reset()
        BoTTrack._count = 0

    def update(self, detections: list[Detection], image=None) -> list[Track]:
        self.frame_count += 1
        have_img = image is not None

        # high/low confidence split (ByteTrack)
        high = [d for d in detections if d.confidence >= self.track_thresh]
        low = [d for d in detections if 0.1 <= d.confidence < self.track_thresh]

        # appearance descriptors for the high-confidence detections
        if have_img and self.use_appearance:
            high_feat = [appearance_feature(image, d.xyxy) for d in high]
        else:
            high_feat = [None] * len(high)

        for trk in self.tracks:
            trk.predict(self.kf)

        # global motion compensation: warp predictions by the frame ego-motion
        if have_img and self.use_gmc:
            G, b = GMC.to_state_transform(self.gmc.estimate(image))
            for trk in self.tracks:
                trk.apply_gmc(G, b)

        trk_xyxy = [t.xyxy for t in self.tracks]
        trk_feat = ([t.feature for t in self.tracks]
                    if (have_img and self.use_appearance) else None)

        # first pass: high-confidence detections, IoU fused with appearance
        det_feat_valid = high_feat if (have_img and self.use_appearance) else None
        m1, u_high, u_trk = associate(
            [d.xyxy for d in high], det_feat_valid,
            trk_xyxy, trk_feat,
            self.match_thresh1, self.proximity_thresh,
            self.appearance_thresh, self.use_appearance and have_img)
        for di, ti in m1:
            self.tracks[ti].update(self.kf, high[di], high_feat[di])

        # second pass: low-confidence detections vs leftover tracks, IoU only
        if u_trk.size > 0 and low:
            leftover_xyxy = [self.tracks[t].xyxy for t in u_trk]
            m2, _, _ = associate(
                [d.xyxy for d in low], None,
                leftover_xyxy, None,
                self.match_thresh2, self.proximity_thresh,
                self.appearance_thresh, use_appearance=False)
            for di, rel_ti in m2:
                self.tracks[int(u_trk[rel_ti])].update(self.kf, low[di], None)

        # new tracks only from confident, unmatched detections
        for di in u_high:
            if high[di].confidence >= self.new_track_thresh:
                self.tracks.append(BoTTrack(self.kf, high[di], high_feat[di]))

        # confirmation hysteresis identical to SORT
        outputs: list[Track] = []
        for trk in self.tracks:
            recently_seen = trk.time_since_update < 1
            confirmed = (trk.hit_streak >= self.min_hits
                         or self.frame_count <= self.min_hits)
            if recently_seen and confirmed:
                x1, y1, x2, y2 = trk.xyxy
                outputs.append(Track(
                    track_id=trk.id,
                    bb_left=float(x1), bb_top=float(y1),
                    bb_width=float(x2 - x1), bb_height=float(y2 - y1),
                    confidence=float(trk.confidence),
                    class_id=trk.class_id))

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return outputs
