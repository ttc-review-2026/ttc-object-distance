"""
ByteTrack (Zhang et al., ECCV 2022), self-contained re-implementation.

Same algorithm as the official repo (Kalman filter on [cx, cy, aspect, h],
two-stage association: high-score detections first, then low-score
detections for the still-unmatched tracks, unconfirmed tracks, new-track
initialization), but only numpy + scipy are needed (no cython_bbox / lap /
yolox build, which often fail to compile on Windows).

Differences from the official code: scipy.optimize.linear_sum_assignment +
threshold filtering instead of lap.lapjv with a cost limit.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    """a: (N,4) tlbr, b: (M,4) tlbr -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def linear_assignment(cost, thresh):
    """Returns matches [(i,j)], unmatched_rows, unmatched_cols (cost <= thresh)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    r, c = linear_sum_assignment(cost)
    matches, ur, uc = [], set(range(n)), set(range(m))
    for i, j in zip(r, c):
        if cost[i, j] <= thresh:
            matches.append((i, j))
            ur.discard(i)
            uc.discard(j)
    return matches, sorted(ur), sorted(uc)


class KalmanFilterXYAH:
    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = 1.0
        self.H = np.eye(4, 8)
        self.wp, self.wv = 1.0 / 20, 1.0 / 160

    def initiate(self, m):
        mean = np.r_[m, np.zeros(4)]
        h = m[3]
        std = [2 * self.wp * h, 2 * self.wp * h, 1e-2, 2 * self.wp * h,
               10 * self.wv * h, 10 * self.wv * h, 1e-5, 10 * self.wv * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.wp * h, self.wp * h, 1e-2, self.wp * h,
               self.wv * h, self.wv * h, 1e-5, self.wv * h]
        Q = np.diag(np.square(std))
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + Q
        return mean, cov

    def project(self, mean, cov):
        h = mean[3]
        std = [self.wp * h, self.wp * h, 1e-1, self.wp * h]
        R = np.diag(np.square(std))
        return self.H @ mean, self.H @ cov @ self.H.T + R

    def update(self, mean, cov, m):
        pm, pc = self.project(mean, cov)
        K = np.linalg.solve(pc, (cov @ self.H.T).T).T
        new_mean = mean + K @ (m - pm)
        new_cov = cov - K @ pc @ K.T
        return new_mean, new_cov


def tlbr_to_xyah(t):
    w, h = t[2] - t[0], t[3] - t[1]
    return np.array([t[0] + w / 2, t[1] + h / 2, w / max(h, 1e-9), h])


def xyah_to_tlbr(x):
    w = x[2] * x[3]
    return np.array([x[0] - w / 2, x[1] - x[3] / 2, x[0] + w / 2, x[1] + x[3] / 2])


class Track:
    _next = 1
    New, Tracked, Lost, Removed = 0, 1, 2, 3

    @classmethod
    def reset_ids(cls):
        cls._next = 1

    def __init__(self, tlbr, score, det_idx):
        self.tlbr0 = np.asarray(tlbr, float)
        self.score = float(score)
        self.det_idx = det_idx
        self.mean = self.cov = None
        self.state = Track.New
        self.is_activated = False
        self.track_id = 0
        self.start_frame = self.frame_id = 0

    @property
    def tlbr(self):
        return xyah_to_tlbr(self.mean[:4]) if self.mean is not None else self.tlbr0

    def predict(self, kf):
        m = self.mean.copy()
        if self.state != Track.Tracked:
            m[7] = 0
        self.mean, self.cov = kf.predict(m, self.cov)

    def activate(self, kf, frame_id):
        self.track_id = Track._next
        Track._next += 1
        self.mean, self.cov = kf.initiate(tlbr_to_xyah(self.tlbr0))
        self.state = Track.Tracked
        self.is_activated = frame_id == 1
        self.frame_id = self.start_frame = frame_id

    def update(self, kf, new, frame_id):
        self.mean, self.cov = kf.update(self.mean, self.cov, tlbr_to_xyah(new.tlbr0))
        self.state = Track.Tracked
        self.is_activated = True
        self.score, self.det_idx, self.frame_id = new.score, new.det_idx, frame_id

    def re_activate(self, kf, new, frame_id):
        self.update(kf, new, frame_id)  # keep the old id


class ByteTrackLite:
    def __init__(self, high_thresh=0.25, low_thresh=0.10, new_track_thresh=0.25,
                 match_thresh=0.8, second_thresh=0.5, unconfirmed_thresh=0.7,
                 track_buffer=30, frame_rate=10, fuse_score=True):
        self.high, self.low, self.new_thr = high_thresh, low_thresh, new_track_thresh
        self.match_thresh, self.second_thresh = match_thresh, second_thresh
        self.unconf_thresh = unconfirmed_thresh
        self.max_lost = int(frame_rate / 30.0 * track_buffer)
        self.fuse = fuse_score
        self.kf = KalmanFilterXYAH()
        self.tracked, self.unconfirmed, self.lost = [], [], []
        self.frame_id = 0
        Track.reset_ids()

    def _cost(self, tracks, dets):
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)))
        iou = iou_matrix([t.tlbr for t in tracks], [d.tlbr0 for d in dets])
        if self.fuse:
            iou = iou * np.array([d.score for d in dets])[None, :]
        return 1.0 - iou

    def update(self, boxes, scores):
        """boxes (N,4) tlbr, scores (N,). Returns list of (track_id, det_idx, score)
        for activated tracks matched to a detection in THIS frame."""
        self.frame_id += 1
        f = self.frame_id
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores = np.asarray(scores, float).reshape(-1)
        dets_hi = [Track(b, s, i) for i, (b, s) in enumerate(zip(boxes, scores)) if s >= self.high]
        dets_lo = [Track(b, s, i) for i, (b, s) in enumerate(zip(boxes, scores))
                   if self.low < s < self.high]

        unconfirmed = [t for t in self.tracked if not t.is_activated]
        tracked = [t for t in self.tracked if t.is_activated]
        pool = tracked + [t for t in self.lost]
        for t in pool:
            t.predict(self.kf)

        refind, activated, lost, removed = [], [], [], []

        # 1st association: all (tracked + lost) with high-score detections
        matches, u_trk, u_det = linear_assignment(self._cost(pool, dets_hi), self.match_thresh)
        for i, j in matches:
            t, d = pool[i], dets_hi[j]
            if t.state == Track.Tracked:
                t.update(self.kf, d, f); activated.append(t)
            else:
                t.re_activate(self.kf, d, f); refind.append(t)

        # 2nd association: still-unmatched TRACKED tracks with low-score detections
        rem = [pool[i] for i in u_trk if pool[i].state == Track.Tracked]
        matches, u_trk2, _ = linear_assignment(self._cost(rem, dets_lo), self.second_thresh)
        for i, j in matches:
            t, d = rem[i], dets_lo[j]
            t.update(self.kf, d, f); activated.append(t)
        for i in u_trk2:
            t = rem[i]
            if t.state != Track.Lost:
                t.state = Track.Lost; lost.append(t)

        # unconfirmed tracks vs remaining high-score detections
        det_left = [dets_hi[j] for j in u_det]
        matches, u_unc, u_det2 = linear_assignment(self._cost(unconfirmed, det_left), self.unconf_thresh)
        for i, j in matches:
            unconfirmed[i].update(self.kf, det_left[j], f); activated.append(unconfirmed[i])
        for i in u_unc:
            unconfirmed[i].state = Track.Removed; removed.append(unconfirmed[i])

        # new tracks
        for j in u_det2:
            d = det_left[j]
            if d.score >= self.new_thr:
                d.activate(self.kf, f); activated.append(d)

        # lost tracks that exceeded the buffer
        for t in self.lost:
            if f - t.frame_id > self.max_lost:
                t.state = Track.Removed; removed.append(t)

        self.tracked = [t for t in self.tracked if t.state == Track.Tracked]
        self.tracked = self._join(self.tracked, activated)
        self.tracked = self._join(self.tracked, refind)
        self.lost = [t for t in self.lost if t.state == Track.Lost and t not in self.tracked]
        self.lost = self._join(self.lost, lost)
        self.lost = [t for t in self.lost if t.state != Track.Removed]

        return [(t.track_id, t.det_idx, t.score) for t in self.tracked
                if t.is_activated and t.frame_id == f]

    @staticmethod
    def _join(a, b):
        ids = {t.track_id for t in a}
        out = list(a)
        for t in b:
            if t.track_id not in ids:
                ids.add(t.track_id); out.append(t)
        return out
