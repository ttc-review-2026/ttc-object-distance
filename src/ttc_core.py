"""
ttc_core.py - framework-independent core of the collision-avoidance pipeline.

Contains (numpy / OpenCV only, no torch, no KITTI paths):
  * object-level depth statistics from a monocular depth map
  * the 32 numeric features -> 20 kept features, and the 13 geometry features
  * RGB / depth patch construction (96 x 96, 20 % padding)
  * least-squares closing speed, TTC and the SAFE / WARNING / CRITICAL_AVOID rule
  * TrackTTC: per-track sliding window that turns distance estimates into TTC

Every function is a faithful copy of the one used for the paper's results
(tracking_ttc_gt_ids.py script). Constants below must NOT be changed if you
want to reproduce the published numbers.
"""
from collections import deque

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Constants (identical to the training / evaluation configuration)
# --------------------------------------------------------------------------
KITTI_IMAGE_WIDTH = 1242.0
KITTI_IMAGE_HEIGHT = 375.0
PATCH_SIZE = 96
PADDING = 0.20
MAX_DEPTH_CLIP = 300.0

BOTTOM_REGION_SIZE = 5          # 11 x 11 window
BOTTOM_VERTICAL_OFFSET = 10     # px above the bottom edge of the box
BOTTOM_TRIM_FRACTION = 0.10     # 10 % trimmed mean

NUMERIC_KEEP_INDICES = list(range(17)) + [29, 30, 31]

RGB_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_MAPPING = {"Car": 0, "Pedestrian": 1, "Cyclist": 2, "Van": 3, "Truck": 4}
VALID_CLASSES = set(CLASS_MAPPING)

# TTC rule
WINDOW_FRAMES_10HZ = 15         # W = 15 frames at 10 Hz (span 1.4 s)
WINDOW_SPAN_SECONDS = (WINDOW_FRAMES_10HZ - 1) / 10.0
MIN_CLOSING_SPEED_MPS = 0.50    # epsilon
WARNING_THRESHOLD_S = 3.0
CRITICAL_THRESHOLD_S = 1.5


def normalize_class_name(name):
    if name is None:
        return None
    aliases = {"car": "Car", "cars": "Car", "pedestrian": "Pedestrian",
               "person": "Pedestrian", "people": "Pedestrian",
               "cyclist": "Cyclist", "bicyclist": "Cyclist",
               "van": "Van", "truck": "Truck"}
    return aliases.get(str(name).strip().lower())


# --------------------------------------------------------------------------
# Object-level depth statistics
# --------------------------------------------------------------------------
def _trimmed_mean(values, fraction=BOTTOM_TRIM_FRACTION):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    values = np.sort(values)
    n = len(values)
    trim = int(np.floor(n * fraction))
    if trim <= 0 or 2 * trim >= n:
        return float(np.mean(values))
    trimmed = values[trim:n - trim]
    if len(trimmed) == 0:
        return None
    return float(np.mean(trimmed))


def extract_bottom_depth(depth, x1, y1, x2, y2, region_size=BOTTOM_REGION_SIZE):
    """11x11 window centred at (box centre x, bottom edge - 10 px); box given
    in DEPTH-MAP pixel coordinates. Returns a dict of statistics or None."""
    H, W = depth.shape
    center_x = (x1 + x2) / 2.0
    shifted_y = y2 - BOTTOM_VERTICAL_OFFSET

    px = max(0, min(int(round(center_x)), W - 1))
    py = max(0, min(int(round(shifted_y)), H - 1))

    x_start = max(0, px - region_size)
    x_end = min(W, px + region_size + 1)
    y_start = max(0, py - region_size)
    y_end = min(H, py + region_size + 1)

    region = depth[y_start:y_end, x_start:x_end]
    region = region[np.isfinite(region)]
    if len(region) == 0:
        return None

    z = _trimmed_mean(region)
    if z is None:
        return None

    depth_std = float(np.std(region))
    depth_min = float(np.min(region))
    depth_max = float(np.max(region))
    q1 = float(np.percentile(region, 25))
    q3 = float(np.percentile(region, 75))
    mean = float(np.mean(region))
    return {
        "Z": float(z),
        "depth_std": depth_std,
        "depth_range": depth_max - depth_min,
        "depth_min": depth_min,
        "depth_max": depth_max,
        "depth_q1": q1,
        "depth_q3": q3,
        "depth_iqr": q3 - q1,
        "depth_mad": float(np.median(np.abs(region - z))),
        "valid_depth_pixels": float(len(region)),
        "depth_mean": mean,
        "depth_median_mean_diff": abs(z - mean),
    }


def build_numeric32(x1, y1, x2, y2, s, class_id, confidence):
    """32 numeric features. Box in KITTI pixel coordinates (1242 x 375)."""
    W, H = KITTI_IMAGE_WIDTH, KITTI_IMAGE_HEIGHT
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bottom_y = y2
    area = width * height
    diag = np.sqrt(width ** 2 + height ** 2)
    aspect = width / height

    z = float(s["Z"])
    std = float(s["depth_std"])
    rng = float(s["depth_range"])
    iqr = float(s["depth_iqr"])
    mad = float(s["depth_mad"])
    npx = float(s["valid_depth_pixels"])
    mean = float(s["depth_mean"])
    mmd = float(s["depth_median_mean_diff"])
    e = 1e-6

    f = [
        std, rng, float(s["depth_min"]), float(s["depth_max"]),
        std / (z + e),
        float(s["depth_q1"]), float(s["depth_q3"]),
        iqr, mad, npx,
        height / (z + e),
        z / (bottom_y + e),
        npx / (std + e),
        mad / (z + e),
        iqr / (z + e),
        mean, mmd,
        width, height, area, np.log1p(area),
        height / H, width / W,
        (cx - W / 2.0) / W,
        cy / H,
        bottom_y / H,
        1.0 - bottom_y / H,
        diag, aspect,
        std / (rng + e),
        float(class_id), float(confidence),
    ]
    out = np.asarray(f, dtype=np.float32)
    if out.shape != (32,) or not np.all(np.isfinite(out)):
        raise RuntimeError("Invalid 32-feature vector.")
    return out


def build_geometry13(x1, y1, x2, y2):
    """13 geometry features. Box in KITTI pixel coordinates."""
    W, H = KITTI_IMAGE_WIDTH, KITTI_IMAGE_HEIGHT
    width = max(float(x2 - x1), 1.0)
    height = max(float(y2 - y1), 1.0)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    area = width * height
    aspect = width / height
    inv_h = H / height
    diag = np.sqrt(width ** 2 + height ** 2)
    img_diag = np.sqrt(W ** 2 + H ** 2)
    raw = np.asarray([x1 / W, y1 / H, x2 / W, y2 / H, width / W, height / H,
                      cx / W, cy / H, area / (W * H), aspect, inv_h,
                      1.0 - y2 / H, diag / img_diag], dtype=np.float32)
    if raw.shape != (13,) or not np.all(np.isfinite(raw)):
        raise RuntimeError("Invalid Geometry13.")
    return raw


# --------------------------------------------------------------------------
# Patches
# --------------------------------------------------------------------------
def scale_bbox(x1, y1, x2, y2, dst_w, dst_h):
    """KITTI-coordinate box -> pixel coordinates of an image of size dst."""
    sx = dst_w / KITTI_IMAGE_WIDTH
    sy = dst_h / KITTI_IMAGE_HEIGHT
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def _padded_crop(arr, x1, y1, x2, y2, padding=PADDING):
    H, W = arr.shape[:2]
    x1, x2 = sorted([float(x1), float(x2)])
    y1, y2 = sorted([float(y1), float(y2)])
    x1 = max(0.0, min(float(W), x1))
    x2 = max(0.0, min(float(W), x2))
    y1 = max(0.0, min(float(H), y1))
    y2 = max(0.0, min(float(H), y2))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    padx = int(bw * padding)
    pady = int(bh * padding)
    cx1 = max(0, int(round(x1)) - padx)
    cy1 = max(0, int(round(y1)) - pady)
    cx2 = min(W, int(round(x2)) + padx)
    cy2 = min(H, int(round(y2)) + pady)
    return arr[cy1:cy2, cx1:cx2]


def build_depth_patch(depth, dx1, dy1, dx2, dy2, depth_mean, depth_std):
    """96x96 normalised depth patch, shape (1, 96, 96). Box in depth-map pixels."""
    patch = _padded_crop(depth, dx1, dy1, dx2, dy2)
    if patch.size == 0:
        raise RuntimeError("Empty depth patch.")
    finite = np.isfinite(patch)
    if not np.any(finite):
        raise RuntimeError("No valid depth in patch.")
    patch = patch.copy()
    patch[~finite] = float(np.median(patch[finite]))
    patch = np.clip(patch, 1e-6, MAX_DEPTH_CLIP)
    patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE),
                       interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return ((patch - depth_mean) / depth_std)[None, ...].astype(np.float32)


def build_rgb_patch(image_rgb, x1, y1, x2, y2):
    """Normalised RGB patch, shape (3, 96, 96). image_rgb: HxWx3 uint8 (RGB);
    the box is given in KITTI coordinates and rescaled to the image size."""
    H, W = image_rgb.shape[:2]
    x1, x2 = sorted([float(x1), float(x2)])
    y1, y2 = sorted([float(y1), float(y2)])
    x1 = max(0.0, min(KITTI_IMAGE_WIDTH, x1))
    x2 = max(0.0, min(KITTI_IMAGE_WIDTH, x2))
    y1 = max(0.0, min(KITTI_IMAGE_HEIGHT, y1))
    y2 = max(0.0, min(KITTI_IMAGE_HEIGHT, y2))
    sx, sy = W / KITTI_IMAGE_WIDTH, H / KITTI_IMAGE_HEIGHT
    crop = _padded_crop(image_rgb, x1 * sx, y1 * sy, x2 * sx, y2 * sy)
    if crop.size == 0:
        raise RuntimeError("Empty RGB crop.")
    crop = cv2.resize(crop, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
    crop = crop.astype(np.float32) / 255.0
    crop = (crop - RGB_MEAN.reshape(1, 1, 3)) / RGB_STD.reshape(1, 1, 3)
    crop = np.transpose(crop, (2, 0, 1)).astype(np.float32)
    if not np.all(np.isfinite(crop)):
        raise RuntimeError("RGB patch has NaN/Inf.")
    return crop


# --------------------------------------------------------------------------
# TTC
# --------------------------------------------------------------------------
def linear_slope(times_s, z_values):
    t = np.asarray(times_s, dtype=np.float64)
    z = np.asarray(z_values, dtype=np.float64)
    if len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(z)):
        return np.nan
    c = t - t.mean()
    denom = float(np.sum(c ** 2))
    if denom <= 0:
        return np.nan
    return float(np.sum(c * (z - z.mean())) / denom)


def compute_ttc_from_series(times_s, z_values, min_closing_speed=MIN_CLOSING_SPEED_MPS):
    """Returns (ttc, slope, closing_speed, status). status in
    {valid, non_closing, unstable_closing_speed, invalid_*}."""
    z = np.asarray(z_values, dtype=np.float64)
    if len(z) == 0 or not np.all(np.isfinite(z)):
        return np.nan, np.nan, np.nan, "invalid_z"
    slope = linear_slope(times_s, z)
    if not np.isfinite(slope):
        return np.nan, slope, np.nan, "invalid_slope"
    v_rel = -slope                      # positive = closing
    if v_rel <= 0:
        return np.nan, slope, v_rel, "non_closing"
    if v_rel < float(min_closing_speed):
        return np.nan, slope, v_rel, "unstable_closing_speed"
    z_now = float(z[-1])
    if not np.isfinite(z_now) or z_now <= 0:
        return np.nan, slope, v_rel, "invalid_current_z"
    ttc = z_now / v_rel
    if not np.isfinite(ttc) or ttc <= 0:
        return np.nan, slope, v_rel, "invalid_ttc"
    return float(ttc), float(slope), float(v_rel), "valid"


def ttc_to_decision(ttc):
    if not np.isfinite(ttc):
        return "NO_VALID_TTC"
    if ttc <= CRITICAL_THRESHOLD_S:
        return "CRITICAL_AVOID"
    if ttc <= WARNING_THRESHOLD_S:
        return "WARNING"
    return "SAFE"


def window_frames_for_fps(fps, span_seconds=WINDOW_SPAN_SECONDS):
    """Number of frames covering the paper's 1.4 s window at a given frame rate
    (15 frames at 10 Hz)."""
    return max(3, int(round(span_seconds * fps)) + 1)


class TrackTTC:
    """Sliding window of distance estimates for ONE tracked object.

    The paper's rule requires W consecutive frames; if the track is missed in
    any processed frame, the window is restarted.
    """

    def __init__(self, window_frames, dt):
        self.n = int(window_frames)
        self.dt = float(dt)
        self.z = deque(maxlen=self.n)
        self.last_step = None

    def push(self, step, z):
        if self.last_step is not None and step != self.last_step + 1:
            self.z.clear()
        self.last_step = step
        self.z.append(float(z))

    def evaluate(self):
        """Returns dict(ready, ttc, closing_speed, status, decision)."""
        if len(self.z) < self.n:
            return {"ready": False, "ttc": np.nan, "closing_speed": np.nan,
                    "status": "warming_up", "decision": "WARMING_UP"}
        times = (np.arange(self.n, dtype=np.float64) - (self.n - 1)) * self.dt
        ttc, _, v, status = compute_ttc_from_series(times, list(self.z))
        return {"ready": True, "ttc": ttc, "closing_speed": v,
                "status": status, "decision": ttc_to_decision(ttc)}
