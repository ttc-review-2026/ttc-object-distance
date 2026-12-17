# tracking_ttc_gt_ids.py
# ======================================================================
# FINAL CONTROLLED DEPTH-TO-TTC + RISK + AVOIDANCE DECISION EXPERIMENT
# ON KITTI TRACKING
#
# ======================================================================
# EXPERIMENTAL QUESTION
# ======================================================================
#
# Does G13 depth refinement improve:
#
#   1. Frame-level depth estimation
#   2. TTC estimation
#   3. TTC-based collision-risk classification
#   4. TTC-based avoidance decision quality
#
# compared with the raw UniDepth bottom-center depth baseline?
#
#
# ======================================================================
# CONTROLLED DESIGN
# ======================================================================
#
# KITTI GT Tracking objects provide:
#
#   sequence
#   frame
#   track_id
#   GT bbox
#   GT X
#   GT Z
#   class
#
# IMPORTANT:
#
# No external tracker is used.
# No predicted trajectory is used.
#
# YOLO11m provides the predicted 2D bbox used for both methods.
# KITTI GT track_id remains the temporal identity.
# Because YOLO detections do not contain KITTI track IDs, each frame performs
# a one-to-one association between YOLO detections and KITTI GT objects using
# class agreement + 2D IoU. The GT bbox is used ONLY for this frame-level
# association; it is NOT used for the RGB/Depth crop.
# No temporal tracker is used.
#
#   1) Baseline = raw UniDepth bottom-center Z from YOLO bbox
#   2) G13      = UniDepth RGB/depth/metadata -> refined Z from YOLO bbox
#
# KITTI GT X/Z remain the reference trajectory for TTC ground truth.
#
#
# ======================================================================
# TTC DEFINITION
# ======================================================================
#
# For the same GT track over consecutive frames:
#
#     Z(t)
#
# is the longitudinal range/depth in the camera coordinate system.
#
# We fit:
#
#     Z(t) = a + b t
#
# Therefore:
#
#     dZ/dt = b
#
# Define positive relative closing speed as:
#
#     V_rel = -dZ/dt
#
# Hence:
#
#   V_rel > 0  -> range is decreasing -> object approaching
#   V_rel <= 0 -> no longitudinal closing
#
# TTC:
#
#     TTC = Z_current / V_rel
#
# under the constant relative-speed approximation.
#
#
# ======================================================================
# COLLISION-RELEVANT FILTER
# ======================================================================
#
# We do NOT perform lane detection.
#
# Instead, to exclude objects clearly far from the forward direction,
# an object is retained only if:
#
#     atan2(|X|, Z) <= 5 degrees
#
# for EVERY frame inside the temporal window.
#
# This is a fixed forward-cone relevance filter.
# It is NOT a full lane-membership estimator.
#
#
# ======================================================================
# TEMPORAL WINDOWS
# ======================================================================
#
# Development:
#
#   W = [2,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31]
#
# The best COMMON window is selected ONLY on development sequences
# 0-10.
#
# Then that window is frozen and evaluated on held-out sequences 11-20.
#
# There is NO TTC training.
#
#
# ======================================================================
# TTC NUMERICAL STABILITY
# ======================================================================
#
# Ground-truth TTC:
#
#   Any finite V_rel > 0 is physically valid.
#
# Predicted TTC:
#
#   A minimum positive closing speed epsilon is used only to avoid
#   numerical instability caused by tiny estimated slopes.
#
# Main:
#
#     epsilon = 0.50 m/s
#
# Sensitivity:
#
#     [0.10, 0.25, 0.50, 1.00] m/s
#
# This is NOT a collision threshold.
#
#
# ======================================================================
# RISK
# ======================================================================
#
# Primary risk threshold:
#
#     TTC <= 1.5 s
#
# Secondary:
#
#     TTC <= 3.0 s
#     TTC <= 1.0 s
#
# Binary classification metrics:
#
#     Precision
#     Recall
#     F1
#     Accuracy
#
#
# ======================================================================
# AVOIDANCE DECISION
# ======================================================================
#
# Three-state deterministic decision:
#
#     TTC > 3.0 s
#         -> SAFE
#
#     1.5 s < TTC <= 3.0 s
#         -> WARNING
#
#     TTC <= 1.5 s
#         -> CRITICAL_AVOID
#
# If predicted TTC is invalid:
#
#         -> NO_VALID_TTC
#
# This is a TTC-based decision layer, NOT an actual brake/steering
# controller.
#
#
# ======================================================================
# OUTPUT
# ======================================================================
#
# frame_depth_predictions.csv
# ttc_window_results.csv
# ttc_window_summary.csv
# ttc_sequence_summary.csv
# experiment_summary.json
# ttc_experiment_config.json
# G13_KITTI_Tracking_TTC_Results.xlsx
#
# Figures:
#
#   01_ttc_mae_vs_window.png
#   02_ttc_rmse_vs_window.png
#   03_risk_f1_vs_threshold.png
#   04_epsilon_sensitivity.png
#   05_lateral_sensitivity.png
#   06_lateral_relevance_example.png
#   07_ttc_scatter_baseline-unidepth.png
#   07_ttc_scatter_g13.png
#   08_depth_scatter_baseline-unidepth.png
#   08_depth_scatter_g13.png
#
# ======================================================================

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tvm
import matplotlib.pyplot as plt

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise ImportError(
        "Ultralytics is required for the YOLO11m bbox experiment. "
        "Install it in the project .venv before running this script."
    ) from exc

from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter


# ======================================================================
# PROJECT / IMPORT PATHS
# ======================================================================

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
FINAL_SCRIPTS = THIS_FILE.parent

if str(FINAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FINAL_SCRIPTS))

# IMPORTANT: use the exact validated base preprocessing/configuration
# used by the Full EfficientNet-B0 -> 192 training script.
import train_common as g13


# ======================================================================
# CONFIGURATION
# ======================================================================

SEED = g13.SEED

# KITTI Tracking temporal convention used here.
FPS = 10.0
FRAME_DT = 1.0 / FPS

# Temporal-window ablation.
WINDOWS = [
    2, 3, 5, 7, 9, 11, 13, 15,
    17, 19, 21, 23, 25, 27, 29, 31
]

# ----------------------------------------------------------------------
# TTC evaluation split
#
# IMPORTANT:
# There is NO training split for TTC.
#
# 0-10  = Development/Validation
# 11-20 = Held-out Test
# ----------------------------------------------------------------------

DEVELOPMENT_SEQUENCES = set(range(0, 11))
TEST_SEQUENCES = set(range(11, 21))

# ----------------------------------------------------------------------
# Collision relevance
# ----------------------------------------------------------------------

MAIN_LATERAL_ANGLE_DEG = 5.0

# Main TTC evaluation uses ALL valid GT tracks. The 5-degree forward cone
# is retained only for lateral sensitivity analysis / visual diagnostics.
MAIN_USE_LATERAL_GATE = False

LATERAL_SENSITIVITY_DEG = [
    3.0,
    5.0,
    7.0,
    10.0,
]

# ----------------------------------------------------------------------
# Numerical stability
# ----------------------------------------------------------------------

MAIN_MIN_CLOSING_SPEED_MPS = 0.50

CLOSING_SPEED_SENSITIVITY_MPS = [
    0.10,
    0.25,
    0.50,
    1.00,
]

# ----------------------------------------------------------------------
# Risk thresholds
# ----------------------------------------------------------------------

PRIMARY_RISK_THRESHOLD_S = 1.5

RISK_THRESHOLDS = [
    3.0,
    1.5,
    1.0,
]

# Avoidance-decision thresholds
DECISION_WARNING_THRESHOLD_S = 3.0
DECISION_CRITICAL_THRESHOLD_S = 1.5

# Frozen G13 inference batch.
INFER_BATCH = 128

# GT bbox has no detector confidence.
# Keep same fixed value for every GT box.
# The training experiment used GT boxes and fixed detector-confidence input 1.0.
# Keep it fixed here so the controlled change is bbox geometry/source only.
GT_BOX_CONFIDENCE = 1.0   # fallback only; real YOLO confidence is used when available

# ALIGNED WITH TRAINING (build_object_dataset.py):
#   Bottom + all depth statistics = 11x11 window centred at (bbox centre x,
#   bbox_bottom - 10 depth pixels), 10% trimmed mean, finite values only.
BOTTOM_REGION_SIZE = 5
BOTTOM_VERTICAL_OFFSET = 10
BOTTOM_TRIM_FRACTION = 0.10


# ======================================================================
# CLASS DEFINITIONS
# ======================================================================

CLASS_MAPPING = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
    "Van": 3,
    "Truck": 4,
}

VALID_CLASSES = set(CLASS_MAPPING.keys())


# ======================================================================
# PATHS
# ======================================================================

RESULTS_DIR = PROJECT_ROOT / "resultsy"

LABEL_ROOT = (
    PROJECT_ROOT
    / "KITTI"
    / "data_tracking_label_2"
    / "training"
    / "label_02"
)

IMAGE_ROOT = (
    PROJECT_ROOT
    / "KITTI"
    / "data_tracking_image_2"
    / "training"
    / "image_02"
)

DEPTH_ROOT = (
    PROJECT_ROOT
    / "UniDepth-main"
    / "depth_maps_npy"
)

G13_CHECKPOINT = (
    RESULTS_DIR
    / "Clean_V24_G13_FullEfficientNetB0_Controlled192_42"
    / "checkpoints"
    / "best_val_mae.pth"
)

ROOT = PROJECT_ROOT
YOLO_WEIGHTS = (
    ROOT
    / "yolo11m_kitti"
    / "weights"
    / "best.pt"
)

YOLO_CONF_THRESHOLD = 0.25
YOLO_NMS_IOU_THRESHOLD = 0.70
YOLO_IMAGE_SIZE = 640
YOLO_MATCH_IOU_THRESHOLD = 0.50

# Separate output directory: this experiment uses YOLO predicted boxes.
OUT = RESULTS_DIR / "G13_FullB0_Controlled192_42_ALIGNED_YOLO11m_BBOX_KITTI_Tracking_TTC"

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FRAME_PREDICTIONS_PATH = (
    OUT / "frame_depth_predictions.csv"
)

TTC_ROWS_PATH = (
    OUT / "ttc_window_results.csv"
)

TTC_SUMMARY_PATH = (
    OUT / "ttc_window_summary.csv"
)

YOLO_MATCHES_PATH = (
    OUT / "yolo11m_gt_track_matches.csv"
)

YOLO_DETECTION_SUMMARY_PATH = (
    OUT / "yolo11m_detection_summary.csv"
)

YOLO_GLOBAL_SUMMARY_PATH = (
    OUT / "yolo11m_global_detection_summary.csv"
)

SEQUENCE_SUMMARY_PATH = (
    OUT / "ttc_sequence_summary.csv"
)

CONFIG_PATH = (
    OUT / "ttc_experiment_config.json"
)

EXPERIMENT_SUMMARY_PATH = (
    OUT / "experiment_summary.json"
)

EXCEL_PATH = (
    OUT / "G13_KITTI_Tracking_TTC_Results.xlsx"
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ======================================================================
# UTILITIES
# ======================================================================

def seed_everything(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def safe_nanmean(values):
    arr = np.asarray(
        values,
        dtype=np.float64,
    )

    valid = np.isfinite(arr)

    if not np.any(valid):
        return np.nan

    return float(
        np.mean(arr[valid])
    )


def finite_positive(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return (
        np.isfinite(values)
        &
        (values > 0)
    )


def normalize_class_name(name):
    if name is None:
        return None

    text = str(name).strip().lower()

    aliases = {
        "car": "Car",
        "cars": "Car",
        "pedestrian": "Pedestrian",
        "person": "Pedestrian",
        "people": "Pedestrian",
        "cyclist": "Cyclist",
        "bicyclist": "Cyclist",
        "van": "Van",
        "truck": "Truck",
    }

    return aliases.get(
        text,
        None,
    )


# ======================================================================
# YOLO11m FRAME-LEVEL DETECTION + GT TRACK-ID ASSOCIATION
# ======================================================================

def bbox_iou_xyxy(a, b):
    """IoU for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter

    if union <= 0.0:
        return 0.0
    return inter / union


class YOLO11mFrameDetector:
    """Frame-level YOLO11m detector; no temporal tracking."""

    def __init__(self):
        if not YOLO_WEIGHTS.exists():
            raise FileNotFoundError(
                f"Missing YOLO11m weights: {YOLO_WEIGHTS}"
            )

        self.model = YOLO(str(YOLO_WEIGHTS))
        self.device = 0 if torch.cuda.is_available() else "cpu"

        names = self.model.names
        if isinstance(names, dict):
            self.class_names = {
                int(k): normalize_class_name(v)
                for k, v in names.items()
            }
        else:
            self.class_names = {
                int(i): normalize_class_name(v)
                for i, v in enumerate(names)
            }

        valid = {
            n for n in self.class_names.values()
            if n in VALID_CLASSES
        }
        if not valid:
            raise RuntimeError(
                "YOLO11m class names do not overlap KITTI classes. "
                f"YOLO names={self.class_names}; expected={sorted(VALID_CLASSES)}"
            )

        print(f"YOLO11m class mapping: {self.class_names}")

    def predict(self, image_bgr):
        results = self.model.predict(
            source=image_bgr,
            conf=YOLO_CONF_THRESHOLD,
            iou=YOLO_NMS_IOU_THRESHOLD,
            imgsz=YOLO_IMAGE_SIZE,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        conf = boxes.conf.detach().cpu().numpy()
        cls = boxes.cls.detach().cpu().numpy().astype(int)

        detections = []
        for box, score, class_idx in zip(xyxy, conf, cls):
            class_name = self.class_names.get(int(class_idx))
            if class_name not in VALID_CLASSES:
                continue

            x1, y1, x2, y2 = map(float, box.tolist())
            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "confidence": float(score),
                "yolo_class_id": int(class_idx),
                "yolo_class_name": class_name,
            })

        return detections


def attach_yolo_bboxes_to_gt_tracks(gt):
    """
    Use YOLO11m predicted bbox for the crop while preserving KITTI
    GT track_id through same-frame class+IoU association.

    No temporal tracker is used. Each frame is matched independently.
    KITTI GT bbox is used only for this association step.
    """

    detector = YOLO11mFrameDetector()

    matched_rows = []
    frame_summary_rows = []
    total_gt = 0
    total_matched = 0

    for (sequence, frame), frame_gt in gt.groupby(
        ["sequence", "frame"], sort=True
    ):
        image_path = resolve_image_path(int(sequence), int(frame))
        if not image_path.exists():
            raise FileNotFoundError(f"Missing image: {image_path}")

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        detections = detector.predict(image)
        gt_records = frame_gt.reset_index(drop=True).to_dict("records")

        candidates = []
        for gi, grow in enumerate(gt_records):
            gt_box = [
                grow["gt_bbox_left"],
                grow["gt_bbox_top"],
                grow["gt_bbox_right"],
                grow["gt_bbox_bottom"],
            ]

            for di, det in enumerate(detections):
                if det["yolo_class_name"] != grow["type_normalized"]:
                    continue

                iou = bbox_iou_xyxy(
                    gt_box,
                    [
                        det["bbox_x1"],
                        det["bbox_y1"],
                        det["bbox_x2"],
                        det["bbox_y2"],
                    ],
                )

                if iou >= YOLO_MATCH_IOU_THRESHOLD:
                    candidates.append(
                        (iou, det["confidence"], gi, di)
                    )

        # One-to-one frame-level matching: highest IoU first.
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        used_gt = set()
        used_det = set()
        frame_matched = 0

        for iou, confidence, gi, di in candidates:
            if gi in used_gt or di in used_det:
                continue

            row = gt_records[gi].copy()
            det = detections[di]

            # These bbox_* columns are now the predicted YOLO bbox and
            # are the only bbox coordinates passed to the depth model.
            row["bbox_left"] = det["bbox_x1"]
            row["bbox_top"] = det["bbox_y1"]
            row["bbox_right"] = det["bbox_x2"]
            row["bbox_bottom"] = det["bbox_y2"]
            row["yolo_confidence"] = float(confidence)
            row["yolo_class_id"] = int(det["yolo_class_id"])
            row["bbox_match_iou"] = float(iou)
            row["bbox_source"] = "YOLO11m"

            matched_rows.append(row)
            used_gt.add(gi)
            used_det.add(di)
            frame_matched += 1

        total_gt += len(gt_records)
        total_matched += frame_matched

        frame_summary_rows.append({
            "sequence": int(sequence),
            "frame": int(frame),
            "N_GT": int(len(gt_records)),
            "N_YOLO_detections": int(len(detections)),
            "N_matched": int(frame_matched),
            "N_unmatched_GT": int(len(gt_records) - frame_matched),
            "Match_Rate_pct": (
                100.0 * frame_matched / len(gt_records)
                if len(gt_records) else np.nan
            ),
        })

    if not matched_rows:
        raise RuntimeError(
            "No GT objects matched YOLO11m. "
            "Check YOLO weights, class names, confidence threshold, "
            "and match IoU threshold."
        )

    matched = pd.DataFrame(matched_rows)
    matched = matched.sort_values(
        ["sequence", "track_id", "frame"]
    ).reset_index(drop=True)

    frame_summary = pd.DataFrame(frame_summary_rows)
    frame_summary.to_csv(YOLO_DETECTION_SUMMARY_PATH, index=False)

    match_rate = 100.0 * total_matched / total_gt if total_gt else np.nan

    print()
    print("=" * 100)
    print("YOLO11m BBOX ASSOCIATION")
    print("=" * 100)
    print(f"YOLO weights          : {YOLO_WEIGHTS}")
    print(f"Confidence threshold  : {YOLO_CONF_THRESHOLD:.3f}")
    print(f"NMS IoU threshold     : {YOLO_NMS_IOU_THRESHOLD:.3f}")
    print(f"Match IoU threshold   : {YOLO_MATCH_IOU_THRESHOLD:.3f}")
    print(f"GT object instances   : {total_gt}")
    print(f"Matched YOLO boxes    : {total_matched}")
    print(f"Unmatched GT objects  : {total_gt - total_matched}")
    print(f"Match rate             : {match_rate:.2f}%")
    print("Association            : same-frame class + IoU")
    print("Temporal tracker       : NONE")
    print("Crop source            : YOLO11m predicted bbox")
    print("GT bbox usage          : association only")
    print("=" * 100)

    return matched, frame_summary


# ======================================================================
# PATH CHECK
# ======================================================================

def check_paths():

    print("=" * 100)
    print("PATH CHECK")
    print("=" * 100)

    paths = {
        "LABEL_ROOT": LABEL_ROOT,
        "IMAGE_ROOT": IMAGE_ROOT,
        "DEPTH_ROOT": DEPTH_ROOT,
        "G13_CHECKPOINT": G13_CHECKPOINT,
        "YOLO_WEIGHTS": YOLO_WEIGHTS,
    }

    for name, path in paths.items():

        print(
            f"{name:<20}: {path}"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name}: {path}"
            )


# ======================================================================
# KITTI TRACKING LABEL FORMAT
# ======================================================================

KITTI_COLUMNS = [
    "frame",
    "track_id",
    "type",
    "truncated",
    "occluded",
    "alpha",
    "bbox_left",
    "bbox_top",
    "bbox_right",
    "bbox_bottom",
    "height",
    "width",
    "length",
    "x",
    "y",
    "z",
    "rotation_y",
]


# ======================================================================
# LOAD ALL GT TRACKING DATA
# ======================================================================

def load_all_gt():

    rows = []

    label_files = sorted(
        LABEL_ROOT.glob("*.txt")
    )

    if not label_files:
        raise RuntimeError(
            f"No KITTI Tracking label files found: {LABEL_ROOT}"
        )

    for label_path in label_files:

        try:
            sequence = int(
                label_path.stem
            )
        except ValueError:
            continue

        df = pd.read_csv(
            label_path,
            sep=r"\s+",
            header=None,
            names=KITTI_COLUMNS,
        )

        df["type_normalized"] = (
            df["type"]
            .apply(normalize_class_name)
        )

        df = df[
            df["type_normalized"].isin(
                VALID_CLASSES
            )
        ].copy()

        # No anonymous/non-tracked objects.
        df = df[
            df["track_id"] >= 0
        ].copy()

        if df.empty:
            continue

        df["sequence"] = sequence

        df["class_id"] = (
            df["type_normalized"]
            .map(CLASS_MAPPING)
            .astype(int)
        )

        numeric_columns = [
            "frame",
            "track_id",
            "bbox_left",
            "bbox_top",
            "bbox_right",
            "bbox_bottom",
            "x",
            "z",
            "truncated",
            "occluded",
        ]

        for col in numeric_columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

        df = df.dropna(
            subset=[
                "frame",
                "track_id",
                "bbox_left",
                "bbox_top",
                "bbox_right",
                "bbox_bottom",
                "x",
                "z",
            ]
        )

        df = df[
            (df["bbox_right"] > df["bbox_left"])
            &
            (df["bbox_bottom"] > df["bbox_top"])
            &
            (df["z"] > 0)
            &
            np.isfinite(df["x"])
            &
            np.isfinite(df["z"])
        ].copy()

        if df.empty:
            continue

        # Preserve KITTI GT bbox for frame-level YOLO association only.
        df["gt_bbox_left"] = df["bbox_left"]
        df["gt_bbox_top"] = df["bbox_top"]
        df["gt_bbox_right"] = df["bbox_right"]
        df["gt_bbox_bottom"] = df["bbox_bottom"]

        rows.append(
            df[
                [
                    "sequence",
                    "frame",
                    "track_id",
                    "type_normalized",
                    "class_id",
                    "bbox_left",
                    "bbox_top",
                    "bbox_right",
                    "bbox_bottom",
                    "gt_bbox_left",
                    "gt_bbox_top",
                    "gt_bbox_right",
                    "gt_bbox_bottom",
                    "x",
                    "z",
                    "truncated",
                    "occluded",
                ]
            ]
        )

    if not rows:
        raise RuntimeError(
            "No valid GT tracking objects found."
        )

    gt = pd.concat(
        rows,
        ignore_index=True,
    )

    gt["sequence"] = (
        gt["sequence"]
        .astype(int)
    )

    gt["frame"] = (
        gt["frame"]
        .astype(int)
    )

    gt["track_id"] = (
        gt["track_id"]
        .astype(int)
    )

    gt = gt.sort_values(
        [
            "sequence",
            "track_id",
            "frame",
        ]
    ).reset_index(
        drop=True
    )

    duplicate = gt.duplicated(
        subset=[
            "sequence",
            "frame",
            "track_id",
        ],
        keep=False,
    )

    if duplicate.any():
        raise RuntimeError(
            "Duplicate GT sequence/frame/track_id keys found."
        )

    return gt


# ======================================================================
# IMAGE / DEPTH RESOLUTION
# ======================================================================

def resolve_image_path(
    sequence: int,
    frame: int,
):

    return (
        IMAGE_ROOT
        / f"{sequence:04d}"
        / f"{frame:06d}.png"
    )


def resolve_depth_path(
    sequence: int,
    frame: int,
):

    seq4 = f"{sequence:04d}"
    frame6 = f"{frame:06d}"

    candidates = [

        DEPTH_ROOT
        / seq4
        / f"{frame6}.npy",

        DEPTH_ROOT
        / seq4
        / f"{frame}.npy",

        DEPTH_ROOT
        / f"{seq4}_{frame6}.npy",

        DEPTH_ROOT
        / f"{sequence}_{frame}.npy",

        DEPTH_ROOT
        / f"{frame6}.npy",

    ]

    for path in candidates:

        if path.exists():
            return path

    matches = list(
        DEPTH_ROOT.rglob(
            f"{seq4}_{frame6}.npy"
        )
    )

    if len(matches) == 1:
        return matches[0]

    matches = list(
        DEPTH_ROOT.rglob(
            f"{frame6}.npy"
        )
    )

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        seq_matches = [
            p
            for p in matches
            if p.parent.name == seq4
        ]

        if len(seq_matches) == 1:
            return seq_matches[0]

    return None


# ======================================================================
# DEPTH PATCH HELPERS
# ======================================================================

def scale_bbox_to_depth(
    x1,
    y1,
    x2,
    y2,
    depth_w,
    depth_h,
):

    sx = (
        depth_w
        /
        g13.KITTI_IMAGE_WIDTH
    )

    sy = (
        depth_h
        /
        g13.KITTI_IMAGE_HEIGHT
    )

    return (
        x1 * sx,
        y1 * sy,
        x2 * sx,
        y2 * sy,
    )


def crop_depth_patch(
    depth,
    x1,
    y1,
    x2,
    y2,
    padding=g13.PADDING,
):

    H, W = depth.shape

    x1, x2 = sorted(
        [
            float(x1),
            float(x2),
        ]
    )

    y1, y2 = sorted(
        [
            float(y1),
            float(y2),
        ]
    )

    x1 = max(
        0.0,
        min(
            float(W),
            x1,
        )
    )

    x2 = max(
        0.0,
        min(
            float(W),
            x2,
        )
    )

    y1 = max(
        0.0,
        min(
            float(H),
            y1,
        )
    )

    y2 = max(
        0.0,
        min(
            float(H),
            y2,
        )
    )

    bw = max(
        1.0,
        x2 - x1,
    )

    bh = max(
        1.0,
        y2 - y1,
    )

    padx = int(
        bw * padding
    )

    pady = int(
        bh * padding
    )

    cx1 = max(
        0,
        int(round(x1)) - padx,
    )

    cy1 = max(
        0,
        int(round(y1)) - pady,
    )

    cx2 = min(
        W,
        int(round(x2)) + padx,
    )

    cy2 = min(
        H,
        int(round(y2)) + pady,
    )

    return depth[
        cy1:cy2,
        cx1:cx2,
    ]


# ======================================================================
# BOTTOM CENTER DEPTH
# ======================================================================

def _trimmed_mean_aligned(values, fraction=BOTTOM_TRIM_FRACTION):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    values = np.sort(values)
    n = len(values)
    trim_count = int(np.floor(n * fraction))
    if trim_count <= 0 or 2 * trim_count >= n:
        return float(np.mean(values))
    trimmed = values[trim_count:n - trim_count]
    if len(trimmed) == 0:
        return None
    return float(np.mean(trimmed))


def extract_bottom_depth(
    depth,
    x1,
    y1,
    x2,
    y2,
    region_size=BOTTOM_REGION_SIZE,
):
    """EXACT copy of extract_bottom_depth_v12 used to build the training
    dataset (offset -10 px, 10% trimmed mean, finite values only)."""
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

    bottom_depth = _trimmed_mean_aligned(region)
    if bottom_depth is None:
        return None

    depth_std = float(np.std(region))
    depth_min = float(np.min(region))
    depth_max = float(np.max(region))
    depth_range = depth_max - depth_min
    depth_q1 = float(np.percentile(region, 25))
    depth_q3 = float(np.percentile(region, 75))
    depth_iqr = depth_q3 - depth_q1
    depth_mad = float(np.median(np.abs(region - bottom_depth)))
    depth_mean = float(np.mean(region))
    depth_median_mean_diff = abs(bottom_depth - depth_mean)

    return {
        "Z": float(bottom_depth),
        "depth_std": depth_std,
        "depth_range": depth_range,
        "depth_min": depth_min,
        "depth_max": depth_max,
        "depth_q1": depth_q1,
        "depth_q3": depth_q3,
        "depth_iqr": depth_iqr,
        "depth_mad": depth_mad,
        "valid_depth_pixels": float(len(region)),
        "depth_mean": depth_mean,
        "depth_median_mean_diff": depth_median_mean_diff,
    }


def extract_bottom_depth_old_median_y2(
    depth,
    x1,
    y1,
    x2,
    y2,
    region_size=5,
):

    H, W = depth.shape

    center_x = (
        x1 + x2
    ) / 2.0

    bottom_y = y2

    px = max(
        0,
        min(
            W - 1,
            int(round(center_x)),
        )
    )

    py = max(
        0,
        min(
            H - 1,
            int(round(bottom_y)),
        )
    )

    xs = max(
        0,
        px - region_size,
    )

    xe = min(
        W,
        px + region_size + 1,
    )

    ys = max(
        0,
        py - region_size,
    )

    ye = min(
        H,
        py + region_size + 1,
    )

    region = depth[
        ys:ye,
        xs:xe,
    ]

    region = region[
        np.isfinite(region)
    ]

    region = region[
        region > 0
    ]

    if len(region) == 0:
        return None

    z = float(
        np.median(region)
    )

    depth_std = float(
        np.std(region)
    )

    depth_min = float(
        np.min(region)
    )

    depth_max = float(
        np.max(region)
    )

    depth_range = (
        depth_max
        -
        depth_min
    )

    depth_q1 = float(
        np.percentile(
            region,
            25,
        )
    )

    depth_q3 = float(
        np.percentile(
            region,
            75,
        )
    )

    depth_iqr = (
        depth_q3
        -
        depth_q1
    )

    depth_mad = float(
        np.median(
            np.abs(
                region - z
            )
        )
    )

    valid_depth_pixels = int(
        len(region)
    )

    depth_mean = float(
        np.mean(region)
    )

    depth_median_mean_diff = abs(
        z - depth_mean
    )

    return {
        "Z": z,
        "depth_std": depth_std,
        "depth_range": depth_range,
        "depth_min": depth_min,
        "depth_max": depth_max,
        "depth_q1": depth_q1,
        "depth_q3": depth_q3,
        "depth_iqr": depth_iqr,
        "depth_mad": depth_mad,
        "valid_depth_pixels": valid_depth_pixels,
        "depth_mean": depth_mean,
        "depth_median_mean_diff": depth_median_mean_diff,
    }


# ======================================================================
# ORIGINAL 32 FEATURES
# SAME DEFINITIONS USED FOR TRACKING E2 DATASET
# ======================================================================

def build_numeric32(
    bbox_x1,
    bbox_y1,
    bbox_x2,
    bbox_y2,
    depth_stats,
    class_id,
    confidence,
):

    width = max(
        1.0,
        bbox_x2 - bbox_x1,
    )

    height = max(
        1.0,
        bbox_y2 - bbox_y1,
    )

    center_x = (
        bbox_x1
        +
        bbox_x2
    ) / 2.0

    center_y = (
        bbox_y1
        +
        bbox_y2
    ) / 2.0

    bottom_y = bbox_y2

    bbox_area = (
        width
        *
        height
    )

    bbox_diagonal = np.sqrt(
        width ** 2
        +
        height ** 2
    )

    bbox_aspect_ratio = (
        width
        /
        height
    )

    bottom_depth = float(
        depth_stats["Z"]
    )

    depth_std = float(
        depth_stats["depth_std"]
    )

    depth_range = float(
        depth_stats["depth_range"]
    )

    depth_iqr = float(
        depth_stats["depth_iqr"]
    )

    depth_mad = float(
        depth_stats["depth_mad"]
    )

    valid_depth_pixels = float(
        depth_stats["valid_depth_pixels"]
    )

    depth_mean = float(
        depth_stats["depth_mean"]
    )

    depth_median_mean_diff = float(
        depth_stats[
            "depth_median_mean_diff"
        ]
    )

    features = [

        depth_std,

        depth_range,

        float(
            depth_stats["depth_min"]
        ),

        float(
            depth_stats["depth_max"]
        ),

        depth_std
        /
        (
            bottom_depth
            +
            1e-6
        ),

        float(
            depth_stats["depth_q1"]
        ),

        float(
            depth_stats["depth_q3"]
        ),

        depth_iqr,

        depth_mad,

        valid_depth_pixels,

        height
        /
        (
            bottom_depth
            +
            1e-6
        ),

        bottom_depth
        /
        (
            bottom_y
            +
            1e-6
        ),

        valid_depth_pixels
        /
        (
            depth_std
            +
            1e-6
        ),

        depth_mad
        /
        (
            bottom_depth
            +
            1e-6
        ),

        depth_iqr
        /
        (
            bottom_depth
            +
            1e-6
        ),

        depth_mean,

        depth_median_mean_diff,

        width,

        height,

        bbox_area,

        np.log1p(
            bbox_area
        ),

        height
        /
        g13.KITTI_IMAGE_HEIGHT,

        width
        /
        g13.KITTI_IMAGE_WIDTH,

        (
            center_x
            -
            g13.KITTI_IMAGE_WIDTH / 2.0
        )
        /
        g13.KITTI_IMAGE_WIDTH,

        center_y
        /
        g13.KITTI_IMAGE_HEIGHT,

        bottom_y
        /
        g13.KITTI_IMAGE_HEIGHT,

        1.0
        -
        (
            bottom_y
            /
            g13.KITTI_IMAGE_HEIGHT
        ),

        bbox_diagonal,

        bbox_aspect_ratio,

        depth_std
        /
        (
            depth_range
            +
            1e-6
        ),

        float(class_id),

        float(confidence),
    ]

    out = np.asarray(
        features,
        dtype=np.float32,
    )

    if (
        out.shape != (32,)
        or
        not np.all(
            np.isfinite(out)
        )
    ):
        raise RuntimeError(
            "Invalid 32-feature vector."
        )

    return out


# ======================================================================
# G13 GEOMETRY 13
# ======================================================================

def build_geometry13_from_bbox(
    x1,
    y1,
    x2,
    y2,
):

    W = g13.KITTI_IMAGE_WIDTH
    H = g13.KITTI_IMAGE_HEIGHT

    width = max(
        float(x2 - x1),
        1.0,
    )

    height = max(
        float(y2 - y1),
        1.0,
    )

    cx = (
        x1 + x2
    ) / 2.0

    cy = (
        y1 + y2
    ) / 2.0

    area = (
        width
        *
        height
    )

    aspect = (
        width
        /
        height
    )

    inv_h = (
        H
        /
        height
    )

    diagonal = np.sqrt(
        width ** 2
        +
        height ** 2
    )

    image_diagonal = np.sqrt(
        W ** 2
        +
        H ** 2
    )

    raw = np.asarray(
        [
            x1 / W,
            y1 / H,
            x2 / W,
            y2 / H,
            width / W,
            height / H,
            cx / W,
            cy / H,
            area / (W * H),
            aspect,
            inv_h,
            1.0 - y2 / H,
            diagonal / image_diagonal,
        ],
        dtype=np.float32,
    )

    if (
        raw.shape != (13,)
        or
        not np.all(
            np.isfinite(raw)
        )
    ):
        raise RuntimeError(
            "Invalid Geometry13."
        )

    return raw


# ======================================================================
# RGB PATCH
# ======================================================================

def build_rgb_patch(
    image,
    x1,
    y1,
    x2,
    y2,
):

    H, W = image.shape[:2]

    x1, x2 = sorted(
        [
            float(x1),
            float(x2),
        ]
    )

    y1, y2 = sorted(
        [
            float(y1),
            float(y2),
        ]
    )

    x1 = max(
        0.0,
        min(
            g13.KITTI_IMAGE_WIDTH,
            x1,
        )
    )

    x2 = max(
        0.0,
        min(
            g13.KITTI_IMAGE_WIDTH,
            x2,
        )
    )

    y1 = max(
        0.0,
        min(
            g13.KITTI_IMAGE_HEIGHT,
            y1,
        )
    )

    y2 = max(
        0.0,
        min(
            g13.KITTI_IMAGE_HEIGHT,
            y2,
        )
    )

    sx = (
        W
        /
        g13.KITTI_IMAGE_WIDTH
    )

    sy = (
        H
        /
        g13.KITTI_IMAGE_HEIGHT
    )

    x1 *= sx
    x2 *= sx
    y1 *= sy
    y2 *= sy

    bw = max(
        1.0,
        x2 - x1,
    )

    bh = max(
        1.0,
        y2 - y1,
    )

    padx = int(
        bw * g13.PADDING
    )

    pady = int(
        bh * g13.PADDING
    )

    cx1 = max(
        0,
        int(round(x1)) - padx,
    )

    cy1 = max(
        0,
        int(round(y1)) - pady,
    )

    cx2 = min(
        W,
        int(round(x2)) + padx,
    )

    cy2 = min(
        H,
        int(round(y2)) + pady,
    )

    crop = image[
        cy1:cy2,
        cx1:cx2,
    ]

    if crop.size == 0:
        raise RuntimeError(
            "Empty RGB crop."
        )

    crop = cv2.resize(
        crop,
        (
            g13.PATCH_SIZE,
            g13.PATCH_SIZE,
        ),
        interpolation=cv2.INTER_LINEAR,
    )

    crop = (
        crop.astype(
            np.float32
        )
        /
        255.0
    )

    crop = (
        crop
        -
        g13.RGB_MEAN.reshape(
            1,
            1,
            3,
        )
    ) / g13.RGB_STD.reshape(
        1,
        1,
        3,
    )

    crop = np.transpose(
        crop,
        (
            2,
            0,
            1,
        ),
    ).astype(
        np.float32
    )

    if not np.all(
        np.isfinite(crop)
    ):
        raise RuntimeError(
            "RGB patch has NaN/Inf."
        )

    return crop


# ======================================================================
# FULL EfficientNet-B0 -> 1280 -> 192 VISUAL REPRESENTATION
# ======================================================================
# This architecture is copied from the training experiment:
# train_g13.py
#
# The checkpoint contains the trained 4-channel EfficientNet-B0 weights,
# including the adapted first convolution. Therefore inference does NOT
# need to download ImageNet weights; weights=None is intentional here.
# ======================================================================

def adapt_first_conv_rgb_depth(conv):
    """Create the same 3->4 channel adaptation used during training."""

    if conv.in_channels != 3:
        raise RuntimeError(
            "Expected original RGB first convolution with 3 channels, "
            f"got {conv.in_channels}"
        )

    old_weight = conv.weight.data.clone()

    new = nn.Conv2d(
        in_channels=4,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=conv.padding_mode,
    ).to(conv.weight.device)

    with torch.no_grad():
        new.weight[:, :3].copy_(old_weight)
        new.weight[:, 3:4].copy_(old_weight.mean(dim=1, keepdim=True))
        new.weight.mul_(math.sqrt(3.0 / 4.0))
        if conv.bias is not None:
            new.bias.copy_(conv.bias.data)

    return new


class FullEfficientNetB0VisualControlled192(nn.Module):
    """Exact visual branch used in the Full-B0-Controlled192 training run."""

    def __init__(self):
        super().__init__()

        # weights=None is deliberate: the saved checkpoint contains the
        # fully trained EfficientNet-B0 weights. Using DEFAULT here could
        # trigger an unnecessary ImageNet download before loading the ckpt.
        net = tvm.efficientnet_b0(weights=None)

        net.features[0][0] = adapt_first_conv_rgb_depth(
            net.features[0][0]
        )

        self.features = net.features
        self.pool = net.avgpool

        self.backbone_dim = 1280
        self.output_dim = 192

        self.projection = nn.Sequential(
            nn.Linear(1280, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.projection(x)
        return x


class BottleneckMLP(nn.Module):
    """Exact downstream regression bottleneck used during training."""

    def __init__(self, in_dim, hidden_dim=128, bottleneck_dim=64):
        super().__init__()

        self.input = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.down = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )

        self.up = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.out = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
        )

    def forward(self, x):
        h = self.input(x)
        z = self.down(h)
        h = h + self.up(z)
        return self.out(h)


class CleanV24FullB0G13Controlled192(nn.Module):
    """Exact full model architecture saved in the new checkpoint."""

    def __init__(self):
        super().__init__()

        self.visual = FullEfficientNetB0VisualControlled192()
        self.visual_backbone_dim = 1280
        self.visual_dim = 192

        self.bottom_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )

        self.numeric_proj = nn.Sequential(
            nn.Linear(g13.NUMERIC_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.geometry_proj = nn.Sequential(
            nn.Linear(13, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.fusion_dim = 192 + 16 + 32 + 32
        assert self.fusion_dim == 272

        self.modality_gate = nn.Sequential(
            nn.Linear(self.fusion_dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),
            nn.Sigmoid(),
        )

        self.regressor = BottleneckMLP(
            in_dim=self.fusion_dim,
            hidden_dim=128,
            bottleneck_dim=64,
        )

        self.z_head = nn.Linear(32, 1)

    def forward(self, rgb_depth, bottom_norm, numeric_norm, geometry_norm):
        visual = self.visual(rgb_depth)
        bottom = self.bottom_proj(bottom_norm)
        numeric = self.numeric_proj(numeric_norm)
        geometry = self.geometry_proj(geometry_norm)

        fused = torch.cat(
            [visual, bottom, numeric, geometry],
            dim=1,
        )

        assert fused.shape[1] == 272

        gate = self.modality_gate(fused)

        visual = visual * (1.0 + gate[:, 0:1])
        bottom = bottom * (1.0 + gate[:, 1:2])
        numeric = numeric * (1.0 + gate[:, 2:3])
        geometry = geometry * (1.0 + gate[:, 3:4])

        fused = torch.cat(
            [visual, bottom, numeric, geometry],
            dim=1,
        )

        assert fused.shape[1] == 272

        hidden = self.regressor(fused)
        z_norm_pred = self.z_head(hidden)

        return z_norm_pred, gate


# ======================================================================
# FROZEN FULL-B0 G13 INFERENCE BUILDER
# ======================================================================

class G13FrameBuilder:

    def __init__(
        self,
        checkpoint,
    ):

        self.ckpt = checkpoint

        self.depth_mean = float(
            checkpoint[
                "depth_mean"
            ]
        )

        self.depth_std = float(
            checkpoint[
                "depth_std"
            ]
        )

        self.z_mean = float(
            checkpoint[
                "z_mean"
            ]
        )

        self.z_std = float(
            checkpoint[
                "z_std"
            ]
        )

        self.bottom_mean = float(
            checkpoint[
                "bottom_mean"
            ]
        )

        self.bottom_std = float(
            checkpoint[
                "bottom_std"
            ]
        )

        self.numeric_mean = np.asarray(
            checkpoint[
                "numeric_mean"
            ],
            dtype=np.float32,
        )

        self.numeric_std = np.asarray(
            checkpoint[
                "numeric_std"
            ],
            dtype=np.float32,
        )

        self.geometry_mean = np.asarray(
            checkpoint[
                "geometry_mean"
            ],
            dtype=np.float32,
        )

        self.geometry_std = np.asarray(
            checkpoint[
                "geometry_std"
            ],
            dtype=np.float32,
        )

        if checkpoint.get(
            "geometry_dim"
        ) != 13:
            raise RuntimeError(
                "Checkpoint is not Geometry13."
            )

        if checkpoint.get(
            "numeric_dim"
        ) != 20:
            raise RuntimeError(
                "Checkpoint numeric_dim is not 20."
            )

        if self.numeric_mean.shape != (
            20,
        ):
            raise RuntimeError(
                "Invalid Numeric(20) mean."
            )

        if self.numeric_std.shape != (
            20,
        ):
            raise RuntimeError(
                "Invalid Numeric(20) std."
            )

        if self.geometry_mean.shape != (
            13,
        ):
            raise RuntimeError(
                "Invalid Geometry(13) mean."
            )

        if self.geometry_std.shape != (
            13,
        ):
            raise RuntimeError(
                "Invalid Geometry(13) std."
            )

        # --------------------------------------------------------------
        # Validate that this is the new Full EfficientNet-B0 -> 192
        # checkpoint, not the previous intermediate-feature G13 model.
        # --------------------------------------------------------------
        expected_arch = "Clean-V24-Full-B0-Controlled-192"
        actual_arch = checkpoint.get("architecture")
        if actual_arch != expected_arch:
            raise RuntimeError(
                "Wrong checkpoint architecture. "
                f"Expected '{expected_arch}', got '{actual_arch}'. "
                "Use Clean_V24_G13_FullEfficientNetB0_Controlled192 "
                "best_val_mae.pth."
            )

        if checkpoint.get("visual_feature_dim") != 192:
            raise RuntimeError(
                "Checkpoint visual_feature_dim is not 192."
            )

        if checkpoint.get("visual_backbone_feature_dim") != 1280:
            raise RuntimeError(
                "Checkpoint visual_backbone_feature_dim is not 1280."
            )

        if checkpoint.get("input_channels") != 4:
            raise RuntimeError(
                "Checkpoint input_channels is not 4."
            )

        if checkpoint.get("fusion_dim") != 272:
            raise RuntimeError(
                "Checkpoint fusion_dim is not 272."
            )

        if checkpoint.get("parameterization") != "DIRECT_Z":
            raise RuntimeError(
                "Checkpoint parameterization is not DIRECT_Z."
            )

        self.model = CleanV24FullB0G13Controlled192().to(DEVICE)

        checkpoint_state = checkpoint["model"]
        model_state = self.model.state_dict()

        missing = sorted(
            set(model_state.keys()) - set(checkpoint_state.keys())
        )
        unexpected = sorted(
            set(checkpoint_state.keys()) - set(model_state.keys())
        )

        if missing or unexpected:
            msg = [
                "Checkpoint/model state_dict mismatch.",
                f"Missing keys ({len(missing)}): {missing[:10]}",
                f"Unexpected keys ({len(unexpected)}): {unexpected[:10]}",
                "The checkpoint must be loaded into the exact Full-B0-Controlled192 architecture.",
            ]
            raise RuntimeError("\n".join(msg))

        self.model.load_state_dict(
            checkpoint_state,
            strict=True,
        )

        self.model.eval()


    def prepare_row(
        self,
        row,
    ):

        sequence = int(
            row.sequence
        )

        frame = int(
            row.frame
        )

        class_id = int(
            row.class_id
        )

        image_path = resolve_image_path(
            sequence,
            frame,
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing image: {image_path}"
            )

        depth_path = resolve_depth_path(
            sequence,
            frame,
        )

        if depth_path is None:
            raise FileNotFoundError(
                "Missing depth map: "
                f"sequence={sequence}, frame={frame}"
            )

        bgr = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR,
        )

        if bgr is None:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        image = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2RGB,
        )

        depth = np.load(
            depth_path
        )

        if depth.ndim != 2:
            raise RuntimeError(
                f"Invalid depth map: {depth_path} "
                f"shape={depth.shape}"
            )

        depth = depth.astype(
            np.float32,
            copy=False,
        )

        h, w = depth.shape

        x1 = float(
            row.bbox_left
        )

        y1 = float(
            row.bbox_top
        )

        x2 = float(
            row.bbox_right
        )

        y2 = float(
            row.bbox_bottom
        )

        dx1, dy1, dx2, dy2 = (
            scale_bbox_to_depth(
                x1,
                y1,
                x2,
                y2,
                w,
                h,
            )
        )

        patch = crop_depth_patch(
            depth,
            dx1,
            dy1,
            dx2,
            dy2,
        )

        if patch.size == 0:
            raise RuntimeError(
                "Empty depth patch."
            )

        finite = np.isfinite(patch)

        if not np.any(finite):
            raise RuntimeError(
                "No valid depth in patch."
            )

        vals = patch[
            finite
        ]

        local_median = float(
            np.median(vals)
        )

        patch = patch.copy()

        patch[
            ~finite
        ] = local_median

        patch = np.clip(
            patch,
            1e-6,
            g13.MAX_DEPTH_CLIP,
        )

        patch = cv2.resize(
            patch,
            (
                g13.PATCH_SIZE,
                g13.PATCH_SIZE,
            ),
            interpolation=cv2.INTER_LINEAR,
        ).astype(
            np.float32
        )

        # EXACT G13 depth representation
        depth_input = (
            patch
            -
            self.depth_mean
        ) / self.depth_std

        depth_input = (
            depth_input[
                None,
                ...,
            ]
            .astype(
                np.float32
            )
        )

        depth_stats = extract_bottom_depth(
            depth,
            dx1,
            dy1,
            dx2,
            dy2,
        )

        if depth_stats is None:
            raise RuntimeError(
                "No valid bottom-center depth."
            )

        bottom_raw = float(
            depth_stats["Z"]
        )

        bottom_norm = np.asarray(
            [
                (
                    bottom_raw
                    -
                    self.bottom_mean
                )
                /
                self.bottom_std
            ],
            dtype=np.float32,
        )

        numeric32 = build_numeric32(
            x1,
            y1,
            x2,
            y2,
            depth_stats,
            class_id,
            float(getattr(row, "yolo_confidence", GT_BOX_CONFIDENCE)),
        )

        numeric20_raw = (
            numeric32[
                g13.NUMERIC_KEEP_INDICES
            ]
        )

        numeric20 = (
            numeric20_raw
            -
            self.numeric_mean
        ) / self.numeric_std

        numeric20 = numeric20.astype(
            np.float32
        )

        geometry_raw = (
            build_geometry13_from_bbox(
                x1,
                y1,
                x2,
                y2,
            )
        )

        geometry13 = (
            geometry_raw
            -
            self.geometry_mean
        ) / self.geometry_std

        geometry13 = geometry13.astype(
            np.float32
        )

        rgb = build_rgb_patch(
            image,
            x1,
            y1,
            x2,
            y2,
        )

        arrays = [
            depth_input,
            rgb,
            bottom_norm,
            numeric20,
            geometry13,
        ]

        for arr in arrays:
            if not np.all(
                np.isfinite(arr)
            ):
                raise RuntimeError(
                    "Non-finite G13 input."
                )

        return {
            "sequence": sequence,
            "frame": frame,
            "track_id": int(
                row.track_id
            ),
            "class_id": class_id,
            "gt_x": float(
                row.x
            ),
            "gt_z": float(
                row.z
            ),
            "baseline_z": bottom_raw,
            "depth": depth_input,
            "rgb": rgb,
            "bottom": bottom_norm,
            "numeric": numeric20,
            "geometry": geometry13,
            "bbox_x1": x1,
            "bbox_y1": y1,
            "bbox_x2": x2,
            "bbox_y2": y2,
            "bbox_source": str(getattr(row, "bbox_source", "YOLO11m")),
            "yolo_confidence": float(getattr(row, "yolo_confidence", np.nan)),
            "bbox_match_iou": float(getattr(row, "bbox_match_iou", np.nan)),
            "yolo_class_id": int(getattr(row, "yolo_class_id", class_id)),
            "gt_bbox_x1": float(row.gt_bbox_left),
            "gt_bbox_y1": float(row.gt_bbox_top),
            "gt_bbox_x2": float(row.gt_bbox_right),
            "gt_bbox_y2": float(row.gt_bbox_bottom),
        }


    @torch.no_grad()
    def predict_batch(
        self,
        batch_rows,
    ):

        depth = torch.from_numpy(
            np.stack(
                [
                    r["depth"]
                    for r in batch_rows
                ],
                axis=0,
            )
        ).to(
            DEVICE,
            non_blocking=True,
        )

        rgb = torch.from_numpy(
            np.stack(
                [
                    r["rgb"]
                    for r in batch_rows
                ],
                axis=0,
            )
        ).to(
            DEVICE,
            non_blocking=True,
        )

        bottom = torch.from_numpy(
            np.stack(
                [
                    r["bottom"]
                    for r in batch_rows
                ],
                axis=0,
            )
        ).to(
            DEVICE,
            non_blocking=True,
        )

        numeric = torch.from_numpy(
            np.stack(
                [
                    r["numeric"]
                    for r in batch_rows
                ],
                axis=0,
            )
        ).to(
            DEVICE,
            non_blocking=True,
        )

        geometry = torch.from_numpy(
            np.stack(
                [
                    r["geometry"]
                    for r in batch_rows
                ],
                axis=0,
            )
        ).to(
            DEVICE,
            non_blocking=True,
        )

        rgb_depth = torch.cat(
            [
                rgb,
                depth,
            ],
            dim=1,
        )

        with torch.amp.autocast(
            "cuda",
            enabled=USE_AMP,
        ):

            z_norm_pred, gate = (
                self.model(
                    rgb_depth,
                    bottom,
                    numeric,
                    geometry,
                )
            )

            z_pred = (
                z_norm_pred
                *
                self.z_std
                +
                self.z_mean
            )

        z_pred = torch.clamp(
            z_pred,
            min=1e-6,
        )

        return (
            z_pred
            .float()
            .cpu()
            .numpy()
            .reshape(-1),
            gate
            .float()
            .cpu()
            .numpy(),
        )


# ======================================================================
# FRAME-LEVEL DEPTH INFERENCE
# ======================================================================

def run_frame_level_inference(
    gt,
    builder,
):

    print("=" * 100)
    print("FRAME-LEVEL DEPTH INFERENCE")
    print("=" * 100)

    print(
        f"GT rows: {len(gt)}"
    )

    print(
        f"G13 checkpoint: {G13_CHECKPOINT}"
    )

    print(
        f"Device: {DEVICE}"
    )

    output_rows = []

    batch_rows = []

    counters = {
        "input_rows": int(
            len(gt)
        ),
        "valid_rows": 0,
        "failed_rows": 0,
    }

    for i, row in enumerate(
        gt.itertuples(
            index=False
        ),
        start=1,
    ):

        try:

            prepared = (
                builder
                .prepare_row(row)
            )

            batch_rows.append(
                prepared
            )

        except Exception as exc:

            counters[
                "failed_rows"
            ] += 1

            if (
                counters[
                    "failed_rows"
                ]
                <= 20
            ):

                print(
                    "[WARN] skipped "
                    f"seq={row.sequence} "
                    f"frame={row.frame} "
                    f"track={row.track_id}: "
                    f"{exc}"
                )

            continue

        if len(batch_rows) >= INFER_BATCH:

            z_pred, gates = (
                builder
                .predict_batch(
                    batch_rows
                )
            )

            for item, zp, gate in zip(
                batch_rows,
                z_pred,
                gates,
            ):

                output_rows.append(
                    {
                        "sequence":
                            item["sequence"],

                        "frame":
                            item["frame"],

                        "track_id":
                            item["track_id"],

                        "class_id":
                            item["class_id"],

                        "bbox_x1":
                            item["bbox_x1"],

                        "bbox_y1":
                            item["bbox_y1"],

                        "bbox_x2":
                            item["bbox_x2"],

                        "bbox_y2":
                            item["bbox_y2"],

                        "bbox_source":
                            item["bbox_source"],

                        "yolo_confidence":
                            item["yolo_confidence"],

                        "bbox_match_iou":
                            item["bbox_match_iou"],

                        "yolo_class_id":
                            item["yolo_class_id"],

                        "gt_bbox_x1":
                            item["gt_bbox_x1"],

                        "gt_bbox_y1":
                            item["gt_bbox_y1"],

                        "gt_bbox_x2":
                            item["gt_bbox_x2"],

                        "gt_bbox_y2":
                            item["gt_bbox_y2"],


                        "gt_x":
                            item["gt_x"],

                        "gt_z":
                            item["gt_z"],

                        "baseline_z":
                            item["baseline_z"],

                        "g13_z":
                            float(zp),

                        "gate_visual":
                            float(gate[0]),

                        "gate_bottom":
                            float(gate[1]),

                        "gate_numeric":
                            float(gate[2]),

                        "gate_geometry":
                            float(gate[3]),
                    }
                )

            counters[
                "valid_rows"
            ] += len(batch_rows)

            batch_rows = []

        if i % 1000 == 0:

            print(
                f"Processed GT rows: "
                f"{i}/{len(gt)} | "
                f"valid="
                f"{counters['valid_rows']} | "
                f"failed="
                f"{counters['failed_rows']}"
            )

    if batch_rows:

        z_pred, gates = (
            builder
            .predict_batch(
                batch_rows
            )
        )

        for item, zp, gate in zip(
            batch_rows,
            z_pred,
            gates,
        ):

            output_rows.append(
                {
                    "sequence":
                        item["sequence"],

                    "frame":
                        item["frame"],

                    "track_id":
                        item["track_id"],

                    "class_id":
                        item["class_id"],

                    "bbox_x1":
                        item["bbox_x1"],

                    "bbox_y1":
                        item["bbox_y1"],

                    "bbox_x2":
                        item["bbox_x2"],

                    "bbox_y2":
                        item["bbox_y2"],

                        "bbox_source":
                            item["bbox_source"],

                        "yolo_confidence":
                            item["yolo_confidence"],

                        "bbox_match_iou":
                            item["bbox_match_iou"],

                        "yolo_class_id":
                            item["yolo_class_id"],

                        "gt_bbox_x1":
                            item["gt_bbox_x1"],

                        "gt_bbox_y1":
                            item["gt_bbox_y1"],

                        "gt_bbox_x2":
                            item["gt_bbox_x2"],

                        "gt_bbox_y2":
                            item["gt_bbox_y2"],


                    "gt_x":
                        item["gt_x"],

                    "gt_z":
                        item["gt_z"],

                    "baseline_z":
                        item["baseline_z"],

                    "g13_z":
                        float(zp),

                    "gate_visual":
                        float(gate[0]),

                    "gate_bottom":
                        float(gate[1]),

                    "gate_numeric":
                        float(gate[2]),

                    "gate_geometry":
                        float(gate[3]),
                }
            )

        counters[
            "valid_rows"
        ] += len(batch_rows)

    pred_df = pd.DataFrame(
        output_rows
    )

    if pred_df.empty:
        raise RuntimeError(
            "No valid frame-level predictions produced."
        )

    pred_df = (
        pred_df
        .sort_values(
            [
                "sequence",
                "track_id",
                "frame",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    pred_df["evaluation_split"] = (
        pred_df["sequence"]
        .apply(
            lambda s:
            (
                "development"
                if int(s)
                in
                DEVELOPMENT_SEQUENCES
                else
                (
                    "test"
                    if int(s)
                    in
                    TEST_SEQUENCES
                    else
                    "other"
                )
            )
        )
    )

    pred_df[
        "baseline_abs_error"
    ] = np.abs(
        pred_df["baseline_z"]
        -
        pred_df["gt_z"]
    )

    pred_df[
        "g13_abs_error"
    ] = np.abs(
        pred_df["g13_z"]
        -
        pred_df["gt_z"]
    )

    pred_df.to_csv(
        FRAME_PREDICTIONS_PATH,
        index=False,
    )

    print(
        f"[SAVED] {FRAME_PREDICTIONS_PATH} "
        f"| rows={len(pred_df)}"
    )

    print(
        f"Frame-level valid="
        f"{counters['valid_rows']} | "
        f"failed="
        f"{counters['failed_rows']}"
    )

    return (
        pred_df,
        counters,
    )


# ======================================================================
# TTC MATH
# ======================================================================

def linear_slope(
    times_s,
    z_values,
):

    times_s = np.asarray(
        times_s,
        dtype=np.float64,
    )

    z_values = np.asarray(
        z_values,
        dtype=np.float64,
    )

    if len(times_s) < 2:
        return np.nan

    if not np.all(
        np.isfinite(times_s)
    ):
        return np.nan

    if not np.all(
        np.isfinite(z_values)
    ):
        return np.nan

    centered = (
        times_s
        -
        times_s.mean()
    )

    denom = float(
        np.sum(
            centered ** 2
        )
    )

    if denom <= 0:
        return np.nan

    slope = float(
        np.sum(
            centered
            *
            (
                z_values
                -
                z_values.mean()
            )
        )
        /
        denom
    )

    return slope


def compute_ttc_from_series(
    times_s,
    z_values,
    min_closing_speed=None,
    is_ground_truth=False,
):

    z_values = np.asarray(
        z_values,
        dtype=np.float64,
    )

    if (
        len(z_values) == 0
        or
        not np.all(
            np.isfinite(z_values)
        )
    ):
        return (
            np.nan,
            np.nan,
            np.nan,
            "invalid_z",
        )

    slope = linear_slope(
        times_s,
        z_values,
    )

    if not np.isfinite(
        slope
    ):
        return (
            np.nan,
            slope,
            np.nan,
            "invalid_slope",
        )

    # Positive means closing.
    v_rel = -slope

    if not np.isfinite(
        v_rel
    ):
        return (
            np.nan,
            slope,
            v_rel,
            "invalid_slope",
        )

    if v_rel <= 0:
        return (
            np.nan,
            slope,
            v_rel,
            "non_closing",
        )

    if not is_ground_truth:

        eps = (
            MAIN_MIN_CLOSING_SPEED_MPS
            if min_closing_speed is None
            else float(
                min_closing_speed
            )
        )

        if v_rel < eps:

            return (
                np.nan,
                slope,
                v_rel,
                "unstable_closing_speed",
            )

    z_current = float(
        z_values[-1]
    )

    if (
        not np.isfinite(
            z_current
        )
        or
        z_current <= 0
    ):
        return (
            np.nan,
            slope,
            v_rel,
            "invalid_current_z",
        )

    ttc = (
        z_current
        /
        v_rel
    )

    if (
        not np.isfinite(ttc)
        or
        ttc <= 0
    ):
        return (
            np.nan,
            slope,
            v_rel,
            "invalid_ttc",
        )

    return (
        float(ttc),
        float(slope),
        float(v_rel),
        "valid",
    )


# ======================================================================
# LATERAL RELEVANCE
# ======================================================================

def lateral_relevant(
    window_df,
    lateral_angle_deg,
):

    angle_rad = math.radians(
        float(
            lateral_angle_deg
        )
    )

    x = np.abs(
        window_df[
            "gt_x"
        ].to_numpy(
            dtype=np.float64
        )
    )

    z = np.maximum(
        window_df[
            "gt_z"
        ].to_numpy(
            dtype=np.float64
        ),
        1e-6,
    )

    angle = np.arctan2(
        x,
        z,
    )

    return bool(
        np.all(
            np.isfinite(angle)
        )
        and
        np.max(angle)
        <=
        angle_rad
    )


# ======================================================================
# DECISION FUNCTIONS
# ======================================================================

def ttc_to_risk(
    ttc,
    threshold_s,
):

    if not np.isfinite(
        ttc
    ):
        return 0

    return int(
        ttc <= threshold_s
    )


def ttc_to_decision(
    ttc,
):

    if not np.isfinite(
        ttc
    ):
        return "NO_VALID_TTC"

    if (
        ttc
        <=
        DECISION_CRITICAL_THRESHOLD_S
    ):
        return "CRITICAL_AVOID"

    if (
        ttc
        <=
        DECISION_WARNING_THRESHOLD_S
    ):
        return "WARNING"

    return "SAFE"


def gt_ttc_to_decision(
    ttc,
    status,
):

    if np.isfinite(
        ttc
    ):

        return ttc_to_decision(
            ttc
        )

    # Non-closing GT is treated as safe,
    # because current longitudinal motion does
    # not predict a collision.
    if str(status) == "non_closing":
        return "SAFE"

    return "UNKNOWN"


# ======================================================================
# BUILD TTC WINDOWS
# ======================================================================

def build_ttc_rows(
    pred_df,
    lateral_angle_deg=MAIN_LATERAL_ANGLE_DEG,
    use_lateral_gate=MAIN_USE_LATERAL_GATE,
):

    rows = []

    filtered_lateral = 0
    skipped_gap = 0
    window_stats = {
    int(size): {
        "track_groups_seen": 0,
        "track_groups_too_short": 0,
        "candidate_windows": 0,
        "skipped_nonconsecutive": 0,
        "filtered_laterally": 0,
    }
    for size in WINDOWS
}

    grouped = (
        pred_df
        .groupby(
            [
                "sequence",
                "track_id",
            ],
            sort=False,
        )
    )

    for (
        sequence,
        track_id,
    ), track in grouped:

        track = (
            track
            .sort_values(
                "frame"
            )
            .reset_index(
                drop=True
            )
        )

        frames = (
            track["frame"]
            .to_numpy(
                dtype=np.int32
            )
        )

        for window_size in WINDOWS:

            stats = window_stats[int(window_size)]
            stats["track_groups_seen"] += 1

            if len(track) < window_size:
                stats["track_groups_too_short"] += 1
                continue

            for end_idx in range(
                window_size - 1,
                len(track),
            ):
                stats["candidate_windows"] += 1
                current_frame = int(
                    frames[end_idx]
                )

                idxs = slice(
                    end_idx
                    -
                    window_size
                    +
                    1,
                    end_idx + 1,
                )

                w = (
                    track
                    .iloc[idxs]
                    .copy()
                )

                expected_frames = list(
                    range(
                        current_frame
                        -
                        window_size
                        +
                        1,
                        current_frame
                        + 1,
                    )
                )

                actual_frames = (
                    w["frame"]
                    .astype(int)
                    .tolist()
                )

                if (actual_frames!=expected_frames):
                    skipped_gap += 1
                    stats["skipped_nonconsecutive"] += 1
                    continue

                if use_lateral_gate and not lateral_relevant(w,lateral_angle_deg,):

                    filtered_lateral += 1
                    stats["filtered_laterally"] += 1
                    continue

                times = (
                    np.arange(
                        window_size,
                        dtype=np.float64,
                    )
                    -
                    (
                        window_size
                        -
                        1
                    )
                ) * FRAME_DT

                gt_z = (
                    w["gt_z"]
                    .to_numpy(
                        dtype=np.float64
                    )
                )

                baseline_z = (
                    w["baseline_z"]
                    .to_numpy(
                        dtype=np.float64
                    )
                )

                g13_z = (
                    w["g13_z"]
                    .to_numpy(
                        dtype=np.float64
                    )
                )

                # GT:
                # no epsilon cutoff.
                (
                    ttc_gt,
                    slope_gt,
                    vrel_gt,
                    status_gt,
                ) = compute_ttc_from_series(
                    times,
                    gt_z,
                    is_ground_truth=True,
                )

                # Baseline:
                (
                    ttc_base,
                    slope_base,
                    vrel_base,
                    status_base,
                ) = compute_ttc_from_series(
                    times,
                    baseline_z,
                    min_closing_speed=MAIN_MIN_CLOSING_SPEED_MPS,
                    is_ground_truth=False,
                )

                # G13:
                (
                    ttc_g13,
                    slope_g13,
                    vrel_g13,
                    status_g13,
                ) = compute_ttc_from_series(
                    times,
                    g13_z,
                    min_closing_speed=MAIN_MIN_CLOSING_SPEED_MPS,
                    is_ground_truth=False,
                )

                gt_decision = (
                    gt_ttc_to_decision(
                        ttc_gt,
                        status_gt,
                    )
                )

                baseline_decision = (
                    ttc_to_decision(
                        ttc_base
                    )
                )

                g13_decision = (
                    ttc_to_decision(
                        ttc_g13
                    )
                )

                rows.append(
                    {
                        "sequence":
                            int(sequence),

                        "track_id":
                            int(track_id),

                        "current_frame":
                            current_frame,

                        "window_size":
                            int(window_size),

                        "window_start_frame":
                            int(
                                current_frame
                                -
                                window_size
                                +
                                1
                            ),

                        "window_end_frame":
                            current_frame,

                        "frame_span_seconds":
                            float(
                                (
                                    window_size
                                    -
                                    1
                                )
                                *
                                FRAME_DT
                            ),

                        "evaluation_split":
                            (
                                "development"
                                if int(sequence)
                                in
                                DEVELOPMENT_SEQUENCES
                                else
                                (
                                    "test"
                                    if int(sequence)
                                    in
                                    TEST_SEQUENCES
                                    else
                                    "other"
                                )
                            ),

                        "class_id":
                            int(
                                w[
                                    "class_id"
                                ].iloc[-1]
                            ),

                        "gt_x_current":
                            float(
                                w[
                                    "gt_x"
                                ].iloc[-1]
                            ),

                        "gt_z_current":
                            float(
                                gt_z[-1]
                            ),

                        "baseline_z_current":
                            float(
                                baseline_z[-1]
                            ),

                        "g13_z_current":
                            float(
                                g13_z[-1]
                            ),

                        "slope_gt":
                            float(slope_gt)
                            if np.isfinite(
                                slope_gt
                            )
                            else np.nan,

                        "slope_baseline":
                            float(slope_base)
                            if np.isfinite(
                                slope_base
                            )
                            else np.nan,

                        "slope_g13":
                            float(slope_g13)
                            if np.isfinite(
                                slope_g13
                            )
                            else np.nan,

                        "vrel_gt":
                            float(vrel_gt)
                            if np.isfinite(
                                vrel_gt
                            )
                            else np.nan,

                        "vrel_baseline":
                            float(vrel_base)
                            if np.isfinite(
                                vrel_base
                            )
                            else np.nan,

                        "vrel_g13":
                            float(vrel_g13)
                            if np.isfinite(
                                vrel_g13
                            )
                            else np.nan,

                        "gt_ttc_status":
                            status_gt,

                        "baseline_ttc_status":
                            status_base,

                        "g13_ttc_status":
                            status_g13,

                        "ttc_gt":
                            float(ttc_gt)
                            if np.isfinite(
                                ttc_gt
                            )
                            else np.nan,

                        "ttc_baseline":
                            float(ttc_base)
                            if np.isfinite(
                                ttc_base
                            )
                            else np.nan,

                        "ttc_g13":
                            float(ttc_g13)
                            if np.isfinite(
                                ttc_g13
                            )
                            else np.nan,

                        "gt_decision":
                            gt_decision,

                        "baseline_decision":
                            baseline_decision,

                        "g13_decision":
                            g13_decision,

                        "baseline_ttc_abs_error":
                            (
                                abs(
                                    float(ttc_base)
                                    -
                                    float(ttc_gt)
                                )
                                if
                                (
                                    np.isfinite(ttc_base)
                                    and
                                    np.isfinite(ttc_gt)
                                )
                                else np.nan
                            ),

                        "g13_ttc_abs_error":
                            (
                                abs(
                                    float(ttc_g13)
                                    -
                                    float(ttc_gt)
                                )
                                if
                                (
                                    np.isfinite(ttc_g13)
                                    and
                                    np.isfinite(ttc_gt)
                                )
                                else np.nan
                            ),
                    }
                )

    ttc_df = pd.DataFrame(
        rows
    )

    if ttc_df.empty:
        raise RuntimeError(
            "No TTC windows were created."
        )

    
    # Save only the primary ALL-TRACKS analysis.
    # Lateral sensitivity runs must use a separate output file.

    is_primary_all_tracks = (
        not use_lateral_gate
        and
        float(lateral_angle_deg)
        == float(MAIN_LATERAL_ANGLE_DEG)
    )

    if is_primary_all_tracks:

        ttc_df.to_csv(
            TTC_ROWS_PATH,
            index=False,
        )

        print(
            f"[SAVED PRIMARY ALL-TRACKS] "
            f"{TTC_ROWS_PATH} "
            f"| rows={len(ttc_df)}"
        )

        print(
            "Skipped because of "
            f"non-consecutive frames: {skipped_gap}"
        )

        print(
            "Filtered as laterally "
            f"non-relevant: {filtered_lateral}"
        )
        print("\n===== WINDOW GENERATION COUNTS =====")

        for window_size in WINDOWS:
            stats = window_stats[int(window_size)]

            created_rows = int((ttc_df["window_size"] == int(window_size)).sum())

            rejected = (stats["skipped_nonconsecutive"]+ stats["filtered_laterally"])

            print(f"\nW={window_size}")
            print(
        "Track groups too short:",
        stats["track_groups_too_short"],
    )
            print(
        "Candidate windows:",
        stats["candidate_windows"],
        )
            print(
        "Skipped due to frame gaps:",
        stats["skipped_nonconsecutive"],
    )
            print(
        "Filtered laterally:",
        stats["filtered_laterally"],
    )
            print(
        "Rows created:",
        created_rows,
    )
            print(
        "Accounting check:",
        stats["candidate_windows"],
        "==",
        rejected + created_rows,
    )


    return ttc_df



# ======================================================================
# BINARY CLASSIFICATION METRICS
# ======================================================================

def binary_classification_metrics(
    gt_ttc,
    pred_ttc,
    threshold_s,
):

    gt_ttc = np.asarray(
        gt_ttc,
        dtype=np.float64,
    )

    pred_ttc = np.asarray(
        pred_ttc,
        dtype=np.float64,
    )

    gt_valid = np.isfinite(
        gt_ttc
    )

    gt_eval = gt_ttc[
        gt_valid
    ]

    pred_eval = pred_ttc[
        gt_valid
    ]

    gt_risk = (
        gt_eval
        <=
        threshold_s
    )

    # Invalid predicted TTC means no predicted warning.
    pred_risk = (
        np.isfinite(
            pred_eval
        )
        &
        (
            pred_eval
            <=
            threshold_s
        )
    )

    tp = int(
        np.sum(
            gt_risk
            &
            pred_risk
        )
    )

    tn = int(
        np.sum(
            ~gt_risk
            &
            ~pred_risk
        )
    )

    fp = int(
        np.sum(
            ~gt_risk
            &
            pred_risk
        )
    )

    fn = int(
        np.sum(
            gt_risk
            &
            ~pred_risk
        )
    )

    precision = (
        tp
        /
        (
            tp + fp
        )
        if
        (
            tp + fp
        )
        else
        np.nan
    )

    recall = (
        tp
        /
        (
            tp + fn
        )
        if
        (
            tp + fn
        )
        else
        np.nan
    )

    if (
        np.isfinite(
            precision
        )
        and
        np.isfinite(
            recall
        )
        and
        (
            precision
            +
            recall
            >
            0
        )
    ):

        f1 = (
            2
            *
            precision
            *
            recall
            /
            (
                precision
                +
                recall
            )
        )

    else:
        f1 = np.nan

    accuracy = (
        (
            tp + tn
        )
        /
        len(gt_eval)
        if len(gt_eval)
        else np.nan
    )

    return {
        "Threshold_s":
            float(threshold_s),

        "N_GT_valid":
            int(len(gt_eval)),

        "N_GT_positive":
            int(
                gt_risk.sum()
            ),

        "TP":
            tp,

        "TN":
            tn,

        "FP":
            fp,

        "FN":
            fn,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1":
            f1,

        "Accuracy":
            accuracy,
    }


# ======================================================================
# MULTI-CLASS AVOIDANCE DECISION METRICS
# ======================================================================

DECISION_CLASSES = [
    "SAFE",
    "WARNING",
    "CRITICAL_AVOID",
]


def multiclass_decision_metrics(
    gt_decisions,
    pred_decisions,
    method_name,
):

    gt_decisions = np.asarray(
        gt_decisions,
        dtype=str,
    )

    pred_decisions = np.asarray(
        pred_decisions,
        dtype=str,
    )

    valid_gt = np.isin(
        gt_decisions,
        DECISION_CLASSES,
    )

    y_true = gt_decisions[
        valid_gt
    ]

    y_pred = pred_decisions[
        valid_gt
    ]

    if len(y_true) == 0:

        return {
            "Method":
                method_name,

            "N":
                0,

            "Decision_Accuracy":
                np.nan,

            "Macro_F1":
                np.nan,

            "SAFE_F1":
                np.nan,

            "WARNING_F1":
                np.nan,

            "CRITICAL_AVOID_F1":
                np.nan,

            "N_NO_VALID_TTC":
                int(
                    np.sum(
                        pred_decisions
                        ==
                        "NO_VALID_TTC"
                    )
                ),
        }

    class_f1 = {}

    for label in DECISION_CLASSES:

        tp = int(
            np.sum(
                (
                    y_true
                    ==
                    label
                )
                &
                (
                    y_pred
                    ==
                    label
                )
            )
        )

        fp = int(
            np.sum(
                (
                    y_true
                    !=
                    label
                )
                &
                (
                    y_pred
                    ==
                    label
                )
            )
        )

        fn = int(
            np.sum(
                (
                    y_true
                    ==
                    label
                )
                &
                (
                    y_pred
                    !=
                    label
                )
            )
        )

        denom = (
            2 * tp
            +
            fp
            +
            fn
        )

        class_f1[
            label
        ] = (
            2 * tp / denom
            if denom > 0
            else np.nan
        )

    finite_f1 = [
        x
        for x in class_f1.values()
        if np.isfinite(x)
    ]

    macro_f1 = (
        float(
            np.mean(
                finite_f1
            )
        )
        if finite_f1
        else np.nan
    )

    accuracy = float(
        np.mean(
            y_true
            ==
            y_pred
        )
    )

    return {
        "Method":
            method_name,

        "N":
            int(len(y_true)),

        "Decision_Accuracy":
            accuracy,

        "Macro_F1":
            macro_f1,

        "SAFE_F1":
            class_f1[
                "SAFE"
            ],

        "WARNING_F1":
            class_f1[
                "WARNING"
            ],

        "CRITICAL_AVOID_F1":
            class_f1[
                "CRITICAL_AVOID"
            ],

        "N_NO_VALID_TTC":
            int(
                np.sum(
                    pred_decisions
                    ==
                    "NO_VALID_TTC"
                )
            ),
    }


# ======================================================================
# SUMMARY OF TTC METRICS
# ======================================================================

def summarize_method(
    sub,
    ttc_col,
    error_col,
    status_col,
    decision_col,
    name,
):

    gt_ttc_arr = (
        sub["ttc_gt"]
        .to_numpy(
            dtype=np.float64
        )
    )

    pred_ttc_arr = (
        sub[ttc_col]
        .to_numpy(
            dtype=np.float64
        )
    )

    status_arr = (
        sub[status_col]
        .astype(str)
        .to_numpy()
    )

    gt_valid = np.isfinite(
        gt_ttc_arr
    )

    pred_valid = np.isfinite(
        pred_ttc_arr
    )

    pair_valid = (
        gt_valid
        &
        pred_valid
    )

    errors = (
        sub.loc[
            pair_valid,
            error_col,
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    gt_eval = gt_ttc_arr[
        pair_valid
    ]

    pred_eval = pred_ttc_arr[
        pair_valid
    ]

    result = {

        "Method":
            name,

        "N_all_windows":
            int(len(sub)),

        "N_GT_valid":
            int(
                gt_valid.sum()
            ),

        "N_pred_valid":
            int(
                pred_valid.sum()
            ),

        "N_pair_valid":
            int(
                pair_valid.sum()
            ),

        "GT_valid_rate":
            float(
                gt_valid.mean()
            )
            if len(sub)
            else np.nan,

        "Pred_valid_rate":
            float(
                pred_valid.mean()
            )
            if len(sub)
            else np.nan,

        "Pair_valid_rate":
            float(
                pair_valid.mean()
            )
            if len(sub)
            else np.nan,

        "N_non_closing":
            int(
                np.sum(
                    status_arr
                    ==
                    "non_closing"
                )
            ),

        "N_unstable_closing_speed":
            int(
                np.sum(
                    status_arr
                    ==
                    "unstable_closing_speed"
                )
            ),

        "N_invalid":
            int(
                np.sum(
                    ~np.isin(
                        status_arr,
                        [
                            "valid",
                            "non_closing",
                            "unstable_closing_speed",
                        ],
                    )
                )
            ),

        "TTC_MAE_s":
            np.nan,

        "TTC_RMSE_s":
            np.nan,

        "TTC_MedianAE_s":
            np.nan,

        "TTC_MeanError_s":
            np.nan,

        "TTC_Within_0.5s_pct":
            np.nan,

        "TTC_Within_1.0s_pct":
            np.nan,

        "Critical_N_GT_TTC_le_3s":
            0,

        "Critical_MAE_le_3s":
            np.nan,

        "Critical_RMSE_le_3s":
            np.nan,

        "Critical_N_pair_le_3s":
            0,

        "Critical_N_GT_TTC_le_1.5s":
            0,

        "Critical_MAE_le_1.5s":
            np.nan,

        "Critical_RMSE_le_1.5s":
            np.nan,

        "Critical_N_pair_le_1.5s":
            0,

        "Critical_N_GT_TTC_le_1.0s":
            0,

        "Critical_MAE_le_1.0s":
            np.nan,

        "Critical_RMSE_le_1.0s":
            np.nan,

        "Critical_N_pair_le_1.0s":
            0,
    }

    if len(errors):

        abs_errors = np.abs(
            errors
        )

        result[
            "TTC_MAE_s"
        ] = float(
            np.mean(
                abs_errors
            )
        )

        result[
            "TTC_RMSE_s"
        ] = float(
            np.sqrt(
                np.mean(
                    errors ** 2
                )
            )
        )

        result[
            "TTC_MedianAE_s"
        ] = float(
            np.median(
                abs_errors
            )
        )

        result[
            "TTC_MeanError_s"
        ] = float(
            np.mean(
                pred_eval
                -
                gt_eval
            )
        )

        result[
            "TTC_Within_0.5s_pct"
        ] = float(
            np.mean(
                abs_errors
                <=
                0.5
            )
            *
            100.0
        )

        result[
            "TTC_Within_1.0s_pct"
        ] = float(
            np.mean(
                abs_errors
                <=
                1.0
            )
            *
            100.0
        )

        thresholds = [
            (
                3.0,
                "3s",
            ),
            (
                1.5,
                "1.5s",
            ),
            (
                1.0,
                "1.0s",
            ),
        ]

        for threshold, suffix in thresholds:

            gt_critical = (
                gt_eval
                <=
                threshold
            )

            crit_errors = (
                errors[
                    gt_critical
                ]
            )

            result[
                f"Critical_N_GT_TTC_le_{suffix}"
            ] = int(
                np.sum(
                    gt_ttc_arr[
                        gt_valid
                    ]
                    <=
                    threshold
                )
            )

            result[
                f"Critical_N_pair_le_{suffix}"
            ] = int(
                len(
                    crit_errors
                )
            )

            if len(
                crit_errors
            ):

                result[
                    f"Critical_MAE_le_{suffix}"
                ] = float(
                    np.mean(
                        np.abs(
                            crit_errors
                        )
                    )
                )

                result[
                    f"Critical_RMSE_le_{suffix}"
                ] = float(
                    np.sqrt(
                        np.mean(
                            crit_errors
                            ** 2
                        )
                    )
                )

    return result


# ======================================================================
# BUILD TTC SUMMARY
# ======================================================================

def build_summary(
    ttc_df,
    split=None,
):

    work = ttc_df.copy()

    if split is not None:

        work = work[
            work[
                "evaluation_split"
            ]
            ==
            split
        ].copy()

    rows = []

    for window_size in WINDOWS:

        sub = work[
            work[
                "window_size"
            ]
            ==
            window_size
        ].copy()

        if sub.empty:
            continue

        methods = [

            (
                "Baseline_UniDepth",
                "ttc_baseline",
                "baseline_ttc_abs_error",
                "baseline_ttc_status",
                "baseline_decision",
            ),

            (
                "G13",
                "ttc_g13",
                "g13_ttc_abs_error",
                "g13_ttc_status",
                "g13_decision",
            ),
        ]

        for (
            method,
            ttc_col,
            error_col,
            status_col,
            decision_col,
        ) in methods:

            row = summarize_method(
                sub,
                ttc_col,
                error_col,
                status_col,
                decision_col,
                method,
            )

            row[
                "Window"
            ] = int(
                window_size
            )

            row[
                "Frame_Span_s"
            ] = float(
                (
                    window_size
                    -
                    1
                )
                *
                FRAME_DT
            )

            row[
                "Lateral_Angle_deg"
            ] = float(
                MAIN_LATERAL_ANGLE_DEG
            )

            row[
                "Min_Closing_Speed_mps"
            ] = float(
                MAIN_MIN_CLOSING_SPEED_MPS
            )

            row[
                "Split"
            ] = (
                split
                if split is not None
                else "all"
            )

            rows.append(
                row
            )

    summary = pd.DataFrame(
        rows
    )

    if summary.empty:
        return summary

    summary = summary[
        [
            "Window",
            "Frame_Span_s",
        ]
        +
        [
            c
            for c in summary.columns
            if c
            not in
            {
                "Window",
                "Frame_Span_s",
            }
        ]
    ]

    if (
        split is None
    ):

        summary.to_csv(
            TTC_SUMMARY_PATH,
            index=False,
        )

        print(
            f"[SAVED] {TTC_SUMMARY_PATH}"
        )

    return summary


# ======================================================================
# VALIDATION WINDOW DECISION TABLE
# ======================================================================

def build_window_selection_table(
    ttc_df,
):

    dev = ttc_df[
        ttc_df[
            "evaluation_split"
        ]
        ==
        "development"
    ].copy()

    rows = []

    for window_size in WINDOWS:

        sub = dev[
            dev[
                "window_size"
            ]
            ==
            window_size
        ]

        if sub.empty:
            continue

        for method, ttc_col in [
            (
                "Baseline_UniDepth",
                "ttc_baseline",
            ),
            (
                "G13",
                "ttc_g13",
            ),
        ]:

            pred_ttc = (
                sub[
                    ttc_col
                ]
                .to_numpy(
                    dtype=float
                )
            )

            gt_ttc = (
                sub[
                    "ttc_gt"
                ]
                .to_numpy(
                    dtype=float
                )
            )

            # Binary F1 at 1.5 s.
            m15 = (
                binary_classification_metrics(
                    gt_ttc,
                    pred_ttc,
                    1.5,
                )
            )

            # Binary F1 at 3.0 s.
            m30 = (
                binary_classification_metrics(
                    gt_ttc,
                    pred_ttc,
                    3.0,
                )
            )

            if method == "Baseline_UniDepth":

                decision_values = (
                    sub[
                        "baseline_decision"
                    ]
                    .astype(str)
                    .to_numpy()
                )

            else:

                decision_values = (
                    sub[
                        "g13_decision"
                    ]
                    .astype(str)
                    .to_numpy()
                )

            gt_decisions = (
                sub[
                    "gt_decision"
                ]
                .astype(str)
                .to_numpy()
            )

            dm = (
                multiclass_decision_metrics(
                    gt_decisions,
                    decision_values,
                    method,
                )
            )

            finite_errors = (
                sub[
                    (
                        "g13_ttc_abs_error"
                        if method == "G13"
                        else "baseline_ttc_abs_error"
                    )
                ]
                .to_numpy(
                    dtype=float
                )
            )

            rows.append(
                {
                    "Method":
                        method,

                    "Window":
                        int(window_size),

                    "Frame_Span_s":
                        float(
                            (
                                window_size
                                -
                                1
                            )
                            *
                            FRAME_DT
                        ),

                    "Risk_F1_1.5s":
                        m15["F1"],

                    "Risk_Precision_1.5s":
                        m15[
                            "Precision"
                        ],

                    "Risk_Recall_1.5s":
                        m15[
                            "Recall"
                        ],

                    "Risk_F1_3.0s":
                        m30["F1"],

                    "Risk_Precision_3.0s":
                        m30[
                            "Precision"
                        ],

                    "Risk_Recall_3.0s":
                        m30[
                            "Recall"
                        ],

                    "Decision_Macro_F1":
                        dm[
                            "Macro_F1"
                        ],

                    "Decision_Accuracy":
                        dm[
                            "Decision_Accuracy"
                        ],

                    #"TTC_MedianAE_s":
                        #safe_nanmean(
                         #   finite_errors
                        #),
                        
                    "TTC_MedianAE_s": (
                        float(np.nanmedian(finite_errors[np.isfinite(finite_errors)]))
                        if np.isfinite(finite_errors).any()
                        else np.nan
                        ),


                    "N_pair_valid":
                        int(np.sum(np.isfinite(pred_ttc) & np.isfinite(gt_ttc))),
                }
            )

    table = pd.DataFrame(
        rows
    )

    return table


# ======================================================================
# SELECT COMMON WINDOW
# ======================================================================

def select_best_window(
    selection_df,
):

    g13 = selection_df[
        selection_df[
            "Method"
        ]
        ==
        "G13"
    ].copy()

    if g13.empty:
        raise RuntimeError(
            "No G13 development results."
        )

    # Primary selection criterion:
    #
    #   3-state avoidance decision Macro-F1
    #
    # because the research goal includes
    # TTC -> Risk -> Avoidance Decision.
    #
    # Tie-breakers:
    #   1) binary F1 at 1.5 s
    #   2) TTC median error
    #   3) smaller window
    #

    g13 = g13[
        np.isfinite(
            g13[
                "Decision_Macro_F1"
            ]
        )
    ].copy()

    if not g13.empty:

        g13 = g13.sort_values(
            [
                "Decision_Macro_F1",
                "Risk_F1_1.5s",
                "TTC_MedianAE_s",
                "Window",
            ],
            ascending=[
                False,
                False,
                True,
                True,
            ],
        )

        return int(
            g13.iloc[0][
                "Window"
            ]
        )

    # Fallback:
    # binary 3-second risk F1.
    g13 = selection_df[
        selection_df[
            "Method"
        ]
        ==
        "G13"
    ].copy()

    g13 = g13[
        np.isfinite(
            g13[
                "Risk_F1_3.0s"
            ]
        )
    ]

    if g13.empty:
        raise RuntimeError(
            "Unable to select temporal window."
        )

    g13 = g13.sort_values(
        [
            "Risk_F1_3.0s",
            "Risk_F1_1.5s",
            "Window",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    )

    return int(
        g13.iloc[0][
            "Window"
        ]
    )


# ======================================================================
# DEPTH METRICS
# ======================================================================

def depth_metric_summary(
    pred_df,
    split=None,
):

    d = pred_df.copy()

    if split is not None:

        d = d[
            d[
                "evaluation_split"
            ]
            ==
            split
        ].copy()

    rows = []

    gt = d[
        "gt_z"
    ].to_numpy(
        dtype=float
    )

    for method, col in [
        (
            "Baseline_UniDepth",
            "baseline_z",
        ),
        (
            "G13",
            "g13_z",
        ),
    ]:

        pred = d[
            col
        ].to_numpy(
            dtype=float
        )

        valid = (
            np.isfinite(gt)
            &
            np.isfinite(pred)
            &
            (gt > 0)
            &
            (pred > 0)
        )

        if not np.any(valid):

            rows.append(
                {
                    "Split":
                        split or "all",

                    "Method":
                        method,

                    "N":
                        0,

                    "MAE_m":
                        np.nan,

                    "MRE":
                        np.nan,

                    "RMSE_m":
                        np.nan,

                    "RMSLE":
                        np.nan,
                }
            )

            continue

        e = (
            pred[valid]
            -
            gt[valid]
        )

        ae = np.abs(e)

        mre = (
            ae
            /
            gt[valid]
        )

        rmsle = np.sqrt(
            np.mean(
                (
                    np.log1p(
                        pred[valid]
                    )
                    -
                    np.log1p(
                        gt[valid]
                    )
                )
                ** 2
            )
        )

        rows.append(
            {
                "Split":
                    split or "all",

                "Method":
                    method,

                "N":
                    int(
                        valid.sum()
                    ),

                "MAE_m":
                    float(
                        np.mean(
                            ae
                        )
                    ),

                "MRE":
                    float(
                        np.mean(
                            mre
                        )
                    ),

                "RMSE_m":
                    float(
                        np.sqrt(
                            np.mean(
                                e ** 2
                            )
                        )
                    ),

                "RMSLE":
                    float(
                        rmsle
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# CLASSIFICATION TABLE
# ======================================================================

def build_risk_classification_table(
    ttc_df,
    window_size,
    split,
):

    sub = ttc_df[
        (
            ttc_df[
                "window_size"
            ]
            ==
            int(window_size)
        )
        &
        (
            ttc_df[
                "evaluation_split"
            ]
            ==
            split
        )
    ].copy()

    rows = []

    methods = [
        (
            "Baseline_UniDepth",
            "ttc_baseline",
        ),
        (
            "G13",
            "ttc_g13",
        ),
    ]

    for method, col in methods:

        pred = (
            sub[
                col
            ]
            .to_numpy(
                dtype=float
            )
        )

        gt = (
            sub[
                "ttc_gt"
            ]
            .to_numpy(
                dtype=float
            )
        )

        for threshold in RISK_THRESHOLDS:

            m = (
                binary_classification_metrics(
                    gt,
                    pred,
                    threshold,
                )
            )

            rows.append(
                {
                    "Method":
                        method,

                    "Window":
                        int(window_size),

                    "Split":
                        split,

                    **m,

                    "Coverage_pct":
                        float(
                            np.mean(
                                np.isfinite(pred)
                            )
                            *
                            100.0
                        )
                        if len(pred)
                        else np.nan,

                    "Min_Closing_Speed_mps":
                        float(
                            MAIN_MIN_CLOSING_SPEED_MPS
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# AVOIDANCE DECISION TABLE
# ======================================================================

def build_avoidance_decision_table(
    ttc_df,
    window_size,
    split,
):

    sub = ttc_df[
        (
            ttc_df[
                "window_size"
            ]
            ==
            int(window_size)
        )
        &
        (
            ttc_df[
                "evaluation_split"
            ]
            ==
            split
        )
    ].copy()

    rows = []

    for method, col in [
        (
            "Baseline_UniDepth",
            "baseline_decision",
        ),
        (
            "G13",
            "g13_decision",
        ),
    ]:

        dm = (
            multiclass_decision_metrics(
                sub[
                    "gt_decision"
                ]
                .astype(str)
                .to_numpy(),

                sub[
                    col
                ]
                .astype(str)
                .to_numpy(),

                method,
            )
        )

        rows.append(
            {
                "Window":
                    int(window_size),

                "Split":
                    split,

                **dm,
            }
        )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# DECISION CONFUSION TABLE
# ======================================================================

def build_decision_confusion_table(
    ttc_df,
    window_size,
    split,
):

    sub = ttc_df[
        (
            ttc_df[
                "window_size"
            ]
            ==
            int(window_size)
        )
        &
        (
            ttc_df[
                "evaluation_split"
            ]
            ==
            split
        )
    ].copy()

    tables = []

    for method, col in [
        (
            "Baseline_UniDepth",
            "baseline_decision",
        ),
        (
            "G13",
            "g13_decision",
        ),
    ]:

        valid = np.isin(
            sub[
                "gt_decision"
            ].astype(str),
            DECISION_CLASSES,
        )

        gt = (
            sub.loc[
                valid,
                "gt_decision",
            ]
            .astype(str)
        )

        pred = (
            sub.loc[
                valid,
                col,
            ]
            .astype(str)
        )

        confusion = pd.crosstab(
            gt,
            pred,
            rownames=[
                "GT_Decision"
            ],
            colnames=[
                "Predicted_Decision"
            ],
            dropna=False,
        ).reset_index()

        confusion.insert(
            0,
            "Method",
            method,
        )

        tables.append(
            confusion
        )

    if not tables:
        return pd.DataFrame()

    return pd.concat(
        tables,
        ignore_index=True,
    )


# ======================================================================
# EPSILON SENSITIVITY
# ======================================================================

def sensitivity_epsilon(
    ttc_df,
    window_size,
    split,
):

    rows = []

    sub = ttc_df[
        (
            ttc_df[
                "window_size"
            ]
            ==
            int(window_size)
        )
        &
        (
            ttc_df[
                "evaluation_split"
            ]
            ==
            split
        )
    ].copy()

    gt = (
        sub[
            "ttc_gt"
        ].to_numpy(
            dtype=float
        )
    )

    for epsilon in (
        CLOSING_SPEED_SENSITIVITY_MPS
    ):

        for method, vcol, zcol in [
            (
                "Baseline_UniDepth",
                "vrel_baseline",
                "baseline_z_current",
            ),
            (
                "G13",
                "vrel_g13",
                "g13_z_current",
            ),
        ]:

            v = (
                sub[
                    vcol
                ].to_numpy(
                    dtype=float
                )
            )

            z = (
                sub[
                    zcol
                ].to_numpy(
                    dtype=float
                )
            )

            with np.errstate(
                divide="ignore",
                invalid="ignore",
            ):

                pred = (
                    z
                    /
                    v
                )

            invalid = (
                ~np.isfinite(v)
                |
                (v < epsilon)
                |
                ~np.isfinite(pred)
                |
                (pred <= 0)
            )

            pred[
                invalid
            ] = np.nan

            valid = (
                np.isfinite(gt)
                &
                np.isfinite(pred)
            )

            if np.any(valid):

                errors = (
                    pred[valid]
                    -
                    gt[valid]
                )

                mae = float(
                    np.mean(
                        np.abs(
                            errors
                        )
                    )
                )

                rmse = float(
                    np.sqrt(
                        np.mean(
                            errors ** 2
                        )
                    )
                )

            else:

                mae = np.nan
                rmse = np.nan

            rows.append(
                {
                    "Split":
                        split,

                    "Window":
                        int(window_size),

                    "Epsilon_mps":
                        float(epsilon),

                    "Method":
                        method,

                    "N_pair_valid":
                        int(
                            valid.sum()
                        ),

                    "Pair_valid_rate":
                        float(
                            valid.mean()
                        )
                        if len(valid)
                        else np.nan,

                    "TTC_MAE_s":
                        mae,

                    "TTC_RMSE_s":
                        rmse,
                }
            )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# LATERAL SENSITIVITY
# ======================================================================

def lateral_sensitivity(
    pred_df,
    window_size,
    split,
):

    rows = []

    # This is recomputed because lateral relevance depends on
    # all X/Z frames in each temporal window.

    for angle in (
        LATERAL_SENSITIVITY_DEG
    ):

        temp = build_ttc_rows(
            pred_df,
            lateral_angle_deg=angle,
            use_lateral_gate=True,
        )

        temp = temp[
            temp[
                "evaluation_split"
            ]
            ==
            split
        ].copy()

        temp = temp[
            temp[
                "window_size"
            ]
            ==
            int(window_size)
        ].copy()

        for method, col in [
            (
                "Baseline_UniDepth",
                "ttc_baseline",
            ),
            (
                "G13",
                "ttc_g13",
            ),
        ]:

            gt = (
                temp[
                    "ttc_gt"
                ].to_numpy(
                    dtype=float
                )
            )

            pred = (
                temp[
                    col
                ].to_numpy(
                    dtype=float
                )
            )

            valid = (
                np.isfinite(gt)
                &
                np.isfinite(pred)
            )

            if np.any(valid):

                err = (
                    pred[valid]
                    -
                    gt[valid]
                )

                mae = float(
                    np.mean(
                        np.abs(
                            err
                        )
                    )
                )

            else:

                mae = np.nan

            rows.append(
                {
                    "Split":
                        split,

                    "Window":
                        int(window_size),

                    "Lateral_Angle_deg":
                        float(angle),

                    "Method":
                        method,

                    "N_total":
                        int(
                            len(temp)
                        ),

                    "N_pair_valid":
                        int(
                            valid.sum()
                        ),

                    "Pair_valid_rate":
                        float(
                            valid.mean()
                        )
                        if len(valid)
                        else np.nan,

                    "TTC_MAE_s":
                        mae,
                }
            )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# DEPTH PLOTS
# ======================================================================

def make_depth_plots(
    pred_df,
):

    test = pred_df[
        pred_df[
            "evaluation_split"
        ]
        ==
        "test"
    ].copy()

    for method, col in [
        (
            "Baseline_UniDepth",
            "baseline_z",
        ),
        (
            "G13",
            "g13_z",
        ),
    ]:

        valid = (
            np.isfinite(
                test[
                    "gt_z"
                ]
            )
            &
            np.isfinite(
                test[col]
            )
            &
            (
                test[
                    "gt_z"
                ]
                >
                0
            )
            &
            (
                test[col]
                >
                0
            )
        )

        x = (
            test.loc[
                valid,
                "gt_z",
            ]
            .to_numpy(
                dtype=float
            )
        )

        y = (
            test.loc[
                valid,
                col,
            ]
            .to_numpy(
                dtype=float
            )
        )

        if len(x) == 0:
            continue

        lim = max(
            float(
                np.max(x)
            ),
            float(
                np.max(y)
            ),
        )

        fig, ax = plt.subplots(
            figsize=(
                7,
                6,
            )
        )

        ax.scatter(
            x,
            y,
            s=7,
            alpha=0.35,
        )

        ax.plot(
            [
                0,
                lim,
            ],
            [
                0,
                lim,
            ],
            linestyle="--",
        )

        ax.set_xlabel(
            "Ground-truth Z (m)"
        )

        ax.set_ylabel(
            f"{method} Z (m)"
        )

        ax.set_title(
            f"Depth: {method} vs GT "
            "(held-out test)"
        )

        ax.grid(
            True,
            alpha=0.2,
        )

        fig.tight_layout()

        filename = (
            "08_depth_scatter_"
            +
            method.lower().replace(
                "_",
                "-",
            )
            +
            ".png"
        )

        fig.savefig(
            FIG_DIR / filename,
            dpi=200,
        )

        plt.close(fig)


# ======================================================================
# TTC PLOTS
# ======================================================================

def make_ttc_scatter_plots(
    ttc_df,
    final_window,
):

    test = ttc_df[
        (
            ttc_df[
                "window_size"
            ]
            ==
            int(final_window)
        )
        &
        (
            ttc_df[
                "evaluation_split"
            ]
            ==
            "test"
        )
    ].copy()

    for method, col in [
        (
            "Baseline_UniDepth",
            "ttc_baseline",
        ),
        (
            "G13",
            "ttc_g13",
        ),
    ]:

        valid = (
            np.isfinite(
                test["ttc_gt"]
            )
            &
            np.isfinite(
                test[col]
            )
            &
            (
                test["ttc_gt"]
                >
                0
            )
            &
            (
                test[col]
                >
                0
            )
        )

        x = (
            test.loc[
                valid,
                "ttc_gt",
            ]
            .to_numpy(
                dtype=float
            )
        )

        y = (
            test.loc[
                valid,
                col,
            ]
            .to_numpy(
                dtype=float
            )
        )

        if len(x) == 0:
            continue

        all_vals = np.concatenate(
            [
                x,
                y,
            ]
        )

        if len(all_vals) > 10:

            xmax = float(
                np.quantile(
                    all_vals,
                    0.99,
                )
            )

        else:

            xmax = float(
                np.max(
                    all_vals
                )
            )

        xmax = max(
            xmax,
            3.0,
        )

        fig, ax = plt.subplots(
            figsize=(
                7,
                6,
            )
        )

        ax.scatter(
            x,
            y,
            s=7,
            alpha=0.30,
        )

        ax.plot(
            [
                0,
                xmax,
            ],
            [
                0,
                xmax,
            ],
            linestyle="--",
        )

        ax.axvline(
            1.5,
            linestyle=":",
            alpha=0.6,
        )

        ax.axvline(
            3.0,
            linestyle=":",
            alpha=0.6,
        )

        ax.set_xlim(
            0,
            xmax,
        )

        ax.set_ylim(
            0,
            xmax,
        )

        ax.set_xlabel(
            "Ground-truth TTC (s)"
        )

        ax.set_ylabel(
            f"{method} TTC (s)"
        )

        ax.set_title(
            f"TTC: {method} vs GT "
            f"(test, W={final_window})"
        )

        ax.grid(
            True,
            alpha=0.2,
        )

        fig.tight_layout()

        filename = (
            "07_ttc_scatter_"
            +
            method.lower().replace(
                "_",
                "-",
            )
            +
            ".png"
        )

        fig.savefig(
            FIG_DIR / filename,
            dpi=200,
        )

        plt.close(fig)


# ======================================================================
# MAIN SUMMARY PLOTS
# ======================================================================

def make_main_plots(
    all_summary,
    classification,
    epsilon_df,
    lateral_df,
):

    if not all_summary.empty:

        fig, ax = plt.subplots(
            figsize=(
                9,
                5.5,
            )
        )

        for method in [
            "Baseline_UniDepth",
            "G13",
        ]:

            d = (
                all_summary[
                    all_summary[
                        "Method"
                    ]
                    ==
                    method
                ]
                .sort_values(
                    "Window"
                )
            )

            ax.plot(
                d["Window"],
                d["TTC_MAE_s"],
                marker="o",
                label=method,
            )

        ax.set_xlabel(
            "Temporal window (frames)"
        )

        ax.set_ylabel(
            "TTC MAE (s)"
        )

        ax.set_title(
            "TTC MAE vs temporal window"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIG_DIR
            /
            "01_ttc_mae_vs_window.png",
            dpi=200,
        )

        plt.close(fig)


        fig, ax = plt.subplots(
            figsize=(
                9,
                5.5,
            )
        )

        for method in [
            "Baseline_UniDepth",
            "G13",
        ]:

            d = (
                all_summary[
                    all_summary[
                        "Method"
                    ]
                    ==
                    method
                ]
                .sort_values(
                    "Window"
                )
            )

            ax.plot(
                d["Window"],
                d["TTC_RMSE_s"],
                marker="o",
                label=method,
            )

        ax.set_xlabel(
            "Temporal window (frames)"
        )

        ax.set_ylabel(
            "TTC RMSE (s)"
        )

        ax.set_title(
            "TTC RMSE vs temporal window"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIG_DIR
            /
            "02_ttc_rmse_vs_window.png",
            dpi=200,
        )

        plt.close(fig)


    if not classification.empty:

        pivot = (
            classification[
                classification[
                    "Threshold_s"
                ]
                .isin(
                    RISK_THRESHOLDS
                )
            ]
            .pivot_table(
                index="Threshold_s",
                columns="Method",
                values="F1",
                aggfunc="first",
            )
        )

        if not pivot.empty:

            ax = pivot.plot(
                kind="bar",
                figsize=(
                    9,
                    5.5,
                ),
                rot=0,
            )

            ax.set_xlabel(
                "TTC risk threshold (s)"
            )

            ax.set_ylabel(
                "F1-score"
            )

            ax.set_title(
                "Collision-risk classification F1"
            )

            ax.grid(
                True,
                axis="y",
                alpha=0.25,
            )

            fig = (
                ax
                .get_figure()
            )

            fig.tight_layout()

            fig.savefig(
                FIG_DIR
                /
                "03_risk_f1_vs_threshold.png",
                dpi=200,
            )

            plt.close(fig)


    if not epsilon_df.empty:

        fig, ax = plt.subplots(
            figsize=(
                9,
                5.5,
            )
        )

        for method in [
            "Baseline_UniDepth",
            "G13",
        ]:

            d = (
                epsilon_df[
                    epsilon_df[
                        "Method"
                    ]
                    ==
                    method
                ]
                .sort_values(
                    "Epsilon_mps"
                )
            )

            ax.plot(
                d["Epsilon_mps"],
                d["TTC_MAE_s"],
                marker="o",
                label=method,
            )

        ax.set_xlabel(
            "Minimum predicted V_rel ε (m/s)"
        )

        ax.set_ylabel(
            "TTC MAE (s)"
        )

        ax.set_title(
            "Sensitivity to TTC numerical-stability threshold"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIG_DIR
            /
            "04_epsilon_sensitivity.png",
            dpi=200,
        )

        plt.close(fig)


    if not lateral_df.empty:

        fig, ax = plt.subplots(
            figsize=(
                9,
                5.5,
            )
        )

        for method in [
            "Baseline_UniDepth",
            "G13",
        ]:

            d = (
                lateral_df[
                    lateral_df[
                        "Method"
                    ]
                    ==
                    method
                ]
                .sort_values(
                    "Lateral_Angle_deg"
                )
            )

            ax.plot(
                d[
                    "Lateral_Angle_deg"
                ],
                d[
                    "TTC_MAE_s"
                ],
                marker="o",
                label=method,
            )

        ax.set_xlabel(
            "Lateral relevance threshold (degrees)"
        )

        ax.set_ylabel(
            "TTC MAE (s)"
        )

        ax.set_title(
            "Sensitivity to collision-relevance cone"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            FIG_DIR
            /
            "05_lateral_sensitivity.png",
            dpi=200,
        )

        plt.close(fig)


# ======================================================================
# LATERAL EXAMPLE IMAGE
# ======================================================================

def make_lateral_example_image(
    pred_df,
):

    for (
        seq,
        frame,
    ), group in (
        pred_df
        .groupby(
            [
                "sequence",
                "frame",
            ],
            sort=True,
        )
    ):

        if len(group) < 2:
            continue

        z = np.maximum(
            group[
                "gt_z"
            ].to_numpy(
                dtype=float
            ),
            1e-6,
        )

        x = np.abs(
            group[
                "gt_x"
            ].to_numpy(
                dtype=float
            )
        )

        angle = np.degrees(
            np.arctan2(
                x,
                z,
            )
        )

        has_keep = np.any(
            angle
            <=
            MAIN_LATERAL_ANGLE_DEG
        )

        has_exclude = np.any(
            angle
            >
            MAIN_LATERAL_ANGLE_DEG
        )

        if not (
            has_keep
            and
            has_exclude
        ):
            continue

        image_path = (
            resolve_image_path(
                int(seq),
                int(frame),
            )
        )

        img = cv2.imread(
            str(image_path)
        )

        if img is None:
            continue

        for (
            (_, r),
            a,
        ) in zip(
            group.iterrows(),
            angle,
        ):

            x1, y1, x2, y2 = (
                map(
                    int,
                    [
                        r["bbox_x1"],
                        r["bbox_y1"],
                        r["bbox_x2"],
                        r["bbox_y2"],
                    ],
                )
            )

            keep = (
                a
                <=
                MAIN_LATERAL_ANGLE_DEG
            )

            label = (
                f"{a:.1f} deg | "
                +
                (
                    "KEEP"
                    if keep
                    else
                    "EXCLUDE"
                )
            )

            # OpenCV visualization colours are intentional here.
            color = (
                (0, 255, 0)
                if keep
                else
                (0, 0, 255)
            )

            cv2.rectangle(
                img,
                (
                    x1,
                    y1,
                ),
                (
                    x2,
                    y2,
                ),
                color,
                2,
            )

            cv2.putText(
                img,
                label,
                (
                    x1,
                    max(
                        20,
                        y1 - 5,
                    ),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        out = (
            FIG_DIR
            /
            "06_lateral_relevance_example.png"
        )

        cv2.imwrite(
            str(out),
            img,
        )

        return out

    return None


# ======================================================================
# EXCEL EXPORT
# ======================================================================

def export_excel(
    pred_df,
    ttc_df,
    all_summary,
    dev_summary,
    test_summary,
    selection_df,
    classification,
    decision_summary,
    decision_confusion,
    epsilon_df,
    lateral_df,
    seq_summary,
    depth_summary,
    final_window,
):

    with pd.ExcelWriter(
        EXCEL_PATH,
        engine="openpyxl",
    ) as writer:

        pred_df.to_excel(
            writer,
            index=False,
            sheet_name="Depth_Frame",
        )

        depth_summary.to_excel(
            writer,
            index=False,
            sheet_name="Depth_Summary",
        )

        ttc_df.to_excel(
            writer,
            index=False,
            sheet_name="TTC_All_Windows",
        )

        all_summary.to_excel(
            writer,
            index=False,
            sheet_name="TTC_Summary_All",
        )

        dev_summary.to_excel(
            writer,
            index=False,
            sheet_name="TTC_Development",
        )

        test_summary.to_excel(
            writer,
            index=False,
            sheet_name="TTC_Test_All_Windows",
        )

        selection_df.to_excel(
            writer,
            index=False,
            sheet_name="Window_Selection",
        )

        classification.to_excel(
            writer,
            index=False,
            sheet_name="Risk_Classification",
        )

        decision_summary.to_excel(
            writer,
            index=False,
            sheet_name="Avoidance_Decision",
        )

        decision_confusion.to_excel(
            writer,
            index=False,
            sheet_name="Decision_Confusion",
        )

        epsilon_df.to_excel(
            writer,
            index=False,
            sheet_name="Sensitivity_Epsilon",
        )

        lateral_df.to_excel(
            writer,
            index=False,
            sheet_name="Sensitivity_Lateral",
        )

        seq_summary.to_excel(
            writer,
            index=False,
            sheet_name="Sequence_Summary",
        )

        settings = pd.DataFrame(
            [
                {
                    "Selected_Window":
                        int(final_window),

                    "Selected_Span_s":
                        float(
                            (
                                final_window
                                -
                                1
                            )
                            *
                            FRAME_DT
                        ),

                    "Development_Sequences":
                        str(
                            sorted(
                                DEVELOPMENT_SEQUENCES
                            )
                        ),

                    "Test_Sequences":
                        str(
                            sorted(
                                TEST_SEQUENCES
                            )
                        ),

                    "FPS":
                        float(FPS),

                    "FRAME_DT_s":
                        float(FRAME_DT),

                    "Main_Lateral_Angle_deg":
                        float(
                            MAIN_LATERAL_ANGLE_DEG
                        ),

                    "Main_Epsilon_mps":
                        float(
                            MAIN_MIN_CLOSING_SPEED_MPS
                        ),

                    "Primary_Risk_Threshold_s":
                        float(
                            PRIMARY_RISK_THRESHOLD_S
                        ),

                    "Warning_Threshold_s":
                        float(
                            DECISION_WARNING_THRESHOLD_S
                        ),

                    "Critical_Avoid_Threshold_s":
                        float(
                            DECISION_CRITICAL_THRESHOLD_S
                        ),

                    "G13_Checkpoint":
                        str(
                            G13_CHECKPOINT
                        ),
                }
            ]
        )

        settings.to_excel(
            writer,
            index=False,
            sheet_name="Experiment_Settings",
        )

    wb = load_workbook(
        EXCEL_PATH
    )

    for ws in wb.worksheets:

        ws.freeze_panes = "A2"

        if ws.max_row >= 1:
            ws.auto_filter.ref = ws.dimensions

        for cell in ws[1]:

            cell.font = Font(
                bold=True
            )

            cell.alignment = Alignment(
                horizontal="center"
            )

        for col in ws.columns:

            values = [
                (
                    len(
                        str(
                            c.value
                        )
                    )
                    if c.value is not None
                    else 0
                )
                for c in col
            ]

            max_len = min(
                max(
                    values,
                    default=0,
                )
                + 2,
                40,
            )

            ws.column_dimensions[
                get_column_letter(
                    col[0].column
                )
            ].width = max_len

    wb.save(
        EXCEL_PATH
    )

    print(
        f"[SAVED] {EXCEL_PATH}"
    )


# ======================================================================
# SEQUENCE SUMMARY
# ======================================================================

def build_sequence_summary(
    ttc_df,
):

    rows = []

    for (
        sequence,
        window_size,
    ), sub in (
        ttc_df
        .groupby(
            [
                "sequence",
                "window_size",
            ]
        )
    ):

        rows.append(
            {
                "sequence":
                    int(sequence),

                "split":
                    str(
                        sub[
                            "evaluation_split"
                        ].iloc[0]
                    ),

                "window":
                    int(window_size),

                "rows":
                    int(
                        len(sub)
                    ),

                "gt_ttc_valid":
                    int(
                        np.isfinite(
                            sub[
                                "ttc_gt"
                            ]
                        ).sum()
                    ),

                "baseline_ttc_valid":
                    int(
                        np.isfinite(
                            sub[
                                "ttc_baseline"
                            ]
                        ).sum()
                    ),

                "g13_ttc_valid":
                    int(
                        np.isfinite(
                            sub[
                                "ttc_g13"
                            ]
                        ).sum()
                    ),

                "baseline_mae":
                    safe_nanmean(
                        sub[
                            "baseline_ttc_abs_error"
                        ]
                    ),

                "g13_mae":
                    safe_nanmean(
                        sub[
                            "g13_ttc_abs_error"
                        ]
                    ),
            }
        )

    out = pd.DataFrame(
        rows
    )

    out.to_csv(
        SEQUENCE_SUMMARY_PATH,
        index=False,
    )

    print(
        f"[SAVED] {SEQUENCE_SUMMARY_PATH}"
    )

    return out


# ======================================================================
# MAIN
# ======================================================================

def main():

    start = time.perf_counter()

    seed_everything(
        SEED
    )

    check_paths()

    print()
    print("=" * 100)
    print(
        "KITTI TRACKING - FINAL "
        "CONTROLLED FULL-B0 DEPTH-TO-TTC "
        "+ RISK + AVOIDANCE DECISION"
    )
    print("=" * 100)

    print(
        "Baseline       : raw UniDepth bottom-center Z"
    )

    print(
        "Refinement     : frozen Full EfficientNet-B0 G13 -> 192"
    )

    print(
        "BBox source    : YOLO11m predicted bbox"
    )

    print(
        "BBox association: same-frame class + GT-bbox IoU (no tracker)"
    )

    print(
        "Track source   : KITTI GT track_id"
    )

    print(
        "TTC reference  : KITTI GT Z trajectory"
    )

    print(
        f"Windows        : {WINDOWS}"
    )

    print(
        f"FPS            : {FPS}"
    )

    print(
        f"Frame dt       : {FRAME_DT:.3f} s"
    )

    print(
        f"Development seq: "
        f"{sorted(DEVELOPMENT_SEQUENCES)}"
    )

    print(
        f"Test seq       : "
        f"{sorted(TEST_SEQUENCES)}"
    )

    print(
        (
            "Main relevance : ALL valid GT tracks (no lateral gate)"
            if not MAIN_USE_LATERAL_GATE
            else f"Main lateral gate: {MAIN_LATERAL_ANGLE_DEG:.1f} deg"
        )
    )

    print(
        f"Main epsilon   : "
        f"{MAIN_MIN_CLOSING_SPEED_MPS:.2f} m/s"
    )

    print(
        f"Primary risk   : "
        f"TTC <= "
        f"{PRIMARY_RISK_THRESHOLD_S:.1f} s"
    )

    print(
        "Decision       : "
        "SAFE / WARNING / CRITICAL_AVOID"
    )

    print("=" * 100)

    # ------------------------------------------------------------------
    # SAVE CONFIG
    # ------------------------------------------------------------------

    config = {

        "experiment":
            "Controlled Depth-to-TTC + Risk + Avoidance Decision",

        "baseline":
            "Raw UniDepth bottom-center depth",

        "refinement":
            "Frozen Full EfficientNet-B0 -> 192 G13",

        "architecture":
            "Clean-V24-Full-B0-Controlled-192",

        "bbox_source":
            "YOLO11m predicted bbox",

        "bbox_association":
            "Same-frame class agreement + KITTI GT bbox IoU threshold; no temporal tracker",

        "gt_bbox_usage":
            "GT bbox used only for frame-level association; never used for depth crop",

        "track_source":
            "KITTI GT track_id",

        "ttc_definition":
            "TTC = Z_current / V_rel",

        "relative_velocity_definition":
            "V_rel = -dZ/dt",

        "gt_ttc_validity":
            "GT TTC is valid for finite V_rel > 0 and current Z > 0",

        "predicted_ttc_stability":
            "Predicted TTC requires V_rel >= epsilon",

        "main_epsilon_mps":
            MAIN_MIN_CLOSING_SPEED_MPS,

        "epsilon_sensitivity_mps":
            CLOSING_SPEED_SENSITIVITY_MPS,

        "windows":
            WINDOWS,

        "fps":
            FPS,

        "frame_dt":
            FRAME_DT,

        "development_sequences":
            sorted(
                DEVELOPMENT_SEQUENCES
            ),

        "test_sequences":
            sorted(
                TEST_SEQUENCES
            ),

        "main_lateral_angle_deg":
            MAIN_LATERAL_ANGLE_DEG,

        "main_use_lateral_gate":
            MAIN_USE_LATERAL_GATE,

        "lateral_sensitivity_deg":
            LATERAL_SENSITIVITY_DEG,

        "primary_risk_threshold_s":
            PRIMARY_RISK_THRESHOLD_S,

        "risk_thresholds_s":
            RISK_THRESHOLDS,

        "avoidance_decision":
            {
                "SAFE":
                    f"TTC > {DECISION_WARNING_THRESHOLD_S}s",

                "WARNING":
                    (
                        f"{DECISION_CRITICAL_THRESHOLD_S}s "
                        f"< TTC <= "
                        f"{DECISION_WARNING_THRESHOLD_S}s"
                    ),

                "CRITICAL_AVOID":
                    (
                        f"TTC <= "
                        f"{DECISION_CRITICAL_THRESHOLD_S}s"
                    ),

                "NO_VALID_TTC":
                    "Predicted TTC invalid",
            },

        "g13_checkpoint":
            str(
                G13_CHECKPOINT
            ),

        "yolo_weights":
            str(YOLO_WEIGHTS),

        "yolo_conf_threshold":
            float(YOLO_CONF_THRESHOLD),

        "yolo_nms_iou_threshold":
            float(YOLO_NMS_IOU_THRESHOLD),

        "yolo_image_size":
            int(YOLO_IMAGE_SIZE),

        "yolo_match_iou_threshold":
            float(YOLO_MATCH_IOU_THRESHOLD),

        "temporal_tracker_used":
            False,

        "visual_encoder":
            "Full EfficientNet-B0 + 1280->192 projection",

        "visual_backbone_feature_dim":
            1280,

        "visual_feature_dim":
            192,

        "fusion_dim":
            272,

        "regression_head_residual":
            True,

        "checkpoint_architecture":
            "Clean-V24-Full-B0-Controlled-192",
    }

    with open(
        CONFIG_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
        )

    # ------------------------------------------------------------------
    # LOAD FULL-B0 G13 CHECKPOINT
    # ------------------------------------------------------------------

    checkpoint = torch.load(
        G13_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    builder = (
        G13FrameBuilder(
            checkpoint
        )
    )

    # ------------------------------------------------------------------
    # LOAD KITTI GT TRACKING DATA
    # ------------------------------------------------------------------

    gt = load_all_gt()

    print(
        f"GT objects/frames loaded: "
        f"{len(gt)}"
    )

    print(
        f"Sequences: "
        f"{gt['sequence'].nunique()}"
    )

    print(
        f"Tracks: "
        f"{gt.groupby(['sequence', 'track_id']).ngroups}"
    )

    # ------------------------------------------------------------------
    # YOLO11m DETECTION + GT TRACK-ID ASSOCIATION
    # ------------------------------------------------------------------

    # Only the bbox used for cropping is replaced by YOLO11m. The KITTI
    # track_id is preserved by same-frame class+IoU association.
    # No temporal tracker is used.
    matched_gt, yolo_frame_summary = attach_yolo_bboxes_to_gt_tracks(gt)

    matched_gt.to_csv(
        YOLO_MATCHES_PATH,
        index=False,
    )

    yolo_global_summary = pd.DataFrame([
        {
            "GT_Object_Instances": int(len(gt)),
            "YOLO_Matched_Object_Instances": int(len(matched_gt)),
            "YOLO_Unmatched_GT_Instances": int(len(gt) - len(matched_gt)),
            "YOLO_Match_Rate_pct": float(100.0 * len(matched_gt) / len(gt)) if len(gt) else np.nan,
            "Mean_Matched_IoU": float(matched_gt["bbox_match_iou"].mean()) if len(matched_gt) else np.nan,
            "Mean_YOLO_Confidence": float(matched_gt["yolo_confidence"].mean()) if len(matched_gt) else np.nan,
            "YOLO_Confidence_Threshold": float(YOLO_CONF_THRESHOLD),
            "YOLO_Match_IoU_Threshold": float(YOLO_MATCH_IOU_THRESHOLD),
        }
    ])
    yolo_global_summary.to_csv(
        YOLO_GLOBAL_SUMMARY_PATH,
        index=False,
    )

    # ------------------------------------------------------------------
    # FRAME-LEVEL DEPTH USING YOLO PREDICTED BBOX
    # ------------------------------------------------------------------

    (
        pred_df,
        counters,
    ) = run_frame_level_inference(
        matched_gt,
        builder,
    )

    # ------------------------------------------------------------------
    # DEPTH SUMMARY
    # ------------------------------------------------------------------

    depth_summary = pd.concat(
        [
            depth_metric_summary(
                pred_df,
                "development",
            ),

            depth_metric_summary(
                pred_df,
                "test",
            ),

            depth_metric_summary(
                pred_df,
                None,
            ),
        ],
        ignore_index=True,
    )

    print()
    print("=" * 100)
    print("DEPTH SUMMARY")
    print("=" * 100)

    print(
        depth_summary.to_string(
            index=False,
            float_format=
            lambda x:
            f"{x:.4f}",
        )
    )

    # ------------------------------------------------------------------
    # TTC WINDOWS
    # ------------------------------------------------------------------

    ttc_df = build_ttc_rows(
    pred_df,
    lateral_angle_deg=MAIN_LATERAL_ANGLE_DEG,
    use_lateral_gate=False,
    )

    # ------------------------------------------------------------------
    # ALL / DEVELOPMENT / TEST TTC SUMMARY
    # ------------------------------------------------------------------

    all_summary = build_summary(
        ttc_df,
        split=None,
    )

    development_summary = build_summary(
        ttc_df,
        split="development",
    )

    test_summary_all = build_summary(
        ttc_df,
        split="test",
    )

    # ------------------------------------------------------------------
    # WINDOW SELECTION
    #
    # ONLY DEVELOPMENT DATA
    # ------------------------------------------------------------------

    selection_df = (
        build_window_selection_table(
            ttc_df
        )
    )

    best_window = (
        select_best_window(
            selection_df
        )
    )

    # OPTIONAL OVERRIDE (documented deviation from the selection rule):
    #   PowerShell:  $env:TTC_FORCE_WINDOW=13 ; python <this script>
    import os as _os
    _forced = _os.environ.get("TTC_FORCE_WINDOW", "").strip()
    if _forced:
        rule_window = best_window
        best_window = int(_forced)
        if best_window not in WINDOWS:
            raise ValueError(f"TTC_FORCE_WINDOW={best_window} not in {WINDOWS}")
        print(
            f"[WINDOW OVERRIDE] selection rule chose W={rule_window}; "
            f"using forced W={best_window}"
        )

    # Save validation selection table.
    selection_path = (
        OUT
        /
        "development_window_selection.csv"
    )

    selection_df.to_csv(
        selection_path,
        index=False,
    )
    print(f"[SAVED] {selection_path}")
    print(f"[SELECTED WINDOW] W={best_window}")

    print()
    print("=" * 100)
    print(
        "TEMPORAL WINDOW SELECTION"
    )
    print("=" * 100)

    print(
        selection_df[
            selection_df[
                "Method"
            ]
            ==
            "G13"
        ]
        .sort_values(
            [
                "Decision_Macro_F1",
                "Risk_F1_1.5s",
                "TTC_MedianAE_s",
            ],
            ascending=[
                False,
                False,
                True,
            ],
        )
        .to_string(
            index=False,
            float_format=
            lambda x:
            f"{x:.4f}",
        )
    )

    print()
    print(
        "SELECTED COMMON WINDOW "
        f"FROM DEVELOPMENT: "
        f"W={best_window} frames"
    )

    print(
        f"Temporal span: "
        f"{(best_window - 1) * FRAME_DT:.1f} s"
    )

    # ------------------------------------------------------------------
    # FINAL TEST SUMMARY
    # ------------------------------------------------------------------

    final_test_summary = (
        test_summary_all[
            test_summary_all[
                "Window"
            ]
            ==
            best_window
        ].copy()
    )

    print()
    print("=" * 100)
    print("FINAL HELD-OUT TEST TTC")
    print("=" * 100)

    display_columns = [
        "Window",
        "Frame_Span_s",
        "Method",
        "N_GT_valid",
        "N_pred_valid",
        "N_pair_valid",
        "Pair_valid_rate",
        "TTC_MAE_s",
        "TTC_RMSE_s",
        "TTC_MedianAE_s",
        "Critical_N_GT_TTC_le_3s",
        "Critical_MAE_le_3s",
        "Critical_N_GT_TTC_le_1.5s",
        "Critical_MAE_le_1.5s",
        "Critical_N_GT_TTC_le_1.0s",
        "Critical_MAE_le_1.0s",
    ]

    print(
        final_test_summary[
            [
                c
                for c in display_columns
                if c in final_test_summary.columns
            ]
        ].to_string(
            index=False,
            float_format=
            lambda x:
            f"{x:.4f}",
        )
    )

    # ------------------------------------------------------------------
    # RISK CLASSIFICATION
    # ------------------------------------------------------------------

    classification = (
        build_risk_classification_table(
            ttc_df,
            best_window,
            "test",
        )
    )

    # ------------------------------------------------------------------
    # AVOIDANCE DECISION
    # ------------------------------------------------------------------

    decision_summary = (
        build_avoidance_decision_table(
            ttc_df,
            best_window,
            "test",
        )
    )

    decision_confusion = (
        build_decision_confusion_table(
            ttc_df,
            best_window,
            "test",
        )
    )

    print()
    print("=" * 100)
    print("RISK CLASSIFICATION - HELD-OUT TEST")
    print("=" * 100)

    print(
        classification.to_string(
            index=False,
            float_format=
            lambda x:
            f"{x:.4f}",
        )
    )

    print()
    print("=" * 100)
    print("AVOIDANCE DECISION - HELD-OUT TEST")
    print("=" * 100)

    print(
        decision_summary.to_string(
            index=False,
            float_format=
            lambda x:
            f"{x:.4f}",
        )
    )

    print()
    print("=" * 100)
    print("AVOIDANCE DECISION CONFUSION")
    print("=" * 100)

    if not decision_confusion.empty:

        print(
            decision_confusion.to_string(
                index=False
            )
        )

    # ------------------------------------------------------------------
    # SENSITIVITY
    # ------------------------------------------------------------------

    epsilon_df = sensitivity_epsilon(
        ttc_df,
        best_window,
        "test",
    )

    lateral_df = lateral_sensitivity(
        pred_df,
        best_window,
        "test",
    )

    # ------------------------------------------------------------------
    # SEQUENCE SUMMARY
    # ------------------------------------------------------------------

    sequence_summary = (
        build_sequence_summary(
            ttc_df
        )
    )

    # ------------------------------------------------------------------
    # FIGURES
    # ------------------------------------------------------------------

    make_depth_plots(
        pred_df
    )

    make_ttc_scatter_plots(
        ttc_df,
        best_window,
    )

    make_main_plots(
        all_summary,
        classification,
        epsilon_df,
        lateral_df,
    )

    example_path = (
        make_lateral_example_image(
            pred_df
        )
    )

    if example_path:

        print(
            f"[SAVED] {example_path}"
        )

    # ------------------------------------------------------------------
    # EXCEL
    # ------------------------------------------------------------------

    export_excel(
        pred_df=pred_df,
        ttc_df=ttc_df,
        all_summary=all_summary,
        dev_summary=development_summary,
        test_summary=test_summary_all,
        selection_df=selection_df,
        classification=classification,
        decision_summary=decision_summary,
        decision_confusion=decision_confusion,
        epsilon_df=epsilon_df,
        lateral_df=lateral_df,
        seq_summary=sequence_summary,
        depth_summary=depth_summary,
        final_window=best_window,
    )

    # ------------------------------------------------------------------
    # FINAL SUMMARY JSON
    # ------------------------------------------------------------------

    experiment_summary = {

        **config,

        "selected_common_window":
            int(best_window),

        "selected_common_window_span_seconds":
            float(
                (
                    best_window
                    -
                    1
                )
                *
                FRAME_DT
            ),

        "gt_input_rows":
            int(
                len(gt)
            ),

        "frame_level_valid_rows":
            int(
                counters[
                    "valid_rows"
                ]
            ),

        "frame_level_failed_rows":
            int(
                counters[
                    "failed_rows"
                ]
            ),

        "frame_prediction_rows":
            int(
                len(pred_df)
            ),

        "ttc_rows":
            int(
                len(ttc_df)
            ),

        "output_files":
            {
                "frame_predictions":
                    str(
                        FRAME_PREDICTIONS_PATH
                    ),

                "ttc_rows":
                    str(
                        TTC_ROWS_PATH
                    ),

                "ttc_summary":
                    str(
                        TTC_SUMMARY_PATH
                    ),

                "sequence_summary":
                    str(
                        SEQUENCE_SUMMARY_PATH
                    ),

                "excel":
                    str(
                        EXCEL_PATH
                    ),

                "figures_dir":
                    str(
                        FIG_DIR
                    ),

                "development_window_selection":
                    str(
                        selection_path
                    ),
            },

        "runtime_seconds":
            time.perf_counter()
            -
            start,
    }

    with open(
        EXPERIMENT_SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            experiment_summary,
            f,
            indent=4,
        )

    # ------------------------------------------------------------------
    # FINAL
    # ------------------------------------------------------------------

    print()
    print("=" * 100)
    print("FINAL EXPERIMENT COMPLETE")
    print("=" * 100)

    print(
        f"Selected window: "
        f"W={best_window} frames"
    )

    print(
        f"Selected span: "
        f"{(best_window - 1) * FRAME_DT:.1f} s"
    )

    print(
        "Development sequences: "
        f"{sorted(DEVELOPMENT_SEQUENCES)}"
    )

    print(
        "Held-out test sequences: "
        f"{sorted(TEST_SEQUENCES)}"
    )

    print(
        f"Primary risk threshold: "
        f"TTC <= {PRIMARY_RISK_THRESHOLD_S:.1f}s"
    )

    print(
        f"Avoidance critical threshold: "
        f"TTC <= "
        f"{DECISION_CRITICAL_THRESHOLD_S:.1f}s"
    )

    print(
        f"Output folder: {OUT}"
    )

    print(
        f"Excel: {EXCEL_PATH}"
    )

    print(
        f"YOLO matches: {YOLO_MATCHES_PATH}"
    )

    print(
        f"Figures: {FIG_DIR}"
    )

    print(
        f"Experiment summary: "
        f"{EXPERIMENT_SUMMARY_PATH}"
    )

    # Cleanup.
    del builder.model

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ======================================================================
# RUN
# ======================================================================

if __name__ == "__main__":
    main()