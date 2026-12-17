# build_object_dataset.py (object-level dataset for the distance network)

from pathlib import Path
import gc
import json
import random
import time

import cv2
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from torch.utils.data import Dataset, DataLoader


# ======================================================================
# E2-V12
#
# BOTTOM OFFSET-10 + TRIMMED MEAN
# ======================================================================
#
# PURPOSE
# -------
# Test whether the improvement discovered in E2-V11B transfers to the
# actual depth-refinement network.
#
# V11B found:
#
#     original window
#     vertical offset = 10 pixels upward
#     10% trimmed mean
#
# produced a raw Bottom improvement:
#
#     Original Test MAE : 7.037941
#     New Test MAE      : 6.500032
#
# IMPORTANT
# ---------
# Everything else is intentionally kept as close as possible to E2-V5.
#
# SAME:
#   - YOLO model
#   - YOLO confidence threshold
#   - IoU threshold
#   - class matching
#   - image split
#   - depth maps
#   - local patch extraction
#   - patch size = 96
#   - EfficientNet-B0
#   - spatial multi-scale fusion
#   - 32 numeric features
#   - Bottleneck regression
#   - SmoothL1 + Relative + Log loss
#   - optimizer
#   - scheduler
#   - training epochs
#
# ONLY IMPORTANT DATA CHANGE:
#
#     Bottom = 11x11 window centered at:
#
#         x = bbox center
#         y = bbox_bottom - 10 depth pixels
#
#     estimator = 10% trimmed mean
#
# Then:
#
#     delta_z = gt_z - bottom_depth_new
#
# ======================================================================


# ======================================================================
# SEED
# ======================================================================

SEED = 42


# ======================================================================
# TRAINING
# ======================================================================

BATCH = 64
EVAL_BATCH = 128

LR = 3e-4
WD = 1e-4

MAX_EPOCHS = 150
PATIENCE = 12

REL_W = 0.50
LOG_W = 0.10

PATCH_SIZE = 96


# ======================================================================
# BOTTOM CONFIGURATION
# ======================================================================

BOTTOM_REGION_SIZE = 5

BOTTOM_VERTICAL_OFFSET = 10

TRIM_FRACTION = 0.10


# ======================================================================
# IMAGE / KITTI CONFIG
# ======================================================================

KITTI_IMAGE_WIDTH = 1242.0
KITTI_IMAGE_HEIGHT = 375.0

YOLO_CONF_THRESHOLD = 0.25
MATCH_IOU_THRESHOLD = 0.50

STRICT_CLASS_MATCH = True

PADDING = 0.20


# ======================================================================
# PATHS
# ======================================================================

ROOT = (
    Path(__file__).resolve().parent.parent
)

RESULTS = (
    ROOT / "resultsy"
)

IMAGE_ROOT = (
    ROOT
    / "KITTI"
    / "data_object_image_2"
    / "training"
    / "image_2"
)

LABEL_ROOT = (
    ROOT
    / "KITTI"
    / "data_object_label_2"
    / "training"
    / "label_2"
)

DEPTH_ROOT = (
    ROOT
    / "UniDepth-main"
    / "depth_maps_npy_kitti_od"
)

MANIFEST_FILE = (
    RESULTS
    / "kitti_od_image_manifest.csv"
)

YOLO_WEIGHTS = (
    ROOT
    / "yolo11m_kitti"
    / "weights"
    / "best.pt"
)

DATASET_OUTPUT = (
    RESULTS
    / "refinement_yolo_dataset_kitti_od_E22_96x96_bottom_offset10_trimmed.npz"
)

CSV_OUTPUT = (
    RESULTS
    / "yolo_e2_v12_bottom_offset10_trimmed.csv"
)

DATASET_SUMMARY_OUTPUT = (
    RESULTS
    / "yolo_e2_v12_bottom_offset10_trimmed_summary.csv"
)

OUT = (
    RESULTS
    / "e2_v12_bottom_offset10_trimmed"
)

CKPT_DIR = (
    OUT
    / "checkpoints"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

CKPT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# DEVICE
# ======================================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ======================================================================
# SEED
# ======================================================================

def seed_everything(
    seed=SEED
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


seed_everything()


# ======================================================================
# CLASS MAPPING
# ======================================================================

CLASS_MAPPING = {

    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
    "Van": 3,
    "Truck": 4,

}

VALID_CLASSES = set(
    CLASS_MAPPING.keys()
)


# ======================================================================
# KITTI LABEL COLUMNS
# ======================================================================

KITTI_LABEL_COLUMNS = [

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
# NORMALIZE SPLIT
# ======================================================================

def normalize_split(
    value
):

    text = (
        str(value)
        .strip()
        .lower()
    )

    aliases = {

        "train": "train",
        "training": "train",

        "val": "val",
        "validation": "val",
        "valid": "val",

        "test": "test",
        "testing": "test",

    }

    if text not in aliases:

        raise ValueError(
            f"Unsupported split value: {value}"
        )

    return aliases[text]


# ======================================================================
# READ KITTI LABEL
# ======================================================================

def read_kitti_label(
    label_file
):

    df = pd.read_csv(

        label_file,

        sep=r"\s+",

        header=None,

        names=KITTI_LABEL_COLUMNS,

    )

    df = df[
        df["type"].isin(
            VALID_CLASSES
        )
    ].reset_index(
        drop=True
    )

    return df


# ======================================================================
# IOU
# ======================================================================

def compute_iou(

    box_a,
    box_b,

):

    x1 = max(
        box_a[0],
        box_b[0]
    )

    y1 = max(
        box_a[1],
        box_b[1]
    )

    x2 = min(
        box_a[2],
        box_b[2]
    )

    y2 = min(
        box_a[3],
        box_b[3]
    )

    inter_w = max(
        0.0,
        x2 - x1
    )

    inter_h = max(
        0.0,
        y2 - y1
    )

    intersection = (
        inter_w * inter_h
    )

    area_a = (

        max(
            0.0,
            box_a[2] - box_a[0]
        )

        *

        max(
            0.0,
            box_a[3] - box_a[1]
        )

    )

    area_b = (

        max(
            0.0,
            box_b[2] - box_b[0]
        )

        *

        max(
            0.0,
            box_b[3] - box_b[1]
        )

    )

    union = (

        area_a
        +
        area_b
        -
        intersection

    )

    if union <= 0:

        return 0.0

    return (
        intersection
        /
        union
    )


# ======================================================================
# NORMALIZE CLASS
# ======================================================================

def normalize_class_name(
    name
):

    if name is None:

        return None

    text = (
        str(name)
        .strip()
        .lower()
    )

    aliases = {

        "car": "Car",
        "cars": "Car",
        "vehicle": "Car",

        "pedestrian": "Pedestrian",
        "person": "Pedestrian",
        "people": "Pedestrian",

        "cyclist": "Cyclist",
        "bicyclist": "Cyclist",
        "bicycle": "Cyclist",

        "van": "Van",
        "truck": "Truck",

    }

    return aliases.get(
        text,
        None
    )


# ======================================================================
# YOLO
# ======================================================================

def predict_yolo(

    model,
    image_path,

):

    results = model.predict(

        source=str(
            image_path
        ),

        conf=YOLO_CONF_THRESHOLD,

        verbose=False,

        device=0,

    )

    if len(results) == 0:

        return []

    result = results[0]

    if result.boxes is None:

        return []

    boxes = (

        result.boxes.xyxy
        .detach()
        .cpu()
        .numpy()

    )

    confidences = (

        result.boxes.conf
        .detach()
        .cpu()
        .numpy()

    )

    class_ids = (

        result.boxes.cls
        .detach()
        .cpu()
        .numpy()
        .astype(int)

    )

    predictions = []

    for box, conf, cls_id in zip(

        boxes,
        confidences,
        class_ids

    ):

        raw_name = result.names[
            int(cls_id)
        ]

        class_name = (
            normalize_class_name(
                raw_name
            )
        )

        if class_name not in VALID_CLASSES:

            continue

        predictions.append({

            "x1":
                float(box[0]),

            "y1":
                float(box[1]),

            "x2":
                float(box[2]),

            "y2":
                float(box[3]),

            "class_id":
                int(
                    CLASS_MAPPING[
                        class_name
                    ]
                ),

            "class_name":
                class_name,

            "confidence":
                float(conf),

        })

    return predictions


# ======================================================================
# MATCH YOLO -> GT
# ======================================================================

def match_predictions_to_gt(

    predictions,
    gt_df,

):

    if len(predictions) == 0:

        return (

            [],

            list(
                range(
                    len(gt_df)
                )
            ),

            [],

        )

    if len(gt_df) == 0:

        return (

            [],

            [],

            list(
                range(
                    len(predictions)
                )
            ),

        )

    INVALID_COST = 1e6

    cost = np.full(

        (
            len(predictions),
            len(gt_df)
        ),

        INVALID_COST,

        dtype=np.float64

    )

    iou_matrix = np.zeros(

        (
            len(predictions),
            len(gt_df)
        ),

        dtype=np.float64

    )

    for i, prediction in enumerate(
        predictions
    ):

        pred_box = (

            prediction["x1"],
            prediction["y1"],
            prediction["x2"],
            prediction["y2"],

        )

        for j, (_, gt) in enumerate(
            gt_df.iterrows()
        ):

            gt_class = str(
                gt["type"]
            )

            if STRICT_CLASS_MATCH:

                if (
                    prediction[
                        "class_name"
                    ]
                    !=
                    gt_class
                ):

                    continue

            gt_box = (

                float(
                    gt["bbox_left"]
                ),

                float(
                    gt["bbox_top"]
                ),

                float(
                    gt["bbox_right"]
                ),

                float(
                    gt["bbox_bottom"]
                ),

            )

            iou = compute_iou(

                pred_box,
                gt_box

            )

            iou_matrix[
                i,
                j
            ] = iou

            if (
                iou
                >=
                MATCH_IOU_THRESHOLD
            ):

                cost[
                    i,
                    j
                ] = (
                    1.0 - iou
                )

    from scipy.optimize import (
        linear_sum_assignment
    )

    rows, cols = (
        linear_sum_assignment(
            cost
        )
    )

    matched = []

    used_predictions = set()
    used_gt = set()

    for r, c in zip(
        rows,
        cols
    ):

        if (
            cost[
                r,
                c
            ]
            >=
            INVALID_COST
        ):

            continue

        matched.append({

            "prediction_index":
                int(r),

            "gt_index":
                int(c),

            "iou":
                float(
                    iou_matrix[
                        r,
                        c
                    ]
                ),

        })

        used_predictions.add(
            int(r)
        )

        used_gt.add(
            int(c)
        )

    unmatched_gt = [

        j
        for j in range(
            len(gt_df)
        )

        if j not in used_gt

    ]

    unmatched_predictions = [

        i
        for i in range(
            len(predictions)
        )

        if i not in used_predictions

    ]

    return (

        matched,
        unmatched_gt,
        unmatched_predictions

    )


# ======================================================================
# IMAGE -> DEPTH COORDINATES
# ======================================================================

def scale_bbox_to_depth(

    x1,
    y1,
    x2,
    y2,

    depth_width,
    depth_height,

):

    scale_x = (
        depth_width
        /
        KITTI_IMAGE_WIDTH
    )

    scale_y = (
        depth_height
        /
        KITTI_IMAGE_HEIGHT
    )

    return (

        x1 * scale_x,
        y1 * scale_y,
        x2 * scale_x,
        y2 * scale_y,

    )


# ======================================================================
# CROP DEPTH PATCH
# ======================================================================

def crop_depth_patch(

    depth,

    x1,
    y1,
    x2,
    y2,

):

    H, W = depth.shape

    x1, x2 = sorted([
        float(x1),
        float(x2)
    ])

    y1, y2 = sorted([
        float(y1),
        float(y2)
    ])

    x1 = max(
        0.0,
        min(
            float(W),
            x1
        )
    )

    x2 = max(
        0.0,
        min(
            float(W),
            x2
        )
    )

    y1 = max(
        0.0,
        min(
            float(H),
            y1
        )
    )

    y2 = max(
        0.0,
        min(
            float(H),
            y2
        )
    )

    bbox_width = max(
        1.0,
        x2 - x1
    )

    bbox_height = max(
        1.0,
        y2 - y1
    )

    padx = int(
        bbox_width *
        PADDING
    )

    pady = int(
        bbox_height *
        PADDING
    )

    crop_x1 = max(

        0,

        int(
            round(x1)
        )
        -
        padx

    )

    crop_y1 = max(

        0,

        int(
            round(y1)
        )
        -
        pady

    )

    crop_x2 = min(

        W,

        int(
            round(x2)
        )
        +
        padx

    )

    crop_y2 = min(

        H,

        int(
            round(y2)
        )
        +
        pady

    )

    return depth[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]


# ======================================================================
# TRIMMED MEAN
# ======================================================================

def trimmed_mean(
    values,
    fraction=TRIM_FRACTION
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return None

    values = np.sort(
        values
    )

    n = len(values)

    trim_count = int(
        np.floor(
            n *
            fraction
        )
    )

    if (
        trim_count <= 0
        or
        2 * trim_count >= n
    ):

        return float(
            np.mean(values)
        )

    trimmed = values[
        trim_count:
        n - trim_count
    ]

    if len(trimmed) == 0:

        return None

    return float(
        np.mean(
            trimmed
        )
    )


# ======================================================================
# NEW BOTTOM EXTRACTION
# ======================================================================
#
# THIS IS THE ONLY IMPORTANT DATASET CHANGE.
#
# Original:
#
#     center_y = bbox_bottom
#
# New:
#
#     center_y = bbox_bottom - 10
#
# Statistic:
#
#     10% trimmed mean
#
# Region:
#
#     same 11x11 region
#
# Filtering:
#
#     finite values only
#
# ======================================================================

def extract_bottom_depth_v12(

    depth,

    x1,
    y1,
    x2,
    y2,

):

    H, W = depth.shape

    center_x = (
        x1 + x2
    ) / 2.0

    original_bottom_y = y2

    shifted_y = (

        original_bottom_y
        -
        BOTTOM_VERTICAL_OFFSET

    )

    px = int(
        round(
            center_x
        )
    )

    py = int(
        round(
            shifted_y
        )
    )

    px = max(
        0,
        min(
            px,
            W - 1
        )
    )

    py = max(
        0,
        min(
            py,
            H - 1
        )
    )

    x_start = max(

        0,

        px
        -
        BOTTOM_REGION_SIZE

    )

    x_end = min(

        W,

        px
        +
        BOTTOM_REGION_SIZE
        +
        1

    )

    y_start = max(

        0,

        py
        -
        BOTTOM_REGION_SIZE

    )

    y_end = min(

        H,

        py
        +
        BOTTOM_REGION_SIZE
        +
        1

    )

    region = depth[

        y_start:y_end,

        x_start:x_end

    ]

    region = region[
        np.isfinite(region)
    ]

    if len(region) == 0:

        return None

    bottom_depth = (
        trimmed_mean(
            region
        )
    )

    if bottom_depth is None:

        return None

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
            25
        )
    )

    depth_q3 = float(
        np.percentile(
            region,
            75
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

                region
                -
                bottom_depth

            )

        )

    )

    depth_mean = float(
        np.mean(
            region
        )
    )

    depth_median_mean_diff = abs(

        bottom_depth
        -
        depth_mean

    )

    return {

        "Z":
            float(
                bottom_depth
            ),

        "depth_std":
            depth_std,

        "depth_range":
            depth_range,

        "depth_min":
            depth_min,

        "depth_max":
            depth_max,

        "depth_q1":
            depth_q1,

        "depth_q3":
            depth_q3,

        "depth_iqr":
            depth_iqr,

        "depth_mad":
            depth_mad,

        "valid_depth_pixels":
            float(
                len(region)
            ),

        "depth_mean":
            depth_mean,

        "depth_median_mean_diff":
            depth_median_mean_diff,

    }


# ======================================================================
# 32 FEATURES
# ======================================================================

def build_numeric_features(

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

        bbox_x2
        -
        bbox_x1

    )

    height = max(

        1.0,

        bbox_y2
        -
        bbox_y1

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
        depth_stats[
            "valid_depth_pixels"
        ]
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

        # ==============================================================
        # DEPTH STATISTICS
        # ==============================================================

        depth_std,

        depth_range,

        float(
            depth_stats[
                "depth_min"
            ]
        ),

        float(
            depth_stats[
                "depth_max"
            ]
        ),

        depth_std
        /
        (
            bottom_depth
            +
            1e-6
        ),

        float(
            depth_stats[
                "depth_q1"
            ]
        ),

        float(
            depth_stats[
                "depth_q3"
            ]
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

        # ==============================================================
        # GEOMETRY
        # ==============================================================

        width,

        height,

        bbox_area,

        np.log1p(
            bbox_area
        ),

        height
        /
        KITTI_IMAGE_HEIGHT,

        width
        /
        KITTI_IMAGE_WIDTH,

        (
            center_x
            -
            KITTI_IMAGE_WIDTH / 2.0
        )
        /
        KITTI_IMAGE_WIDTH,

        center_y
        /
        KITTI_IMAGE_HEIGHT,

        bottom_y
        /
        KITTI_IMAGE_HEIGHT,

        1.0
        -
        (
            bottom_y
            /
            KITTI_IMAGE_HEIGHT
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

        # ==============================================================
        # DETECTION
        # ==============================================================

        float(
            class_id
        ),

        float(
            confidence
        ),

    ]

    features = np.asarray(

        features,

        dtype=np.float32

    )

    if features.shape != (32,):

        raise RuntimeError(

            "Feature count error: "
            f"{features.shape}"

        )

    return features


# ======================================================================
# DATASET BUILD
# ======================================================================

def build_dataset():

    if not MANIFEST_FILE.exists():

        raise FileNotFoundError(
            f"Manifest not found:\n{MANIFEST_FILE}"
        )

    if not IMAGE_ROOT.exists():

        raise FileNotFoundError(
            f"Image root not found:\n{IMAGE_ROOT}"
        )

    if not LABEL_ROOT.exists():

        raise FileNotFoundError(
            f"Label root not found:\n{LABEL_ROOT}"
        )

    if not DEPTH_ROOT.exists():

        raise FileNotFoundError(
            f"Depth root not found:\n{DEPTH_ROOT}"
        )

    if not YOLO_WEIGHTS.exists():

        raise FileNotFoundError(
            f"YOLO weights not found:\n{YOLO_WEIGHTS}"
        )

    print()
    print("=" * 110)
    print("E2-V12 DATASET BUILD")
    print("=" * 110)

    print()
    print(
        "New Bottom:"
    )

    print(
        "Region      : 11x11"
    )

    print(
        "Y offset    : -10 depth pixels"
    )

    print(
        "Estimator   : 10% trimmed mean"
    )

    print(
        "Filtering   : finite values only"
    )

    # ------------------------------------------------------------------
    # YOLO
    # ------------------------------------------------------------------

    print()
    print("=" * 100)
    print("LOADING YOLO")
    print("=" * 100)

    from ultralytics import YOLO

    yolo_model = YOLO(
        str(
            YOLO_WEIGHTS
        )
    )

    # ------------------------------------------------------------------
    # MANIFEST
    # ------------------------------------------------------------------

    manifest = pd.read_csv(

        MANIFEST_FILE,

        dtype={
            "image_id": str
        }

    )

    manifest["image_id"] = (

        manifest[
            "image_id"
        ]
        .astype(str)
        .str.replace(
            ".0",
            "",
            regex=False
        )
        .str.zfill(6)

    )

    manifest["split"] = (

        manifest[
            "split"
        ]
        .apply(
            normalize_split
        )

    )

    # ------------------------------------------------------------------
    # CHECK SPLITS
    # ------------------------------------------------------------------

    train_images = set(

        manifest.loc[

            manifest["split"] == "train",

            "image_id"

        ]

    )

    val_images = set(

        manifest.loc[

            manifest["split"] == "val",

            "image_id"

        ]

    )

    test_images = set(

        manifest.loc[

            manifest["split"] == "test",

            "image_id"

        ]

    )

    if train_images & val_images:

        raise RuntimeError(
            "Train/Val image leakage."
        )

    if train_images & test_images:

        raise RuntimeError(
            "Train/Test image leakage."
        )

    if val_images & test_images:

        raise RuntimeError(
            "Val/Test image leakage."
        )

    # ------------------------------------------------------------------
    # STORAGE
    # ------------------------------------------------------------------

    patches = []
    numeric_features = []
    delta_z_values = []
    gt_z_values = []
    bottom_depth_values = []

    class_ids = []
    confidences = []

    image_ids = []
    splits = []
    ious = []

    bbox_x1 = []
    bbox_y1 = []
    bbox_x2 = []
    bbox_y2 = []

    # ------------------------------------------------------------------
    # DIAGNOSTICS
    # ------------------------------------------------------------------

    total_gt_objects = 0
    total_yolo = 0
    total_matches = 0

    missing_images = 0
    missing_labels = 0
    missing_depth = 0
    invalid_depth = 0
    invalid_boxes = 0
    empty_patches = 0
    invalid_features = 0
    invalid_gt = 0

    train_matches = 0
    val_matches = 0
    test_matches = 0

    start_build = time.perf_counter()

    # ------------------------------------------------------------------
    # LOOP
    # ------------------------------------------------------------------

    manifest = (
        manifest
        .sort_values(
            "image_id"
        )
        .reset_index(
            drop=True
        )
    )

    for idx, row in manifest.iterrows():

        image_id = str(
            row["image_id"]
        ).zfill(6)

        split = str(
            row["split"]
        )

        image_path = (
            IMAGE_ROOT /
            f"{image_id}.png"
        )

        label_path = (
            LABEL_ROOT /
            f"{image_id}.txt"
        )

        depth_path = (
            DEPTH_ROOT /
            f"{image_id}.npy"
        )

        if not image_path.exists():

            missing_images += 1
            continue

        if not label_path.exists():

            missing_labels += 1
            continue

        if not depth_path.exists():

            missing_depth += 1
            continue

        try:

            gt_df = read_kitti_label(
                label_path
            )

        except Exception:

            continue

        total_gt_objects += len(
            gt_df
        )

        try:

            depth_map = np.load(
                depth_path
            )

        except Exception:

            invalid_depth += 1
            continue

        if depth_map.ndim != 2:

            invalid_depth += 1
            continue

        if not np.any(
            np.isfinite(
                depth_map
            )
        ):

            invalid_depth += 1
            continue

        depth_h, depth_w = (
            depth_map.shape
        )

        # --------------------------------------------------------------
        # YOLO
        # --------------------------------------------------------------

        try:

            predictions = predict_yolo(

                yolo_model,
                image_path

            )

        except Exception as exc:

            print(
                f"YOLO error {image_id}: {exc}"
            )

            continue

        total_yolo += len(
            predictions
        )

        (
            matches,
            _,
            _
        ) = match_predictions_to_gt(

            predictions,
            gt_df

        )

        total_matches += len(
            matches
        )

        if split == "train":

            train_matches += len(
                matches
            )

        elif split == "val":

            val_matches += len(
                matches
            )

        elif split == "test":

            test_matches += len(
                matches
            )

        # --------------------------------------------------------------
        # MATCHED OBJECTS
        # --------------------------------------------------------------

        for match in matches:

            prediction = predictions[
                match[
                    "prediction_index"
                ]
            ]

            gt_row = gt_df.iloc[
                match[
                    "gt_index"
                ]
            ]

            try:

                gt_z = float(
                    gt_row["z"]
                )

            except Exception:

                invalid_gt += 1
                continue

            if (
                not np.isfinite(gt_z)
                or
                gt_z <= 0
            ):

                invalid_gt += 1
                continue

            px1 = float(
                prediction["x1"]
            )

            py1 = float(
                prediction["y1"]
            )

            px2 = float(
                prediction["x2"]
            )

            py2 = float(
                prediction["y2"]
            )

            if (
                px2 <= px1
                or
                py2 <= py1
            ):

                invalid_boxes += 1
                continue

            # ----------------------------------------------------------
            # IMAGE -> DEPTH
            # ----------------------------------------------------------

            dx1, dy1, dx2, dy2 = (

                scale_bbox_to_depth(

                    px1,
                    py1,
                    px2,
                    py2,

                    depth_w,
                    depth_h,

                )

            )

            # ----------------------------------------------------------
            # LOCAL DEPTH PATCH
            # ----------------------------------------------------------

            patch = crop_depth_patch(

                depth_map,

                dx1,
                dy1,
                dx2,
                dy2,

            )

            if patch.size == 0:

                empty_patches += 1
                continue

            finite_mask = np.isfinite(
                patch
            )

            if not np.any(
                finite_mask
            ):

                invalid_depth += 1
                continue

            finite_patch_values = patch[
                finite_mask
            ]

            local_median = float(
                np.median(
                    finite_patch_values
                )
            )

            patch = patch.copy()

            patch[
                ~finite_mask
            ] = local_median

            # ----------------------------------------------------------
            # RESIZE
            # ----------------------------------------------------------

            patch = cv2.resize(

                patch,

                (
                    PATCH_SIZE,
                    PATCH_SIZE
                ),

                interpolation=cv2.INTER_LINEAR

            )

            # ----------------------------------------------------------
            # NORMALIZATION
            # SAME AS ORIGINAL V5
            # ----------------------------------------------------------

            patch_min = float(
                np.min(
                    patch
                )
            )

            patch_max = float(
                np.max(
                    patch
                )
            )

            if (
                not np.isfinite(
                    patch_min
                )
                or
                not np.isfinite(
                    patch_max
                )
            ):

                invalid_depth += 1
                continue

            if patch_max > patch_min:

                patch = (

                    patch
                    -
                    patch_min

                ) / (

                    patch_max
                    -
                    patch_min

                )

            else:

                patch = np.zeros_like(
                    patch,
                    dtype=np.float32
                )

            patch = patch.astype(
                np.float32
            )

            patch = patch[
                ...,
                np.newaxis
            ]

            if not np.all(
                np.isfinite(
                    patch
                )
            ):

                invalid_depth += 1
                continue

            # ----------------------------------------------------------
            # NEW BOTTOM
            # ----------------------------------------------------------

            depth_stats = (
                extract_bottom_depth_v12(

                    depth_map,

                    dx1,
                    dy1,
                    dx2,
                    dy2,

                )
            )

            if depth_stats is None:

                invalid_depth += 1
                continue

            bottom_depth = float(
                depth_stats["Z"]
            )

            if (
                not np.isfinite(
                    bottom_depth
                )
                or
                bottom_depth <= 0
            ):

                invalid_depth += 1
                continue

            # ----------------------------------------------------------
            # DETECTION
            # ----------------------------------------------------------

            predicted_class_id = int(
                prediction["class_id"]
            )

            confidence = float(
                prediction["confidence"]
            )

            # ----------------------------------------------------------
            # FEATURES
            # ----------------------------------------------------------

            try:

                feature_vector = (
                    build_numeric_features(

                        px1,
                        py1,
                        px2,
                        py2,

                        depth_stats,

                        predicted_class_id,

                        confidence,

                    )
                )

            except Exception as exc:

                invalid_features += 1

                print(
                    f"Feature error {image_id}: {exc}"
                )

                continue

            if not np.all(
                np.isfinite(
                    feature_vector
                )
            ):

                invalid_features += 1
                continue

            # ----------------------------------------------------------
            # NEW RESIDUAL
            # ----------------------------------------------------------

            delta_z = (

                gt_z
                -
                bottom_depth

            )

            if not np.isfinite(
                delta_z
            ):

                invalid_gt += 1
                continue

            # ----------------------------------------------------------
            # STORE
            # ----------------------------------------------------------

            patches.append(
                patch
            )

            numeric_features.append(
                feature_vector
            )

            delta_z_values.append(
                np.float32(
                    delta_z
                )
            )

            gt_z_values.append(
                np.float32(
                    gt_z
                )
            )

            bottom_depth_values.append(
                np.float32(
                    bottom_depth
                )
            )

            class_ids.append(
                np.int32(
                    predicted_class_id
                )
            )

            confidences.append(
                np.float32(
                    confidence
                )
            )

            image_ids.append(
                image_id
            )

            splits.append(
                split
            )

            ious.append(
                np.float32(
                    match["iou"]
                )
            )

            bbox_x1.append(
                np.float32(
                    px1
                )
            )

            bbox_y1.append(
                np.float32(
                    py1
                )
            )

            bbox_x2.append(
                np.float32(
                    px2
                )
            )

            bbox_y2.append(
                np.float32(
                    py2
                )
            )

        if (
            (idx + 1) % 100 == 0
            or
            (idx + 1) == len(manifest)
        ):

            print(

                f"[{idx + 1}/"
                f"{len(manifest)}] "

                f"Samples={len(patches)} "
                f"Train={train_matches} "
                f"Val={val_matches} "
                f"Test={test_matches}"

            )

    # ==================================================================
    # ARRAYS
    # ==================================================================

    if len(patches) == 0:

        raise RuntimeError(
            "No valid samples were built."
        )

    patches = np.asarray(
        patches,
        dtype=np.float32
    )

    numeric_features = np.asarray(
        numeric_features,
        dtype=np.float32
    )

    delta_z_values = np.asarray(
        delta_z_values,
        dtype=np.float32
    )

    gt_z_values = np.asarray(
        gt_z_values,
        dtype=np.float32
    )

    bottom_depth_values = np.asarray(
        bottom_depth_values,
        dtype=np.float32
    )

    class_ids = np.asarray(
        class_ids,
        dtype=np.int32
    )

    confidences = np.asarray(
        confidences,
        dtype=np.float32
    )

    image_ids = np.asarray(
        image_ids
    )

    splits = np.asarray(
        splits
    )

    ious = np.asarray(
        ious,
        dtype=np.float32
    )

    bbox_x1 = np.asarray(
        bbox_x1,
        dtype=np.float32
    )

    bbox_y1 = np.asarray(
        bbox_y1,
        dtype=np.float32
    )

    bbox_x2 = np.asarray(
        bbox_x2,
        dtype=np.float32
    )

    bbox_y2 = np.asarray(
        bbox_y2,
        dtype=np.float32
    )

    N = len(
        patches
    )

    # ==================================================================
    # SANITY
    # ==================================================================

    print()

    print("=" * 100)
    print("DATASET SANITY")
    print("=" * 100)

    print(
        "Samples:",
        N
    )

    print(
        "Patch shape:",
        patches.shape
    )

    print(
        "Features:",
        numeric_features.shape
    )

    if patches.shape != (

        N,
        PATCH_SIZE,
        PATCH_SIZE,
        1

    ):

        raise RuntimeError(
            f"Bad patch shape: {patches.shape}"
        )

    if numeric_features.shape != (
        N,
        32
    ):

        raise RuntimeError(
            f"Bad feature shape: {numeric_features.shape}"
        )

    for name, arr in {

        "patches":
            patches,

        "numeric_features":
            numeric_features,

        "delta_z":
            delta_z_values,

        "gt_z":
            gt_z_values,

        "bottom_depth":
            bottom_depth_values,

        "confidence":
            confidences,

        "iou":
            ious,

        "x1":
            bbox_x1,

        "y1":
            bbox_y1,

        "x2":
            bbox_x2,

        "y2":
            bbox_y2,

    }.items():

        if not np.all(
            np.isfinite(arr)
        ):

            raise RuntimeError(
                f"{name} contains NaN/Inf."
            )

    # ==================================================================
    # DELTA CHECK
    # ==================================================================

    delta_check = (

        gt_z_values
        -
        bottom_depth_values

    )

    max_delta_difference = float(

        np.max(

            np.abs(

                delta_z_values
                -
                delta_check

            )

        )

    )

    print(
        "Maximum delta consistency:",
        max_delta_difference
    )

    if max_delta_difference > 1e-4:

        raise RuntimeError(
            "delta_z consistency failed."
        )

    # ==================================================================
    # SPLITS
    # ==================================================================

    train_mask = (
        splits == "train"
    )

    val_mask = (
        splits == "val"
    )

    test_mask = (
        splits == "test"
    )

    print()

    print(
        "Train:",
        int(train_mask.sum())
    )

    print(
        "Validation:",
        int(val_mask.sum())
    )

    print(
        "Test:",
        int(test_mask.sum())
    )

    # ==================================================================
    # SAVE NPZ
    # ==================================================================

    np.savez_compressed(

        DATASET_OUTPUT,

        patches=patches,

        numeric_features=numeric_features,

        delta_z=delta_z_values,

        gt_z=gt_z_values,

        bottom_depth=bottom_depth_values,

        class_id=class_ids,

        confidence=confidences,

        image_id=image_ids,

        split=splits,

        iou=ious,

        x1=bbox_x1,

        y1=bbox_y1,

        x2=bbox_x2,

        y2=bbox_y2,

    )

    print()

    print(
        "Saved NPZ:",
        DATASET_OUTPUT
    )

    # ==================================================================
    # SAVE CSV
    # ==================================================================

    csv_df = pd.DataFrame({

        "image_id":
            image_ids,

        "split":
            splits,

        "x1":
            bbox_x1,

        "y1":
            bbox_y1,

        "x2":
            bbox_x2,

        "y2":
            bbox_y2,

        "class_id":
            class_ids,

        "confidence":
            confidences,

        "iou":
            ious,

        "gt_z":
            gt_z_values,

        "bottom_depth":
            bottom_depth_values,

        "delta_z":
            delta_z_values,

    })

    for i in range(32):

        csv_df[
            f"feature_{i:02d}"
        ] = numeric_features[:, i]

    csv_df.to_csv(

        CSV_OUTPUT,

        index=False

    )

    # ==================================================================
    # SUMMARY
    # ==================================================================

    elapsed = (

        time.perf_counter()
        -
        start_build

    )

    summary = pd.DataFrame([{

        "experiment":
            "E2-V12",

        "bottom_method":
            "11x11 10% trimmed mean",

        "bottom_vertical_offset":
            BOTTOM_VERTICAL_OFFSET,

        "patch_size":
            PATCH_SIZE,

        "samples":
            N,

        "train":
            int(train_mask.sum()),

        "validation":
            int(val_mask.sum()),

        "test":
            int(test_mask.sum()),

        "total_gt_objects":
            total_gt_objects,

        "total_yolo_detections":
            total_yolo,

        "total_matches":
            total_matches,

        "train_matches":
            train_matches,

        "val_matches":
            val_matches,

        "test_matches":
            test_matches,

        "missing_images":
            missing_images,

        "missing_labels":
            missing_labels,

        "missing_depth":
            missing_depth,

        "invalid_depth":
            invalid_depth,

        "invalid_boxes":
            invalid_boxes,

        "empty_patches":
            empty_patches,

        "invalid_features":
            invalid_features,

        "invalid_gt":
            invalid_gt,

        "max_delta_consistency":
            max_delta_difference,

        "runtime_seconds":
            elapsed,

    }])

    summary.to_csv(

        DATASET_SUMMARY_OUTPUT,

        index=False

    )

    print(
        "Dataset summary:",
        DATASET_SUMMARY_OUTPUT
    )

    return (

        patches,

        numeric_features,

        delta_z_values,

        gt_z_values,

        bottom_depth_values,

        image_ids,

        splits,

        class_ids,

        confidences,

        ious,

        bbox_x1,

        bbox_y1,

        bbox_x2,

        bbox_y2,

    )


# ======================================================================
# DATASET CLASS
# ======================================================================

class DepthDataset(
    Dataset
):

    def __init__(

        self,
        patches,
        feats,
        bottom,
        delta,
        gt,

    ):

        self.p = torch.from_numpy(

            patches

        ).permute(

            0,
            3,
            1,
            2

        ).contiguous()

        self.f = torch.from_numpy(
            feats
        )

        self.b = torch.from_numpy(
            bottom
        ).reshape(
            -1,
            1
        )

        self.d = torch.from_numpy(
            delta
        ).reshape(
            -1,
            1
        )

        self.g = torch.from_numpy(
            gt
        ).reshape(
            -1,
            1
        )

    def __len__(self):

        return len(
            self.g
        )

    def __getitem__(self, idx):

        return (

            self.p[idx].float(),

            self.f[idx].float(),

            self.b[idx].float(),

            self.d[idx].float(),

            self.g[idx].float(),

        )


# ======================================================================
# LOAD NORMALIZED TRAIN DATA
# ======================================================================

def prepare_data(

    patches,
    features,
    delta,
    gt,
    bottom,
    splits,

):

    train = (
        splits == "train"
    )

    val = (
        splits == "val"
    )

    test = (
        splits == "test"
    )

    # ------------------------------------------------------------------
    # TRAIN-ONLY FEATURE NORMALIZATION
    # ------------------------------------------------------------------

    fmean = features[train].mean(
        axis=0
    )

    fstd = features[train].std(
        axis=0
    )

    fstd = np.where(

        fstd < 1e-8,

        1.0,

        fstd

    )

    features_norm = (

        (
            features
            -
            fmean
        )
        /
        fstd

    ).astype(
        np.float32
    )

    # ------------------------------------------------------------------
    # TRAIN-ONLY BOTTOM NORMALIZATION
    # ------------------------------------------------------------------

    bmean = float(
        bottom[train].mean()
    )

    bstd = max(

        float(
            bottom[train].std()
        ),

        1e-8

    )

    bottom_norm = (

        (
            bottom
            -
            bmean
        )
        /
        bstd

    ).astype(
        np.float32
    )

    print()

    print("=" * 100)
    print("NORMALIZATION")
    print("=" * 100)

    print(
        "Bottom mean:",
        bmean
    )

    print(
        "Bottom std:",
        bstd
    )

    return (

        features_norm,
        bottom_norm,
        train,
        val,
        test,

        fmean.astype(
            np.float32
        ),

        fstd.astype(
            np.float32
        ),

        bmean,
        bstd,

    )


# ======================================================================
# EFFICIENTNET FIRST CONV
# ======================================================================

def adapt_first_conv(
    conv
):

    if conv.in_channels == 1:

        return conv

    new = nn.Conv2d(

        in_channels=1,

        out_channels=conv.out_channels,

        kernel_size=conv.kernel_size,

        stride=conv.stride,

        padding=conv.padding,

        dilation=conv.dilation,

        groups=1,

        bias=(
            conv.bias is not None
        ),

        padding_mode=conv.padding_mode,

    )

    with torch.no_grad():

        new.weight.copy_(

            conv.weight.mean(

                dim=1,

                keepdim=True

            )

        )

        if conv.bias is not None:

            new.bias.copy_(
                conv.bias
            )

    return new


# ======================================================================
# CONV + GN + GELU
# ======================================================================

class ConvGNAct(
    nn.Module
):

    def __init__(

        self,
        in_channels,
        out_channels,
        kernel_size=3,

    ):

        super().__init__()

        padding = (
            kernel_size // 2
        )

        groups = 8

        if out_channels % groups != 0:

            groups = 4

        if out_channels % groups != 0:

            groups = 1

        self.block = nn.Sequential(

            nn.Conv2d(

                in_channels,
                out_channels,

                kernel_size=
                    kernel_size,

                padding=
                    padding,

                bias=False,

            ),

            nn.GroupNorm(

                groups,

                out_channels

            ),

            nn.GELU(),

        )

    def forward(
        self,
        x
    ):

        return self.block(x)


# ======================================================================
# SPATIAL EFFICIENTNET
# ======================================================================

class SpatialMultiScaleEfficientNetB0(
    nn.Module
):

    def __init__(self):

        super().__init__()

        weights = (
            tvm.EfficientNet_B0_Weights.DEFAULT
        )

        net = tvm.efficientnet_b0(

            weights=weights

        )

        net.features[0][0] = (

            adapt_first_conv(

                net.features[0][0]

            )

        )

        self.features = (
            net.features
        )

        self.lateral1 = nn.Conv2d(

            24,
            64,

            kernel_size=1,

            bias=False

        )

        self.lateral2 = nn.Conv2d(

            80,
            64,

            kernel_size=1,

            bias=False

        )

        self.lateral3 = nn.Conv2d(

            192,
            64,

            kernel_size=1,

            bias=False

        )

        self.refine1 = ConvGNAct(
            64,
            64
        )

        self.refine2 = ConvGNAct(
            64,
            64
        )

        self.refine3 = ConvGNAct(
            64,
            64
        )

        self.pool = (
            nn.AdaptiveAvgPool2d(1)
        )

    def forward(
        self,
        x
    ):

        x = self.features[0](x)
        x = self.features[1](x)

        level1 = self.features[2](x)

        x = self.features[3](
            level1
        )

        level2 = self.features[4](x)

        x = self.features[5](
            level2
        )

        level3 = self.features[6](x)

        p1 = self.lateral1(
            level1
        )

        p2 = self.lateral2(
            level2
        )

        p3 = self.lateral3(
            level3
        )

        p3_up = F.interpolate(

            p3,

            size=p2.shape[-2:],

            mode="bilinear",

            align_corners=False,

        )

        p2 = self.refine2(

            p2
            +
            p3_up

        )

        p2_up = F.interpolate(

            p2,

            size=p1.shape[-2:],

            mode="bilinear",

            align_corners=False,

        )

        p1 = self.refine1(

            p1
            +
            p2_up

        )

        p3 = self.refine3(
            p3
        )

        v1 = self.pool(
            p1
        ).flatten(1)

        v2 = self.pool(
            p2
        ).flatten(1)

        v3 = self.pool(
            p3
        ).flatten(1)

        return torch.cat(

            [
                v1,
                v2,
                v3
            ],

            dim=1

        )


# ======================================================================
# BOTTLENECK MLP
# ======================================================================

class BottleneckMLP(
    nn.Module
):

    def __init__(

        self,
        in_dim,
        hidden_dim=128,
        bottleneck_dim=64,

    ):

        super().__init__()

        self.input = nn.Sequential(

            nn.Linear(
                in_dim,
                hidden_dim
            ),

            nn.LayerNorm(
                hidden_dim
            ),

            nn.GELU(),

        )

        self.down = nn.Sequential(

            nn.Linear(

                hidden_dim,
                bottleneck_dim

            ),

            nn.LayerNorm(
                bottleneck_dim
            ),

            nn.GELU(),

        )

        self.up = nn.Sequential(

            nn.Linear(

                bottleneck_dim,
                hidden_dim

            ),

            nn.LayerNorm(
                hidden_dim
            ),

            nn.GELU(),

        )

        self.out = nn.Sequential(

            nn.Linear(
                hidden_dim,
                32
            ),

            nn.GELU(),

        )

    def forward(
        self,
        x
    ):

        h = self.input(x)

        z = self.down(h)

        h = (

            h
            +
            self.up(z)

        )

        return self.out(h)


# ======================================================================
# FINAL V5 MODEL
# ======================================================================

class FinalE2V5(
    nn.Module
):

    def __init__(self):

        super().__init__()

        self.visual = (
            SpatialMultiScaleEfficientNetB0()
        )

        self.bottom_proj = nn.Sequential(

            nn.Linear(
                1,
                16
            ),

            nn.LayerNorm(
                16
            ),

            nn.GELU(),

        )

        self.numeric_proj = nn.Sequential(

            nn.Linear(
                32,
                32
            ),

            nn.LayerNorm(
                32
            ),

            nn.GELU(),

        )

        fusion_dim = (

            192
            +
            16
            +
            32

        )

        self.modality_gate = nn.Sequential(

            nn.Linear(
                fusion_dim,
                64
            ),

            nn.GELU(),

            nn.Linear(
                64,
                3
            ),

            nn.Sigmoid(),

        )

        self.regressor = BottleneckMLP(

            in_dim=fusion_dim,

            hidden_dim=128,

            bottleneck_dim=64,

        )

        self.delta_head = nn.Linear(

            32,

            1

        )

    def forward(

        self,
        patch,
        bottom_norm,
        numeric_norm,

    ):

        visual = self.visual(
            patch
        )

        bottom = self.bottom_proj(
            bottom_norm
        )

        numeric = self.numeric_proj(
            numeric_norm
        )

        fused = torch.cat(

            [
                visual,
                bottom,
                numeric,
            ],

            dim=1

        )

        gate = self.modality_gate(
            fused
        )

        gv = gate[:, 0:1]
        gb = gate[:, 1:2]
        gn = gate[:, 2:3]

        visual = visual * (
            1.0 + gv
        )

        bottom = bottom * (
            1.0 + gb
        )

        numeric = numeric * (
            1.0 + gn
        )

        fused = torch.cat(

            [
                visual,
                bottom,
                numeric,
            ],

            dim=1

        )

        hidden = self.regressor(
            fused
        )

        delta_pred = self.delta_head(
            hidden
        )

        return (
            delta_pred,
            gate
        )


# ======================================================================
# LOSS
# ======================================================================

def variant_b_uniform_loss(

    delta_pred,
    delta_target,
    gt_depth,
    bottom_real,

):

    smooth = F.smooth_l1_loss(

        delta_pred,

        delta_target,

        reduction="none"

    ).reshape(-1)

    refined = (

        bottom_real
        +
        delta_pred

    )

    eps = 1e-4

    relative = (

        torch.abs(

            refined
            -
            gt_depth

        )

        /

        torch.clamp(

            torch.abs(gt_depth),

            min=eps

        )

    ).reshape(-1)

    log_error = (

        torch.log1p(

            torch.clamp(

                refined,

                min=1e-6

            )

        )

        -

        torch.log1p(

            torch.clamp(

                gt_depth,

                min=1e-6

            )

        )

    ).pow(2).reshape(-1)

    composite = (

        smooth
        +
        REL_W * relative
        +
        LOG_W * log_error

    )

    return composite.mean()


# ======================================================================
# METRICS
# ======================================================================

def compute_metrics(

    gt,
    pred

):

    gt = np.asarray(
        gt,
        dtype=np.float64
    )

    pred = np.asarray(
        pred,
        dtype=np.float64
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

    gt = gt[valid]
    pred = pred[valid]

    if len(gt) == 0:

        return {

            "MAE": np.nan,
            "MRE": np.nan,
            "RMSE": np.nan,
            "RMSLE": np.nan,
            "AbsRel": np.nan,
            "SqRel": np.nan,
            "delta1": np.nan,

        }

    err = (
        pred - gt
    )

    abs_err = np.abs(
        err
    )

    mae = np.mean(
        abs_err
    )

    mre = np.mean(

        abs_err
        /
        gt

    )

    rmse = np.sqrt(

        np.mean(
            err ** 2
        )

    )

    rmsle = np.sqrt(

        np.mean(

            (

                np.log1p(pred)
                -
                np.log1p(gt)

            )
            ** 2

        )

    )

    sqrel = np.mean(

        (
            err ** 2
        )
        /
        gt

    )

    ratio = np.maximum(

        pred / gt,
        gt / pred

    )

    delta1 = np.mean(

        ratio < 1.25

    )

    return {

        "MAE":
            float(mae),

        "MRE":
            float(mre),

        "RMSE":
            float(rmse),

        "RMSLE":
            float(rmsle),

        "AbsRel":
            float(mre),

        "SqRel":
            float(sqrel),

        "delta1":
            float(delta1),

    }


# ======================================================================
# EVALUATION
# ======================================================================

def evaluate(

    model,
    loader,
    bmean,
    bstd,
    return_predictions=False,

):

    model.eval()

    preds = []
    truths = []

    with torch.no_grad():

        for (

            patch,
            feat,
            bottom_n,
            _,
            gt,

        ) in loader:

            patch = patch.to(

                DEVICE,

                non_blocking=True

            )

            feat = feat.to(

                DEVICE,

                non_blocking=True

            )

            bottom_n = bottom_n.to(

                DEVICE,

                non_blocking=True

            )

            bottom_real = (

                bottom_n
                *
                bstd
                +
                bmean

            )

            with torch.amp.autocast(

                "cuda",

                enabled=USE_AMP

            ):

                delta_pred, _ = model(

                    patch,

                    bottom_n,

                    feat

                )

                refined = (

                    bottom_real
                    +
                    delta_pred

                )

            preds.append(

                refined
                .float()
                .cpu()
                .numpy()
                .ravel()

            )

            truths.append(

                gt
                .numpy()
                .ravel()

            )

    pred = np.concatenate(
        preds
    )

    truth = np.concatenate(
        truths
    )

    pred_positive = np.maximum(
        pred,
        1e-6
    )

    metric = compute_metrics(

        truth,

        pred_positive

    )

    if return_predictions:

        return (

            metric,
            truth,
            pred

        )

    return metric


# ======================================================================
# RAW BOTTOM BASELINE
# ======================================================================

def raw_bottom_metrics(

    gt,
    bottom

):

    return compute_metrics(

        gt,

        np.maximum(
            bottom,
            1e-6
        )

    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    total_start = time.perf_counter()

    print()

    print("=" * 120)
    print(
        "E2-V12 BOTTOM OFFSET-10 + TRIMMED MEAN"
    )
    print("=" * 120)

    print()

    print(
        "Device:",
        DEVICE
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        print(
            "CUDA:",
            torch.version.cuda
        )

    print()

    print(
        "Bottom region      : 11x11"
    )

    print(
        "Vertical offset    : -10 depth pixels"
    )

    print(
        "Estimator          : 10% trimmed mean"
    )

    print(
        "Depth filtering    : finite only"
    )

    print(
        "Patch              : 96x96"
    )

    print(
        "Architecture       : E2-V5"
    )

    # ==================================================================
    # BUILD DATASET
    # ==================================================================

    (

        patches,
        features,
        delta,
        gt,
        bottom,
        image_ids,
        splits,
        class_ids,
        confidences,
        ious,
        x1,
        y1,
        x2,
        y2,

    ) = build_dataset()

    # ==================================================================
    # LOAD DATA CHECK
    # ==================================================================

    print()

    print("=" * 100)
    print(
        "V12 RAW BOTTOM BASELINE"
    )
    print("=" * 100)

    train_raw = raw_bottom_metrics(

        gt[splits == "train"],

        bottom[splits == "train"]

    )

    val_raw = raw_bottom_metrics(

        gt[splits == "val"],

        bottom[splits == "val"]

    )

    test_raw = raw_bottom_metrics(

        gt[splits == "test"],

        bottom[splits == "test"]

    )

    for name, m in [

        ("Train", train_raw),
        ("Validation", val_raw),
        ("Test", test_raw),

    ]:

        print()

        print(name)

        for k, v in m.items():

            print(
                f"{k:8s}: {v:.6f}"
            )

    # ==================================================================
    # PREPARE
    # ==================================================================

    (

        features_norm,
        bottom_norm,
        train,
        val,
        test,

        fmean,
        fstd,

        bmean,
        bstd,

    ) = prepare_data(

        patches,
        features,
        delta,
        gt,
        bottom,
        splits,

    )

    datasets = {

        "train":
            DepthDataset(

                patches[train],

                features_norm[train],

                bottom_norm[train],

                delta[train],

                gt[train]

            ),

        "val":
            DepthDataset(

                patches[val],

                features_norm[val],

                bottom_norm[val],

                delta[val],

                gt[val]

            ),

        "test":
            DepthDataset(

                patches[test],

                features_norm[test],

                bottom_norm[test],

                delta[test],

                gt[test]

            ),

    }

    generator = (
        torch.Generator()
        .manual_seed(
            SEED
        )
    )

    train_loader = DataLoader(

        datasets["train"],

        batch_size=BATCH,

        shuffle=True,

        generator=generator,

        num_workers=0,

        pin_memory=USE_AMP,

    )

    val_loader = DataLoader(

        datasets["val"],

        batch_size=EVAL_BATCH,

        shuffle=False,

        num_workers=0,

        pin_memory=USE_AMP,

    )

    test_loader = DataLoader(

        datasets["test"],

        batch_size=EVAL_BATCH,

        shuffle=False,

        num_workers=0,

        pin_memory=USE_AMP,

    )

    # ==================================================================
    # MODEL
    # ==================================================================

    seed_everything()

    print()

    print("=" * 100)
    print(
        "BUILDING E2-V5 ON NEW BOTTOM"
    )
    print("=" * 100)

    model = FinalE2V5().to(
        DEVICE
    )

    parameters = sum(

        p.numel()

        for p in model.parameters()

    )

    print(
        "Trainable parameters:",
        parameters
    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LR,

        weight_decay=WD,

    )

    scheduler = (

        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=0.5,

            patience=4,

        )

    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=USE_AMP

    )

    # ==================================================================
    # TRAINING
    # ==================================================================

    best_mae = None
    best_rmse = None
    best_epoch = None
    patience_counter = 0
    best_state = None

    history = []

    checkpoint_path = (

        CKPT_DIR
        /
        "e2_v12_bottom_offset10_trimmed_best.pth"

    )

    print()

    print("=" * 100)
    print(
        "TRAINING E2-V12"
    )
    print("=" * 100)

    for epoch in range(

        1,

        MAX_EPOCHS + 1

    ):

        model.train()

        loss_sum = 0.0
        batches = 0

        for (

            patch,
            feat,
            bottom_n_b,
            delta_b,
            gt_b,

        ) in train_loader:

            patch = patch.to(

                DEVICE,

                non_blocking=True

            )

            feat = feat.to(

                DEVICE,

                non_blocking=True

            )

            bottom_n_b = bottom_n_b.to(

                DEVICE,

                non_blocking=True

            )

            delta_b = delta_b.to(

                DEVICE,

                non_blocking=True

            )

            gt_b = gt_b.to(

                DEVICE,

                non_blocking=True

            )

            bottom_real_b = (

                bottom_n_b
                *
                bstd
                +
                bmean

            )

            optimizer.zero_grad(

                set_to_none=True

            )

            with torch.amp.autocast(

                "cuda",

                enabled=USE_AMP

            ):

                delta_pred, _ = model(

                    patch,

                    bottom_n_b,

                    feat

                )

                loss = variant_b_uniform_loss(

                    delta_pred,

                    delta_b,

                    gt_b,

                    bottom_real_b

                )

            scaler.scale(
                loss
            ).backward()

            scaler.step(
                optimizer
            )

            scaler.update()

            loss_sum += float(

                loss
                .detach()
                .item()

            )

            batches += 1

        train_loss = (

            loss_sum
            /
            max(
                batches,
                1
            )

        )

        val_metrics = evaluate(

            model,

            val_loader,

            bmean,

            bstd,

            False

        )

        scheduler.step(

            val_metrics["MAE"]

        )

        current_lr = (

            optimizer
            .param_groups[0]["lr"]

        )

        print(

            f"Epoch {epoch:03d} | "

            f"Train {train_loss:.5f} | "

            f"Val MAE "
            f"{val_metrics['MAE']:.5f} | "

            f"Val MRE "
            f"{val_metrics['MRE']:.5f} | "

            f"Val RMSE "
            f"{val_metrics['RMSE']:.5f} | "

            f"Val RMSLE "
            f"{val_metrics['RMSLE']:.5f} | "

            f"LR "
            f"{current_lr:.2e}"

        )

        history.append({

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_mae":
                val_metrics["MAE"],

            "val_mre":
                val_metrics["MRE"],

            "val_rmse":
                val_metrics["RMSE"],

            "val_rmsle":
                val_metrics["RMSLE"],

            "val_absrel":
                val_metrics["AbsRel"],

            "val_sqrel":
                val_metrics["SqRel"],

            "val_delta1":
                val_metrics["delta1"],

            "lr":
                current_lr,

        })

        better = (

            best_mae is None

            or

            val_metrics["MAE"] < best_mae

            or

            (

                val_metrics["MAE"] == best_mae

                and

                val_metrics["RMSE"] < best_rmse

            )

        )

        if better:

            best_mae = (
                val_metrics["MAE"]
            )

            best_rmse = (
                val_metrics["RMSE"]
            )

            best_epoch = epoch

            patience_counter = 0

            best_state = {

                k:

                    v.detach()
                    .cpu()
                    .clone()

                for k, v
                in model.state_dict().items()

            }

            torch.save(

                {

                    "model":
                        best_state,

                    "architecture":
                        "E2-V5",

                    "experiment":
                        "E2-V12",

                    "bottom_method":
                        "11x11 10% trimmed mean",

                    "bottom_vertical_offset":
                        BOTTOM_VERTICAL_OFFSET,

                    "patch":
                        "96x96x1",

                    "visual":
                        "Spatial multi-scale FPN-like fusion",

                    "target":
                        "Residual Delta-Z",

                    "loss":
                        "Uniform Variant B",

                    "relative_weight":
                        REL_W,

                    "log_weight":
                        LOG_W,

                    "bottom_mean":
                        bmean,

                    "bottom_std":
                        bstd,

                    "feature_mean":
                        fmean,

                    "feature_std":
                        fstd,

                    "best_val_mae":
                        best_mae,

                    "best_val_rmse":
                        best_rmse,

                    "best_epoch":
                        best_epoch,

                    "parameters":
                        parameters,

                },

                checkpoint_path

            )

            print(
                "  -> BEST CHECKPOINT SAVED"
            )

        else:

            patience_counter += 1

        if (
            patience_counter
            >=
            PATIENCE
        ):

            print(
                "  -> EARLY STOPPING"
            )

            break

    # ==================================================================
    # HISTORY
    # ==================================================================

    history_path = (

        OUT /
        "e2_v12_training_history.csv"

    )

    pd.DataFrame(
        history
    ).to_csv(

        history_path,

        index=False

    )

    # ==================================================================
    # BEST VALIDATION
    # ==================================================================

    print()

    print("=" * 100)
    print(
        "BEST VALIDATION"
    )
    print("=" * 100)

    print(
        "MAE:",
        best_mae
    )

    print(
        "RMSE:",
        best_rmse
    )

    print(
        "Epoch:",
        best_epoch
    )

    # ==================================================================
    # LOAD BEST
    # ==================================================================

    checkpoint = torch.load(

        checkpoint_path,

        map_location=DEVICE,

        weights_only=False

    )

    final_model = FinalE2V5().to(
        DEVICE
    )

    final_model.load_state_dict(
        checkpoint["model"]
    )

    final_model.eval()

    # ==================================================================
    # FINAL VALIDATION
    # ==================================================================

    val_metrics = evaluate(

        final_model,

        val_loader,

        bmean,

        bstd,

        False

    )

    print()

    print("=" * 100)
    print(
        "FINAL VALIDATION - E2-V12"
    )
    print("=" * 100)

    for k, v in val_metrics.items():

        print(

            f"{k:8s}: "
            f"{v:.6f}"

        )

    # ==================================================================
    # FINAL TEST
    # ==================================================================

    inference_start = (
        time.perf_counter()
    )

    test_metrics, test_gt, test_pred = evaluate(

        final_model,

        test_loader,

        bmean,

        bstd,

        True

    )

    inference_time = (

        time.perf_counter()
        -
        inference_start

    )

    print()

    print("=" * 100)
    print(
        "FINAL TEST - E2-V12"
    )
    print("=" * 100)

    for k, v in test_metrics.items():

        print(

            f"{k:8s}: "
            f"{v:.6f}"

        )

    print(
        "Inference:",
        f"{inference_time:.2f}s"
    )

    # ==================================================================
    # ORIGINAL V5 REFERENCE
    # ==================================================================

    reference_v5 = {

        "MAE":
            0.942846,

        "MRE":
            0.047101,

        "RMSE":
            1.599963,

        "RMSLE":
            0.074029,

    }

    reference_v3 = {

        "MAE":
            0.954216,

        "MRE":
            0.047448,

        "RMSE":
            1.602539,

        "RMSLE":
            0.073844,

    }

    reference_2025 = {

        "MAE":
            0.645,

        "MRE":
            0.030,

        "RMSE":
            1.200,

        "RMSLE":
            0.053,

    }

    # ==================================================================
    # COMPARISON
    # ==================================================================

    print()

    print("=" * 100)
    print(
        "COMPARISON"
    )
    print("=" * 100)

    print(

        f"{'Metric':<10}"
        f"{'V12':>12}"
        f"{'V5':>12}"
        f"{'V3':>12}"
        f"{'2025':>12}"

    )

    comparison_rows = []

    for metric in [

        "MAE",
        "MRE",
        "RMSE",
        "RMSLE",

    ]:

        ours = test_metrics[
            metric
        ]

        v5 = reference_v5[
            metric
        ]

        v3 = reference_v3[
            metric
        ]

        ref2025 = reference_2025[
            metric
        ]

        print(

            f"{metric:<10}"
            f"{ours:>12.6f}"
            f"{v5:>12.6f}"
            f"{v3:>12.6f}"
            f"{ref2025:>12.6f}"

        )

        comparison_rows.append({

            "metric":
                metric,

            "V12":
                ours,

            "V5":
                v5,

            "V3":
                v3,

            "2025":
                ref2025,

            "improvement_vs_v5_percent":
                100.0 *
                (
                    v5 - ours
                )
                /
                v5,

            "beats_v5":
                bool(
                    ours < v5
                ),

            "beats_v3":
                bool(
                    ours < v3
                ),

            "beats_2025":
                bool(
                    ours < ref2025
                ),

        })

    comparison_path = (

        OUT /
        "e2_v12_vs_v5_v3_2025.csv"

    )

    pd.DataFrame(
        comparison_rows
    ).to_csv(

        comparison_path,

        index=False

    )

    # ==================================================================
    # DISTANCE-BIN TEST ANALYSIS
    # ==================================================================

    print()

    print("=" * 100)
    print(
        "TEST PERFORMANCE BY GT DEPTH"
    )
    print("=" * 100)

    depth_bins = [

        (
            "0-5m",
            0,
            5
        ),

        (
            "5-10m",
            5,
            10
        ),

        (
            "10-20m",
            10,
            20
        ),

        (
            "20-30m",
            20,
            30
        ),

        (
            "30-40m",
            30,
            40
        ),

        (
            "40-50m",
            40,
            50
        ),

        (
            "50-60m",
            50,
            60
        ),

        (
            "60-80m",
            60,
            80
        ),

        (
            "80-100m",
            80,
            100
        ),

        (
            "100m+",
            100,
            np.inf
        ),

    ]

    gt_test = test_gt
    pred_test = test_pred

    distance_rows = []

    for label, lo, hi in depth_bins:

        if np.isinf(hi):

            mask = (
                gt_test >= lo
            )

        else:

            mask = (

                (gt_test >= lo)
                &
                (gt_test < hi)

            )

        if not np.any(mask):

            continue

        m = compute_metrics(

            gt_test[mask],

            np.maximum(
                pred_test[mask],
                1e-6
            )

        )

        distance_rows.append({

            "depth_bin":
                label,

            "N":
                int(mask.sum()),

            "V12_MAE":
                m["MAE"],

            "V12_MRE":
                m["MRE"],

            "V12_RMSE":
                m["RMSE"],

            "V12_RMSLE":
                m["RMSLE"],

        })

    distance_df = pd.DataFrame(
        distance_rows
    )

    distance_path = (

        OUT /
        "e2_v12_test_by_gt_depth.csv"

    )

    distance_df.to_csv(

        distance_path,

        index=False

    )

    print(

        distance_df.to_string(
            index=False
        )

    )

    # ==================================================================
    # NEW BOTTOM STATISTICS
    # ==================================================================

    delta_new = (

        gt
        -
        bottom

    )

    bottom_stats = {

        "bottom_min":
            float(
                np.min(bottom)
            ),

        "bottom_p01":
            float(
                np.percentile(
                    bottom,
                    1
                )
            ),

        "bottom_median":
            float(
                np.median(bottom)
            ),

        "bottom_p99":
            float(
                np.percentile(
                    bottom,
                    99
                )
            ),

        "bottom_max":
            float(
                np.max(bottom)
            ),

        "delta_mean":
            float(
                np.mean(delta_new)
            ),

        "delta_std":
            float(
                np.std(delta_new)
            ),

        "delta_median":
            float(
                np.median(delta_new)
            ),

        "delta_p01":
            float(
                np.percentile(
                    delta_new,
                    1
                )
            ),

        "delta_p99":
            float(
                np.percentile(
                    delta_new,
                    99
                )
            ),

    }

    with open(

        OUT /
        "e2_v12_bottom_statistics.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            bottom_stats,

            f,

            indent=4

        )

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    total_runtime = (

        time.perf_counter()
        -
        total_start

    )

    final_summary = {

        "experiment":
            "E2-V12",

        "description":
            "Same E2-V5 architecture trained with "
            "Bottom extracted from the 11x11 window "
            "shifted 10 depth pixels upward and summarized "
            "using 10% trimmed mean.",

        "bottom_region_size":
            BOTTOM_REGION_SIZE,

        "bottom_vertical_offset":
            BOTTOM_VERTICAL_OFFSET,

        "trim_fraction":
            TRIM_FRACTION,

        "patch_size":
            PATCH_SIZE,

        "architecture":
            "E2-V5",

        "loss":
            "Uniform Variant B",

        "relative_weight":
            REL_W,

        "log_weight":
            LOG_W,

        "parameters":
            parameters,

        "best_epoch":
            best_epoch,

        "best_val_mae":
            best_mae,

        "best_val_rmse":
            best_rmse,

        "test_metrics":
            test_metrics,

        "raw_bottom_test":
            test_raw,

        "reference_v5":
            reference_v5,

        "reference_v3":
            reference_v3,

        "reference_2025":
            reference_2025,

        "inference_seconds":
            inference_time,

        "total_runtime_seconds":
            total_runtime,

        "checkpoint":
            str(
                checkpoint_path
            ),

        "dataset":
            str(
                DATASET_OUTPUT
            ),

        "comparison":
            str(
                comparison_path
            ),

    }

    summary_path = (

        OUT /
        "e2_v12_summary.json"

    )

    with open(

        summary_path,

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            final_summary,

            f,

            indent=4

        )

    # ==================================================================
    # FINAL PRINT
    # ==================================================================

    print()

    print("=" * 120)
    print(
        "E2-V12 COMPLETE"
    )
    print("=" * 120)

    print()

    print(
        "Bottom method:",
        "11x11 / offset -10 / 10% trimmed mean"
    )

    print()

    print(
        "Raw Bottom Test MAE:",
        f"{test_raw['MAE']:.6f}"
    )

    print(
        "V12 Test MAE:",
        f"{test_metrics['MAE']:.6f}"
    )

    print(
        "Original V5 Test MAE:",
        f"{reference_v5['MAE']:.6f}"
    )

    print(
        "2025 reference MAE:",
        f"{reference_2025['MAE']:.6f}"
    )

    v12_vs_v5 = (

        100.0 *
        (
            reference_v5["MAE"]
            -
            test_metrics["MAE"]
        )
        /
        reference_v5["MAE"]

    )

    print()

    print(
        "V12 improvement vs V5:",
        f"{v12_vs_v5:+.4f}%"
    )

    print()

    if test_metrics["MAE"] < reference_v5["MAE"]:

        print(
            "RESULT: V12 BEATS ORIGINAL V5."
        )

    else:

        print(
            "RESULT: V12 DOES NOT BEAT ORIGINAL V5."
        )

    print()

    print(
        "Dataset:",
        DATASET_OUTPUT
    )

    print(
        "Checkpoint:",
        checkpoint_path
    )

    print(
        "Comparison:",
        comparison_path
    )

    print(
        "Summary:",
        summary_path
    )

    print()

    del model
    del final_model

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ======================================================================
# RUN
# ======================================================================

if __name__ == "__main__":

    main()

