# train_common.py (shared training protocol)
# ======================================================================
# CLEAN V24
#
# Purpose
# -------
# Controlled comparison against the original V24.
#
# ORIGINAL V24:
#   RGB + Depth
#   Numeric = original 32 features (including old geometry features)
#   Geometry = 12 old geometry features
#   Bottom = independent branch
#   Adaptive modality gate = YES
#   Target = DIRECT Z
#
# CLEAN V24:
#   RGB + Depth
#   Numeric = 20 non-geometry features from the original 32
#   Geometry = 12 explicitly defined geometry features
#   Bottom = independent branch
#   Adaptive modality gate = YES
#   Target = DIRECT Z
#
# CRITICAL CONTROLLED CHANGE
# ---------------------------
# Only the metadata feature organization changes.
# The total scalar metadata dimensionality remains:
#       20 Numeric + 12 Geometry = 32
#
# No change to:
#   - dataset
#   - train/val/test split
#   - RGB preprocessing
#   - depth preprocessing
#   - Bottom extraction
#   - EfficientNet-B0 backbone
#   - RGB+Depth 4-channel input
#   - multi-scale fusion
#   - Bottom branch
#   - modality gate
#   - BottleneckMLP
#   - DIRECT-Z target
#   - loss
#   - optimizer
#   - scheduler
#   - batch size
#   - early stopping
#   - random seed
#
# IMPORTANT
# ---------
# GT depth is supervision only. It is never provided as an input.
# ======================================================================

import gc
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import Dataset, DataLoader


# ======================================================================
# CONFIG
# ======================================================================

SEED = 42

BATCH = 64
EVAL_BATCH = 128

LR = 3e-4
WD = 1e-4

MAX_EPOCHS = 200
PATIENCE = 12

# KEEP IDENTICAL TO ORIGINAL V24
REL_W = 0.50
LOG_W = 0.10

PATCH_SIZE = 96
PADDING = 0.20

KITTI_IMAGE_WIDTH = 1242.0
KITTI_IMAGE_HEIGHT = 375.0

MAX_DEPTH_CLIP = 300.0

# Original V24 reference reported previously.
# This is used ONLY for reporting; it does not affect training.
ORIGINAL_V24_TEST_MAE = 0.506336
ORIGINAL_V24_BEST_VAL_MAE = 0.483548


# ======================================================================
# PATHS
# ======================================================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "resultsy"

DATASET = (
    RESULTS
    / "refinement_yolo_dataset_kitti_od_E22_96x96_bottom_offset10_trimmed.npz"
)

DEPTH_ROOT = (
    ROOT
    / "UniDepth-main"
    / "depth_maps_npy_kitti_od"
)

IMAGE_ROOT = (
    ROOT
    / "KITTI"
    / "data_object_image_2"
    / "training"
    / "image_2"
)

OUT = RESULTS / "Clean_V24_RGB_Depth_DirectZ"
CKPT_DIR = OUT / "checkpoints"
CACHE_DIR = OUT / "cache"

OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# DEVICE
# ======================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
USE_AMP = DEVICE.type == "cuda"


# ======================================================================
# RGB NORMALIZATION
# ======================================================================

RGB_MEAN = np.asarray(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
)

RGB_STD = np.asarray(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
)


# ======================================================================
# CLEAN FEATURE DEFINITION
# ======================================================================
#
# Original 32 features from the dataset:
#   1-17  = kept as Numeric
#   18-29 = old geometry features removed from Numeric
#   30-32 = kept as Numeric
#
# Therefore:
#   Numeric = 20
#   Geometry = 12 NEW explicit geometry descriptors
#
# Zero-based indices in the original 32-vector:
#   0..16, 29, 30, 31
# ======================================================================

NUMERIC_KEEP_INDICES = list(range(17)) + [29, 30, 31]

NUMERIC_DIM = 20
GEOMETRY_DIM = 12

GEOMETRY_NAMES = [
    "x1/W",
    "y1/H",
    "x2/W",
    "y2/H",
    "width/W",
    "height/H",
    "cx/W",
    "cy/H",
    "area/(W*H)",
    "aspect",
    "H/height",
    "1-y2/H",
]


# ======================================================================
# SEED
# ======================================================================

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ======================================================================
# LOGGING
# ======================================================================

def status(message):
    print(message, flush=True)


# ======================================================================
# METRICS
# ======================================================================

def compute_metrics(gt, pred):
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)

    valid = (
        np.isfinite(gt)
        & np.isfinite(pred)
        & (gt > 0)
        & (pred > 0)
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

    err = pred - gt
    abs_err = np.abs(err)

    mae = np.mean(abs_err)

    mre = np.mean(
        abs_err / np.maximum(gt, 1e-6)
    )

    rmse = np.sqrt(
        np.mean(err ** 2)
    )

    rmsle = np.sqrt(
        np.mean(
            (
                np.log1p(pred)
                - np.log1p(gt)
            ) ** 2
        )
    )

    sqrel = np.mean(
        (err ** 2)
        / np.maximum(gt, 1e-6)
    )

    ratio = np.maximum(
        pred / np.maximum(gt, 1e-6),
        gt / np.maximum(pred, 1e-6),
    )

    delta1 = np.mean(ratio < 1.25)

    return {
        "MAE": float(mae),
        "MRE": float(mre),
        "RMSE": float(rmse),
        "RMSLE": float(rmsle),
        "AbsRel": float(mre),
        "SqRel": float(sqrel),
        "delta1": float(delta1),
    }


# ======================================================================
# DIRECT-Z LOSS
# ======================================================================

def direct_z_loss(z_pred, gt_depth):
    smooth = F.smooth_l1_loss(
        z_pred,
        gt_depth,
        reduction="none",
    ).reshape(-1)

    relative = (
        torch.abs(z_pred - gt_depth)
        / torch.clamp(torch.abs(gt_depth), min=1e-4)
    ).reshape(-1)

    log_error = (
        torch.log1p(torch.clamp(z_pred, min=1e-6))
        - torch.log1p(torch.clamp(gt_depth, min=1e-6))
    ).pow(2).reshape(-1)

    return (
        smooth
        + REL_W * relative
        + LOG_W * log_error
    ).mean()


# ======================================================================
# LOAD DATASET
# ======================================================================

def load_npz_data():
    if not DATASET.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET}"
        )

    with np.load(DATASET, allow_pickle=False) as d:
        required = [
            "patches",
            "numeric_features",
            "delta_z",
            "gt_z",
            "bottom_depth",
            "image_id",
            "split",
            "x1",
            "y1",
            "x2",
            "y2",
        ]

        missing = [
            k for k in required
            if k not in d.files
        ]

        if missing:
            raise RuntimeError(
                "Dataset missing keys: "
                + ", ".join(missing)
            )

        data = {
            "patches": d["patches"].astype(np.float32),
            "features": d["numeric_features"].astype(np.float32),
            "delta": d["delta_z"].astype(np.float32),
            "gt": d["gt_z"].astype(np.float32),
            "bottom": d["bottom_depth"].astype(np.float32),
            "ids": d["image_id"].astype(str),
            "splits": d["split"].astype(str),
            "x1": d["x1"].astype(np.float32),
            "y1": d["y1"].astype(np.float32),
            "x2": d["x2"].astype(np.float32),
            "y2": d["y2"].astype(np.float32),
        }

    n = len(data["gt"])

    for name in [
        "patches",
        "features",
        "delta",
        "gt",
        "bottom",
        "x1",
        "y1",
        "x2",
        "y2",
    ]:
        arr = data[name]

        if len(arr) != n:
            raise RuntimeError(
                f"{name} length mismatch"
            )

        if not np.all(np.isfinite(arr)):
            raise RuntimeError(
                f"{name} contains NaN/Inf"
            )

    if data["features"].shape[1] != 32:
        raise RuntimeError(
            "This Clean V24 expects exactly 32 original numeric features; "
            f"got {data['features'].shape[1]}"
        )

    data["train"] = data["splits"] == "train"
    data["val"] = data["splits"] == "val"
    data["test"] = data["splits"] == "test"

    if (
        not data["train"].any()
        or not data["val"].any()
        or not data["test"].any()
    ):
        raise RuntimeError(
            "One or more splits are empty"
        )

    train_ids = set(data["ids"][data["train"]].tolist())
    val_ids = set(data["ids"][data["val"]].tolist())
    test_ids = set(data["ids"][data["test"]].tolist())

    if (
        train_ids & val_ids
        or train_ids & test_ids
        or val_ids & test_ids
    ):
        raise RuntimeError(
            "Image-level split leakage detected"
        )

    delta_error = np.max(
        np.abs(
            data["delta"]
            - (data["gt"] - data["bottom"])
        )
    )

    if delta_error > 1e-4:
        raise RuntimeError(
            f"delta_z consistency failed: {delta_error}"
        )

    return data


# ======================================================================
# DEPTH PATCH RECONSTRUCTION
# ======================================================================

def reconstruct_raw_depth_patches(data):
    cache_file = (
        CACHE_DIR
        / "raw_metric_depth_patches_float32.npy"
    )

    if cache_file.exists():
        arr = np.load(
            cache_file,
            mmap_mode="r",
        )

        expected = (
            len(data["gt"]),
            PATCH_SIZE,
            PATCH_SIZE,
        )

        if arr.shape == expected:
            status(
                "[CACHE] Using RAW depth patches: "
                + str(cache_file)
            )
            return np.asarray(arr, dtype=np.float32)

    n = len(data["gt"])

    raw = np.empty(
        (n, PATCH_SIZE, PATCH_SIZE),
        dtype=np.float32,
    )

    image_cache = {}

    for i in range(n):
        image_id = str(data["ids"][i]).zfill(6)

        if image_id not in image_cache:
            path = DEPTH_ROOT / f"{image_id}.npy"

            if not path.exists():
                raise FileNotFoundError(
                    f"Depth map missing: {path}"
                )

            depth = np.load(path)

            if depth.ndim != 2:
                raise RuntimeError(
                    f"Invalid depth shape for {image_id}: {depth.shape}"
                )

            image_cache[image_id] = depth.astype(np.float32)

            if len(image_cache) > 32:
                image_cache.pop(next(iter(image_cache)))

        depth = image_cache[image_id]
        H, W = depth.shape

        sx = W / KITTI_IMAGE_WIDTH
        sy = H / KITTI_IMAGE_HEIGHT

        bx1 = float(data["x1"][i]) * sx
        by1 = float(data["y1"][i]) * sy
        bx2 = float(data["x2"][i]) * sx
        by2 = float(data["y2"][i]) * sy

        bx1, bx2 = sorted([bx1, bx2])
        by1, by2 = sorted([by1, by2])

        bx1 = max(0.0, min(float(W), bx1))
        bx2 = max(0.0, min(float(W), bx2))
        by1 = max(0.0, min(float(H), by1))
        by2 = max(0.0, min(float(H), by2))

        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)

        padx = int(bw * PADDING)
        pady = int(bh * PADDING)

        cx1 = max(0, int(round(bx1)) - padx)
        cy1 = max(0, int(round(by1)) - pady)
        cx2 = min(W, int(round(bx2)) + padx)
        cy2 = min(H, int(round(by2)) + pady)

        patch = depth[cy1:cy2, cx1:cx2].copy()

        finite = np.isfinite(patch)

        if not finite.any():
            raise RuntimeError(
                f"No finite depth in {image_id}"
            )

        vals = patch[finite]
        patch[~finite] = float(np.median(vals))

        patch = np.clip(
            patch,
            1e-6,
            MAX_DEPTH_CLIP,
        )

        patch = cv2.resize(
            patch,
            (PATCH_SIZE, PATCH_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )

        raw[i] = patch.astype(np.float32)

        if (i + 1) % 5000 == 0 or i + 1 == n:
            status(
                f"[DEPTH] {i + 1}/{n} patches reconstructed"
            )

    np.save(cache_file, raw)

    status(
        "[CACHE] Saved RAW depth patches: "
        + str(cache_file)
    )

    return raw


# ======================================================================
# RGB PATCH RECONSTRUCTION
# ======================================================================

def reconstruct_rgb_patches(data):
    cache_file = (
        CACHE_DIR
        / "rgb_patches_float32.npy"
    )

    if cache_file.exists():
        arr = np.load(
            cache_file,
            mmap_mode="r",
        )

        expected = (
            len(data["gt"]),
            3,
            PATCH_SIZE,
            PATCH_SIZE,
        )

        if arr.shape == expected:
            status(
                "[CACHE] Using RGB patches: "
                + str(cache_file)
            )
            return np.asarray(arr, dtype=np.float32)

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Image root not found:\n{IMAGE_ROOT}"
        )

    n = len(data["gt"])

    rgb = np.empty(
        (n, 3, PATCH_SIZE, PATCH_SIZE),
        dtype=np.float32,
    )

    image_cache = {}

    for i in range(n):
        image_id = str(data["ids"][i]).zfill(6)

        if image_id not in image_cache:
            image_path = IMAGE_ROOT / f"{image_id}.png"

            if not image_path.exists():
                raise FileNotFoundError(
                    f"RGB image missing: {image_path}"
                )

            bgr = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR,
            )

            if bgr is None:
                raise RuntimeError(
                    f"Could not read image: {image_path}"
                )

            image_cache[image_id] = cv2.cvtColor(
                bgr,
                cv2.COLOR_BGR2RGB,
            )

            if len(image_cache) > 32:
                image_cache.pop(next(iter(image_cache)))

        img = image_cache[image_id]
        H, W = img.shape[:2]

        bx1 = float(data["x1"][i])
        by1 = float(data["y1"][i])
        bx2 = float(data["x2"][i])
        by2 = float(data["y2"][i])

        bx1, bx2 = sorted([bx1, bx2])
        by1, by2 = sorted([by1, by2])

        bx1 = max(0.0, min(KITTI_IMAGE_WIDTH, bx1))
        bx2 = max(0.0, min(KITTI_IMAGE_WIDTH, bx2))
        by1 = max(0.0, min(KITTI_IMAGE_HEIGHT, by1))
        by2 = max(0.0, min(KITTI_IMAGE_HEIGHT, by2))

        sx = W / KITTI_IMAGE_WIDTH
        sy = H / KITTI_IMAGE_HEIGHT

        bx1 *= sx
        bx2 *= sx
        by1 *= sy
        by2 *= sy

        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)

        padx = int(bw * PADDING)
        pady = int(bh * PADDING)

        cx1 = max(0, int(round(bx1)) - padx)
        cy1 = max(0, int(round(by1)) - pady)
        cx2 = min(W, int(round(bx2)) + padx)
        cy2 = min(H, int(round(by2)) + pady)

        crop = img[cy1:cy2, cx1:cx2]

        if crop.size == 0:
            raise RuntimeError(
                f"Empty RGB crop at index {i}, image {image_id}"
            )

        crop = cv2.resize(
            crop,
            (PATCH_SIZE, PATCH_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )

        crop = crop.astype(np.float32) / 255.0

        crop = (
            crop - RGB_MEAN.reshape(1, 1, 3)
        ) / RGB_STD.reshape(1, 1, 3)

        crop = np.transpose(crop, (2, 0, 1))

        if not np.all(np.isfinite(crop)):
            raise RuntimeError(
                f"RGB crop contains NaN/Inf at {image_id}"
            )

        rgb[i] = crop.astype(np.float32)

        if (i + 1) % 5000 == 0 or i + 1 == n:
            status(
                f"[RGB] {i + 1}/{n} patches reconstructed"
            )

    np.save(cache_file, rgb)

    status(
        "[CACHE] Saved RGB patches: "
        + str(cache_file)
    )

    return rgb


# ======================================================================
# DEPTH NORMALIZATION
# ======================================================================

def build_global_zscore(raw, train_mask):
    tr = raw[train_mask]

    mean = float(tr.mean())
    std = max(float(tr.std()), 1e-6)

    out = (
        (raw - mean) / std
    ).astype(np.float32)

    out = out[:, None, :, :]

    return out, mean, std


# ======================================================================
# CLEAN NUMERIC(20)
# ======================================================================

def build_numeric20(data):
    original = data["features"]

    selected = original[:, NUMERIC_KEEP_INDICES].astype(np.float32)

    if selected.shape[1] != NUMERIC_DIM:
        raise RuntimeError(
            f"Numeric dimension error: {selected.shape}"
        )

    tr = data["train"]

    mean = selected[tr].mean(axis=0).astype(np.float32)
    std = selected[tr].std(axis=0).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)

    normalized = (
        (selected - mean) / std
    ).astype(np.float32)

    if not np.all(np.isfinite(normalized)):
        raise RuntimeError(
            "Numeric(20) contains NaN/Inf"
        )

    return normalized, mean, std


# ======================================================================
# CLEAN GEOMETRY(12)
# ======================================================================

def build_geometry12(data):
    W = KITTI_IMAGE_WIDTH
    H = KITTI_IMAGE_HEIGHT

    x1 = data["x1"]
    y1 = data["y1"]
    x2 = data["x2"]
    y2 = data["y2"]

    width = np.maximum(
        x2 - x1,
        1.0,
    )

    height = np.maximum(
        y2 - y1,
        1.0,
    )

    # cx and cy are calculated directly from the predicted bbox.
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    area = width * height
    aspect = width / height
    inv_h = H / height

    geometry = np.stack(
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
            1.0 - (y2 / H),
        ],
        axis=1,
    ).astype(np.float32)

    if geometry.shape[1] != GEOMETRY_DIM:
        raise RuntimeError(
            f"Geometry dimension error: {geometry.shape}"
        )

    if not np.all(np.isfinite(geometry)):
        raise RuntimeError(
            "Geometry(12) contains NaN/Inf"
        )

    tr = data["train"]

    mean = geometry[tr].mean(axis=0).astype(np.float32)
    std = geometry[tr].std(axis=0).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)

    normalized = (
        (geometry - mean) / std
    ).astype(np.float32)

    if not np.all(np.isfinite(normalized)):
        raise RuntimeError(
            "Normalized Geometry(12) contains NaN/Inf"
        )

    return normalized, mean, std


# ======================================================================
# BOTTOM NORMALIZATION
# ======================================================================

def normalize_bottom(data):
    bottom = data["bottom"]
    tr = data["train"]

    mean = float(bottom[tr].mean())
    std = max(float(bottom[tr].std()), 1e-8)

    normalized = (
        (bottom - mean) / std
    ).astype(np.float32)

    return normalized, mean, std


# ======================================================================
# DIRECT-Z TARGET NORMALIZATION
# ======================================================================

def build_z_target(data):
    gt = data["gt"]
    tr = data["train"]

    mean = float(gt[tr].mean())
    std = max(float(gt[tr].std()), 1e-6)

    normalized = (
        (gt - mean) / std
    ).astype(np.float32)

    return normalized, mean, std


# ======================================================================
# DATASET CLASS
# ======================================================================

class CleanV24Dataset(Dataset):
    def __init__(
        self,
        depth,
        rgb,
        numeric20,
        bottom_norm,
        z_norm,
        gt,
        geometry12,
    ):
        self.depth = torch.from_numpy(depth).contiguous()
        self.rgb = torch.from_numpy(rgb).contiguous()
        self.numeric = torch.from_numpy(numeric20).float().contiguous()
        self.bottom = torch.from_numpy(bottom_norm).reshape(-1, 1).float().contiguous()
        self.z_norm = torch.from_numpy(z_norm).reshape(-1, 1).float().contiguous()
        self.gt = torch.from_numpy(gt).reshape(-1, 1).float().contiguous()
        self.geometry = torch.from_numpy(geometry12).float().contiguous()

    def __len__(self):
        return len(self.gt)

    def __getitem__(self, idx):
        depth = self.depth[idx].float()
        rgb = self.rgb[idx].float()

        if (
            depth.ndim == 3
            and depth.shape[-1] == 1
        ):
            depth = depth.permute(2, 0, 1).contiguous()
        elif depth.ndim != 3 or depth.shape[0] != 1:
            raise RuntimeError(
                f"Unexpected depth shape: {tuple(depth.shape)}"
            )

        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise RuntimeError(
                f"Unexpected RGB shape: {tuple(rgb.shape)}"
            )

        return (
            depth,
            rgb,
            self.numeric[idx].float(),
            self.bottom[idx].float(),
            self.z_norm[idx].float(),
            self.gt[idx].float(),
            self.geometry[idx].float(),
        )


# ======================================================================
# FIRST CONV: 3 -> 4 CHANNELS
# ======================================================================

def adapt_first_conv_rgb_depth(conv):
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
        # Preserve pretrained RGB filters.
        new.weight[:, :3].copy_(old_weight)

        # Initialize depth channel from mean RGB filter.
        new.weight[:, 3:4].copy_(
            old_weight.mean(dim=1, keepdim=True)
        )

        # Same initialization rule as original V24.
        new.weight.mul_(math.sqrt(3.0 / 4.0))

        if conv.bias is not None:
            new.bias.copy_(conv.bias.data)

    return new


# ======================================================================
# CONV + GN + GELU
# ======================================================================

class ConvGNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()

        padding = kernel_size // 2
        groups = 8

        if out_channels % groups != 0:
            groups = 4

        if out_channels % groups != 0:
            groups = 1

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(
                groups,
                out_channels,
            ),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


# ======================================================================
# VISUAL ENCODER
# ======================================================================

class SpatialMultiScaleEfficientNetB0(nn.Module):
    def __init__(self):
        super().__init__()

        net = tvm.efficientnet_b0(
            weights=tvm.EfficientNet_B0_Weights.DEFAULT
        )

        net.features[0][0] = adapt_first_conv_rgb_depth(
            net.features[0][0]
        )

        self.features = net.features

        self.lateral1 = nn.Conv2d(
            24, 64, 1, bias=False
        )

        self.lateral2 = nn.Conv2d(
            80, 64, 1, bias=False
        )

        self.lateral3 = nn.Conv2d(
            192, 64, 1, bias=False
        )

        self.refine1 = ConvGNAct(64, 64)
        self.refine2 = ConvGNAct(64, 64)
        self.refine3 = ConvGNAct(64, 64)

        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.features[0](x)
        x = self.features[1](x)

        level1 = self.features[2](x)

        x = self.features[3](level1)
        level2 = self.features[4](x)

        x = self.features[5](level2)
        level3 = self.features[6](x)

        p1 = self.lateral1(level1)
        p2 = self.lateral2(level2)
        p3 = self.lateral3(level3)

        p2 = self.refine2(
            p2
            + F.interpolate(
                p3,
                size=p2.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )

        p1 = self.refine1(
            p1
            + F.interpolate(
                p2,
                size=p1.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )

        p3 = self.refine3(p3)

        v1 = self.pool(p1).flatten(1)
        v2 = self.pool(p2).flatten(1)
        v3 = self.pool(p3).flatten(1)

        return torch.cat([v1, v2, v3], dim=1)


# ======================================================================
# BOTTLENECK MLP
# ======================================================================

class BottleneckMLP(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim=128,
        bottleneck_dim=64,
    ):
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


# ======================================================================
# CLEAN V24 MODEL
# ======================================================================

class CleanV24RGBDepth(nn.Module):
    def __init__(self):
        super().__init__()

        self.visual = SpatialMultiScaleEfficientNetB0()

        self.bottom_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )

        self.numeric_proj = nn.Sequential(
            nn.Linear(NUMERIC_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.geometry_proj = nn.Sequential(
            nn.Linear(GEOMETRY_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # 192 visual + 16 bottom + 32 numeric + 32 geometry.
        self.fusion_dim = 272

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

    def forward(
        self,
        rgb_depth,
        bottom_norm,
        numeric_norm,
        geometry_norm,
    ):
        visual = self.visual(rgb_depth)
        bottom = self.bottom_proj(bottom_norm)
        numeric = self.numeric_proj(numeric_norm)
        geometry = self.geometry_proj(geometry_norm)

        fused = torch.cat(
            [visual, bottom, numeric, geometry],
            dim=1,
        )

        gate = self.modality_gate(fused)

        visual = visual * (1.0 + gate[:, 0:1])
        bottom = bottom * (1.0 + gate[:, 1:2])
        numeric = numeric * (1.0 + gate[:, 2:3])
        geometry = geometry * (1.0 + gate[:, 3:4])

        fused = torch.cat(
            [visual, bottom, numeric, geometry],
            dim=1,
        )

        hidden = self.regressor(fused)
        z_norm_pred = self.z_head(hidden)

        return z_norm_pred, gate


# ======================================================================
# DATA LOADERS
# ======================================================================

def make_loader(
    depth,
    rgb,
    numeric20,
    bottom_norm,
    z_norm,
    gt,
    geometry12,
    mask,
    shuffle,
    batch_size,
    generator=None,
):
    ds = CleanV24Dataset(
        depth[mask],
        rgb[mask],
        numeric20[mask],
        bottom_norm[mask],
        z_norm[mask],
        gt[mask],
        geometry12[mask],
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=USE_AMP,
    )


# ======================================================================
# EVALUATION
# ======================================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    z_mean,
    z_std,
    return_predictions=False,
):
    model.eval()

    preds = []
    truths = []
    gates = []

    for (
        depth,
        rgb,
        numeric,
        bottom_norm,
        _,
        gt,
        geometry,
    ) in loader:
        depth = depth.to(
            DEVICE,
            non_blocking=True,
        )

        rgb = rgb.to(
            DEVICE,
            non_blocking=True,
        )

        numeric = numeric.to(
            DEVICE,
            non_blocking=True,
        )

        bottom_norm = bottom_norm.to(
            DEVICE,
            non_blocking=True,
        )

        geometry = geometry.to(
            DEVICE,
            non_blocking=True,
        )

        rgb_depth = torch.cat(
            [rgb, depth],
            dim=1,
        )

        with torch.amp.autocast(
            "cuda",
            enabled=USE_AMP,
        ):
            z_norm_pred, gate = model(
                rgb_depth,
                bottom_norm,
                numeric,
                geometry,
            )

            # Direct-Z de-normalization.
            refined = (
                z_norm_pred * z_std
                + z_mean
            )

        refined = torch.clamp(
            refined,
            min=1e-6,
        )

        preds.append(
            refined.float()
            .cpu()
            .numpy()
            .ravel()
        )

        truths.append(
            gt.numpy().ravel()
        )

        gates.append(
            gate.float()
            .cpu()
            .numpy()
        )

    pred = np.concatenate(preds)
    truth = np.concatenate(truths)
    gate = np.concatenate(gates)

    metrics = compute_metrics(
        truth,
        pred,
    )

    if return_predictions:
        return metrics, truth, pred, gate

    return metrics


# ======================================================================
# DISTANCE ANALYSIS
# ======================================================================

def build_distance_table(truth, raw_pred, clean_pred):
    bins = [
        ("0–10 m", 0.0, 10.0),
        ("10–20 m", 10.0, 20.0),
        ("20–30 m", 20.0, 30.0),
        ("30+ m", 30.0, np.inf),
    ]

    rows = []

    for label, lo, hi in bins:
        mask = truth >= lo

        if np.isfinite(hi):
            mask &= truth < hi

        if not np.any(mask):
            rows.append({
                "Distance": label,
                "N": 0,
                "Raw MAE": np.nan,
                "Clean V24 MAE": np.nan,
                "Improvement (%)": np.nan,
            })
            continue

        raw_mae = compute_metrics(
            truth[mask],
            raw_pred[mask],
        )["MAE"]

        clean_mae = compute_metrics(
            truth[mask],
            clean_pred[mask],
        )["MAE"]

        improvement = (
            100.0 * (raw_mae - clean_mae) / raw_mae
            if raw_mae > 0
            else np.nan
        )

        rows.append({
            "Distance": label,
            "N": int(mask.sum()),
            "Raw MAE": raw_mae,
            "Clean V24 MAE": clean_mae,
            "Improvement (%)": improvement,
        })

    raw_all = compute_metrics(
        truth,
        raw_pred,
    )["MAE"]

    clean_all = compute_metrics(
        truth,
        clean_pred,
    )["MAE"]

    rows.append({
        "Distance": "Overall",
        "N": int(len(truth)),
        "Raw MAE": raw_all,
        "Clean V24 MAE": clean_all,
        "Improvement (%)": (
            100.0 * (raw_all - clean_all) / raw_all
            if raw_all > 0
            else np.nan
        ),
    })

    return pd.DataFrame(rows)


# ======================================================================
# MAIN
# ======================================================================

def main():
    total_start = time.perf_counter()
    seed_everything(SEED)

    status("=" * 110)
    status("CLEAN V24 - CONTROLLED FEATURE ORGANIZATION EXPERIMENT")
    status("=" * 110)
    status(f"[CONFIG] Device       : {DEVICE}")
    status(f"[CONFIG] Batch        : {BATCH}")
    status(f"[CONFIG] Max epochs   : {MAX_EPOCHS}")
    status(f"[CONFIG] Patience     : {PATIENCE}")
    status(f"[CONFIG] Loss         : SmoothL1 + {REL_W:.2f} Relative + {LOG_W:.2f} Log")
    status(f"[CONFIG] Target       : DIRECT Z")
    status(f"[CONFIG] Visual       : RGB + Depth = 4 channels")
    status(f"[CONFIG] Numeric      : {NUMERIC_DIM}")
    status(f"[CONFIG] Geometry     : {GEOMETRY_DIM}")
    status(f"[CONFIG] Bottom       : YES")
    status(f"[CONFIG] Gate         : YES")
    status("[CONTROL] Only metadata organization changes versus original V24.")
    status("")

    # --------------------------------------------------------------
    # DATA
    # --------------------------------------------------------------
    status("[STAGE 1/8] Loading dataset...")
    data = load_npz_data()

    status(f"[DATA] Samples : {len(data['gt'])}")
    status(f"[DATA] Train   : {int(data['train'].sum())}")
    status(f"[DATA] Val     : {int(data['val'].sum())}")
    status(f"[DATA] Test    : {int(data['test'].sum())}")
    status("[CHECK] Image-level leakage : PASS")
    status("[CHECK] delta_z consistency  : PASS")
    status("[CHECK] Original features    : 32")

    # --------------------------------------------------------------
    # DEPTH
    # --------------------------------------------------------------
    status("[STAGE 2/8] Loading/reconstructing raw depth patches...")
    raw_depth = reconstruct_raw_depth_patches(data)

    depth_patches, depth_mean, depth_std = build_global_zscore(
        raw_depth,
        data["train"],
    )

    status(
        f"[DEPTH] Global train z-score: mean={depth_mean:.6f}, std={depth_std:.6f}"
    )

    # --------------------------------------------------------------
    # RGB
    # --------------------------------------------------------------
    status("[STAGE 3/8] Loading/reconstructing RGB patches...")
    rgb_patches = reconstruct_rgb_patches(data)
    status(f"[RGB] Shape: {rgb_patches.shape}")

    # --------------------------------------------------------------
    # CLEAN FEATURES
    # --------------------------------------------------------------
    status("[STAGE 4/8] Building Numeric(20) and Geometry(12)...")

    numeric20, numeric_mean, numeric_std = build_numeric20(data)
    geometry12, geometry_mean, geometry_std = build_geometry12(data)

    status(f"[FEATURES] Numeric shape  : {numeric20.shape}")
    status(f"[FEATURES] Geometry shape : {geometry12.shape}")
    status("[FEATURES] Total metadata : 20 + 12 = 32")

    # --------------------------------------------------------------
    # BOTTOM + DIRECT Z
    # --------------------------------------------------------------
    status("[STAGE 5/8] Preparing Bottom branch and Direct-Z target...")

    bottom_norm, bottom_mean, bottom_std = normalize_bottom(data)
    z_norm, z_mean, z_std = build_z_target(data)

    status(
        f"[BOTTOM] Train mean={bottom_mean:.6f}, std={bottom_std:.6f}"
    )

    status(
        f"[Z TARGET] Train mean={z_mean:.6f}, std={z_std:.6f}"
    )
    status("[Z TARGET] Network predicts normalized absolute Z, then de-normalizes to meters.")

    # --------------------------------------------------------------
    # LOADERS
    # --------------------------------------------------------------
    status("[STAGE 6/8] Building train/val/test loaders...")

    generator = torch.Generator().manual_seed(SEED)

    train_loader = make_loader(
        depth_patches,
        rgb_patches,
        numeric20,
        bottom_norm,
        z_norm,
        data["gt"],
        geometry12,
        data["train"],
        True,
        BATCH,
        generator,
    )

    val_loader = make_loader(
        depth_patches,
        rgb_patches,
        numeric20,
        bottom_norm,
        z_norm,
        data["gt"],
        geometry12,
        data["val"],
        False,
        EVAL_BATCH,
    )

    test_loader = make_loader(
        depth_patches,
        rgb_patches,
        numeric20,
        bottom_norm,
        z_norm,
        data["gt"],
        geometry12,
        data["test"],
        False,
        EVAL_BATCH,
    )

    # --------------------------------------------------------------
    # MODEL
    # --------------------------------------------------------------
    status("[STAGE 7/8] Building Clean V24 model...")

    seed_everything(SEED)
    model = CleanV24RGBDepth().to(DEVICE)

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    status(f"[MODEL] Input              : RGB + Depth")
    status(f"[MODEL] Numeric            : 20")
    status(f"[MODEL] Geometry           : 12")
    status(f"[MODEL] Bottom             : 16-D")
    status(f"[MODEL] Visual             : 192-D")
    status(f"[MODEL] Fusion             : {model.fusion_dim}-D")
    status(f"[MODEL] Gate               : 4 modalities")
    status(f"[MODEL] Parameters         : {params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP,
    )

    best_mae = None
    best_rmse = None
    best_epoch = None
    best_state = None
    patience_counter = 0
    history = []

    ckpt_path = (
        CKPT_DIR
        / "clean_v24_rgb_depth_direct_z_best.pth"
    )

    status("[STAGE 8/8] Training Clean V24...")
    status("[TRAIN] Test set is NOT used for model selection.")

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()

        model.train()
        loss_sum = 0.0
        batches = 0

        for (
            depth,
            rgb,
            numeric,
            bottom_norm_b,
            _,
            gt_b,
            geometry,
        ) in train_loader:
            depth = depth.to(DEVICE, non_blocking=True)
            rgb = rgb.to(DEVICE, non_blocking=True)
            numeric = numeric.to(DEVICE, non_blocking=True)
            bottom_norm_b = bottom_norm_b.to(DEVICE, non_blocking=True)
            gt_b = gt_b.to(DEVICE, non_blocking=True)
            geometry = geometry.to(DEVICE, non_blocking=True)

            rgb_depth = torch.cat([rgb, depth], dim=1)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                "cuda",
                enabled=USE_AMP,
            ):
                z_norm_pred, _ = model(
                    rgb_depth,
                    bottom_norm_b,
                    numeric,
                    geometry,
                )

                z_pred = (
                    z_norm_pred * z_std
                    + z_mean
                )

                loss = direct_z_loss(
                    z_pred,
                    gt_b,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.detach().item())
            batches += 1

            if batches == 1 or batches % 50 == 0:
                status(
                    f"[TRAIN] Epoch {epoch:03d} | batch {batches} | "
                    f"loss {float(loss.detach().item()):.5f}"
                )

        train_loss = loss_sum / max(1, batches)

        val_metrics = evaluate(
            model,
            val_loader,
            z_mean,
            z_std,
            False,
        )

        scheduler.step(val_metrics["MAE"])

        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.perf_counter() - epoch_start

        status(
            f"Epoch {epoch:03d} | "
            f"Train {train_loss:.5f} | "
            f"Val MAE {val_metrics['MAE']:.5f} | "
            f"Val MRE {val_metrics['MRE']:.5f} | "
            f"Val RMSE {val_metrics['RMSE']:.5f} | "
            f"Val RMSLE {val_metrics['RMSLE']:.5f} | "
            f"LR {current_lr:.2e} | "
            f"Time {elapsed/60.0:.2f} min"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae": val_metrics["MAE"],
            "val_mre": val_metrics["MRE"],
            "val_rmse": val_metrics["RMSE"],
            "val_rmsle": val_metrics["RMSLE"],
            "val_absrel": val_metrics["AbsRel"],
            "val_sqrel": val_metrics["SqRel"],
            "val_delta1": val_metrics["delta1"],
            "lr": current_lr,
            "epoch_minutes": elapsed / 60.0,
        })

        better = (
            best_mae is None
            or val_metrics["MAE"] < best_mae
            or (
                val_metrics["MAE"] == best_mae
                and val_metrics["RMSE"] < best_rmse
            )
        )

        if better:
            best_mae = val_metrics["MAE"]
            best_rmse = val_metrics["RMSE"]
            best_epoch = epoch
            patience_counter = 0

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            torch.save(
                {
                    "model": best_state,
                    "architecture": "Clean-V24",
                    "experiment": "Clean_V24_RGB_Depth_DirectZ",
                    "baseline": "Original V24",
                    "input": "RGB + Depth",
                    "input_channels": 4,
                    "numeric_dim": NUMERIC_DIM,
                    "geometry_dim": GEOMETRY_DIM,
                    "numeric_keep_indices_zero_based": NUMERIC_KEEP_INDICES,
                    "geometry_features": GEOMETRY_NAMES,
                    "bottom_branch": True,
                    "adaptive_modality_gate": True,
                    "parameterization": "DIRECT_Z",
                    "depth_representation": "GLOBAL_ZSCORE",
                    "depth_mean": depth_mean,
                    "depth_std": depth_std,
                    "z_mean": z_mean,
                    "z_std": z_std,
                    "bottom_mean": bottom_mean,
                    "bottom_std": bottom_std,
                    "numeric_mean": numeric_mean,
                    "numeric_std": numeric_std,
                    "geometry_mean": geometry_mean,
                    "geometry_std": geometry_std,
                    "rgb_mean": RGB_MEAN,
                    "rgb_std": RGB_STD,
                    "best_val_mae": best_mae,
                    "best_val_rmse": best_rmse,
                    "best_epoch": best_epoch,
                    "parameters": params,
                    "relative_weight": REL_W,
                    "log_weight": LOG_W,
                    "original_v24_test_mae": ORIGINAL_V24_TEST_MAE,
                },
                ckpt_path,
            )

            status(
                f"  -> BEST CHECKPOINT SAVED | Val MAE={best_mae:.6f} | Epoch={best_epoch}"
            )

        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            status(
                f"  -> EARLY STOPPING at epoch {epoch}"
            )
            break

    # --------------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------------
    history_path = OUT / "training_history.csv"
    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    # --------------------------------------------------------------
    # LOAD BEST
    # --------------------------------------------------------------
    if best_state is None:
        raise RuntimeError(
            "Training ended without a best checkpoint."
        )

    checkpoint = torch.load(
        ckpt_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    # --------------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------------
    final_val = evaluate(
        model,
        val_loader,
        z_mean,
        z_std,
        False,
    )

    status("")
    status("=" * 110)
    status("FINAL VALIDATION - CLEAN V24")
    status("=" * 110)
    status(
        f"Best epoch   : {best_epoch}"
    )
    status(
        f"Best Val MAE : {best_mae:.6f}"
    )
    status(
        f"Final Val MAE: {final_val['MAE']:.6f}"
    )
    status(
        f"Final Val MRE: {final_val['MRE']:.6f}"
    )
    status(
        f"Final Val RMSE: {final_val['RMSE']:.6f}"
    )
    status(
        f"Final Val RMSLE: {final_val['RMSLE']:.6f}"
    )

    # --------------------------------------------------------------
    # FINAL TEST - THIS IS THE IMPORTANT PART
    # --------------------------------------------------------------
    status("")
    status("=" * 110)
    status("FINAL TEST - CLEAN V24")
    status("=" * 110)
    status("[TEST] Loading BEST checkpoint selected ONLY using validation MAE...")

    (
        test_metrics,
        test_gt,
        test_pred,
        test_gate,
    ) = evaluate(
        model,
        test_loader,
        z_mean,
        z_std,
        True,
    )

    status(
        f"Test MAE   : {test_metrics['MAE']:.6f}"
    )
    status(
        f"Test MRE   : {test_metrics['MRE']:.6f}"
    )
    status(
        f"Test RMSE  : {test_metrics['RMSE']:.6f}"
    )
    status(
        f"Test RMSLE : {test_metrics['RMSLE']:.6f}"
    )
    status(
        f"Test AbsRel: {test_metrics['AbsRel']:.6f}"
    )
    status(
        f"Test SqRel : {test_metrics['SqRel']:.6f}"
    )
    status(
        f"Test delta1: {test_metrics['delta1']:.6f}"
    )

    # --------------------------------------------------------------
    # RAW BASELINE
    # --------------------------------------------------------------
    raw_test_gt = data["gt"][data["test"]]
    raw_test_pred = np.maximum(
        data["bottom"][data["test"]],
        1e-6,
    )

    raw_test_metrics = compute_metrics(
        raw_test_gt,
        raw_test_pred,
    )

    # Sanity: the test GT order should match test_loader order because
    # test loader uses shuffle=False and the dataset uses the same mask.
    if not np.allclose(
        raw_test_gt,
        test_gt,
        atol=0.0,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Test GT ordering mismatch between raw baseline and Clean V24 evaluation."
        )

    # --------------------------------------------------------------
    # GATE STATISTICS
    # --------------------------------------------------------------
    gate_mean = {
        "visual": float(test_gate[:, 0].mean()),
        "bottom": float(test_gate[:, 1].mean()),
        "numeric": float(test_gate[:, 2].mean()),
        "geometry": float(test_gate[:, 3].mean()),
    }

    # --------------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------------
    predictions_path = OUT / "test_predictions.csv"

    pd.DataFrame({
        "gt_z": test_gt,
        "pred_z": test_pred,
        "error": test_pred - test_gt,
        "abs_error": np.abs(test_pred - test_gt),
        "gate_visual": test_gate[:, 0],
        "gate_bottom": test_gate[:, 1],
        "gate_numeric": test_gate[:, 2],
        "gate_geometry": test_gate[:, 3],
    }).to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------------
    # COMPARISON WITH ORIGINAL V24
    # --------------------------------------------------------------
    change_vs_original = (
        test_metrics["MAE"]
        - ORIGINAL_V24_TEST_MAE
    )

    improvement_vs_original = (
        100.0
        * (
            ORIGINAL_V24_TEST_MAE
            - test_metrics["MAE"]
        )
        / ORIGINAL_V24_TEST_MAE
    )

    status("")
    status("=" * 110)
    status("COMPARISON WITH ORIGINAL V24")
    status("=" * 110)
    status(
        f"Original V24 Test MAE : {ORIGINAL_V24_TEST_MAE:.6f}"
    )
    status(
        f"Clean V24 Test MAE    : {test_metrics['MAE']:.6f}"
    )
    status(
        f"Change                 : {change_vs_original:+.6f}"
    )
    status(
        f"Improvement             : {improvement_vs_original:+.4f}%"
    )

    # --------------------------------------------------------------
    # DISTANCE-WISE TEST
    # --------------------------------------------------------------
    distance_df = build_distance_table(
        test_gt,
        raw_test_pred,
        test_pred,
    )

    distance_path = OUT / "distance_test.csv"
    distance_df.to_csv(
        distance_path,
        index=False,
    )

    status("")
    status("=" * 110)
    status("DISTANCE-WISE TEST")
    status("=" * 110)
    status(
        distance_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # --------------------------------------------------------------
    # FINAL PUBLICATION-READY SINGLE-ROW RESULT
    # --------------------------------------------------------------
    result_row = pd.DataFrame([{
        "Configuration": "Clean V24",
        "MAE": test_metrics["MAE"],
        "MRE": test_metrics["MRE"],
        "RMSE": test_metrics["RMSE"],
        "RMSLE": test_metrics["RMSLE"],
        "Best_Val_MAE": best_mae,
        "Best_Epoch": best_epoch,
        "Parameters": params,
    }])

    result_path = OUT / "clean_v24_result.csv"
    result_row.to_csv(
        result_path,
        index=False,
    )

    # --------------------------------------------------------------
    # SUMMARY JSON
    # --------------------------------------------------------------
    summary = {
        "experiment": "Clean_V24_RGB_Depth_DirectZ",
        "baseline": "Original V24",
        "controlled_change": "Original Numeric(32) reorganized into Numeric(20) + explicit Geometry(12)",
        "numeric_dim": NUMERIC_DIM,
        "geometry_dim": GEOMETRY_DIM,
        "numeric_keep_indices_zero_based": NUMERIC_KEEP_INDICES,
        "geometry_features": GEOMETRY_NAMES,
        "input": "RGB + Depth",
        "input_channels": 4,
        "bottom_branch": True,
        "adaptive_modality_gate": True,
        "fusion_dim": 272,
        "target": "DIRECT_Z",
        "depth_representation": "GLOBAL_ZSCORE",
        "loss": "SmoothL1 + 0.50 Relative + 0.10 Log",
        "lr": LR,
        "weight_decay": WD,
        "batch": BATCH,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "parameters": params,
        "best_epoch": best_epoch,
        "best_val_mae": float(best_mae),
        "best_val_rmse": float(best_rmse),
        "final_val_metrics": final_val,
        "test_metrics": test_metrics,
        "raw_bottom_test_metrics": raw_test_metrics,
        "original_v24_test_mae_reference": ORIGINAL_V24_TEST_MAE,
        "original_v24_best_val_mae_reference": ORIGINAL_V24_BEST_VAL_MAE,
        "change_vs_original_v24_test_mae": float(change_vs_original),
        "improvement_vs_original_v24_test_mae_percent": float(improvement_vs_original),
        "gate_mean": gate_mean,
        "checkpoint": str(ckpt_path),
        "history": str(history_path),
        "predictions": str(predictions_path),
        "distance_test": str(distance_path),
        "result": str(result_path),
        "runtime_seconds": time.perf_counter() - total_start,
    }

    summary_path = OUT / "summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=4,
        )

    # --------------------------------------------------------------
    # FINAL GATE / RESULT PRINT
    # --------------------------------------------------------------
    status("")
    status("=" * 110)
    status("CLEAN V24 COMPLETE")
    status("=" * 110)
    status(f"Best epoch       : {best_epoch}")
    status(f"Best Val MAE     : {best_mae:.6f}")
    status(f"Test MAE         : {test_metrics['MAE']:.6f}")
    status(f"Test MRE         : {test_metrics['MRE']:.6f}")
    status(f"Test RMSE        : {test_metrics['RMSE']:.6f}")
    status(f"Test RMSLE       : {test_metrics['RMSLE']:.6f}")
    status("")
    status("Gate means:")
    status(f"  Visual   : {gate_mean['visual']:.6f}")
    status(f"  Bottom   : {gate_mean['bottom']:.6f}")
    status(f"  Numeric  : {gate_mean['numeric']:.6f}")
    status(f"  Geometry : {gate_mean['geometry']:.6f}")
    status("")
    status("Feature organization:")
    status("  Numeric  = 20")
    status("  Geometry = 12")
    status("  Total    = 32")
    status("")
    status("Original V24 reference Test MAE:")
    status(f"  {ORIGINAL_V24_TEST_MAE:.6f}")
    status("Clean V24 Test MAE:")
    status(f"  {test_metrics['MAE']:.6f}")
    status("Change vs Original V24:")
    status(f"  {change_vs_original:+.6f}")
    status("Improvement vs Original V24:")
    status(f"  {improvement_vs_original:+.4f}%")
    status("")
    status(f"Results folder : {OUT}")
    status(f"Checkpoint     : {ckpt_path}")
    status(f"Test results   : {result_path}")
    status(f"Predictions    : {predictions_path}")
    status(f"Distance test  : {distance_path}")
    status(f"Summary        : {summary_path}")

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
