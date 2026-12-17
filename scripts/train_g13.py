# ======================================================================
# CLEAN V24 - CONTROLLED FULL EfficientNet-B0 -> 192-D EXPERIMENT
# ======================================================================
# Purpose
# -------
# Compare the validated Ours visual representation with a controlled
# Full EfficientNet-B0 representation.
#
# Validated Ours visual representation:
#   intermediate EfficientNet levels -> 192-D
#
# Controlled experiment:
#   Full EfficientNet-B0 -> 1280-D -> learned projection -> 192-D
#
# EVERYTHING AFTER THE VISUAL REPRESENTATION IS KEPT THE SAME:
#   Bottom      -> 16-D
#   Numeric20   -> 32-D
#   Geometry13  -> 32-D
#   Fusion      -> 272-D
#   Adaptive gate -> 272 -> 64 -> 4 -> sigmoid
#   Bottleneck regressor -> 128 -> 64 -> 128 -> 32
#   IMPORTANT: the regression-head residual h + up(z) is preserved
#              exactly from the previously working code.
#   Z head -> 32 -> 1
#
# Same protocol is reused from train_common.py:
#   same dataset / split / preprocessing / normalization / loss /
#   optimizer / scheduler / batch size / seed / patience.
#
# Test selection:
#   canonical result = best Validation MAE checkpoint only.
# ======================================================================

import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torchvision.models as tvm

from torch.utils.data import Dataset, DataLoader

import train_common as base


# ======================================================================
# SHARED CONFIGURATION - inherited from validated base
# ======================================================================

SEED = base
BATCH = base.BATCH
EVAL_BATCH = base.EVAL_BATCH
LR = base.LR
WD = base.WD
MAX_EPOCHS = base.MAX_EPOCHS
PATIENCE = base.PATIENCE
REL_W = base.REL_W
LOG_W = base.LOG_W
PATCH_SIZE = base.PATCH_SIZE
PADDING = base.PADDING
KITTI_IMAGE_WIDTH = base.KITTI_IMAGE_WIDTH
KITTI_IMAGE_HEIGHT = base.KITTI_IMAGE_HEIGHT
DEVICE = base.DEVICE
USE_AMP = base.USE_AMP
NUMERIC_DIM = base.NUMERIC_DIM

# ======================================================================
# OUTPUT
# ======================================================================

RESULTS = base.RESULTS
OUT = RESULTS / "Clean_V24_G13_FullEfficientNetB0_Controlled192"
CKPT_DIR = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ======================================================================
# REFERENCE - validated Ours G13
# ======================================================================

REFERENCE_G13 = {
    "MAE": 0.5136350061494299,
    "MRE": 0.027908462339286677,
    "RMSE": 0.9504070784560997,
    "RMSLE": 0.052110978388373384,
}

# ======================================================================
# GEOMETRY13
# ======================================================================

GEOMETRY13_DIM = 13
GEOMETRY13_NAMES = [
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
    "bbox_diagonal/sqrt(W^2+H^2)",
]


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def status(message):
    print(message, flush=True)


# ======================================================================
# GEOMETRY13 BUILDER - identical to previous working experiment
# ======================================================================

def build_geometry13(data):
    W = KITTI_IMAGE_WIDTH
    H = KITTI_IMAGE_HEIGHT

    x1 = data["x1"]
    y1 = data["y1"]
    x2 = data["x2"]
    y2 = data["y2"]

    width = np.maximum(x2 - x1, 1.0)
    height = np.maximum(y2 - y1, 1.0)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    area = width * height
    aspect = width / height
    inv_h = H / height

    bbox_diagonal = np.sqrt(width ** 2 + height ** 2)
    image_diagonal = np.sqrt(W ** 2 + H ** 2)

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
            bbox_diagonal / image_diagonal,
        ],
        axis=1,
    ).astype(np.float32)

    if geometry.shape[1] != GEOMETRY13_DIM:
        raise RuntimeError(f"Geometry13 dimension error: {geometry.shape}")
    if not np.all(np.isfinite(geometry)):
        raise RuntimeError("Geometry13 contains NaN/Inf")

    train_mask = data["train"]

    mean = geometry[train_mask].mean(axis=0).astype(np.float32)
    std = geometry[train_mask].std(axis=0).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)

    normalized = ((geometry - mean) / std).astype(np.float32)

    if not np.all(np.isfinite(normalized)):
        raise RuntimeError("Normalized Geometry13 contains NaN/Inf")

    return normalized, mean, std


# ======================================================================
# DATASET / LOADER - same as previous working experiment
# ======================================================================

class ControlledB0Dataset(Dataset):
    def __init__(self, depth, rgb, numeric, bottom, z_norm, gt, geometry):
        self.depth = torch.from_numpy(depth).contiguous()
        self.rgb = torch.from_numpy(rgb).contiguous()
        self.numeric = torch.from_numpy(numeric).float().contiguous()
        self.bottom = torch.from_numpy(bottom).reshape(-1, 1).float().contiguous()
        self.z_norm = torch.from_numpy(z_norm).reshape(-1, 1).float().contiguous()
        self.gt = torch.from_numpy(gt).reshape(-1, 1).float().contiguous()
        self.geometry = torch.from_numpy(geometry).float().contiguous()

    def __len__(self):
        return len(self.gt)

    def __getitem__(self, idx):
        depth = self.depth[idx].float()
        rgb = self.rgb[idx].float()

        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth.permute(2, 0, 1).contiguous()
        elif depth.ndim != 3 or depth.shape[0] != 1:
            raise RuntimeError(f"Unexpected depth shape: {tuple(depth.shape)}")

        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise RuntimeError(f"Unexpected RGB shape: {tuple(rgb.shape)}")

        return (
            depth,
            rgb,
            self.numeric[idx],
            self.bottom[idx],
            self.z_norm[idx],
            self.gt[idx],
            self.geometry[idx],
        )


def make_loader(
    depth,
    rgb,
    numeric,
    bottom,
    z_norm,
    gt,
    geometry,
    mask,
    shuffle,
    batch_size,
    generator=None,
):
    dataset = ControlledB0Dataset(
        depth[mask],
        rgb[mask],
        numeric[mask],
        bottom[mask],
        z_norm[mask],
        gt[mask],
        geometry[mask],
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=USE_AMP,
    )


# ======================================================================
# RGB 3 -> RGB+Depth 4 - identical adaptation used previously
# ======================================================================

def adapt_first_conv_rgb_depth(conv):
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


# ======================================================================
# FULL EfficientNet-B0 -> 1280 -> PROJECTION TO 192
# ======================================================================

class FullEfficientNetB0VisualControlled192(nn.Module):
    """
    Full EfficientNet-B0 backbone.

    Input:
        B x 4 x 96 x 96

    Backbone output:
        B x 1280 after global average pooling

    Controlled visual representation:
        B x 192 after learned projection

    ImageNet classifier is NOT used.
    """

    def __init__(self):
        super().__init__()

        net = tvm.efficientnet_b0(
            weights=tvm.EfficientNet_B0_Weights.DEFAULT
        )

        net.features[0][0] = adapt_first_conv_rgb_depth(
            net.features[0][0]
        )

        self.features = net.features
        self.pool = net.avgpool

        self.backbone_dim = 1280
        self.output_dim = 192

        # ONLY new visual representation step:
        # 1280 -> 192.
        self.projection = nn.Sequential(
            nn.Linear(1280, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)       # B x 1280
        x = self.projection(x)       # B x 192
        return x


# ======================================================================
# BOTTLENECK MLP - PRESERVED EXACTLY
# ======================================================================
# IMPORTANT:
# This is a SEPARATE residual connection from the internal EfficientNet
# residuals. It is intentionally preserved because it existed in the
# previously working experiment and is part of "everything after the
# visual encoder stays the same".
#
# h = input(x)          -> 128
# z = down(h)           -> 64
# h_res = h + up(z)     -> 128
# out -> 32
# ======================================================================

class BottleneckMLP(nn.Module):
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
        h = self.input(x)       # 128
        z = self.down(h)        # 64
        h = h + self.up(z)      # residual: 128 + 128 -> 128
        return self.out(h)      # 32


# ======================================================================
# CONTROLLED FULL-B0 + G13 + BOTTOM + GATE
# ======================================================================

class CleanV24FullB0G13Controlled192(nn.Module):
    def __init__(self):
        super().__init__()

        # --------------------------------------------------------------
        # Visual branch: Full B0 1280 -> 192
        # --------------------------------------------------------------
        self.visual = FullEfficientNetB0VisualControlled192()
        self.visual_backbone_dim = 1280
        self.visual_dim = 192

        # --------------------------------------------------------------
        # Bottom: 1 -> 16
        # --------------------------------------------------------------
        self.bottom_proj = nn.Sequential(
            nn.Linear(1, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )

        # --------------------------------------------------------------
        # Numeric20: 20 -> 32
        # --------------------------------------------------------------
        self.numeric_proj = nn.Sequential(
            nn.Linear(NUMERIC_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # --------------------------------------------------------------
        # Geometry13: 13 -> 32
        # --------------------------------------------------------------
        self.geometry_proj = nn.Sequential(
            nn.Linear(GEOMETRY13_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        # --------------------------------------------------------------
        # SAME fusion size as Ours: 192 + 16 + 32 + 32 = 272
        # --------------------------------------------------------------
        self.fusion_dim = 192 + 16 + 32 + 32
        assert self.fusion_dim == 272

        # --------------------------------------------------------------
        # SAME adaptive modality gate as the intended Ours design
        # --------------------------------------------------------------
        self.modality_gate = nn.Sequential(
            nn.Linear(self.fusion_dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),
            nn.Sigmoid(),
        )

        # --------------------------------------------------------------
        # SAME bottleneck regression head as previous working code
        # --------------------------------------------------------------
        self.regressor = BottleneckMLP(
            in_dim=self.fusion_dim,
            hidden_dim=128,
            bottleneck_dim=64,
        )

        # --------------------------------------------------------------
        # SAME DIRECT-Z head
        # --------------------------------------------------------------
        self.z_head = nn.Linear(32, 1)

    def forward(self, rgb_depth, bottom_norm, numeric_norm, geometry_norm):
        # 1) visual = 192
        visual = self.visual(rgb_depth)

        # 2) metadata embeddings
        bottom = self.bottom_proj(bottom_norm)          # 16
        numeric = self.numeric_proj(numeric_norm)       # 32
        geometry = self.geometry_proj(geometry_norm)    # 32

        # 3) first fusion = 272
        fused = torch.cat(
            [visual, bottom, numeric, geometry],
            dim=1,
        )

        assert fused.shape[1] == 272

        # 4) adaptive modality gate
        gate = self.modality_gate(fused)  # B x 4

        visual = visual * (1.0 + gate[:, 0:1])
        bottom = bottom * (1.0 + gate[:, 1:2])
        numeric = numeric * (1.0 + gate[:, 2:3])
        geometry = geometry * (1.0 + gate[:, 3:4])

        # 5) second fusion = 272
        fused = torch.cat(
            [visual, bottom, numeric, geometry],
            dim=1,
        )

        assert fused.shape[1] == 272

        # 6) same bottleneck + residual regression head
        hidden = self.regressor(fused)  # B x 32

        # 7) Direct-Z normalized prediction
        z_norm_pred = self.z_head(hidden)  # B x 1

        return z_norm_pred, gate


# ======================================================================
# EVALUATION - identical metric path
# ======================================================================

@torch.no_grad()
def evaluate(model, loader, z_mean, z_std, return_predictions=False):
    model.eval()

    predictions = []
    truths = []
    gates = []

    for depth, rgb, numeric, bottom, _, gt, geometry in loader:
        depth = depth.to(DEVICE, non_blocking=True)
        rgb = rgb.to(DEVICE, non_blocking=True)
        numeric = numeric.to(DEVICE, non_blocking=True)
        bottom = bottom.to(DEVICE, non_blocking=True)
        geometry = geometry.to(DEVICE, non_blocking=True)

        rgb_depth = torch.cat([rgb, depth], dim=1)

        with torch.amp.autocast("cuda", enabled=USE_AMP):
            z_norm_pred, gate = model(
                rgb_depth,
                bottom,
                numeric,
                geometry,
            )
            pred = z_norm_pred * z_std + z_mean

        pred = torch.clamp(pred, min=1e-6)

        predictions.append(pred.float().cpu().numpy().ravel())
        truths.append(gt.numpy().ravel())
        gates.append(gate.float().cpu().numpy())

    predictions = np.concatenate(predictions)
    truths = np.concatenate(truths)
    gates = np.concatenate(gates)

    metrics = base.compute_metrics(truths, predictions)

    if return_predictions:
        return metrics, truths, predictions, gates

    return metrics


# ======================================================================
# CHECKPOINT
# ======================================================================

def make_checkpoint(
    model_state,
    metric_name,
    metric_value,
    metric_epoch,
    best_values,
    best_epochs,
    params,
    depth_mean,
    depth_std,
    z_mean,
    z_std,
    bottom_mean,
    bottom_std,
    numeric_mean,
    numeric_std,
    geometry_mean,
    geometry_std,
):
    return {
        "model": model_state,
        "experiment": "Clean_V24_G13_FullEfficientNetB0_Controlled192",
        "architecture": "Clean-V24-Full-B0-Controlled-192",
        "visual_encoder": "Full EfficientNet-B0 + 1280->192 projection",
        "visual_backbone_feature_dim": 1280,
        "visual_feature_dim": 192,
        "visual_projection": "1280 -> 192",
        "input": "RGB + Depth",
        "input_channels": 4,
        "numeric_dim": NUMERIC_DIM,
        "geometry_dim": GEOMETRY13_DIM,
        "geometry_features": GEOMETRY13_NAMES,
        "numeric_keep_indices_zero_based": base.NUMERIC_KEEP_INDICES,
        "bottom_branch": True,
        "adaptive_modality_gate": True,
        "gate_modalities": ["visual", "bottom", "numeric", "geometry"],
        "fusion_dim": 272,
        "parameterization": "DIRECT_Z",
        "depth_representation": "GLOBAL_ZSCORE",
        "depth_mean": float(depth_mean),
        "depth_std": float(depth_std),
        "z_mean": float(z_mean),
        "z_std": float(z_std),
        "bottom_mean": float(bottom_mean),
        "bottom_std": float(bottom_std),
        "numeric_mean": numeric_mean,
        "numeric_std": numeric_std,
        "geometry_mean": geometry_mean,
        "geometry_std": geometry_std,
        "rgb_mean": base.RGB_MEAN,
        "rgb_std": base.RGB_STD,
        "selected_metric": metric_name,
        "selected_val": float(metric_value),
        "selected_epoch": int(metric_epoch),
        "best_val_mae": None if best_values["MAE"] is None else float(best_values["MAE"]),
        "best_val_mre": None if best_values["MRE"] is None else float(best_values["MRE"]),
        "best_val_rmse": None if best_values["RMSE"] is None else float(best_values["RMSE"]),
        "best_val_rmsle": None if best_values["RMSLE"] is None else float(best_values["RMSLE"]),
        "best_epoch_mae": best_epochs["MAE"],
        "best_epoch_mre": best_epochs["MRE"],
        "best_epoch_rmse": best_epochs["RMSE"],
        "best_epoch_rmsle": best_epochs["RMSLE"],
        "parameters": int(params),
        "relative_weight": REL_W,
        "log_weight": LOG_W,
        "seed": SEED,
        "lr": LR,
        "weight_decay": WD,
        "batch": BATCH,
        "patience": PATIENCE,
        "regression_head_residual": True,
        "regression_head_residual_description": "h(128) + up(z)(128), with z bottleneck 64",
    }


# ======================================================================
# TRAIN ONE MODEL
# ======================================================================

def train_one(
    data,
    depth_patches,
    depth_mean,
    depth_std,
    rgb_patches,
    numeric20,
    numeric_mean,
    numeric_std,
    bottom_norm,
    bottom_mean,
    bottom_std,
    z_norm,
    z_mean,
    z_std,
    geometry13,
    geometry_mean,
    geometry_std,
):
    ckpt_paths = {
        "MAE": CKPT_DIR / "best_val_mae.pth",
        "MRE": CKPT_DIR / "best_val_mre.pth",
        "RMSE": CKPT_DIR / "best_val_rmse.pth",
        "RMSLE": CKPT_DIR / "best_val_rmsle.pth",
    }

    seed_everything(SEED)
    generator = torch.Generator().manual_seed(SEED)

    train_loader = make_loader(
        depth_patches,
        rgb_patches,
        numeric20,
        bottom_norm,
        z_norm,
        data["gt"],
        geometry13,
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
        geometry13,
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
        geometry13,
        data["test"],
        False,
        EVAL_BATCH,
    )

    seed_everything(SEED)
    model = CleanV24FullB0G13Controlled192().to(DEVICE)

    params = sum(p.numel() for p in model.parameters())

    status("")
    status("=" * 110)
    status("TRAINING: Clean V24 G13 + FULL EfficientNet-B0 -> 192 controlled")
    status("=" * 110)
    status("[MODEL] Visual input     : RGB + Depth (4 channels)")
    status("[MODEL] Visual backbone  : Full EfficientNet-B0")
    status("[MODEL] Backbone output  : 1280-D")
    status("[MODEL] Visual projection : 1280 -> 192-D")
    status("[MODEL] Bottom            : 16-D")
    status("[MODEL] Numeric20         : 32-D")
    status("[MODEL] Geometry13        : 32-D")
    status("[MODEL] Fusion            : 272-D")
    status("[MODEL] Gate              : 4 modalities")
    status("[MODEL] Regressor         : SAME bottleneck + residual")
    status(f"[MODEL] Parameters        : {params:,}")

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

    best_values = {"MAE": None, "MRE": None, "RMSE": None, "RMSLE": None}
    best_epochs = {"MAE": None, "MRE": None, "RMSE": None, "RMSLE": None}

    patience_counter = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        batches = 0

        for depth, rgb, numeric, bottom, _, gt, geometry in train_loader:
            depth = depth.to(DEVICE, non_blocking=True)
            rgb = rgb.to(DEVICE, non_blocking=True)
            numeric = numeric.to(DEVICE, non_blocking=True)
            bottom = bottom.to(DEVICE, non_blocking=True)
            gt = gt.to(DEVICE, non_blocking=True)
            geometry = geometry.to(DEVICE, non_blocking=True)

            rgb_depth = torch.cat([rgb, depth], dim=1)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=USE_AMP):
                z_norm_pred, _ = model(
                    rgb_depth,
                    bottom,
                    numeric,
                    geometry,
                )
                z_pred = z_norm_pred * z_std + z_mean
                loss = base.direct_z_loss(z_pred, gt)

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
            f"Epoch {epoch:03d} | Train {train_loss:.5f} | "
            f"Val MAE {val_metrics['MAE']:.5f} | "
            f"Val MRE {val_metrics['MRE']:.5f} | "
            f"Val RMSE {val_metrics['RMSE']:.5f} | "
            f"Val RMSLE {val_metrics['RMSLE']:.5f} | "
            f"LR {current_lr:.2e} | Time {elapsed/60.0:.2f} min"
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

        improved_metrics = []

        for metric_name in ("MAE", "MRE", "RMSE", "RMSLE"):
            value = float(val_metrics[metric_name])
            old = best_values[metric_name]

            if old is None or value < old:
                best_values[metric_name] = value
                best_epochs[metric_name] = epoch
                improved_metrics.append((metric_name, value))

        if improved_metrics:
            current_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            for metric_name, value in improved_metrics:
                torch.save(
                    make_checkpoint(
                        current_state,
                        metric_name,
                        value,
                        epoch,
                        best_values,
                        best_epochs,
                        params,
                        depth_mean,
                        depth_std,
                        z_mean,
                        z_std,
                        bottom_mean,
                        bottom_std,
                        numeric_mean,
                        numeric_std,
                        geometry_mean,
                        geometry_std,
                    ),
                    ckpt_paths[metric_name],
                )

                status(
                    f"  -> BEST VAL {metric_name:5s} SAVED | "
                    f"{value:.6f} | Epoch={epoch}"
                )

        if best_epochs["MAE"] == epoch:
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            status(f"  -> EARLY STOPPING at epoch {epoch}")
            break

    history_path = OUT / "training_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    for metric_name, path in ckpt_paths.items():
        if not path.exists():
            raise RuntimeError(f"Missing checkpoint for {metric_name}: {path}")

    # --------------------------------------------------------------
    # Evaluate all four validation-best checkpoints
    # --------------------------------------------------------------
    all_results = []

    for selected_metric in ("MAE", "MRE", "RMSE", "RMSLE"):
        path = ckpt_paths[selected_metric]
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model"])

        val_metrics = evaluate(model, val_loader, z_mean, z_std, False)
        test_metrics, test_gt, test_pred, test_gate = evaluate(
            model,
            test_loader,
            z_mean,
            z_std,
            True,
        )

        all_results.append({
            "Configuration": "Clean V24 G13 Full EfficientNet-B0 Controlled192",
            "Selected_Val_Metric": selected_metric,
            "Best_Val_Value": float(best_values[selected_metric]),
            "Best_Epoch": int(best_epochs[selected_metric]),
            "Val_MAE": float(val_metrics["MAE"]),
            "Val_MRE": float(val_metrics["MRE"]),
            "Val_RMSE": float(val_metrics["RMSE"]),
            "Val_RMSLE": float(val_metrics["RMSLE"]),
            "Test_MAE": float(test_metrics["MAE"]),
            "Test_MRE": float(test_metrics["MRE"]),
            "Test_RMSE": float(test_metrics["RMSE"]),
            "Test_RMSLE": float(test_metrics["RMSLE"]),
            "Test_AbsRel": float(test_metrics["AbsRel"]),
            "Test_SqRel": float(test_metrics["SqRel"]),
            "Test_delta1": float(test_metrics["delta1"]),
            "Checkpoint": str(path),
        })

        status(
            f"[Val-best {selected_metric}] Epoch={best_epochs[selected_metric]} | "
            f"Test MAE={test_metrics['MAE']:.6f} | "
            f"MRE={test_metrics['MRE']:.6f} | "
            f"RMSE={test_metrics['RMSE']:.6f} | "
            f"RMSLE={test_metrics['RMSLE']:.6f}"
        )

    all_results_path = OUT / "all_val_best_test_results.csv"
    pd.DataFrame(all_results).to_csv(all_results_path, index=False)

    # --------------------------------------------------------------
    # Canonical = best Validation MAE
    # --------------------------------------------------------------
    mae_checkpoint = torch.load(
        ckpt_paths["MAE"],
        map_location=DEVICE,
        weights_only=False,
    )
    model.load_state_dict(mae_checkpoint["model"])

    canonical_test_metrics, test_gt, test_pred, test_gate = evaluate(
        model,
        test_loader,
        z_mean,
        z_std,
        True,
    )

    canonical_val_metrics = evaluate(
        model,
        val_loader,
        z_mean,
        z_std,
        False,
    )

    gate_mean = {
        "visual": float(test_gate[:, 0].mean()),
        "bottom": float(test_gate[:, 1].mean()),
        "numeric": float(test_gate[:, 2].mean()),
        "geometry": float(test_gate[:, 3].mean()),
    }

    # --------------------------------------------------------------
    # Raw bottom baseline and distance analysis - same as prior code
    # --------------------------------------------------------------
    raw_test_gt = data["gt"][data["test"]]
    raw_test_pred = np.maximum(data["bottom"][data["test"]], 1e-6)

    raw_metrics = base.compute_metrics(raw_test_gt, raw_test_pred)

    if not np.allclose(test_gt, raw_test_gt, atol=0.0, rtol=0.0):
        raise RuntimeError("Test GT ordering mismatch.")

    distance_df = base.build_distance_table(
        test_gt,
        raw_test_pred,
        test_pred,
    )
    distance_path = OUT / "distance_test_best_val_mae.csv"
    distance_df.to_csv(distance_path, index=False)

    predictions_path = OUT / "test_predictions_best_val_mae.csv"
    pd.DataFrame({
        "gt_z": test_gt,
        "pred_z": test_pred,
        "error": test_pred - test_gt,
        "abs_error": np.abs(test_pred - test_gt),
        "gate_visual": test_gate[:, 0],
        "gate_bottom": test_gate[:, 1],
        "gate_numeric": test_gate[:, 2],
        "gate_geometry": test_gate[:, 3],
    }).to_csv(predictions_path, index=False)

    deltas = {
        metric: float(
            canonical_test_metrics[metric] - REFERENCE_G13[metric]
        )
        for metric in ("MAE", "MRE", "RMSE", "RMSLE")
    }

    summary = {
        "experiment": "Clean_V24_G13_FullEfficientNetB0_Controlled192",
        "purpose": (
            "Controlled comparison between the validated intermediate-feature "
            "G13 visual representation and the full EfficientNet-B0 final "
            "representation projected to the same 192-D visual size."
        ),
        "previous_validated_g13": REFERENCE_G13,
        "visual_encoder": {
            "type": "Full EfficientNet-B0 + projection",
            "pretrained": True,
            "weights": "EfficientNet_B0_Weights.DEFAULT",
            "input_channels": 4,
            "backbone_final_feature_channels": 1280,
            "pooling": "AdaptiveAvgPool2d(1)",
            "backbone_output_dim": 1280,
            "projection": "1280 -> 192",
            "output_dim": 192,
            "classifier_used": False,
        },
        "metadata": {
            "numeric_dim": NUMERIC_DIM,
            "numeric_projected_dim": 32,
            "geometry_dim": GEOMETRY13_DIM,
            "geometry_projected_dim": 32,
            "bottom_projected_dim": 16,
        },
        "fusion": {
            "visual_dim": 192,
            "bottom_dim": 16,
            "numeric_dim": 32,
            "geometry_dim": 32,
            "fusion_dim": 272,
        },
        "gate": {
            "enabled": True,
            "input_dim": 272,
            "hidden_dim": 64,
            "output_dim": 4,
            "modalities": ["visual", "bottom", "numeric", "geometry"],
        },
        "regressor": {
            "input_dim": 272,
            "hidden_dim": 128,
            "bottleneck_dim": 64,
            "output_dim": 32,
            "residual": True,
            "residual_formula": "h_res = h + f_up(z)",
        },
        "z_head": {
            "input_dim": 32,
            "output_dim": 1,
        },
        "protocol": {
            "seed": SEED,
            "input": "RGB + Depth",
            "input_channels": 4,
            "numeric_dim": NUMERIC_DIM,
            "geometry_dim": GEOMETRY13_DIM,
            "bottom": True,
            "adaptive_gate": True,
            "target": "DIRECT_Z",
            "loss": f"SmoothL1 + {REL_W:.2f} Relative + {LOG_W:.2f} Log",
            "lr": LR,
            "weight_decay": WD,
            "batch": BATCH,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "scheduler_metric": "Validation MAE",
            "early_stopping_metric": "Validation MAE",
            "test_used_for_selection": False,
        },
        "parameters": int(params),
        "best_epochs_by_val_metric": {k: int(v) for k, v in best_epochs.items()},
        "best_values_by_val_metric": {k: float(v) for k, v in best_values.items()},
        "canonical_selection": "Best Validation MAE",
        "canonical_val_metrics": canonical_val_metrics,
        "canonical_test_metrics": canonical_test_metrics,
        "raw_bottom_test_metrics": raw_metrics,
        "gate_mean": gate_mean,
        "difference_from_previous_validated_g13": deltas,
        "checkpoints": {k: str(v) for k, v in ckpt_paths.items()},
        "history": str(history_path),
        "predictions": str(predictions_path),
        "distance_test": str(distance_path),
        "all_val_best_test_results": str(all_results_path),
    }

    summary_path = OUT / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    # --------------------------------------------------------------
    # Final report
    # --------------------------------------------------------------
    status("")
    status("=" * 110)
    status("FINAL - CONTROLLED FULL EfficientNet-B0 -> 192 G13")
    status("=" * 110)
    status("Visual backbone output : 1280-D")
    status("Visual projection      : 1280 -> 192-D")
    status("Bottom representation  : 16-D")
    status("Numeric representation : 32-D")
    status("Geometry representation: 32-D")
    status("Fusion representation  : 272-D")
    status("Regressor residual     : YES (same as previous working code)")
    status(f"Parameters             : {params:,}")
    status("")
    status(f"Best Val MAE  : {best_values['MAE']:.6f} (Epoch {best_epochs['MAE']})")
    status(f"Best Val MRE  : {best_values['MRE']:.6f} (Epoch {best_epochs['MRE']})")
    status(f"Best Val RMSE : {best_values['RMSE']:.6f} (Epoch {best_epochs['RMSE']})")
    status(f"Best Val RMSLE: {best_values['RMSLE']:.6f} (Epoch {best_epochs['RMSLE']})")
    status("")
    status(f"Canonical Test MAE  : {canonical_test_metrics['MAE']:.6f}")
    status(f"Canonical Test MRE  : {canonical_test_metrics['MRE']:.6f}")
    status(f"Canonical Test RMSE : {canonical_test_metrics['RMSE']:.6f}")
    status(f"Canonical Test RMSLE: {canonical_test_metrics['RMSLE']:.6f}")
    status("")
    status("Previous validated G13:")
    status(f"  MAE   = {REFERENCE_G13['MAE']:.6f}")
    status(f"  MRE   = {REFERENCE_G13['MRE']:.6f}")
    status(f"  RMSE  = {REFERENCE_G13['RMSE']:.6f}")
    status(f"  RMSLE = {REFERENCE_G13['RMSLE']:.6f}")
    status("")
    status("Full-B0-Controlled192 minus previous G13:")
    status(f"  MAE   = {deltas['MAE']:+.6f}")
    status(f"  MRE   = {deltas['MRE']:+.6f}")
    status(f"  RMSE  = {deltas['RMSE']:+.6f}")
    status(f"  RMSLE = {deltas['RMSLE']:+.6f}")
    status("")
    status("Independent checkpoints:")
    for metric_name, path in ckpt_paths.items():
        status(f"  {metric_name:5s}: {path}")
    status("")
    status(f"[SAVED] {all_results_path}")
    status(f"[SAVED] {predictions_path}")
    status(f"[SAVED] {distance_path}")
    status(f"[SAVED] {summary_path}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ======================================================================
# MAIN
# ======================================================================

def main():
    start = time.perf_counter()
    seed_everything(SEED)

    status("=" * 110)
    status("CLEAN V24 - G13 + FULL EfficientNet-B0 -> 192 CONTROL")
    status("=" * 110)
    status("[CONTROL] Same validated G13 protocol and same downstream architecture.")
    status("[CONTROL] Only visual representation changes: Full B0 1280 -> 192.")
    status("[CONTROL] Fusion remains 272-D.")
    status("[CONTROL] Regression bottleneck + residual remains unchanged.")
    status("[CONTROL] Test is NOT used for model selection.")
    status("[CONTROL] Four independent validation-best checkpoints.")
    status("")

    # 1/6 DATASET
    status("[1/6] Loading dataset...")
    data = base.load_npz_data()
    status(
        f"Train={int(data['train'].sum())} | "
        f"Val={int(data['val'].sum())} | "
        f"Test={int(data['test'].sum())}"
    )

    # 2/6 DEPTH
    status("[2/6] Preparing depth...")
    raw_depth = base.reconstruct_raw_depth_patches(data)
    depth_patches, depth_mean, depth_std = base.build_global_zscore(
        raw_depth,
        data["train"],
    )
    status(f"Depth mean={depth_mean:.6f} | std={depth_std:.6f}")

    # 3/6 RGB
    status("[3/6] Preparing RGB...")
    rgb_patches = base.reconstruct_rgb_patches(data)
    status(f"RGB shape={rgb_patches.shape}")

    # 4/6 NUMERIC20 + GEOMETRY13
    status("[4/6] Preparing Numeric20 + Geometry13...")
    numeric20, numeric_mean, numeric_std = base.build_numeric20(data)
    geometry13, geometry_mean, geometry_std = build_geometry13(data)
    status(f"Numeric shape={numeric20.shape}")
    status(f"Geometry shape={geometry13.shape}")

    # 5/6 BOTTOM + DIRECT-Z
    status("[5/6] Preparing Bottom + Direct-Z target...")
    bottom_norm, bottom_mean, bottom_std = base.normalize_bottom(data)
    z_norm, z_mean, z_std = base.build_z_target(data)
    status(f"Bottom mean={bottom_mean:.6f} | std={bottom_std:.6f}")
    status(f"Z mean={z_mean:.6f} | std={z_std:.6f}")

    # 6/6 TRAIN
    status("[6/6] Training CONTROLLED Full EfficientNet-B0 -> 192 G13...")
    train_one(
        data=data,
        depth_patches=depth_patches,
        depth_mean=depth_mean,
        depth_std=depth_std,
        rgb_patches=rgb_patches,
        numeric20=numeric20,
        numeric_mean=numeric_mean,
        numeric_std=numeric_std,
        bottom_norm=bottom_norm,
        bottom_mean=bottom_mean,
        bottom_std=bottom_std,
        z_norm=z_norm,
        z_mean=z_mean,
        z_std=z_std,
        geometry13=geometry13,
        geometry_mean=geometry_mean,
        geometry_std=geometry_std,
    )

    runtime = time.perf_counter() - start
    summary_path = OUT / "summary.json"

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    summary["runtime_seconds"] = runtime

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    status("")
    status(f"Runtime = {runtime / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()
