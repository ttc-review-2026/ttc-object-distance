"""
g13_inference.py - torch-side components: YOLO11m detector, UniDepthV2 (online)
and the G13 gated-fusion distance network.

The G13 architecture below is copied from the training script
(Full EfficientNet-B0 -> 1280 -> 192, 4-channel RGB+Depth input, gated fusion
272-D, bottleneck MLP, Direct-Z head). The checkpoint stores all normalisation
statistics, so no dataset files are needed at inference time.
"""
import math
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

import ttc_core as core

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


# --------------------------------------------------------------------------
# G13 network
# --------------------------------------------------------------------------
def _adapt_first_conv_rgb_depth(conv):
    old = conv.weight.data.clone()
    new = nn.Conv2d(4, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, conv.dilation, conv.groups,
                    bias=(conv.bias is not None), padding_mode=conv.padding_mode)
    with torch.no_grad():
        new.weight[:, :3].copy_(old)
        new.weight[:, 3:4].copy_(old.mean(dim=1, keepdim=True))
        new.weight.mul_(math.sqrt(3.0 / 4.0))
        if conv.bias is not None:
            new.bias.copy_(conv.bias.data)
    return new


class _Visual(nn.Module):
    def __init__(self):
        super().__init__()
        net = tvm.efficientnet_b0(weights=None)   # weights come from the checkpoint
        net.features[0][0] = _adapt_first_conv_rgb_depth(net.features[0][0])
        self.features = net.features
        self.pool = net.avgpool
        self.projection = nn.Sequential(nn.Linear(1280, 192), nn.LayerNorm(192), nn.GELU())

    def forward(self, x):
        x = self.pool(self.features(x))
        return self.projection(torch.flatten(x, 1))


class _BottleneckMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, bottleneck_dim=64):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.down = nn.Sequential(nn.Linear(hidden_dim, bottleneck_dim), nn.LayerNorm(bottleneck_dim), nn.GELU())
        self.up = nn.Sequential(nn.Linear(bottleneck_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.out = nn.Sequential(nn.Linear(hidden_dim, 32), nn.GELU())

    def forward(self, x):
        h = self.input(x)
        z = self.down(h)
        h = h + self.up(z)
        return self.out(h)


class G13Network(nn.Module):
    def __init__(self, numeric_dim=20):
        super().__init__()
        self.visual = _Visual()
        self.bottom_proj = nn.Sequential(nn.Linear(1, 16), nn.LayerNorm(16), nn.GELU())
        self.numeric_proj = nn.Sequential(nn.Linear(numeric_dim, 32), nn.LayerNorm(32), nn.GELU())
        self.geometry_proj = nn.Sequential(nn.Linear(13, 32), nn.LayerNorm(32), nn.GELU())
        self.modality_gate = nn.Sequential(nn.Linear(272, 64), nn.GELU(),
                                           nn.Linear(64, 4), nn.Sigmoid())
        self.regressor = _BottleneckMLP(272, 128, 64)
        self.z_head = nn.Linear(32, 1)

    def forward(self, rgb_depth, bottom, numeric, geometry):
        v = self.visual(rgb_depth)
        b = self.bottom_proj(bottom)
        n = self.numeric_proj(numeric)
        g = self.geometry_proj(geometry)
        gate = self.modality_gate(torch.cat([v, b, n, g], dim=1))
        fused = torch.cat([v * (1 + gate[:, 0:1]), b * (1 + gate[:, 1:2]),
                           n * (1 + gate[:, 2:3]), g * (1 + gate[:, 3:4])], dim=1)
        return self.z_head(self.regressor(fused)), gate


class G13Distance:
    """Loads best_val_mae.pth and predicts object distance Z (metres)."""

    def __init__(self, checkpoint_path):
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if ck.get("architecture") != "Clean-V24-Full-B0-Controlled-192":
            raise RuntimeError(
                f"Unexpected checkpoint architecture: {ck.get('architecture')!r}. "
                "Use the Full-EfficientNet-B0 G13 'best_val_mae.pth'.")
        if ck.get("geometry_dim") != 13 or ck.get("numeric_dim") != 20:
            raise RuntimeError("Checkpoint is not Numeric20 + Geometry13.")
        self.keep = list(ck.get("numeric_keep_indices", core.NUMERIC_KEEP_INDICES))
        self.depth_mean = float(ck["depth_mean"])
        self.depth_std = float(ck["depth_std"])
        self.z_mean = float(ck["z_mean"])
        self.z_std = float(ck["z_std"])
        self.bottom_mean = float(ck["bottom_mean"])
        self.bottom_std = float(ck["bottom_std"])
        self.numeric_mean = np.asarray(ck["numeric_mean"], dtype=np.float32)
        self.numeric_std = np.asarray(ck["numeric_std"], dtype=np.float32)
        self.geometry_mean = np.asarray(ck["geometry_mean"], dtype=np.float32)
        self.geometry_std = np.asarray(ck["geometry_std"], dtype=np.float32)

        self.model = G13Network(len(self.keep)).to(DEVICE)
        self.model.load_state_dict(ck["model"], strict=True)
        self.model.eval()

    def prepare(self, rgb, depth, box_kitti, class_name, confidence):
        """rgb: HxWx3 uint8 RGB; depth: HxW float32 metres (same frame);
        box_kitti: (x1,y1,x2,y2) already converted to KITTI pixel coordinates."""
        x1, y1, x2, y2 = [float(v) for v in box_kitti]
        dh, dw = depth.shape
        dx1, dy1, dx2, dy2 = core.scale_bbox(x1, y1, x2, y2, dw, dh)

        depth_in = core.build_depth_patch(depth, dx1, dy1, dx2, dy2,
                                          self.depth_mean, self.depth_std)
        stats = core.extract_bottom_depth(depth, dx1, dy1, dx2, dy2)
        if stats is None:
            raise RuntimeError("No valid bottom-centre depth.")
        bottom = np.asarray([(stats["Z"] - self.bottom_mean) / self.bottom_std],
                            dtype=np.float32)
        n32 = core.build_numeric32(x1, y1, x2, y2, stats,
                                   core.CLASS_MAPPING[class_name], confidence)
        numeric = ((n32[self.keep] - self.numeric_mean) / self.numeric_std).astype(np.float32)
        geom = ((core.build_geometry13(x1, y1, x2, y2) - self.geometry_mean)
                / self.geometry_std).astype(np.float32)
        rgb_patch = core.build_rgb_patch(rgb, x1, y1, x2, y2)
        return {"depth": depth_in, "rgb": rgb_patch, "bottom": bottom,
                "numeric": numeric, "geometry": geom, "raw_depth_z": stats["Z"]}

    @torch.no_grad()
    def predict(self, items):
        if not items:
            return np.zeros(0, dtype=np.float32)

        def stack(key):
            return torch.from_numpy(np.stack([i[key] for i in items])).to(DEVICE)

        x = torch.cat([stack("rgb"), stack("depth")], dim=1)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            z_norm, _ = self.model(x, stack("bottom"), stack("numeric"), stack("geometry"))
            z = z_norm * self.z_std + self.z_mean
        return torch.clamp(z, min=1e-6).float().cpu().numpy().reshape(-1)


# --------------------------------------------------------------------------
# Detector and depth model
# --------------------------------------------------------------------------
class YoloDetector:
    def __init__(self, weights, conf=0.10, iou=0.70, imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        names = self.model.names
        items = names.items() if isinstance(names, dict) else enumerate(names)
        self.class_names = {int(k): core.normalize_class_name(v) for k, v in items}
        if not any(n in core.VALID_CLASSES for n in self.class_names.values()):
            raise RuntimeError(f"YOLO class names do not match KITTI classes: {self.class_names}")

    def predict(self, bgr):
        res = self.model.predict(source=bgr, conf=self.conf, iou=self.iou,
                                 imgsz=self.imgsz, device=0 if DEVICE.type == "cuda" else "cpu",
                                 verbose=False)
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return []
        b = res[0].boxes
        out = []
        for box, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                             b.cls.cpu().numpy().astype(int)):
            name = self.class_names.get(int(c))
            if name not in core.VALID_CLASSES:
                continue
            x1, y1, x2, y2 = map(float, box)
            if x2 <= x1 or y2 <= y1:
                continue
            out.append({"box": (x1, y1, x2, y2), "conf": float(s), "name": name})
        return out


class UniDepth:
    """UniDepthV2 (ViT-S/14), run online on the frame (no camera intrinsics given,
    exactly as in the experiments)."""

    def __init__(self, model_id="lpiccinelli/unidepth-v2-vits14", repo_path=None, resolution_level=None):
        if repo_path:
            sys.path.insert(0, str(repo_path))
        try:
            from unidepth.models import UniDepthV2
        except ImportError as e:
            raise ImportError(
                "UniDepth is not importable. Clone https://github.com/lpiccinelli-eth/UniDepth "
                "and either `pip install -e .` it or pass --unidepth-path <clone folder>.") from e
        self.model = UniDepthV2.from_pretrained(model_id).to(DEVICE).eval()
        if resolution_level is not None:      # speed knob of UniDepthV2 (lower = faster, coarser); UNTESTED for accuracy
            self.model.resolution_level = resolution_level

    @torch.no_grad()
    def depth(self, rgb):
        t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        pred = self.model.infer(t)
        return pred["depth"].squeeze().float().cpu().numpy()
