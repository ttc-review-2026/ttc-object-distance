# ======================================================================
# permutation_importance.py - how much does each input group matter? (test set, original model)
#
# No training. Loads the trained ORIGINAL model (the one behind MAE 0.490 m) and, for each input group,
# randomly shuffles that group ACROSS the test samples (so the model receives a valid but wrong value for
# the group) and measures how much the test MAE grows. Repeated several times (different shuffles).
#
# Groups: RGB patch | depth patch | bottom depth | numeric features | geometry features |
#         all depth-derived (depth patch + bottom + numeric) | all visual (RGB + depth patch).
# Note: groups carry partly redundant information (e.g. bottom depth also appears in the numeric features),
#       so a single-group shuffle UNDER-states its total value; the combined groups show the joint effect.
#
# Run (one line, project root; the ORIGINAL training scripts must be in scripts/):
#   python scripts/permutation_importance.py --ckpt "resultsy\Clean_V24_G13_FullEfficientNetB0_Controlled192_42\checkpoints\best_val_mae.pth"
# Output: next to the checkpoint's parent folder: permutation_importance.csv / .txt
# ======================================================================
import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
import torch                                          # noqa: E402
from torch.utils.data import DataLoader               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--g13-module", default="train_g13")
    a = ap.parse_args()

    g13 = importlib.import_module(a.g13_module)
    base = g13.base
    dev = g13.DEVICE

    print("Loading data (same preprocessing as training)...", flush=True)
    data = base.load_npz_data()
    raw_depth = base.reconstruct_raw_depth_patches(data)
    depth_patches, _, _ = base.build_global_zscore(raw_depth, data["train"])
    rgb_patches = base.reconstruct_rgb_patches(data)
    numeric20, _, _ = base.build_numeric20(data)
    geometry13, _, _ = g13.build_geometry13(data)
    bottom_norm, _, _ = base.normalize_bottom(data)
    z_norm, z_mean, z_std = base.build_z_target(data)
    m = data["test"]
    ds = g13.ControlledB0Dataset(depth_patches[m], rgb_patches[m], numeric20[m], bottom_norm[m],
                                 z_norm[m], data["gt"][m], geometry13[m])
    parts = {"depth": [], "rgb": [], "numeric": [], "bottom": [], "geometry": [], "gt": []}
    for depth, rgb, numeric, bottom, _, gt, geometry in DataLoader(ds, batch_size=512, shuffle=False):
        for k, v in zip(parts, (depth, rgb, numeric, bottom, geometry, gt)):
            parts[k].append(v)
    T = {k: torch.cat(v) for k, v in parts.items()}
    N = len(T["gt"])
    print(f"test samples: {N}", flush=True)

    model = g13.CleanV24FullB0G13Controlled192().to(dev)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    @torch.no_grad()
    def mae(tens):
        pred = []
        for i in range(0, N, 512):
            sl = slice(i, i + 512)
            x = torch.cat([tens["rgb"][sl], tens["depth"][sl]], dim=1).to(dev)
            with torch.amp.autocast("cuda", enabled=g13.USE_AMP):
                zp, _ = model(x, tens["bottom"][sl].to(dev), tens["numeric"][sl].to(dev),
                              tens["geometry"][sl].to(dev))
                p = zp * z_std + z_mean
            pred.append(torch.clamp(p, min=1e-6).float().cpu().numpy().ravel())
        return float(base.compute_metrics(T["gt"].numpy().ravel(), np.concatenate(pred))["MAE"])

    ref = mae(T)
    print(f"reference test MAE (no shuffling): {ref:.4f} m\n", flush=True)

    groups = {
        "RGB patch": ["rgb"],
        "depth patch": ["depth"],
        "bottom depth": ["bottom"],
        "numeric features": ["numeric"],
        "geometry features": ["geometry"],
        "all visual (RGB + depth patch)": ["rgb", "depth"],
        "all depth-derived (patch + bottom + numeric)": ["depth", "bottom", "numeric"],
    }
    rng = np.random.default_rng(a.seed)
    rows = []
    for name, keys in groups.items():
        vals = []
        for _ in range(a.repeats):
            perm = torch.from_numpy(rng.permutation(N))
            tens = dict(T)
            for k in keys:                         # same permutation for the keys of one group
                tens[k] = T[k][perm]
            vals.append(mae(tens))
        v = np.array(vals)
        rows.append({"group": name, "MAE_shuffled_m": v.mean(), "MAE_sd": v.std(ddof=1) if len(v) > 1 else 0.0,
                     "increase_m": v.mean() - ref, "increase_x": v.mean() / ref})
        print(f"{name:48s} MAE {v.mean():8.3f} m (+-{rows[-1]['MAE_sd']:.3f})  increase {v.mean() - ref:+8.3f} m  x{v.mean() / ref:6.1f}",
              flush=True)

    res = pd.DataFrame(rows)
    out = a.ckpt.parent.parent
    res.to_csv(out / "permutation_importance.csv", index=False)
    (out / "permutation_importance.txt").write_text(
        f"reference MAE {ref:.4f} m, repeats {a.repeats}\n" + res.round(4).to_string(index=False), encoding="utf-8")
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
