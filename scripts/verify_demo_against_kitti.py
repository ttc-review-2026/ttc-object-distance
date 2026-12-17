r"""
verify_demo_against_kitti.py - checks that the standalone demo code reproduces the
distances saved by the paper's KITTI experiment (frame_depth_predictions.csv).

For rows of that CSV (same YOLO boxes, same confidence) it computes G13 distance
  A) from the SAVED depth maps (.npy)      -> must equal the CSV's g13_z   (tests the code port)
  B) from ONLINE UniDepth on the frame     -> shows the effect of live depth (demo mode)

Example
  python scripts/verify_demo_against_kitti.py ^
     --csv  resultsy\G13_FullB0_Controlled192_42_FACT_bottomB_confREAL_YOLO11m_BBOX_KITTI_Tracking_TTC\frame_depth_predictions.csv ^
     --images KITTI\data_tracking_image_2\training\image_02 ^
     --depth  UniDepth-main\depth_maps_npy ^
     --g13 resultsy\Clean_V24_G13_FullEfficientNetB0_Controlled192_42\checkpoints\best_val_mae.pth ^
     --sequence 11 --max-rows 300 --unidepth-path UniDepth-main
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
for _c in (_here, _here / "src", _here.parent / "src", _here.parent / "repo" / "src",
           _here.parent / "repo_demo" / "repo" / "src"):
    if (_c / "ttc_core.py").exists():
        sys.path.insert(0, str(_c))
        break
else:
    raise SystemExit("Cannot find ttc_core.py / g13_inference.py / bytetrack_lite.py. "
                     "Copy them next to this script (or into a 'src' folder next to its parent).")
import ttc_core as core                                   # noqa: E402

ID2NAME = {v: k for k, v in core.CLASS_MAPPING.items()}


def find_depth(root, seq, frame):
    for p in (root / f"{seq:04d}" / f"{frame:06d}.npy", root / f"{seq:04d}" / f"{frame}.npy",
              root / f"{seq:04d}_{frame:06d}.npy", root / f"{seq}_{frame}.npy", root / f"{frame:06d}.npy"):
        if p.exists():
            return p
    m = list(root.rglob(f"{seq:04d}_{frame:06d}.npy"))
    return m[0] if len(m) == 1 else None


def stats(name, ref, new):
    d = new - ref
    print(f"{name}: n={len(d)}  MAE={np.mean(np.abs(d)):.4f} m  max|diff|={np.max(np.abs(d)):.4f} m  "
          f"median rel diff={np.median(np.abs(d) / ref) * 100:.3f} %  corr={np.corrcoef(ref, new)[0, 1]:.5f}")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--depth", required=True)
    ap.add_argument("--g13", required=True)
    ap.add_argument("--sequence", type=int, default=11)
    ap.add_argument("--max-rows", type=int, default=300)
    ap.add_argument("--unidepth-id", default="lpiccinelli/unidepth-v2-vits14")
    ap.add_argument("--unidepth-path", default=None)
    ap.add_argument("--skip-online", action="store_true")
    ap.add_argument("--out", default="comparison.csv")
    a = ap.parse_args()

    from g13_inference import G13Distance, UniDepth
    df = pd.read_csv(a.csv)
    df = df[df["sequence"] == a.sequence].sort_values(["frame", "track_id"]).head(a.max_rows)
    print(f"{len(df)} rows from sequence {a.sequence}")

    g13 = G13Distance(a.g13)
    ud = None if a.skip_online else UniDepth(a.unidepth_id, a.unidepth_path)
    img_root, depth_root = Path(a.images), Path(a.depth)

    rows = []
    cache = {}
    for frame, g in df.groupby("frame"):
        seq = a.sequence
        bgr = cv2.imread(str(img_root / f"{seq:04d}" / f"{int(frame):06d}.png"))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dp = find_depth(depth_root, seq, int(frame))
        if dp is None:
            continue
        depth_saved = np.load(dp).astype(np.float32)
        depth_live = ud.depth(rgb) if ud else None
        for r in g.itertuples(index=False):
            box = (r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2)
            name = ID2NAME[int(r.class_id)]
            try:
                zs = g13.predict([g13.prepare(rgb, depth_saved, box, name, r.yolo_confidence)])[0]
                zl = (g13.predict([g13.prepare(rgb, depth_live, box, name, r.yolo_confidence)])[0]
                      if ud else np.nan)
            except RuntimeError:
                continue
            rows.append({"frame": int(frame), "track_id": int(r.track_id), "csv_g13_z": r.g13_z,
                         "port_saved_depth_z": float(zs), "online_depth_z": float(zl),
                         "csv_baseline_z": r.baseline_z, "gt_z": r.gt_z})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"\nSaved {len(out)} rows -> {a.out}\n")
    ref = out["csv_g13_z"].to_numpy()
    stats("A) port + saved depth vs CSV g13_z   (expect ~0)", ref, out["port_saved_depth_z"].to_numpy())
    if ud:
        stats("B) online UniDepth    vs CSV g13_z   (demo mode)", ref, out["online_depth_z"].to_numpy())
        gt = out["gt_z"].to_numpy()
        print(f"   MAE vs GT  - CSV (paper): {np.mean(np.abs(ref - gt)):.3f} m | "
              f"port+saved: {np.mean(np.abs(out['port_saved_depth_z'] - gt)):.3f} m | "
              f"online: {np.mean(np.abs(out['online_depth_z'] - gt)):.3f} m")


if __name__ == "__main__":
    main()
