r"""
compare_leakfree_vs_original.py - WHERE did the Object-test error go up after removing the overlapping
training images?  Compares the OLD and the NEW (leak-free) model on the same 7,729 test samples,
grouped by whether the test image is one of the frames shared with KITTI Tracking.

Groups (by the test image):
  seq11-20 : identical to a frame of tracking sequences 11-20 (the images removed from train/val)
  other    : identical to a frame of tracking sequences 0-10
  none     : not in KITTI Tracking
Also prints the raw UniDepth bottom-depth MAE per group (the group's inherent difficulty).

Example (one line, PowerShell)
  python scripts/compare_leakfree_vs_original.py --npz resultsy\refinement_yolo_dataset_kitti_od_E22_96x96_bottom_offset10_trimmed.npz --frames frame_matches.csv --old resultsy\Clean_V24_G13_FullEfficientNetB0_Controlled192_42\test_predictions_best_val_mae.csv --new resultsy\Clean_V24_G13_FullEfficientNetB0_Controlled192_LEAKFREE_42\test_predictions_best_val_mae.csv
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--npz", required=True, help="ORIGINAL object dataset (same test rows/order as the clean one)")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    a = ap.parse_args()

    z = np.load(a.npz, allow_pickle=False)
    ids = np.char.zfill(z["image_id"].astype(str), 6)
    test = z["split"].astype(str) == "test"
    tid, gt, bottom = ids[test], z["gt_z"][test].astype(float), z["bottom_depth"][test].astype(float)
    old, new = pd.read_csv(a.old), pd.read_csv(a.new)
    assert len(old) == len(new) == len(tid), (len(old), len(new), len(tid))
    assert np.allclose(old.gt_z.values, gt, atol=1e-4) and np.allclose(new.gt_z.values, gt, atol=1e-4), \
        "test rows are not aligned with the npz order"

    fr = pd.read_csv(a.frames, dtype={"object_image": str}).dropna(subset=["object_image"])
    fr["object_image"] = fr.object_image.str.zfill(6)
    hi = set(fr[fr.sequence >= 11].object_image)
    lo = set(fr[fr.sequence <= 10].object_image) - hi
    grp = np.where(np.isin(tid, list(hi)), "seq11-20", np.where(np.isin(tid, list(lo)), "other(0-10)", "none"))

    e_old, e_new = np.abs(old.pred_z.values - gt), np.abs(new.pred_z.values - gt)
    e_raw = np.abs(np.maximum(bottom, 1e-6) - gt)
    rows = []
    for g in ["seq11-20", "other(0-10)", "none", "ALL"]:
        m = np.ones(len(gt), bool) if g == "ALL" else grp == g
        rows.append({"group": g, "n": int(m.sum()), "raw_UniDepth_MAE": e_raw[m].mean(),
                     "old_MAE": e_old[m].mean(), "new_MAE": e_new[m].mean(),
                     "delta": e_new[m].mean() - e_old[m].mean(),
                     "median_old": np.median(e_old[m]), "median_new": np.median(e_new[m])})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))

    print("\nBy GT distance range (all test samples):")
    bins = [0, 10, 20, 30, 40, 50, 1000]
    lab = ["0-10", "10-20", "20-30", "30-40", "40-50", ">50"]
    cut = pd.cut(gt, bins=bins, labels=lab)
    d2 = pd.DataFrame({"range": cut, "old": e_old, "new": e_new, "raw": e_raw})
    print(d2.groupby("range", observed=True).agg(n=("old", "size"), raw=("raw", "mean"),
                                                 old=("old", "mean"), new=("new", "mean")).round(4).to_string())
    print("\nLargest single errors (new model):")
    top = np.argsort(-e_new)[:8]
    print(pd.DataFrame({"image": tid[top], "gt": gt[top].round(1), "new_pred": new.pred_z.values[top].round(1),
                        "old_pred": old.pred_z.values[top].round(1)}).to_string(index=False))


if __name__ == "__main__":
    main()
