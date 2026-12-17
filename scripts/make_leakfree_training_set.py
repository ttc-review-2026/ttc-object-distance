r"""
make_leakfree_training_set.py - builds a leakage-free training set for the distance network.

Removes from the chosen splits (default: train + val) every sample whose KITTI-Object image is
pixel-identical to a frame of the KITTI-Tracking sequences listed by --min-seq / --max-seq
(default 11-20 = the test sequences of the TTC evaluation). The Object TEST split is kept
unchanged, so object-level results stay comparable.

Example (one line)
  python scripts/make_leakfree_training_set.py --npz resultsy\refinement_yolo_dataset_kitti_od_E22_96x96_bottom_offset10_trimmed.npz --frames frame_matches.csv --out resultsy\refinement_yolo_dataset_kitti_od_E22_96x96_bottom_offset10_trimmed_LEAKFREE.npz
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--frames", required=True, help="frame_matches.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-seq", type=int, default=11)
    ap.add_argument("--max-seq", type=int, default=20)
    ap.add_argument("--splits", default="train,val", help="splits to clean (comma separated)")
    a = ap.parse_args()

    fr = pd.read_csv(a.frames, dtype={"object_image": str})
    fr = fr[(fr.sequence >= a.min_seq) & (fr.sequence <= a.max_seq) & fr.object_image.notna()]
    bad = set(fr.object_image.astype(str).str.zfill(6))
    print(f"Object images identical to tracking sequences {a.min_seq}-{a.max_seq}: {len(bad)}")

    z = np.load(a.npz, allow_pickle=False)
    ids = np.char.zfill(z["image_id"].astype(str), 6)
    split = z["split"].astype(str)
    n = len(ids)
    drop = np.isin(ids, list(bad)) & np.isin(split, a.splits.split(","))
    keep = ~drop
    print(f"samples: {n} -> {int(keep.sum())}  (removed {int(drop.sum())})")
    for s in ("train", "val", "test"):
        print(f"  {s}: {int((split == s).sum())} -> {int(((split == s) & keep).sum())}")
    out = {}
    for k in z.files:
        arr = z[k]
        out[k] = arr[keep] if arr.ndim >= 1 and arr.shape[0] == n else arr
    np.savez_compressed(a.out, **out)
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
