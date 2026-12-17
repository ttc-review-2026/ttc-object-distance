r"""
nearest_frame_gap.py - how close is every KITTI-Tracking frame to a KITTI-Object TRAINING image
of the same sequence?  (quantifies the "near-duplicate" leakage beyond exact copies)

For each tracking frame (default: test sequences 11-20) it finds the nearest frame, in the same
sequence, that is identical to an Object image of the chosen split(s), and reports the gap in frames
(10 frames = 1 s).

Example (one line)
  python scripts/nearest_frame_gap.py --frames frame_matches.csv
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--min-seq", type=int, default=11)
    ap.add_argument("--max-seq", type=int, default=20)
    ap.add_argument("--splits", default="train,val", help="Object splits counted as 'seen in training'")
    a = ap.parse_args()
    fr = pd.read_csv(a.frames)
    fr = fr[(fr.sequence >= a.min_seq) & (fr.sequence <= a.max_seq)]
    seen = a.splits.split(",")
    gaps, per_seq = [], []
    for s, g in fr.groupby("sequence"):
        tf = np.sort(g.frame[g.object_split.isin(seen)].values)
        allf = np.sort(g.frame.values)
        if len(tf) == 0:
            gap = np.full(len(allf), np.inf)
        else:
            idx = np.searchsorted(tf, allf)
            left = np.abs(allf - tf[np.clip(idx - 1, 0, len(tf) - 1)])
            right = np.abs(allf - tf[np.clip(idx, 0, len(tf) - 1)])
            gap = np.minimum(left, right)
        gaps.append(gap)
        per_seq.append({"sequence": s, "frames": len(allf), "train_val_images": len(tf),
                        "median_gap": float(np.median(gap)), "max_gap": float(np.max(gap))})
    gap = np.concatenate(gaps)
    print(f"Tracking frames {a.min_seq}-{a.max_seq}: {len(gap)}")
    for k in (0, 1, 2, 5, 10, 20):
        print(f"  gap <= {k:2d} frames ({k / 10:.1f} s): {100 * (gap <= k).mean():5.1f} %")
    print(f"  median gap {np.median(gap):.1f} frames, 90th percentile {np.percentile(gap, 90):.1f}")
    print(pd.DataFrame(per_seq).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
