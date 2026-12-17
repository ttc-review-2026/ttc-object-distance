r"""
check_object_tracking_overlap.py - are KITTI Object-Detection training images also
frames of the KITTI Tracking sequences?

Two checks, per tracking sequence:
  * EXACT : identical decoded pixels (same frame)
  * NEAR  : a tiny grey thumbnail differs by < --near-thr grey levels (mean abs diff)
            (catches re-encoded copies; adjacent but different frames are NOT near)

Example
  python scripts\check_object_tracking_overlap.py ^
     --object   KITTI\data_object_image_2\training\image_2 ^
     --tracking KITTI\data_tracking_image_2\training\image_02 ^
     --out overlap_report.csv
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

THUMB = (64, 20)


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    h = hashlib.md5(img.tobytes()).hexdigest()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(g, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return h, t


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--object", required=True, help="folder with Object Detection training images (image_2)")
    ap.add_argument("--tracking", required=True, help="folder with tracking sequences 0000..0020 (image_02)")
    ap.add_argument("--near-thr", type=float, default=1.0)
    ap.add_argument("--out", default="overlap_report.csv")
    ap.add_argument("--npz", default=None,
                    help="object dataset .npz (has image_id + split); adds the object split of each matched image")
    ap.add_argument("--frames-out", default="frame_matches.csv")
    a = ap.parse_args()

    split_of = {}
    if a.npz:
        z = np.load(a.npz, allow_pickle=True)
        for i, sp in zip(z["image_id"].astype(str), z["split"].astype(str)):
            split_of[i.zfill(6)] = sp
        print("npz images with samples:", len(split_of))

    obj_files = sorted(Path(a.object).glob("*.png"))
    print(f"{len(obj_files)} object images")
    oh, ot = {}, []
    for i, p in enumerate(obj_files):
        h, t = load(p)
        if h is None:
            continue
        oh[h] = p.name
        ot.append(t)
        if (i + 1) % 1000 == 0:
            print(f"  object {i + 1}")
    O = np.stack(ot)
    O2 = (O ** 2).sum(1)

    rows, frame_rows = [], []
    for seq in sorted(d for d in Path(a.tracking).iterdir() if d.is_dir()):
        files = sorted(seq.glob("*.png"))
        T, exact, names = [], 0, []
        for p in files:
            h, t = load(p)
            if h is None:
                continue
            T.append(t)
            on = oh.get(h)
            if on is not None:
                exact += 1
                names.append(f"{p.name}={on}")
            oid = Path(on).stem if on else ""
            frame_rows.append({"sequence": int(seq.name), "frame": int(p.stem), "object_image": oid,
                               "object_split": (split_of.get(oid, "unused") if on else "none") if a.npz
                               else ("matched" if on else "none")})
        T = np.stack(T)
        d2 = (T ** 2).sum(1)[:, None] + O2[None, :] - 2 * T @ O.T
        mad = np.sqrt(np.maximum(d2.min(1), 0) / T.shape[1])      # RMS grey-level diff of best match
        near = int((mad < a.near_thr).sum())
        rows.append({"sequence": seq.name, "frames": len(files), "exact_matches": exact,
                     "near_matches": near, "min_rms_diff": float(mad.min()),
                     "examples": "; ".join(names[:3])})
        print(f"seq {seq.name}: {len(files)} frames | exact {exact} | near {near} | min diff {mad.min():.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    fr = pd.DataFrame(frame_rows)
    fr.to_csv(a.frames_out, index=False)
    print("\nMatched frames by object split (all sequences):")
    print(fr["object_split"].value_counts().to_string())
    print("\nTest sequences 11-20:")
    print(fr[fr["sequence"] >= 11]["object_split"].value_counts().to_string())
    print("\nTOTAL exact:", int(df.exact_matches.sum()), " near:", int(df.near_matches.sum()),
          " of", int(df.frames.sum()), "tracking frames ->", a.out)


if __name__ == "__main__":
    main()
