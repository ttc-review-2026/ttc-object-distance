r"""
leakfree_eval.py - re-evaluates the TTC decision results on windows that do NOT contain
frames also used (train / val) by the KITTI-Object distance network.

Inputs
  --frames  frame_matches.csv   (from check_object_tracking_overlap.py --npz ...)
  --run "label=folder"          folder with ttc_window_results.csv (repeat for several runs)

Example (one line, PowerShell)
  python scripts/leakfree_eval.py --frames frame_matches.csv --run "GT=resultsy\G13_FullB0_Controlled192_42_ALIGNED_YOLO11m_BBOX_KITTI_Tracking_TTC" --run "ByteTrack=resultsy\G13_FullB0_Controlled192_42_BYTETRACK_SETUP_B_YOLO11m_KITTI_Tracking_TTC"

Sanity: the row "ALL windows" must reproduce the paper (GT: Macro-F1 0.8685 / 0.6191; 18,028 windows).
Output: leakfree_summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLS = ["SAFE", "WARNING", "CRITICAL_AVOID"]
COLS = ["sequence", "track_id", "current_frame", "window_size", "evaluation_split",
        "gt_decision", "g13_decision", "baseline_decision"]


def f1s(g, p):
    out = []
    for c in CLS:
        tp = ((g == c) & (p == c)).sum()
        fp = ((g != c) & (p == c)).sum()
        fn = ((g == c) & (p != c)).sum()
        d = 2 * tp + fp + fn
        out.append(2 * tp / d if d else np.nan)
    return out


def metrics(sub, col):
    g, p = sub.gt_decision.values, sub[col].values
    f = f1s(g, p)
    crit = g == "CRITICAL_AVOID"
    return {"windows": len(sub),
            "coverage_%": round(100 * float((p != "NO_VALID_TTC").mean()), 2) if len(sub) else np.nan,
            "macroF1": round(float(np.nanmean(f)), 4) if len(sub) else np.nan,
            "F1_crit": round(f[2], 4) if len(sub) else np.nan,
            "crit_windows": int(crit.sum()),
            "crit_recall_%": round(100 * float((p[crit] == "CRITICAL_AVOID").mean()), 2) if crit.any() else np.nan,
            "false_crit": int(((g != "CRITICAL_AVOID") & (p == "CRITICAL_AVOID")).sum())}


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--W", type=int, default=15)
    ap.add_argument("--out", default="leakfree_summary.csv")
    a = ap.parse_args()

    fr = pd.read_csv(a.frames)
    leaked = set(zip(fr.sequence[fr.object_split.isin(["train", "val"])],
                     fr.frame[fr.object_split.isin(["train", "val"])]))
    print(f"leaked frames (matched to Object train/val): {len(leaked)}")

    rows = []
    for spec in a.run:
        label, folder = spec.split("=", 1)
        t = pd.read_csv(Path(folder.strip()) / "ttc_window_results.csv", usecols=COLS)
        t = t[(t.window_size == a.W) & (t.evaluation_split == "test") & t.gt_decision.isin(CLS)].copy()
        seqs, cur = t.sequence.values, t.current_frame.values
        n_leak = np.zeros(len(t), int)
        for k in range(a.W):                       # the W frames of each window
            n_leak += np.fromiter(((s, c - k) in leaked for s, c in zip(seqs, cur)), bool, len(t))
        t["n_leaked"] = n_leak
        print(f"\n=== {label}: {len(t)} test windows (W={a.W}); "
              f"windows with 0 leaked frames: {(n_leak == 0).sum()} ({100 * (n_leak == 0).mean():.1f} %)")
        groups = [("ALL windows", np.ones(len(t), bool)),
                  ("CLEAN (0 leaked frames)", n_leak == 0),
                  ("<=3 leaked frames", n_leak <= 3),
                  ("1-5 leaked frames", (n_leak >= 1) & (n_leak <= 5)),
                  (">=6 leaked frames", n_leak >= 6)]
        for gname, m in groups:
            for model, col in (("Proposed", "g13_decision"), ("UniDepthV2", "baseline_decision")):
                r = {"run": label, "subset": gname, "model": model}
                r.update(metrics(t[m], col))
                rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\n", df.to_string(index=False))
    df.to_csv(a.out, index=False)
    print("\nsaved ->", a.out)


if __name__ == "__main__":
    main()
