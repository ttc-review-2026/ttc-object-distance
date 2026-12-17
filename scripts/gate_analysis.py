# ======================================================================
# gate_analysis.py - what does the adaptive modality gate learn?
#
# NO training and NO inference: the gate coefficients of every test image were already saved
# by the G13 training script in
#     <results>\Clean_V24_G13_FullEfficientNetB0_Controlled192_42\test_predictions_best_val_mae.csv
# (columns gt_z, pred_z, abs_error, gate_visual, gate_bottom, gate_numeric, gate_geometry).
#
# Use the ORIGINAL model (the one behind the Object-level results of the paper, MAE 0.490 m), not the
# leak-free one.
#
# Run (one line, from the project root):
#   python scripts/gate_analysis.py --pred "resultsy\Clean_V24_G13_FullEfficientNetB0_Controlled192_42\test_predictions_best_val_mae.csv"
# Output (next to the csv): gate_analysis.txt, gate_by_distance.csv, gate_analysis.png
# ======================================================================
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODS = ["visual", "bottom", "numeric", "geometry"]
BINS = [0, 10, 20, 30, 40, 50, 200]
LAB = ["0-10", "10-20", "20-30", "30-40", "40-50", ">50"]


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.pred)
    out = a.pred.parent
    cols = {m: f"gate_{m}" for m in MODS}
    miss = [c for c in cols.values() if c not in d.columns]
    if miss:
        raise SystemExit(f"Missing columns {miss} in {a.pred}")
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(str(s))

    say(f"{len(d)} test samples | gate = sigmoid output g in (0,1); the modality is scaled by (1+g) in (1,2)\n")

    rows = []
    for m in MODS:
        g = d[cols[m]].to_numpy(float)
        rows.append({"modality": m, "mean": g.mean(), "std": g.std(),
                     "p05": np.percentile(g, 5), "median": np.median(g), "p95": np.percentile(g, 95),
                     "min": g.min(), "max": g.max(),
                     "scale_mean_(1+g)": (1 + g).mean(),
                     "corr_with_distance": spearman(g, d.gt_z),
                     "corr_with_abs_error": spearman(g, d.abs_error)})
    s = pd.DataFrame(rows)
    say("== Gate statistics over the whole test set (Spearman correlations) ==")
    say(s.round(3).to_string(index=False))

    d["bin"] = pd.cut(d.gt_z, BINS, labels=LAB, right=False)
    by = d.groupby("bin", observed=True)[[cols[m] for m in MODS]].mean()
    by.columns = MODS
    by.insert(0, "N", d.groupby("bin", observed=True).size())
    say("\n== Mean gate by true distance bin ==")
    say(by.round(3).to_string())
    by.to_csv(out / "gate_by_distance.csv")

    G = d[[cols[m] for m in MODS]].to_numpy(float)
    dom = np.array(MODS)[G.argmax(axis=1)]
    say("\n== Which modality gets the largest gate (share of test samples) ==")
    say(pd.Series(dom).value_counts(normalize=True).mul(100).round(1).to_string())

    # relative weighting actually seen by the regressor: the gate only changes the RELATIVE scale of modalities
    say("\n== Relative scale between modalities, (1+g_i)/(1+g_j): range over samples ==")
    S = 1 + G
    ratio = S.max(axis=1) / S.min(axis=1)
    say(f"  max/min modality scale per sample: median {np.median(ratio):.3f}, 5th-95th pct "
        f"{np.percentile(ratio, 5):.3f}-{np.percentile(ratio, 95):.3f}, max possible 2.0")
    say("  (a ratio near 1.0 would mean the gate is inactive; near 2.0 means one modality is doubled "
        "relative to another)")

    say("\nInterpretation guide (to write in the paper only after reading these numbers):")
    say("  * std/percentile range small  -> gate is nearly constant (acts as a learned fixed re-scaling).")
    say("  * mean gate changing with distance or correlated with error -> input-dependent weighting.")
    say("  * since later layers see only relative scales, amplifying one modality (1+g) is equivalent to")
    say("    attenuating the others by up to a factor of 2, so 'amplification-only' can still re-weight.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].boxplot([d[cols[m]] for m in MODS], showfliers=False)
        ax[0].set_xticks(range(1, len(MODS) + 1)); ax[0].set_xticklabels(MODS)
        ax[0].set_ylabel("gate coefficient g"); ax[0].set_title("Gate distribution (test set)")
        for m in MODS:
            ax[1].plot(range(len(by)), by[m].values, marker="o", label=m)
        ax[1].set_xticks(range(len(by))); ax[1].set_xticklabels(by.index)
        ax[1].set_xlabel("true distance (m)"); ax[1].set_ylabel("mean gate g")
        ax[1].set_title("Mean gate by distance"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out / "gate_analysis.png", dpi=300)
        say(f"\n[SAVED] {out / 'gate_analysis.png'}")
    except Exception as e:
        say(f"\n(figure skipped: {e})")

    (out / "gate_analysis.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
