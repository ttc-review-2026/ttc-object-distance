# ======================================================================
# collect_gate_variants.py - summarise the gate-variant trainings (mean +- SD over seeds, paired differences)
#
#   python scripts/collect_gate_variants.py --results resultsy ^
#       --baseline 42="resultsy\Clean_V24_G13_FullEfficientNetB0_Controlled192_42\test_predictions_best_val_mae.csv" ^
#       --baseline 123="<same file for the learned-gate model trained with seed 123>" ...
# (one line in PowerShell: no ^). --baseline = the learned-gate (paper) model of each seed, so the
# comparison is paired by seed. Variants are read from resultsy\GateVariant_<variant>_seed<seed>\.
# ======================================================================
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def mae_rmse(csv):
    d = pd.read_csv(csv)
    e = d["abs_error"].to_numpy(float)
    return float(np.mean(e)), float(np.sqrt(np.mean((d["pred_z"] - d["gt_z"]) ** 2))), float(
        np.mean(e / d["gt_z"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--baseline", action="append", default=[], help='seed="path\\to\\test_predictions_best_val_mae.csv"')
    a = ap.parse_args()
    rows = []
    for spec in a.baseline:
        seed, path = spec.split("=", 1)
        m, r, rel = mae_rmse(path.strip('"'))
        rows.append({"variant": "learned (paper)", "seed": int(seed), "MAE": m, "RMSE": r, "MRE": rel})
    for f in sorted(a.results.glob("GateVariant_*_seed*")):
        mt = re.match(r"GateVariant_(\w+)_seed(\d+)", f.name)
        p = f / "test_predictions_best_val_mae.csv"
        if mt and p.exists():
            m, r, rel = mae_rmse(p)
            rows.append({"variant": mt.group(1), "seed": int(mt.group(2)), "MAE": m, "RMSE": r, "MRE": rel})
    if not rows:
        raise SystemExit("no runs found")
    df = pd.DataFrame(rows).sort_values(["variant", "seed"])
    print("== per run ==")
    print(df.round(4).to_string(index=False))
    g = df.groupby("variant").agg(n=("seed", "count"), MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std"),
                                  RMSE_mean=("RMSE", "mean"), MRE_mean=("MRE", "mean"))
    print("\n== mean +- SD over seeds ==")
    print(g.round(4).to_string())
    base = df[df.variant == "learned (paper)"].set_index("seed").MAE
    if len(base):
        print("\n== paired difference vs. learned gate (MAE variant - MAE learned; positive = learned gate is better) ==")
        for v in sorted(set(df.variant) - {"learned (paper)"}):
            x = df[df.variant == v].set_index("seed").MAE
            common = sorted(set(x.index) & set(base.index))
            if common:
                d = np.array([x[s] - base[s] for s in common])
                print(f"  {v:10s} seeds={common}  mean diff {d.mean():+.4f} m  per-seed {np.round(d, 4).tolist()}")
    out = a.results / "gate_variants_summary.csv"
    df.to_csv(out, index=False)
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
