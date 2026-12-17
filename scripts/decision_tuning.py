# ======================================================================
# decision_tuning.py - false CRITICAL alarms and coverage: what can the decision rule do?
#
# Works only on stored results (no re-training, no re-inference):
#   <run>\frame_depth_predictions.csv   (per-frame distances)
#   <run>\ttc_window_results.csv        (GT decision / GT TTC of every window)
#
# Part 1  Where do the false CRITICAL calls come from? (test, paper configuration)
#         GT TTC of the false alarms (near-misses just above 1.5 s?) and class.
# Part 2  Decision-rule options, SELECTED ON THE DEVELOPMENT SEQUENCES ONLY (0-10):
#           * epsilon (closing-speed validity limit)        {0.10, 0.25, 0.50}
#           * CRITICAL threshold on the estimated TTC       {1.5, 1.4, 1.3, 1.2} s
#           * persistence k: CRITICAL only if the estimated TTC was <= threshold in the
#             k latest consecutive windows of the same track  {1, 2, 3}
#         The GT labels always keep the paper's 1.5 s / 3 s definition.
#         Rule (fixed before looking at the test split): among configurations whose
#         development Macro-F1 (strict) is within 0.005 of the paper configuration AND whose
#         development critical recall (conditional) is within 2 points of it, take the one
#         with the fewest false CRITICAL calls (ties: higher Macro-F1).
#         The selected configuration and the paper configuration are then evaluated ONCE on
#         the test sequences (11-20), for the proposed model and for UniDepthV2.
#
# Run (project root, sensitivity_table.py next to it):
#   python scripts/decision_tuning.py --run "resultsy\G13_..._BYTETRACK_SETUP_B_YOLO11m_KITTI_Tracking_TTC" --window 15
# Output: <run>\analysis\decision_tuning.txt / decision_tuning_dev_grid.csv
# ======================================================================
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import sensitivity_table as st

DT = 0.1
CLS = st.CLS
EPS_GRID = [0.10, 0.25, 0.50]
TC_GRID = [1.5, 1.4, 1.3, 1.2]
K_GRID = [1, 2, 3]
PAPER = (0.50, 1.5, 1)
DEV_SEQ = set(range(0, 11))
TEST_SEQ = set(range(11, 21))


def raw_series(dep, zcol, W):
    """Least-squares closing speed and last distance for every frame that has W consecutive frames."""
    t = np.arange(W) * DT
    tc = t - t.mean()
    den = float((tc ** 2).sum())
    parts = []
    for (s, tid), g in dep.groupby(["sequence", "track_id"], sort=False):
        g = g.drop_duplicates("frame").sort_values("frame")
        fr = g.frame.to_numpy(int)
        z = g[zcol].to_numpy(float)
        if len(fr) < W:
            continue
        fw, zw = sliding_window_view(fr, W), sliding_window_view(z, W)
        ok = (fw[:, -1] - fw[:, 0]) == W - 1
        if not ok.any():
            continue
        v = -(zw[ok] * tc).sum(axis=1) / den
        parts.append(pd.DataFrame({"sequence": s, "track_id": tid, "frame": fw[ok, -1],
                                   "v": v, "z": zw[ok, -1]}))
    return pd.concat(parts, ignore_index=True)


def decide(raw, eps, tcrit, k):
    """Decision of every raw window. raw is sorted by sequence, track_id, frame."""
    v, z = raw.v.to_numpy(), raw.z.to_numpy()
    valid = np.isfinite(v) & (v >= eps) & (z > 0)
    ttc = np.full(len(v), np.nan)
    ttc[valid] = z[valid] / v[valid]
    dec = np.full(len(v), "NO_VALID_TTC", dtype=object)
    dec[valid & (ttc > 3.0)] = "SAFE"
    dec[valid & (ttc <= 3.0)] = "WARNING"
    crit = valid & (ttc <= tcrit)
    if k > 1:                       # persistence: run of consecutive critical windows
        seq, tid, fr = raw.sequence.to_numpy(), raw.track_id.to_numpy(), raw.frame.to_numpy()
        run = np.zeros(len(v), dtype=int)
        for i in range(len(v)):
            if crit[i]:
                same = i > 0 and crit[i - 1] and seq[i] == seq[i - 1] and tid[i] == tid[i - 1] \
                    and fr[i] - fr[i - 1] == 1
                run[i] = run[i - 1] + 1 if same else 1
        crit = run >= k
    dec[crit] = "CRITICAL_AVOID"
    return dec


def metrics(gt, pred):
    gt, pred = np.asarray(gt, str), np.asarray(pred, str)
    soft = pred.copy()
    soft[soft == "NO_VALID_TTC"] = "SAFE"
    crit = gt == "CRITICAL_AVOID"
    det = int(((pred == "CRITICAL_AVOID") & crit).sum())
    fa = int(((pred == "CRITICAL_AVOID") & ~crit).sum())
    return {"Coverage_%": 100.0 * float((pred != "NO_VALID_TTC").mean()),
            "MacroF1_strict": st.macro_f1(gt, pred),
            "MacroF1_NOVALID=SAFE": st.macro_f1(gt, soft),
            "CritRecall_cond_%": 100.0 * det / max(1, int(crit.sum())),
            "Crit_detected": det, "Crit_total": int(crit.sum()), "FalseCRIT": fa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--window", type=int, default=15)
    a = ap.parse_args()
    W = a.window
    out = a.run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(str(s))

    dep = pd.read_csv(a.run / "frame_depth_predictions.csv")
    t = pd.read_csv(a.run / "ttc_window_results.csv")
    t = t[(t.window_size == W) & t.gt_decision.isin(CLS)].copy()
    t["frame"] = t.current_frame.astype(int)
    cls = dep[["sequence", "track_id", "frame", "class_id"]].drop_duplicates(["sequence", "track_id", "frame"])
    t = t.merge(cls, on=["sequence", "track_id", "frame"], how="left")
    t["class"] = t.class_id.map(st.CLASS_MAP)

    sets, raws = {}, {}
    for name, zcol in [("Proposed", "g13_z"), ("UniDepthV2", "baseline_z")]:
        r = raw_series(dep, zcol, W).sort_values(["sequence", "track_id", "frame"]).reset_index(drop=True)
        r["pos"] = np.arange(len(r))
        raws[name] = r
        m = t.merge(r[["sequence", "track_id", "frame", "pos"]], on=["sequence", "track_id", "frame"], how="inner")
        sets[name] = m
    ev = sets["Proposed"]
    dev = ev[ev.sequence.isin(DEV_SEQ)]
    tst = ev[ev.sequence.isin(TEST_SEQ)]
    say(f"W={W} | evaluated windows: development {len(dev)}, test {len(tst)}")

    # sanity: the paper configuration reproduces the stored decisions
    base = decide(raws["Proposed"], *PAPER)
    agree = np.mean(base[tst.pos.to_numpy()] == tst.g13_decision.to_numpy())
    say(f"sanity: paper configuration reproduces stored test decisions: {100 * agree:.2f}%\n")

    # ---------------- Part 1: false CRITICAL analysis (test, paper configuration)
    pred = base[tst.pos.to_numpy()]
    fa = tst[(pred == "CRITICAL_AVOID") & (tst.gt_decision != "CRITICAL_AVOID")]
    say(f"== Part 1: false CRITICAL calls of the proposed model, paper configuration (test): {len(fa)} ==")
    g = fa.ttc_gt.to_numpy(float)
    bins = [("GT TTC in (1.5, 2.0] s", (g > 1.5) & (g <= 2.0)),
            ("GT TTC in (2.0, 2.5] s", (g > 2.0) & (g <= 2.5)),
            ("GT TTC in (2.5, 3.0] s", (g > 2.5) & (g <= 3.0)),
            ("GT TTC > 3 s", g > 3.0),
            ("GT has no valid TTC (not closing)", ~np.isfinite(g))]
    for lab, m in bins:
        say(f"  {lab:38s} {int(m.sum()):4d}  ({100 * m.mean():5.1f}%)" if len(fa) else "  none")
    say("  by class: " + ", ".join(f"{k}={v}" for k, v in fa["class"].value_counts().items()))
    say(f"  by GT decision: {fa.gt_decision.value_counts().to_dict()}")

    # ---------------- Part 2: development grid
    rows = []
    for eps, tcrit, k in product(EPS_GRID, TC_GRID, K_GRID):
        d = decide(raws["Proposed"], eps, tcrit, k)
        m = metrics(dev.gt_decision, d[dev.pos.to_numpy()])
        rows.append({"eps": eps, "crit_ttc_s": tcrit, "k": k, **m})
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "decision_tuning_dev_grid.csv", index=False)
    b = grid[(grid.eps == PAPER[0]) & (grid.crit_ttc_s == PAPER[1]) & (grid.k == PAPER[2])].iloc[0]
    ok = grid[(grid.MacroF1_strict >= b.MacroF1_strict - 0.005) &
              (grid["CritRecall_cond_%"] >= b["CritRecall_cond_%"] - 2.0)]
    sel = ok.sort_values(["FalseCRIT", "MacroF1_strict"], ascending=[True, False]).iloc[0]
    say("\n== Part 2: development sequences (0-10), proposed model ==")
    say(f"paper configuration (eps=0.50, TTC<=1.5 s, k=1): MacroF1 {b.MacroF1_strict:.4f}, "
        f"critical recall {b['CritRecall_cond_%']:.2f}%, false CRITICAL {int(b.FalseCRIT)}, coverage {b['Coverage_%']:.1f}%")
    say("selected by the pre-declared rule: "
        f"eps={sel.eps}, TTC<={sel.crit_ttc_s} s, k={int(sel.k)}: MacroF1 {sel.MacroF1_strict:.4f}, "
        f"critical recall {sel['CritRecall_cond_%']:.2f}%, false CRITICAL {int(sel.FalseCRIT)}, coverage {sel['Coverage_%']:.1f}%")
    say("\ndevelopment grid (top 12 by false CRITICAL among admissible configurations):")
    say(ok.sort_values(["FalseCRIT", "MacroF1_strict"], ascending=[True, False]).head(12).round(4).to_string(index=False))

    # ---------------- test, evaluated once
    say("\n== Test sequences (11-20): paper configuration vs. the configuration selected on development ==")
    res = []
    for name in ["Proposed", "UniDepthV2"]:
        m_ = sets[name]
        m_ = m_[m_.sequence.isin(TEST_SEQ)]
        for lab, cfg in [("paper", PAPER), ("selected", (float(sel.eps), float(sel.crit_ttc_s), int(sel.k)))]:
            d = decide(raws[name], *cfg)
            res.append({"Method": name, "Config": lab, "eps": cfg[0], "crit_ttc_s": cfg[1], "k": cfg[2],
                        "N": len(m_), **metrics(m_.gt_decision, d[m_.pos.to_numpy()])})
    res = pd.DataFrame(res)
    say(res.round(4).to_string(index=False))
    res.to_csv(out / "decision_tuning_test.csv", index=False)
    (out / "decision_tuning.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
