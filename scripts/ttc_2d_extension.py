# ======================================================================
# ttc_2d_extension.py - two-dimensional (closest-point-of-approach) extension of the TTC decision
#
# No training and no new inference. Works on the stored per-frame distances of a TTC run
#   <run>\frame_depth_predictions.csv  (sequence, frame, track_id, bbox_x1/x2, gt_x, gt_z, g13_z, baseline_z, gt_bbox_*)
#
# Lateral position:  X = (u - cx) * Z / fx   with u = box centre column. (fx, cx) are fitted per sequence from the
#                    ground truth (u_gt = fx * gt_x/gt_z + cx), so no calibration files are needed.
# Over the same W-frame window (least squares, dt = 0.1 s) the relative velocity v = (vx, vz) is estimated for
# the ground truth, the proposed model and UniDepthV2. With p = (X, Z) of the current frame:
#     t_cpa = -(p.v)/|v|^2      (time of closest approach; valid if |v| >= eps and t_cpa > 0)
#     d_min = |p + v t_cpa|     (miss distance)
#     collision course  <=>  d_min <= R   (R = corridor half-width, default 1.5 m)
#   CRITICAL_AVOID: collision course and t_cpa <= 1.5 s | WARNING: collision course and t_cpa <= 3 s | else SAFE
#   (for a straight approach vx = 0 this equals the longitudinal TTC of the paper.)
#
# Reports (test sequences 11-20):
#   A. How different the 2D reference is from the paper's longitudinal reference (a concern about lateral motion:
#      windows the longitudinal rule calls SAFE/non-closing but that are on a lateral collision course, and
#      windows it calls CRITICAL although the object passes beside the vehicle).
#   B. Macro-F1 / critical recall / false CRITICAL of the proposed model and UniDepthV2 against the 2D reference.
#
# Run (one line, project root):
#   python scripts/ttc_2d_extension.py --run "resultsy\G13_FullB0_Controlled192_LEAKFREE_42_ALIGNED_YOLO11m_BBOX_KITTI_Tracking_TTC" --window 15
# Output: <run>\analysis\ttc_2d.txt / ttc_2d.csv
# ======================================================================
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

DT = 0.1
CLS = ["SAFE", "WARNING", "CRITICAL_AVOID"]
TEST_SEQ = set(range(11, 21))


def fit_cameras(dep):
    cams, allq, allu = {}, [], []
    for s, g in dep.groupby("sequence"):
        ok = (g.gt_z > 3) & np.isfinite(g.gt_x) & np.isfinite(g.gt_z)
        q = (g.gt_x / g.gt_z)[ok].to_numpy()
        u = (0.5 * (g.gt_bbox_x1 + g.gt_bbox_x2))[ok].to_numpy()
        allq.append(q)
        allu.append(u)
        if len(q) > 50:
            fx, cx = np.polyfit(q, u, 1)
            cams[s] = (fx, cx, float(np.sqrt(np.mean((u - (fx * q + cx)) ** 2))))
    fx, cx = np.polyfit(np.concatenate(allq), np.concatenate(allu), 1)
    for s in dep.sequence.unique():
        cams.setdefault(s, (fx, cx, np.nan))
    return cams


def windows(dep, W, cams):
    """Per window: current position and LS velocity of GT / proposed / UniDepth."""
    t = np.arange(W) * DT
    tc = t - t.mean()
    den = float((tc ** 2).sum())
    rec = []
    for (s, tid), g in dep.groupby(["sequence", "track_id"], sort=False):
        g = g.drop_duplicates("frame").sort_values("frame")
        if len(g) < W:
            continue
        fr = g.frame.to_numpy(int)
        fw = sliding_window_view(fr, W)
        ok = (fw[:, -1] - fw[:, 0]) == W - 1
        if not ok.any():
            continue
        fx, cx, _ = cams[s]
        u = (0.5 * (g.bbox_x1 + g.bbox_x2)).to_numpy(float)
        series = {"gt": (g.gt_x.to_numpy(float), g.gt_z.to_numpy(float))}
        for name, zc in [("g13", "g13_z"), ("uni", "baseline_z")]:
            z = g[zc].to_numpy(float)
            series[name] = ((u - cx) * z / fx, z)
        row = {"sequence": np.full(ok.sum(), s), "track_id": np.full(ok.sum(), tid), "frame": fw[ok, -1]}
        for name, (x, z) in series.items():
            xw, zw = sliding_window_view(x, W)[ok], sliding_window_view(z, W)[ok]
            row[f"{name}_X"], row[f"{name}_Z"] = xw[:, -1], zw[:, -1]
            row[f"{name}_vx"] = (xw * tc).sum(axis=1) / den
            row[f"{name}_vz"] = (zw * tc).sum(axis=1) / den
        rec.append(pd.DataFrame(row))
    return pd.concat(rec, ignore_index=True)


def decide_2d(X, Z, vx, vz, eps, R):
    sp2 = vx ** 2 + vz ** 2
    dot = X * vx + Z * vz
    valid = np.isfinite(sp2) & (np.sqrt(sp2) >= eps) & (dot < 0) & (Z > 0)
    sp2s = np.where(sp2 > 0, sp2, np.nan)
    t = np.where(valid, -dot / sp2s, np.nan)
    dmin = np.sqrt(np.maximum(X ** 2 + Z ** 2 - dot ** 2 / sp2s, 0))
    coll = valid & (dmin <= R)
    dec = np.full(len(X), "NO_VALID_TTC", dtype=object)
    dec[valid] = "SAFE"
    dec[coll & (t <= 3.0)] = "WARNING"
    dec[coll & (t <= 1.5)] = "CRITICAL_AVOID"
    return dec


def decide_long(Z, vz, eps):
    closing = -vz
    valid = np.isfinite(closing) & (closing >= eps) & (Z > 0)
    ttc = np.where(valid, Z / np.where(closing > 0, closing, np.nan), np.nan)
    dec = np.full(len(Z), "NO_VALID_TTC", dtype=object)
    dec[valid & (ttc > 3.0)] = "SAFE"
    dec[valid & (ttc <= 3.0)] = "WARNING"
    dec[valid & (ttc <= 1.5)] = "CRITICAL_AVOID"
    return dec


def macro_f1(g, p):
    f = []
    for c in CLS:
        tp = int(((g == c) & (p == c)).sum())
        fp = int(((g != c) & (p == c)).sum())
        fn = int(((g == c) & (p != c)).sum())
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d else np.nan)
    return float(np.nanmean(f))


def score(g, p):
    g, p = np.asarray(g, str), np.asarray(p, str)
    soft = np.where(p == "NO_VALID_TTC", "SAFE", p)
    crit = g == "CRITICAL_AVOID"
    return {"N": len(g), "Coverage_%": 100 * float(np.mean(p != "NO_VALID_TTC")),
            "MacroF1_strict": macro_f1(g, p), "MacroF1_NOVALID=SAFE": macro_f1(g, soft),
            "CritRecall_%": 100 * float(((p == "CRITICAL_AVOID") & crit).sum()) / max(1, int(crit.sum())),
            "Crit_total": int(crit.sum()), "FalseCRIT": int(((p == "CRITICAL_AVOID") & ~crit).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--corridor", type=float, default=1.5, help="half-width R of the collision corridor (m)")
    a = ap.parse_args()
    out = a.run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(str(s))

    dep = pd.read_csv(a.run / "frame_depth_predictions.csv")
    cams = fit_cameras(dep)
    rms = [v[2] for v in cams.values() if np.isfinite(v[2])]
    say(f"camera fit (u = fx*X/Z + cx) per sequence: fx {min(v[0] for v in cams.values()):.0f}-"
        f"{max(v[0] for v in cams.values()):.0f}, centre-column residual RMS median {np.median(rms):.1f} px")
    w = windows(dep, a.window, cams)
    w = w[w.sequence.isin(TEST_SEQ)].reset_index(drop=True)
    say(f"W={a.window}, eps={a.eps}, corridor half-width R={a.corridor} m | test windows: {len(w)}\n")

    gt_long = decide_long(w.gt_Z.to_numpy(), w.gt_vz.to_numpy(), a.eps)
    gt_2d = decide_2d(w.gt_X.to_numpy(), w.gt_Z.to_numpy(), w.gt_vx.to_numpy(), w.gt_vz.to_numpy(), a.eps, a.corridor)
    keep = (gt_long != "NO_VALID_TTC") | (gt_long == "NO_VALID_TTC")       # all windows; non-approaching GT -> SAFE
    gl = np.where(gt_long == "NO_VALID_TTC", "SAFE", gt_long)
    g2 = np.where(gt_2d == "NO_VALID_TTC", "SAFE", gt_2d)

    # sanity: longitudinal rule on the same windows (should be close to the paper's numbers)
    rows = []
    for name, pre in [("Proposed", "g13"), ("UniDepthV2", "uni")]:
        p_long = decide_long(w[f"{pre}_Z"].to_numpy(), w[f"{pre}_vz"].to_numpy(), a.eps)
        rows.append({"Method": name, "Reference": "longitudinal (paper)", "Rule": "longitudinal", **score(gl, p_long)})
    say("== Sanity: longitudinal rule against the longitudinal GT reference (compare with the paper's table) ==")
    say(pd.DataFrame(rows).round(4).to_string(index=False))

    # A. how different are the two references?
    say("\n== A. Longitudinal reference vs 2D reference (ground-truth windows) ==")
    ct = pd.crosstab(pd.Series(gl, name="longitudinal GT"), pd.Series(g2, name="2D GT"))
    say(ct.to_string())
    crit_l = gl == "CRITICAL_AVOID"
    crit_2 = g2 == "CRITICAL_AVOID"
    risk_2 = g2 != "SAFE"
    say(f"\n  2D-CRITICAL windows: {int(crit_2.sum())}; of these the longitudinal reference calls SAFE: "
        f"{int((crit_2 & (gl == 'SAFE')).sum())}, WARNING: {int((crit_2 & (gl == 'WARNING')).sum())}")
    say(f"  2D-risky windows (WARNING/CRITICAL): {int(risk_2.sum())}; missed (longitudinal SAFE): {int((risk_2 & (gl == 'SAFE')).sum())} "
        f"({100 * (risk_2 & (gl == 'SAFE')).sum() / max(1, risk_2.sum()):.1f}%)")
    say(f"  longitudinal-CRITICAL windows: {int(crit_l.sum())}; the object passes beside the corridor (2D SAFE): "
        f"{int((crit_l & (g2 == 'SAFE')).sum())} ({100 * (crit_l & (g2 == 'SAFE')).sum() / max(1, crit_l.sum()):.1f}%)")

    # B. models against the 2D reference
    rows2 = []
    for name, pre in [("Proposed", "g13"), ("UniDepthV2", "uni")]:
        p2 = decide_2d(w[f"{pre}_X"].to_numpy(), w[f"{pre}_Z"].to_numpy(), w[f"{pre}_vx"].to_numpy(),
                       w[f"{pre}_vz"].to_numpy(), a.eps, a.corridor)
        rows2.append({"Method": name, "Reference": "2D (CPA)", "Rule": "2D CPA", **score(g2, p2)})
        p_long = decide_long(w[f"{pre}_Z"].to_numpy(), w[f"{pre}_vz"].to_numpy(), a.eps)
        rows2.append({"Method": name, "Reference": "2D (CPA)", "Rule": "longitudinal", **score(g2, p_long)})
    r2 = pd.DataFrame(rows2)
    say("\n== B. Decisions of each model against the 2D reference ==")
    say(r2.round(4).to_string(index=False))
    r2.to_csv(out / "ttc_2d.csv", index=False)
    (out / "ttc_2d.txt").write_text("\n".join(log), encoding="utf-8")
    say(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
