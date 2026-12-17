r"""
latency_per_stage.py - per-stage latency of the full pipeline (what a real-time journal asks for).

Stages timed for every frame (GPU synchronised):
  1 YOLO detection (incl. NMS)      4 UniDepthV2 depth map
  2 ByteTrack association           5 feature preparation (patches + 20/13 features, CPU)
  3 (frame decode/colour convert)   6 G13 network (batched over the objects of the frame)
                                    7 TTC update + decision
Several detectors can be compared in one run (e.g. YOLO11m vs YOLO11n).

Example (one line, PowerShell)
  python scripts/latency_per_stage.py --images KITTI\data_tracking_image_2\training\image_02\0011 --g13 resultsy\Clean_V24_G13_FullEfficientNetB0_Controlled192_42\checkpoints\best_val_mae.pth --yolo "YOLO11m=yolo11m_kitti\weights\best.pt" --yolo "YOLO11n=<path to your YOLO11n best.pt>" --unidepth-path UniDepth-main --n 200 --warmup 20

Notes: the first frames are warm-up and are excluded. Timing depends on the number of objects per
frame (reported). --depth-scale 0.5 feeds UniDepth a half-size frame (timing study only; the
depth map is resized back, accuracy is NOT evaluated here).
"""
import argparse
import sys
import time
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
from bytetrack_lite import ByteTrackLite                  # noqa: E402

EVAL_MIN_CONF = 0.25
STAGES = ["decode", "yolo", "track", "unidepth", "features", "g13", "ttc"]


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def frames_from(args):
    if args.images:
        files = sorted(Path(args.images).glob("*.png")) + sorted(Path(args.images).glob("*.jpg"))
        for p in files[:args.n + args.warmup]:
            yield p
    else:
        cap = cv2.VideoCapture(args.video)
        i = 0
        while i < args.n + args.warmup:
            ok, f = cap.read()
            if not ok:
                break
            i += 1
            yield f


def warm_g13(g13, max_batch=24):
    """Pre-run the G13 network with every batch size 1..max_batch so that cuDNN / allocator
    start-up costs do not appear as outliers in the timed frames."""
    for _ in range(2):
        for b in range(1, max_batch + 1):
            try:
                g13.predict([{"rgb": np.zeros((3, 96, 96), np.float32), "depth": np.zeros((1, 96, 96), np.float32),
                              "bottom": np.zeros(1, np.float32), "numeric": np.zeros(20, np.float32),
                              "geometry": np.zeros(13, np.float32)}] * b)
            except Exception as e:                      # noqa: BLE001
                print("warm-up skipped:", e)
                return
    sync()


def run(label, weights, g13, ud, args):
    from g13_inference import YoloDetector
    yolo = YoloDetector(weights, conf=0.10)
    tracker = ByteTrackLite(frame_rate=10)
    tracks = {}
    rec = []
    step = 0
    for item in frames_from(args):
        step += 1
        t = {}
        t0 = time.perf_counter()
        bgr = cv2.imread(str(item)) if isinstance(item, Path) else item
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = bgr.shape[:2]
        t["decode"] = time.perf_counter() - t0

        sync(); t0 = time.perf_counter()
        dets = yolo.predict(bgr)
        sync(); t["yolo"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        boxes = np.array([d["box"] for d in dets], float).reshape(-1, 4)
        scores = np.array([d["conf"] for d in dets], float)
        matched = [(tid, dets[di]) for tid, di, _ in tracker.update(boxes, scores)
                   if dets[di]["conf"] >= EVAL_MIN_CONF]
        t["track"] = time.perf_counter() - t0

        t["unidepth"] = t["features"] = t["g13"] = t["ttc"] = 0.0
        if matched:
            sync(); t0 = time.perf_counter()
            if args.depth_scale != 1.0:
                small = cv2.resize(rgb, (int(W * args.depth_scale), int(H * args.depth_scale)))
                depth = cv2.resize(ud.depth(small), (W, H), interpolation=cv2.INTER_LINEAR)
            else:
                depth = ud.depth(rgb)
            sync(); t["unidepth"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            items, ids = [], []
            sx, sy = core.KITTI_IMAGE_WIDTH / W, core.KITTI_IMAGE_HEIGHT / H
            for tid, d in matched:
                x1, y1, x2, y2 = d["box"]
                try:
                    items.append(g13.prepare(rgb, depth, (x1 * sx, y1 * sy, x2 * sx, y2 * sy),
                                             d["name"], d["conf"]))
                    ids.append(tid)
                except RuntimeError:
                    pass
            t["features"] = time.perf_counter() - t0

            sync(); t0 = time.perf_counter()
            zs = g13.predict(items)
            sync(); t["g13"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            for tid, z in zip(ids, zs):
                st = tracks.setdefault(tid, core.TrackTTC(15, 0.1))
                st.push(step, float(z))
                st.evaluate()
            t["ttc"] = time.perf_counter() - t0
        if step > args.warmup:
            r = {k: v * 1e3 for k, v in t.items()}
            r["total"] = sum(v for k, v in r.items() if k != "decode")   # camera frames need no PNG decoding
            r["total_with_decode"] = r["total"] + r["decode"]
            r["objects"] = len(matched)
            rec.append(r)
    return pd.DataFrame(rec)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images")
    src.add_argument("--video")
    ap.add_argument("--yolo", action="append", required=True, help='"label=weights.pt" (repeatable)')
    ap.add_argument("--g13", required=True)
    ap.add_argument("--unidepth-id", default="lpiccinelli/unidepth-v2-vits14")
    ap.add_argument("--unidepth-path", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--depth-scale", type=float, default=1.0)
    ap.add_argument("--resolution-level", type=float, default=None,
                    help="UniDepthV2 resolution_level (speed knob; accuracy not evaluated here)")
    ap.add_argument("--out", default="stage_timing.csv")
    a = ap.parse_args()

    from g13_inference import G13Distance, UniDepth, DEVICE
    print("Device:", DEVICE)
    g13 = G13Distance(a.g13)
    ud = UniDepth(a.unidepth_id, a.unidepth_path, a.resolution_level)
    warm_g13(g13)

    summary = []
    for spec in a.yolo:
        label, w = spec.split("=", 1)
        df = run(label, w.strip(), g13, ud, a)
        print(f"\n=== {label}: {len(df)} frames timed, {df.objects.mean():.1f} objects/frame (mean) ===")
        tot = df.total.mean()
        for s in STAGES + ["total"]:
            v = df[s]
            print(f"  {s:9s} mean {v.mean():7.2f} ms | SD {v.std():6.2f} | median {v.median():7.2f} | "
                  f"P95 {v.quantile(.95):7.2f} | {100 * v.mean() / tot:5.1f} %")
            summary.append({"detector": label, "stage": s, "mean_ms": v.mean(), "sd_ms": v.std(),
                            "median_ms": v.median(), "p95_ms": v.quantile(.95), "share_%": 100 * v.mean() / tot})
        med = df.total.median()
        print(f"  (total excludes PNG decoding; incl. decode: mean {df.total_with_decode.mean():.1f} ms)")
        print(f"  -> {1000 / tot:.2f} FPS (mean), {1000 / med:.2f} FPS (median); 10 Hz budget = 100 ms: "
              f"{'MET' if tot <= 100 else 'NOT met'} on average, {100 * (df.total <= 100).mean():.1f} % of frames within 100 ms")
    pd.DataFrame(summary).to_csv(a.out, index=False)
    print("\nsaved ->", a.out)


if __name__ == "__main__":
    main()
