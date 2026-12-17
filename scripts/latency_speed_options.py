r"""
latency_speed_options.py - speed experiments for the full pipeline (does NOT change any repo file).

Options (all optional; combine freely):
  --yolo-half      YOLO11m inference in fp16
  --ud-fp16        UniDepthV2 under torch.autocast(float16)
  --g13-half       G13 network in pure fp16 + channels_last + cudnn.benchmark
  --pipeline       3-thread pipeline (decode | YOLO+UniDepth | tracking+features+G13+TTC):
                   reports THROUGHPUT (frames/s) and per-frame LATENCY (camera-to-decision)
  --check-acc K    compare fp32 vs optimised outputs on K frames (depth map, G13 distance, detections)

Examples (run from the project root; same paths as latency_per_stage.py):
  python scripts/latency_speed_options.py --images KITTI\...\0011 --g13 <best_val_mae.pth> --yolo-weights <best.pt> --unidepth-path UniDepth-main --n 300 --warmup 60
  python scripts/latency_speed_options.py ...same... --yolo-half --ud-fp16 --g13-half
  python scripts/latency_speed_options.py ...same... --yolo-half --ud-fp16 --g13-half --pipeline
  python scripts/latency_speed_options.py ...same... --yolo-half --ud-fp16 --g13-half --check-acc 50
"""
import argparse, queue, sys, threading, time
from pathlib import Path
import cv2, numpy as np, pandas as pd

_here = Path(__file__).resolve().parent
for _c in (_here, _here / "src", _here.parent / "src", _here.parent / "repo" / "src",
           _here.parent / "repo_demo" / "repo" / "src"):
    if (_c / "ttc_core.py").exists():
        sys.path.insert(0, str(_c)); break
else:
    raise SystemExit("Cannot find ttc_core.py / g13_inference.py (copy them next to this script).")
import torch
import ttc_core as core
from bytetrack_lite import ByteTrackLite
import g13_inference as gi
from g13_inference import G13Distance, UniDepth, YoloDetector, DEVICE

EVAL_MIN_CONF = 0.25


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class FastYolo(YoloDetector):
    def __init__(self, weights, half):
        super().__init__(weights, conf=0.10)
        self.half = half

    def predict(self, bgr):
        res = self.model.predict(source=bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                 device=0 if DEVICE.type == "cuda" else "cpu", half=self.half, verbose=False)
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return []
        b = res[0].boxes; out = []
        for box, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
            name = self.class_names.get(int(c))
            if name not in core.VALID_CLASSES:
                continue
            x1, y1, x2, y2 = map(float, box)
            if x2 > x1 and y2 > y1:
                out.append({"box": (x1, y1, x2, y2), "conf": float(s), "name": name})
        return out


@torch.no_grad()
def g13_predict(g13, items, half):
    if not items:
        return np.zeros(0, np.float32)
    def stack(k):
        t = torch.from_numpy(np.stack([i[k] for i in items])).to(DEVICE)
        return t.half() if half else t
    x = torch.cat([stack("rgb"), stack("depth")], dim=1)
    if half:
        x = x.contiguous(memory_format=torch.channels_last)
        z = g13.model(x, stack("bottom"), stack("numeric"), stack("geometry"))[0].float()
    else:
        with torch.amp.autocast("cuda", enabled=gi.USE_AMP):
            z = g13.model(x, stack("bottom"), stack("numeric"), stack("geometry"))[0].float()
    z = z * g13.z_std + g13.z_mean
    return torch.clamp(z, min=1e-6).cpu().numpy().reshape(-1)


def ud_depth(ud, rgb, fp16):
    if not fp16:
        return ud.depth(rgb)
    with torch.autocast("cuda", dtype=torch.float16):
        t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        return ud.model.infer(t)["depth"].squeeze().float().cpu().numpy()


def warm(g13, half, max_batch=24):
    for _ in range(2):
        for b in range(1, max_batch + 1):
            it = {"rgb": np.zeros((3, 96, 96), np.float32), "depth": np.zeros((1, 96, 96), np.float32),
                  "bottom": np.zeros(1, np.float32), "numeric": np.zeros(20, np.float32),
                  "geometry": np.zeros(13, np.float32)}
            g13_predict(g13, [it] * b, half)
    sync()


def frame_files(a):
    return (sorted(Path(a.images).glob("*.png")) + sorted(Path(a.images).glob("*.jpg")))[:a.n + a.warmup]


def process_gpu_a(bgr, yolo, ud, a):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    dets = yolo.predict(bgr)
    depth = ud_depth(ud, rgb, a.ud_fp16)
    return rgb, dets, depth


def process_b(rgb, dets, depth, bgr_shape, tracker, tracks, g13, step, a):
    H, W = bgr_shape[:2]
    boxes = np.array([d["box"] for d in dets], float).reshape(-1, 4)
    scores = np.array([d["conf"] for d in dets], float)
    matched = [(tid, dets[di]) for tid, di, _ in tracker.update(boxes, scores) if dets[di]["conf"] >= EVAL_MIN_CONF]
    items, ids = [], []
    sx, sy = core.KITTI_IMAGE_WIDTH / W, core.KITTI_IMAGE_HEIGHT / H
    for tid, d in matched:
        x1, y1, x2, y2 = d["box"]
        try:
            items.append(g13.prepare(rgb, depth, (x1 * sx, y1 * sy, x2 * sx, y2 * sy), d["name"], d["conf"])); ids.append(tid)
        except RuntimeError:
            pass
    zs = g13_predict(g13, items, a.g13_half)
    for tid, z in zip(ids, zs):
        st = tracks.setdefault(tid, core.TrackTTC(15, 0.1)); st.push(step, float(z)); st.evaluate()
    return len(items)


def run_sequential(files, yolo, ud, g13, a):
    tracker, tracks, rec = ByteTrackLite(frame_rate=10), {}, []
    for step, f in enumerate(files, 1):
        bgr = cv2.imread(str(f)); sync(); t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dets = yolo.predict(bgr); sync(); t1 = time.perf_counter()
        depth = ud_depth(ud, rgb, a.ud_fp16); sync(); t2 = time.perf_counter()
        n = process_b(rgb, dets, depth, bgr.shape, tracker, tracks, g13, step, a); sync(); t3 = time.perf_counter()
        if step > a.warmup:
            rec.append({"yolo": (t1 - t0) * 1e3, "unidepth": (t2 - t1) * 1e3, "rest": (t3 - t2) * 1e3,
                        "total": (t3 - t0) * 1e3, "objects": n})
    df = pd.DataFrame(rec)
    print(f"\nSEQUENTIAL ({len(df)} frames, {df.objects.mean():.1f} obj/frame; PNG decode excluded)")
    for c in ["yolo", "unidepth", "rest", "total"]:
        print(f"  {c:9s} median {df[c].median():7.2f} ms | mean {df[c].mean():7.2f} | P95 {df[c].quantile(.95):7.2f}")
    print(f"  -> median {1000/df.total.median():.2f} FPS; frames within 100 ms: {100*(df.total<=100).mean():.1f} %")


def run_pipeline(files, yolo, ud, g13, a):
    q1, q2 = queue.Queue(2), queue.Queue(2)
    lat, stamps = [], {}
    def t_decode():
        for step, f in enumerate(files, 1):
            q1.put((step, cv2.imread(str(f)), time.perf_counter()))
        q1.put(None)
    def t_gpu():
        while (it := q1.get()) is not None:
            step, bgr, t_in = it
            q2.put((step, bgr.shape, t_in) + process_gpu_a(bgr, yolo, ud, a))
        q2.put(None)
    done = {}
    def t_rest():
        tracker, tracks = ByteTrackLite(frame_rate=10), {}
        while (it := q2.get()) is not None:
            step, shp, t_in, rgb, dets, depth = it
            process_b(rgb, dets, depth, shp, tracker, tracks, g13, step, a); sync()
            done[step] = (t_in, time.perf_counter())
    ths = [threading.Thread(target=f) for f in (t_decode, t_gpu, t_rest)]
    t_start = None
    for t in ths: t.start()
    while len(done) <= a.warmup: time.sleep(0.005)
    t_start = time.perf_counter(); n0 = len(done)
    for t in ths: t.join()
    wall = time.perf_counter() - t_start; n = len(done) - n0
    L = np.array([(done[s][1] - done[s][0]) * 1e3 for s in sorted(done) if s > a.warmup])
    print(f"\nPIPELINE ({n} frames after warm-up)")
    print(f"  throughput: {n / wall:.2f} frames/s  ({1000 * wall / n:.1f} ms per frame)")
    print(f"  latency camera->decision: median {np.median(L):.1f} ms | P95 {np.quantile(L, .95):.1f} ms "
          f"(includes PNG decoding and queue waiting)")


def check_acc(files, yolo32, yolo_o, ud, g13_ref, g13, a):
    K = a.check_acc; dd, zz, nd = [], [], []
    tracker = ByteTrackLite(frame_rate=10)
    for f in files[a.warmup:a.warmup + K]:
        bgr = cv2.imread(str(f)); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        d32 = ud_depth(ud, rgb, False); dop = ud_depth(ud, rgb, a.ud_fp16)
        ok = np.isfinite(d32) & np.isfinite(dop) & (d32 > 0)
        dd.append((np.abs(dop[ok] - d32[ok]) / d32[ok]).mean() * 100)
        a32, aop = yolo32.predict(bgr), yolo_o.predict(bgr); nd.append((len(a32), len(aop)))
        H, W = bgr.shape[:2]; sx, sy = core.KITTI_IMAGE_WIDTH / W, core.KITTI_IMAGE_HEIGHT / H
        items = []
        for d in a32:
            if d["conf"] < EVAL_MIN_CONF: continue
            x1, y1, x2, y2 = d["box"]
            try: items.append(g13_ref.prepare(rgb, d32, (x1*sx, y1*sy, x2*sx, y2*sy), d["name"], d["conf"]))
            except RuntimeError: pass
        if items:
            za = g13_predict(g13_ref, items, False); zb = g13_predict(g13, items, a.g13_half)
            zz += list(np.abs(za - zb))
    print(f"\nACCURACY CHECK on {K} frames (fp32 reference vs optimised)")
    print(f"  UniDepth depth map : mean relative difference {np.mean(dd):.3f} %")
    print(f"  G13 distance       : mean |dZ| {np.mean(zz):.4f} m, max {np.max(zz):.4f} m  (same inputs)")
    print(f"  YOLO detections    : fp32 {sum(x for x,_ in nd)} vs optimised {sum(y for _,y in nd)} boxes")
    print("  -> if these differences are tiny, the optimised path can be used; the full F1 evaluation is still needed for the paper.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True); ap.add_argument("--g13", required=True)
    ap.add_argument("--yolo-weights", required=True)
    ap.add_argument("--unidepth-id", default="lpiccinelli/unidepth-v2-vits14"); ap.add_argument("--unidepth-path", default=None)
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--yolo-half", action="store_true"); ap.add_argument("--ud-fp16", action="store_true")
    ap.add_argument("--g13-half", action="store_true"); ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--check-acc", type=int, default=0)
    a = ap.parse_args()
    print("Device:", DEVICE, "| options:", {k: v for k, v in vars(a).items() if k in
          ("yolo_half", "ud_fp16", "g13_half", "pipeline")})
    torch.backends.cudnn.benchmark = bool(a.g13_half)
    g13 = G13Distance(a.g13)
    if a.g13_half:
        g13.model = g13.model.half().to(memory_format=torch.channels_last)
    ud = UniDepth(a.unidepth_id, a.unidepth_path)
    yolo = FastYolo(a.yolo_weights, a.yolo_half)
    warm(g13, a.g13_half)
    files = frame_files(a)
    if a.check_acc:
        ref = G13Distance(a.g13)          # untouched fp32/autocast copy = reference path
        check_acc(files, FastYolo(a.yolo_weights, False), yolo, ud, ref, g13, a)
    (run_pipeline if a.pipeline else run_sequential)(files, yolo, ud, g13, a)


if __name__ == "__main__":
    main()
