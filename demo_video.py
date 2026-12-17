"""
demo_video.py - run the full pipeline on ANY video and draw, next to every
tracked vehicle / pedestrian, its distance, time-to-collision and decision.

    YOLO11m -> ByteTrack -> UniDepthV2 -> G13 distance net -> LS closing speed
    over a sliding window -> TTC -> SAFE / WARNING / CRITICAL_AVOID

Example
    python demo_video.py --video drive.mp4 --yolo weights/yolo11m_kitti.pt \
        --g13 weights/g13_best_val_mae.pth --out result.mp4

Notes
  * The distance network was trained on KITTI (one camera, 1242x375). Boxes are
    mapped to KITTI coordinates by plain scaling; on other cameras the metric
    distance is therefore an approximation.
  * The first (window) frames of every track show "..." - the paper's rule needs
    W = 15 consecutive frames at 10 Hz (1.4 s); for other frame rates the window
    keeps the same 1.4 s span. Use --target-fps (default 10) to subsample.
  * A track gets "no TTC" when it is not approaching (non_closing) or the
    closing speed is below 0.5 m/s (unstable) - the same statuses as in the paper.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import ttc_core as core                                  # noqa: E402
from bytetrack_lite import ByteTrackLite                 # noqa: E402

COLORS = {                      # BGR
    "SAFE": (60, 180, 75),
    "WARNING": (0, 165, 255),
    "CRITICAL_AVOID": (0, 0, 230),
    "NO_VALID_TTC": (160, 160, 160),
    "WARMING_UP": (200, 200, 200),
}
EVAL_MIN_CONF = 0.25            # boxes below this are not used as objects (as in the paper)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--yolo", required=True, help="YOLO11m weights (.pt)")
    ap.add_argument("--g13", required=True, help="G13 checkpoint (best_val_mae.pth)")
    ap.add_argument("--out", default="result.mp4")
    ap.add_argument("--unidepth-id", default="lpiccinelli/unidepth-v2-vits14")
    ap.add_argument("--unidepth-path", default=None, help="folder of a UniDepth clone, if not pip-installed")
    ap.add_argument("--target-fps", type=float, default=10.0,
                    help="process frames at this rate (frames are skipped to reach it)")
    ap.add_argument("--window-seconds", type=float, default=core.WINDOW_SPAN_SECONDS,
                    help="span of the closing-speed window (paper: 1.4 s = 15 frames at 10 Hz)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N processed frames (0 = all)")
    ap.add_argument("--show", action="store_true", help="show a live preview window")
    return ap.parse_args()


def draw(frame, box, label, color):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    ty = y1 - 4 if y1 - th - bl - 4 > 0 else y2 + th + 4
    cv2.rectangle(frame, (x1, ty - th - bl), (x1 + tw + 4, ty + bl), color, -1)
    cv2.putText(frame, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


def main():
    a = parse_args()
    from g13_inference import G13Distance, UniDepth, YoloDetector, DEVICE   # heavy imports

    print(f"Device: {DEVICE}")
    yolo = YoloDetector(a.yolo, conf=0.10)            # low conf feeds the tracker's 2nd association
    g13 = G13Distance(a.g13)
    depth_model = UniDepth(a.unidepth_id, a.unidepth_path)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {a.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(src_fps / a.target_fps)))
    fps = src_fps / stride
    dt = 1.0 / fps
    window = core.window_frames_for_fps(fps, a.window_seconds)
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video {W0}x{H0} @ {src_fps:.2f} fps -> processing every {stride}th frame "
          f"({fps:.2f} fps), window = {window} frames ({(window - 1) * dt:.2f} s)")

    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W0, H0))
    tracker = ByteTrackLite(high_thresh=0.25, low_thresh=0.10, new_track_thresh=0.25,
                            match_thresh=0.80, track_buffer=30, frame_rate=fps)
    tracks = {}                                       # track_id -> TrackTTC
    sx, sy = core.KITTI_IMAGE_WIDTH / W0, core.KITTI_IMAGE_HEIGHT / H0

    step = idx = n_done = 0
    t_start = time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % stride:
            continue
        step += 1

        dets = yolo.predict(bgr)
        boxes = np.array([d["box"] for d in dets], dtype=float).reshape(-1, 4)
        scores = np.array([d["conf"] for d in dets], dtype=float)
        matched = [(tid, dets[di]) for tid, di, _ in tracker.update(boxes, scores)
                   if dets[di]["conf"] >= EVAL_MIN_CONF]

        results = {}
        if matched:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth = depth_model.depth(rgb)
            items, ids = [], []
            for tid, d in matched:
                x1, y1, x2, y2 = d["box"]
                box_kitti = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
                try:
                    items.append(g13.prepare(rgb, depth, box_kitti, d["name"], d["conf"]))
                    ids.append(tid)
                except RuntimeError:
                    continue
            for tid, z in zip(ids, g13.predict(items)):
                st = tracks.setdefault(tid, core.TrackTTC(window, dt))
                st.push(step, float(z))
                results[tid] = (float(z), st.evaluate())

        for tid, d in matched:
            if tid not in results:
                continue
            z, ev = results[tid]
            dec = ev["decision"]
            if dec == "WARMING_UP":
                label = f"#{tid} Z={z:.1f} m | ..."
            elif dec == "NO_VALID_TTC":
                why = "not approaching" if ev["status"] == "non_closing" else "unstable"
                label = f"#{tid} Z={z:.1f} m | no TTC ({why})"
            else:
                label = f"#{tid} Z={z:.1f} m | TTC {ev['ttc']:.1f} s | {dec}"
            draw(bgr, d["box"], label, COLORS[dec])

        out.write(bgr)
        if a.show:
            cv2.imshow("TTC demo", bgr)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        n_done += 1
        if n_done % 20 == 0:
            print(f"  {n_done} frames, {(time.time() - t_start) / n_done * 1e3:.0f} ms/frame")
        if a.max_frames and n_done >= a.max_frames:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done: {n_done} frames -> {a.out}")


if __name__ == "__main__":
    main()
