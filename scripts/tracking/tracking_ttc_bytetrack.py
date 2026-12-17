# ======================================================================
# tracking_ttc_bytetrack.py
#
# Re-runs the SAME TTC pipeline as
#   tracking_ttc_gt_ids.py
# but replaces the KITTI ground-truth track IDs by IDs produced by an
# independent ByteTrack tracker run on the YOLO11m detections.
#
# Everything else is unchanged (same YOLO weights, same depth model/checkpoint,
# same Setup A feature extraction, same W, epsilon, thresholds), because this
# script IMPORTS the original file and only replaces one function.
#
# How the tracker IDs are used
#   1. YOLO11m is run on EVERY frame of each sequence (conf >= 0.10, so the
#      low-score boxes needed by ByteTrack's 2nd association are available).
#   2. ByteTrack assigns IDs (it never sees ground truth).
#   3. Only tracked boxes with confidence >= 0.25 (same operating point as
#      the main run) are kept as objects.
#   4. Ground truth is used ONLY AFTERWARDS, to evaluate: each kept box is
#      matched one-to-one to a GT object of the same frame (same class,
#      IoU >= 0.5) to obtain the reference depth gt_z.
#   5. If one tracker ID changes the GT object it follows (an ID switch), the
#      tracker track is cut at the switch (new internal id) so that no window
#      mixes two real objects. Windows that would span a switch are therefore
#      not evaluated, and the number of switches is reported.
#
# Run (from the project root, same place as the original script):
#   python scripts/tracking_ttc_bytetrack.py                      (Setup A, default)
#   Setup B (training-matched extraction), using the FACTORIAL script whose defaults are B:
#     $env:TTC_BOTTOM_MODE="B"; $env:TTC_CONF_MODE="real"
#     python scripts/tracking_ttc_bytetrack.py --base scripts/tracking_ttc_gt_ids.py (Setup B variant) --out-name G13_FullB0_Controlled192_42_BYTETRACK_SETUP_B_YOLO11m_KITTI_Tracking_TTC
# Needs next to it:  bytetrack_lite.py  and the original 27_...py script
# (with line "G13_CHECKPOINT ... _Controlled192_42" already edited).
# Output folder:
#   resultsy\G13_FullB0_Controlled192_42_BYTETRACK_YOLO11m_KITTI_Tracking_TTC
# ======================================================================
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))
from bytetrack_lite import ByteTrackLite  # noqa: E402

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--base", type=Path, default=HERE / "tracking_ttc_gt_ids.py",
                 help="original TTC script to import (use the FACTORIAL script for Setup B)")
_ap.add_argument("--out-name", default="G13_FullB0_Controlled192_42_BYTETRACK_YOLO11m_KITTI_Tracking_TTC")
_args, _rest = _ap.parse_known_args()
sys.argv = [sys.argv[0]] + _rest
BASE = _args.base if _args.base.is_absolute() else (Path.cwd() / _args.base)
if not BASE.exists():
    BASE = HERE / _args.base.name
OUT_NAME = _args.out_name

# ---- ByteTrack hyper-parameters (Ultralytics / ByteTrack defaults) -------
TRACK_LOW_CONF = 0.10      # detector confidence fed to the tracker
HIGH_THRESH = 0.25         # 1st association
LOW_THRESH = 0.10          # 2nd association lower bound
NEW_TRACK_THRESH = 0.25
MATCH_THRESH = 0.80
TRACK_BUFFER = 30          # at 30 fps scale
FRAME_RATE = 10            # KITTI -> lost tracks kept 10 frames (1 s)
EVAL_MIN_CONF = 0.25       # boxes below this are not used as objects

spec = importlib.util.spec_from_file_location("ttc27", BASE)
m = importlib.util.module_from_spec(spec)
sys.modules["ttc27"] = m
spec.loader.exec_module(m)

# ---- redirect all outputs to a new folder --------------------------------
NEW_OUT = m.RESULTS_DIR / OUT_NAME
NEW_OUT.mkdir(parents=True, exist_ok=True)
for name in ["FRAME_PREDICTIONS_PATH", "TTC_ROWS_PATH", "TTC_SUMMARY_PATH",
             "YOLO_MATCHES_PATH", "YOLO_DETECTION_SUMMARY_PATH",
             "YOLO_GLOBAL_SUMMARY_PATH", "SEQUENCE_SUMMARY_PATH",
             "CONFIG_PATH", "EXPERIMENT_SUMMARY_PATH", "EXCEL_PATH"]:
    setattr(m, name, NEW_OUT / getattr(m, name).name)
m.OUT = NEW_OUT
m.FIG_DIR = NEW_OUT / "figures"
m.FIG_DIR.mkdir(parents=True, exist_ok=True)
TRACK_STATS_PATH = NEW_OUT / "bytetrack_tracking_stats.csv"
TRACK_STATS_SEQ_PATH = NEW_OUT / "bytetrack_tracking_stats_per_sequence.csv"


def attach_with_bytetrack(gt):
    detector = m.YOLO11mFrameDetector()
    base_conf = m.YOLO_CONF_THRESHOLD

    rows, frame_summary_rows, seq_stats = [], [], []
    total_gt = total_matched = 0
    id_switches_total = 0

    for sequence in sorted(gt["sequence"].unique()):
        sequence = int(sequence)
        img_dir = m.IMAGE_ROOT / f"{sequence:04d}"
        frames = sorted(int(p.stem) for p in img_dir.glob("*.png"))
        if not frames:
            raise FileNotFoundError(f"No images in {img_dir}")

        tracker = ByteTrackLite(
            high_thresh=HIGH_THRESH, low_thresh=LOW_THRESH,
            new_track_thresh=NEW_TRACK_THRESH, match_thresh=MATCH_THRESH,
            track_buffer=TRACK_BUFFER, frame_rate=FRAME_RATE,
        )
        gt_by_frame = {int(f): g.reset_index(drop=True).to_dict("records")
                       for f, g in gt[gt["sequence"] == sequence].groupby("frame")}

        last_gt = {}      # tracker id -> last GT track id
        seg = {}          # tracker id -> segment index
        seq_switches = 0
        seq_rows = []

        for frame in frames:
            image = cv2.imread(str(m.resolve_image_path(sequence, frame)),
                               cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read frame {sequence}/{frame}")

            m.YOLO_CONF_THRESHOLD = TRACK_LOW_CONF
            try:
                dets = detector.predict(image)
            finally:
                m.YOLO_CONF_THRESHOLD = base_conf

            boxes = np.array([[d["bbox_x1"], d["bbox_y1"], d["bbox_x2"], d["bbox_y2"]]
                              for d in dets], dtype=float).reshape(-1, 4)
            scores = np.array([d["confidence"] for d in dets], dtype=float)
            out = tracker.update(boxes, scores)

            # tracked boxes used as objects (same operating point as main run)
            objs = []
            for tid, di, sc in out:
                if dets[di]["confidence"] >= EVAL_MIN_CONF:
                    objs.append((tid, dets[di]))

            gt_records = gt_by_frame.get(frame, [])
            cand = []
            for gi, g in enumerate(gt_records):
                gbox = [g["gt_bbox_left"], g["gt_bbox_top"],
                        g["gt_bbox_right"], g["gt_bbox_bottom"]]
                for oi, (tid, d) in enumerate(objs):
                    if d["yolo_class_name"] != g["type_normalized"]:
                        continue
                    iou = m.bbox_iou_xyxy(
                        gbox, [d["bbox_x1"], d["bbox_y1"], d["bbox_x2"], d["bbox_y2"]])
                    if iou >= m.YOLO_MATCH_IOU_THRESHOLD:
                        cand.append((iou, d["confidence"], gi, oi))
            cand.sort(key=lambda x: (x[0], x[1]), reverse=True)
            used_g, used_o, n_match = set(), set(), 0
            for iou, conf, gi, oi in cand:
                if gi in used_g or oi in used_o:
                    continue
                g = gt_records[gi].copy()
                tid, d = objs[oi]
                gid = int(g["track_id"])
                if tid in last_gt and last_gt[tid] != gid:
                    seg[tid] = seg.get(tid, 0) + 1
                    seq_switches += 1
                last_gt[tid] = gid
                g["gt_track_id"] = gid
                g["tracker_id"] = int(tid)
                g["track_id"] = int(tid) * 1000 + seg.get(tid, 0)
                g["bbox_left"], g["bbox_top"] = d["bbox_x1"], d["bbox_y1"]
                g["bbox_right"], g["bbox_bottom"] = d["bbox_x2"], d["bbox_y2"]
                g["yolo_confidence"] = float(conf)
                g["yolo_class_id"] = int(d["yolo_class_id"])
                g["bbox_match_iou"] = float(iou)
                g["bbox_source"] = "YOLO11m+ByteTrack"
                seq_rows.append(g)
                used_g.add(gi)
                used_o.add(oi)
                n_match += 1

            total_gt += len(gt_records)
            total_matched += n_match
            frame_summary_rows.append({
                "sequence": sequence, "frame": frame,
                "N_GT": len(gt_records), "N_YOLO_detections": len(objs),
                "N_matched": n_match,
                "N_unmatched_GT": len(gt_records) - n_match,
                "Match_Rate_pct": (100.0 * n_match / len(gt_records)
                                   if gt_records else np.nan),
            })

        rows.extend(seq_rows)
        sdf = pd.DataFrame(seq_rows)
        if len(sdf):
            n_gt_tracks = sdf["gt_track_id"].nunique()
            n_trk = sdf["tracker_id"].nunique()
            # fragmentation = extra tracker ids per GT track
            frag = int((sdf.groupby("gt_track_id")["tracker_id"].nunique() - 1).sum())
            # purity = share of boxes whose tracker id mostly follows one GT id
            maj = sdf.groupby("tracker_id")["gt_track_id"].agg(
                lambda s: s.value_counts().iloc[0]).sum()
            purity = float(maj) / len(sdf)
        else:
            n_gt_tracks = n_trk = frag = 0
            purity = np.nan
        seq_stats.append({
            "sequence": sequence, "matched_boxes": len(sdf),
            "gt_tracks_covered": n_gt_tracks, "tracker_ids": n_trk,
            "id_switches": seq_switches, "fragmentation": frag,
            "purity": purity,
        })
        id_switches_total += seq_switches
        print(f"[ByteTrack] seq {sequence:02d}: boxes={len(sdf)} "
              f"gt_tracks={n_gt_tracks} tracker_ids={n_trk} "
              f"id_switches={seq_switches} fragmentation={frag}", flush=True)

    if not rows:
        raise RuntimeError("No tracked box matched a GT object.")

    matched = (pd.DataFrame(rows)
               .sort_values(["sequence", "track_id", "frame"])
               .reset_index(drop=True))
    frame_summary = pd.DataFrame(frame_summary_rows)
    frame_summary.to_csv(m.YOLO_DETECTION_SUMMARY_PATH, index=False)

    ss = pd.DataFrame(seq_stats)
    ss.to_csv(TRACK_STATS_SEQ_PATH, index=False)
    tot = {
        "gt_object_instances": int(total_gt),
        "matched_boxes": int(total_matched),
        "match_rate_pct": 100.0 * total_matched / total_gt,
        "gt_tracks_covered": int(ss["gt_tracks_covered"].sum()),
        "tracker_ids": int(ss["tracker_ids"].sum()),
        "id_switches": int(id_switches_total),
        "fragmentation": int(ss["fragmentation"].sum()),
        "purity": float(np.average(ss["purity"].fillna(0), weights=ss["matched_boxes"])),
        "tracker": "ByteTrack (self-contained re-implementation)",
        "high_thresh": HIGH_THRESH, "low_thresh": LOW_THRESH,
        "new_track_thresh": NEW_TRACK_THRESH, "match_thresh": MATCH_THRESH,
        "track_buffer_frames": int(FRAME_RATE / 30.0 * TRACK_BUFFER),
    }
    pd.DataFrame([tot]).to_csv(TRACK_STATS_PATH, index=False)
    print("\n" + "=" * 90)
    print("BYTETRACK SUMMARY")
    for k, v in tot.items():
        print(f"  {k:22s}: {v}")
    print("=" * 90, flush=True)
    return matched, frame_summary


m.attach_yolo_bboxes_to_gt_tracks = attach_with_bytetrack

if __name__ == "__main__":
    m.main()
    # fix descriptive fields written by the original main()
    cfg_path = Path(m.CONFIG_PATH)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.update({
            "track_source": "ByteTrack IDs on YOLO11m detections (no GT identity)",
            "temporal_tracker_used": True,
            "bbox_association": ("Tracked boxes matched one-to-one to GT (class + IoU>=0.5) "
                                 "only to obtain the reference depth; tracks cut at GT-identity switches"),
            "bytetrack": {"high_thresh": HIGH_THRESH, "low_thresh": LOW_THRESH,
                          "new_track_thresh": NEW_TRACK_THRESH, "match_thresh": MATCH_THRESH,
                          "track_buffer_frames": int(FRAME_RATE / 30.0 * TRACK_BUFFER)},
        })
        cfg_path.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    print(f"\n[DONE] results in {NEW_OUT}")
