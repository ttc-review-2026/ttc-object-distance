> Anonymous repository prepared for double-blind peer review.

# Improving Collision Avoidance for Autonomous Cars Using Object-Specific Monocular Depth

Object-level distance (YOLO11m + UniDepthV2 + G13 gated fusion network) and
time-to-collision (least-squares closing speed over a 1.4 s window, eps = 0.5 m/s)
with a SAFE / WARNING / CRITICAL_AVOID decision.

## Install
    pip install -r requirements.txt
    git clone https://github.com/lpiccinelli-eth/UniDepth && pip install -e UniDepth

## Run on any video
    python demo_video.py --video drive.mp4 --yolo weights/yolo11m_kitti.pt \
        --g13 weights/g13_best_val_mae.pth --out result.mp4

Each tracked object gets a box and a label `#id Z=12.3 m | TTC 2.4 s | WARNING`.
`...` = the 1.4 s window is still filling; `no TTC` = not approaching / closing speed < 0.5 m/s.
Options: `--target-fps` (default 10), `--window-seconds` (default 1.4), `--unidepth-path`, `--show`.

Limits: trained on KITTI (single camera); distances on other cameras are approximate.
~155 ms/frame on GPU, i.e. offline processing, not real time.

## Layout
- `src/ttc_core.py` features, TTC rule (numpy/OpenCV only; identical to the evaluation code)
- `src/g13_inference.py` G13 network, YOLO and UniDepth wrappers
- `src/bytetrack_lite.py` ByteTrack re-implementation (numpy + scipy)
- `demo_video.py` video demo
- `scripts/` evaluation and analysis scripts used for the paper (leak-free evaluation, gate analysis, latency, decision tuning)
- `scripts/tracking/` KITTI Tracking TTC evaluation: `tracking_ttc_gt_ids.py` (ground-truth identities) and `tracking_ttc_bytetrack.py` (ByteTrack identities)

## Training the distance network (G13)
1. `scripts/build_object_dataset.py` builds the object-level dataset (`refinement_yolo_dataset_kitti_od_E22_96x96_bottom_offset10_trimmed.npz`) from KITTI Object images, labels, UniDepthV2 depth maps and YOLO11m detections.
2. `scripts/train_g13.py` trains and evaluates the G13 network (it imports the shared protocol in `scripts/train_common.py`, so keep both files together). Seed 42. Output folders keep the original experiment names (e.g. `Clean_V24_G13_FullEfficientNetB0_Controlled192_42`), which the analysis scripts read.
3. `scripts/make_leakfree_training_set.py` removes the images that are frames of KITTI Tracking sequences 11-20 for the leak-free model.
Paths inside these scripts (`ROOT/resultsy`, dataset, depth and image folders) must be adapted to your machine.

## Licenses / data
Code: license to be added after review (e.g. MIT). Dependencies: UniDepth CC BY-NC 4.0, Ultralytics AGPL-3.0.
KITTI data (CC BY-NC-SA 3.0) and weights are not redistributed here.
