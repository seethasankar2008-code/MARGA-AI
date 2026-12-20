# SIGHTLINE Evaluation Pipeline

This script runs **real** Ultralytics YOLO + OpenCV geometry inference over labelled road-scene images and reports measured Precision, Recall, F1, TP/FP/FN, inference latency, and optional distance-estimation MAE/RMSE.

## Recommended Public Datasets (Credit Required)

- **BDD100K** (UC Berkeley DeepDrive) — daylight, night, rain, highway & urban driving scenes.
- **KITTI Object Detection & Depth** (Karlsruhe Institute of Technology) — calibrated stereo ground-truth object distances in metres.
- **TuSimple Lane Detection** — highway lane geometry and curvature validation.
- **IDD (Indian Driving Dataset)** (IIIT Hyderabad) — unstructured rural/highway scenes relevant to Indian roads (check dataset licence before use).

> Public-dataset results evaluate prototype behaviour only and **do not** prove road certification.

## Label JSON Schema

Create a JSON array matching your image filenames with normalized `[x1, y1, x2, y2]` coordinates in `[0..1]`:

```json
[
  {
    "image": "000123.jpg",
    "boxes": [
      { "label": "car", "bbox": [0.42, 0.51, 0.58, 0.67], "distance_m": 24.5 },
      { "label": "person", "bbox": [0.18, 0.48, 0.24, 0.72] }
    ]
  }
]
```

## Run

```bash
python eval/evaluate.py --images ./data/val_images --labels ./data/val_labels.json \
  --condition daylight --split validation --output ./eval/latest_eval_report.json
```

Once generated, the Performance & Testing view in the SIGHTLINE UI automatically loads `eval/latest_eval_report.json` via `GET /api/metrics`.

## IDD-20k Lite (IIIT Hyderabad) Evaluation

For the coarse 7-class semantic segmentation format (`leftImg8bit/` + `gtFine/` with `*_label.png`, 320×227 RGB):
- `0`: Drivable | `1`: Non-Drivable | `2`: Living Things | `3`: Vehicles | `4`: Roadside Objects | `5`: Far Objects | `6`: Sky | `255`: Void

```bash
python eval/evaluate_idd_lite.py --dataset "C:\path\to\idd20k_lite" --split val --conf 0.30 --output ./eval/idd_lite_val_report.json
```

> Results measure coarse frame-level category agreement and >=15% box-to-mask pixel overlap sanity checks only — **not** bounding-box mAP or road certification.
