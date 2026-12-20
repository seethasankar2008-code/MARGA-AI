"""Reproducible evaluation pipeline for SIGHTLINE object detection & sight-distance error.

Computes Precision, Recall, F1, IoU-matched TP/FP/FN, inference latency, and optional
distance-estimation MAE/RMSE against user-supplied labelled images (YOLO label format
or JSON ground truth). Never fabricates metrics.

Usage:
    python eval/evaluate.py --images ./data/val_images --labels ./data/val_labels.json \
        --condition daylight --output ./eval/latest_eval_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.detector import YOLODetector  # noqa: E402
from app.geometry import analyze_road_geometry, enrich_detections_with_geometry  # noqa: E402
from app.schemas import CameraCalibration  # noqa: E402


def compute_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_dataset(
    images_dir: Path,
    labels_path: Path,
    *,
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.30,
    condition: str = "unspecified",
    split_name: str = "validation",
    output_path: Path | None = None,
) -> dict[str, Any]:
    if not images_dir.exists() or not labels_path.exists():
        raise FileNotFoundError(
            "Both --images directory and --labels JSON file must exist. "
            "See eval/README.md for schema."
        )

    gt_data = json.loads(labels_path.read_text(encoding="utf-8"))
    detector = YOLODetector(conf_threshold=conf_threshold)
    if not detector.ensure_loaded():
        raise RuntimeError(detector.error or "Failed to load YOLO weights.")

    tp = fp = fn = 0
    latencies_ms: list[float] = []
    dist_errors: list[float] = []
    per_image: list[dict[str, Any]] = []

    cal = CameraCalibration()

    for entry in gt_data:
        img_name = entry["image"]
        img_path = images_dir / img_name
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        t0 = time.perf_counter()
        preds, err = detector.detect(frame, conf_threshold=conf_threshold)
        geometry, _sight = analyze_road_geometry(frame, cal)
        preds = enrich_detections_with_geometry(preds, geometry, cal)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        if err:
            raise RuntimeError(err)

        gt_boxes = entry.get("boxes", [])
        matched_gt: set[int] = set()
        img_tp = img_fp = 0

        for pred in preds:
            pbox = [pred.bbox.x1, pred.bbox.y1, pred.bbox.x2, pred.bbox.y2]
            best_iou = 0.0
            best_idx = -1
            for gi, gt in enumerate(gt_boxes):
                if gi in matched_gt or gt["label"] != pred.label:
                    continue
                iou = compute_iou(pbox, gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0 and best_iou >= iou_threshold:
                matched_gt.add(best_idx)
                tp += 1
                img_tp += 1
                gt_dist = gt_boxes[best_idx].get("distance_m")
                if gt_dist is not None and pred.estimated_distance_m is not None:
                    dist_errors.append(abs(pred.estimated_distance_m - float(gt_dist)))
            else:
                fp += 1
                img_fp += 1

        img_fn = len(gt_boxes) - len(matched_gt)
        fn += img_fn
        per_image.append(
            {
                "image": img_name,
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "latency_ms": round(dt_ms, 2),
            }
        )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mae_dist = (sum(dist_errors) / len(dist_errors)) if dist_errors else None
    rmse_dist = ((sum(e * e for e in dist_errors) / len(dist_errors)) ** 0.5) if dist_errors else None

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": detector.model_name,
        "split": split_name,
        "condition": condition,
        "images_evaluated": len(per_image),
        "iou_threshold": iou_threshold,
        "conf_threshold": conf_threshold,
        "counts": {"tp": tp, "fp": fp, "fn": fn},
        "metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else None,
            "distance_mae_m": round(mae_dist, 2) if mae_dist is not None else None,
            "distance_rmse_m": round(rmse_dist, 2) if rmse_dist is not None else None,
            "distance_samples": len(dist_errors),
        },
        "per_image": per_image,
        "disclaimer": (
            "Dataset evaluation measures prototype performance on the supplied images only "
            "and does NOT constitute road certification."
        ),
    }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SIGHTLINE on labelled road images.")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--condition", default="daylight")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "latest_eval_report.json")
    args = parser.parse_args()

    report = evaluate_dataset(
        args.images,
        args.labels,
        iou_threshold=args.iou,
        conf_threshold=args.conf,
        condition=args.condition,
        split_name=args.split,
        output_path=args.output,
    )
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
