"""Reproducible baseline evaluation of SIGHTLINE YOLOX-S ONNX on IDD-20k Lite (IIIT Hyderabad).

Computes REAL, non-fabricated frame-level presence Precision/Recall/F1 for the
coarse IDD-20k Lite Level-1 categories that overlap with COCO road classes:
  - ID 3: Vehicles (car, motorcycle, bus, truck, bicycle, train)
  - ID 2: Living Things (person, cat, dog, horse, sheep, cow, elephant, bear)

Also logs real detection counts per class, OpenCV lane/visibility stats, and
end-to-end CPU latency. Clearly marks all metrics as coarse semantic-mask
frame-level baseline results (NOT bounding-box mAP and NOT road certification).

Usage:
    python eval/evaluate_idd_lite.py --dataset "C:\\path\\to\\idd20k_lite" --split val --limit 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.detector import create_default_detector  # noqa: E402
from app.geometry import analyze_road_geometry  # noqa: E402
from app.schemas import CameraCalibration  # noqa: E402

# Official IDD-20k Lite Level-1 semantic label IDs (IIIT Hyderabad)
IDD_LITE_CLASSES = {
    0: "drivable",
    1: "non_drivable",
    2: "living_things",
    3: "vehicles",
    4: "roadside_objects",
    5: "far_objects",
    6: "sky",
    255: "void",
}


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_idd_lite(
    dataset_root: Path,
    split: str = "val",
    conf_threshold: float = 0.30,
    limit: int = 0,
    output_path: Path | None = None,
) -> dict[str, Any]:
    img_dir = dataset_root / "leftImg8bit" / split
    gt_dir = dataset_root / "gtFine" / split
    if not img_dir.exists() or not gt_dir.exists():
        raise FileNotFoundError(
            f"Expected leftImg8bit/{split} and gtFine/{split} under {dataset_root}"
        )

    images = sorted(img_dir.rglob("*_image.jpg"))
    if limit > 0:
        images = images[:limit]
    if not images:
        raise FileNotFoundError(f"No *_image.jpg files found in {img_dir}")

    detector = create_default_detector()
    if not detector.ensure_loaded():
        raise RuntimeError(detector.error or "Failed to load object detector.")

    cal = CameraCalibration(status="assumed_defaults")
    cls_counts: Counter[str] = Counter()
    vis_counts: Counter[str] = Counter()
    lighting_counts: Counter[str] = Counter()
    lane_counts: Counter[str] = Counter()
    scene_status_counts: Counter[str] = Counter()
    rejected_images: list[dict[str, Any]] = []
    det_latencies_ms: list[float] = []
    geo_latencies_ms: list[float] = []

    veh_tp = veh_fp = veh_fn = 0
    liv_tp = liv_fp = liv_fn = 0
    # Also compute pixel-fraction of predicted road boxes falling inside GT vehicle/living pixels (rough sanity check)
    box_overlap_checks = 0
    box_overlap_hits = 0
    evaluated = 0

    for img_path in images:
        lbl_path = gt_dir / img_path.parent.name / img_path.name.replace("_image.jpg", "_label.png")
        if not lbl_path.exists():
            continue
        frame = cv2.imread(str(img_path))
        mask = cv2.imread(str(lbl_path), cv2.IMREAD_UNCHANGED)
        if frame is None or mask is None:
            continue

        h, w = mask.shape[:2]
        t0 = time.perf_counter()
        dets, err = detector.detect(frame, conf_threshold=conf_threshold)
        det_ms = (time.perf_counter() - t0) * 1000.0
        if err:
            raise RuntimeError(err)

        t1 = time.perf_counter()
        indoor_labels = getattr(detector, "last_indoor_labels", [])
        geo, _sight = analyze_road_geometry(
            frame,
            cal,
            detections=dets,
            indoor_object_labels=indoor_labels,
        )
        geo_ms = (time.perf_counter() - t1) * 1000.0

        det_latencies_ms.append(det_ms)
        geo_latencies_ms.append(geo_ms)
        vis_counts[geo.visibility_status] += 1
        lighting_counts[geo.lighting_condition] += 1
        lane_counts[geo.lane_marking_visibility] += 1
        scene_status_counts[geo.road_scene_status] += 1
        if geo.road_scene_status == "non_road_or_invalid":
            rejected_images.append(
                {
                    "image": f"{img_path.parent.name}/{img_path.name}",
                    "reasons": geo.road_scene_reasons,
                    "indoor_labels": geo.indoor_object_labels,
                }
            )
        for d in dets:
            cls_counts[d.label] += 1
            # Check if predicted vehicle/VRU/animal box overlaps matching coarse GT mask ID
            target_id = 3 if d.label in ("car", "motorcycle", "bus", "truck", "bicycle", "train") else (
                2 if d.label in ("person", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear") else None
            )
            if target_id is not None:
                x1 = max(0, min(w - 1, int(d.bbox.x1 * w)))
                y1 = max(0, min(h - 1, int(d.bbox.y1 * h)))
                x2 = max(x1 + 1, min(w, int(d.bbox.x2 * w)))
                y2 = max(y1 + 1, min(h, int(d.bbox.y2 * h)))
                patch = mask[y1:y2, x1:x2]
                box_overlap_checks += 1
                if patch.size > 0 and float(np.mean(patch == target_id)) >= 0.15:
                    box_overlap_hits += 1

        gt_has_veh = bool(np.any(mask == 3))
        gt_has_liv = bool(np.any(mask == 2))
        pred_has_veh = any(d.label in ("car", "motorcycle", "bus", "truck", "bicycle", "train") for d in dets)
        pred_has_liv = any(d.category in ("vru", "animal") for d in dets)

        if gt_has_veh and pred_has_veh:
            veh_tp += 1
        elif not gt_has_veh and pred_has_veh:
            veh_fp += 1
        elif gt_has_veh and not pred_has_veh:
            veh_fn += 1

        if gt_has_liv and pred_has_liv:
            liv_tp += 1
        elif not gt_has_liv and pred_has_liv:
            liv_fp += 1
        elif gt_has_liv and not pred_has_liv:
            liv_fn += 1

        evaluated += 1

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "IDD-20k Lite (IIIT Hyderabad)",
        "dataset_path": str(dataset_root),
        "split": split,
        "images_evaluated": evaluated,
        "engine": detector.engine_name,
        "model_name": detector.model_name,
        "model_license": detector.model_license,
        "conf_threshold": conf_threshold,
        "latency_ms": {
            "avg_detection_ms": round(float(np.mean(det_latencies_ms)), 2) if det_latencies_ms else None,
            "p95_detection_ms": round(float(np.percentile(det_latencies_ms, 95)), 2) if det_latencies_ms else None,
            "avg_geometry_ms": round(float(np.mean(geo_latencies_ms)), 2) if geo_latencies_ms else None,
        },
        "detections_by_class": dict(cls_counts.most_common()),
        "total_detections": int(sum(cls_counts.values())),
        "frame_level_presence": {
            "vehicles_gt_id_3": _prf(veh_tp, veh_fp, veh_fn),
            "living_things_gt_id_2": _prf(liv_tp, liv_fp, liv_fn),
        },
        "box_mask_sanity_check": {
            "boxes_checked": box_overlap_checks,
            "boxes_with_gt_overlap_ge_15pct": box_overlap_hits,
            "hit_rate": round(box_overlap_hits / box_overlap_checks, 4) if box_overlap_checks > 0 else None,
        },
        "geometry_stats": {
            "road_scene_status": dict(scene_status_counts),
            "false_rejections_count": len(rejected_images),
            "false_rejections_sample": rejected_images[:15],
            "visibility_status": dict(vis_counts),
            "lighting_condition": dict(lighting_counts),
            "lane_marking_visibility": dict(lane_counts),
        },
        "limitations": [
            "IDD-20k Lite images are low resolution (320x227) and coarse 7-class semantic masks, not 2D/3D instance boxes.",
            "Frame-level presence metrics measure coarse category agreement only — NOT COCO mAP or road certification.",
            "Pretrained COCO YOLOX-S does not include an auto-rickshaw class; some Indian vehicles/buses trigger domain-gap misclassifications (e.g. 'train').",
        ],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SIGHTLINE on local IDD-20k Lite dataset.")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to idd20k_lite folder")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--limit", type=int, default=0, help="0 = evaluate entire split")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "idd_lite_val_report.json")
    args = parser.parse_args()

    rep = evaluate_idd_lite(
        args.dataset,
        split=args.split,
        conf_threshold=args.conf,
        limit=args.limit,
        output_path=args.output,
    )
    print(json.dumps(rep, indent=2))
    print(f"\nSaved IDD-20k Lite report to {args.output}")


if __name__ == "__main__":
    main()
