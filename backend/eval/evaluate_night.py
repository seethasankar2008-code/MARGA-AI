"""Reusable CLI evaluator for genuine night-time, low-light, and glare road footage.

Supports either a directory of road images or a single video file (.mp4/.avi/.mov/.mkv).
Reports actual YOLOX-S ONNX detections, lighting/glare/blur telemetry, sight-distance
refusal rates, and measured CPU latency. NEVER fabricates detection accuracy metrics
when ground-truth labels are absent.

Usage:
    python eval/evaluate_night.py --images ./data/bdd_night --limit 50 --output ./eval/night_report.json
    python eval/evaluate_night.py --video ./data/night_drive.mp4 --stride 15 --output ./eval/night_report.json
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
from app.geometry import analyze_road_geometry, enrich_detections_with_geometry  # noqa: E402
from app.schemas import CameraCalibration  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _iter_frames(images_dir: Path | None, video_path: Path | None, stride: int, limit: int):
    count = 0
    if images_dir is not None:
        files = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        for p in files:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            yield p.name, frame
            count += 1
            if limit > 0 and count >= limit:
                return
    elif video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % max(1, stride) == 0:
                    yield f"{video_path.name}#f{idx}", frame
                    count += 1
                    if limit > 0 and count >= limit:
                        return
                idx += 1
        finally:
            cap.release()


def evaluate_night(
    *,
    images_dir: Path | None = None,
    video_path: Path | None = None,
    conf_threshold: float = 0.30,
    stride: int = 15,
    limit: int = 0,
    output_path: Path | None = None,
) -> dict[str, Any]:
    if (images_dir is None) == (video_path is None):
        raise ValueError("Provide exactly one of --images or --video.")

    detector = create_default_detector()
    if not detector.ensure_loaded():
        raise RuntimeError(detector.error or "Failed to load object detector.")

    cal = CameraCalibration(status="assumed_defaults")
    lighting_counts: Counter[str] = Counter()
    vis_status_counts: Counter[str] = Counter()
    cls_counts: Counter[str] = Counter()
    unreliable_count = 0
    glare_count = 0
    withheld_sight_count = 0
    det_lat_ms: list[float] = []
    geo_lat_ms: list[float] = []
    samples: list[dict[str, Any]] = []

    for name, frame in _iter_frames(images_dir, video_path, stride=stride, limit=limit):
        t0 = time.perf_counter()
        dets, err = detector.detect(frame, conf_threshold=conf_threshold)
        det_ms = (time.perf_counter() - t0) * 1000.0
        if err:
            raise RuntimeError(err)

        t1 = time.perf_counter()
        geo, sight = analyze_road_geometry(
            frame,
            cal,
            detections=dets,
            indoor_object_labels=getattr(detector, "last_indoor_labels", []),
        )
        dets = enrich_detections_with_geometry(dets, geo, cal)
        geo_ms = (time.perf_counter() - t1) * 1000.0

        det_lat_ms.append(det_ms)
        geo_lat_ms.append(geo_ms)
        lighting_counts[geo.lighting_condition] += 1
        vis_status_counts[geo.visibility_status] += 1
        if not geo.visibility_reliable:
            unreliable_count += 1
        if geo.glare_detected:
            glare_count += 1
        if sight.estimated_distance_m is None:
            withheld_sight_count += 1
        for d in dets:
            cls_counts[d.label] += 1

        samples.append(
            {
                "frame": name,
                "lighting": geo.lighting_condition,
                "visibility_status": geo.visibility_status,
                "visibility_reliable": geo.visibility_reliable,
                "mean_lum": geo.mean_luminance,
                "road_mean_lum": geo.road_mean_luminance,
                "dark_pixel_ratio": geo.dark_pixel_ratio,
                "local_glare_ratio": geo.local_glare_ratio,
                "glare_detected": geo.glare_detected,
                "sharpness": geo.sharpness_score,
                "sight_distance_m": sight.estimated_distance_m,
                "road_scene_status": geo.road_scene_status,
                "detections": [{"label": d.label, "confidence": d.confidence} for d in dets],
                "det_ms": round(det_ms, 2),
                "geo_ms": round(geo_ms, 2),
            }
        )

    total = len(samples)
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(images_dir or video_path),
        "frames_evaluated": total,
        "engine": detector.engine_name,
        "model_name": detector.model_name,
        "model_license": detector.model_license,
        "conf_threshold": conf_threshold,
        "latency_ms": {
            "avg_detection_ms": round(float(np.mean(det_lat_ms)), 2) if det_lat_ms else None,
            "p95_detection_ms": round(float(np.percentile(det_lat_ms, 95)), 2) if det_lat_ms else None,
            "avg_geometry_ms": round(float(np.mean(geo_lat_ms)), 2) if geo_lat_ms else None,
        },
        "detections_by_class": dict(cls_counts.most_common()),
        "total_detections": int(sum(cls_counts.values())),
        "lighting_counts": dict(lighting_counts),
        "visibility_status_counts": dict(vis_status_counts),
        "glare_detected_frames": glare_count,
        "visibility_unreliable_frames": unreliable_count,
        "sight_distance_withheld_frames": withheld_sight_count,
        "samples": samples[:50],
        "accuracy_note": (
            "No ground-truth object labels were supplied; this report logs actual model "
            "detections, lighting diagnostics, refusal rates, and latency only — NOT precision/recall."
        ),
        "disclaimer": (
            "Thresholds are initial unvalidated heuristics. Prototype output does not prove "
            "night-time road certification or accident prevention."
        ),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SIGHTLINE on night-time road images or video.")
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "night_eval_report.json")
    args = parser.parse_args()

    rep = evaluate_night(
        images_dir=args.images,
        video_path=args.video,
        conf_threshold=args.conf,
        stride=args.stride,
        limit=args.limit,
        output_path=args.output,
    )
    summary = {k: v for k, v in rep.items() if k != "samples"}
    print(json.dumps(summary, indent=2))
    print(f"\nSaved report to {args.output}")


if __name__ == "__main__":
    main()
