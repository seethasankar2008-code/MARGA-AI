"""Integration test verifying real Apache-2.0 YOLOX-S ONNX inference via OpenCV DNN."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.detector import DEFAULT_YOLOX_ONNX_PATH, YOLOXOnnxDetector, create_default_detector


def test_default_detector_uses_yolox_onnx_when_present() -> None:
    if not DEFAULT_YOLOX_ONNX_PATH.exists():
        return
    det = create_default_detector()
    assert isinstance(det, YOLOXOnnxDetector)
    assert det.model_license == "Apache-2.0"
    assert det.ensure_loaded() is True
    assert det.error is None


def test_yolox_onnx_returns_no_fake_detections_on_blank_frame() -> None:
    if not DEFAULT_YOLOX_ONNX_PATH.exists():
        return
    det = YOLOXOnnxDetector()
    blank = np.full((360, 640, 3), 120, dtype=np.uint8)
    preds, err = det.detect(blank, conf_threshold=0.35)
    assert err is None
    assert preds == []


def test_yolox_onnx_missing_file_reports_honest_error() -> None:
    det = YOLOXOnnxDetector(model_path=str(Path("nonexistent_model.onnx")))
    blank = np.full((360, 640, 3), 120, dtype=np.uint8)
    preds, err = det.detect(blank)
    assert preds == []
    assert det.loaded is False
    assert err is not None and "not found" in err.lower()
