"""Real pretrained YOLO object detectors (YOLOX ONNX via OpenCV DNN + Ultralytics YOLO).

Never emits fabricated detections. Defaults to the official Apache-2.0 OpenCV Zoo
YOLOX-S ONNX model (`object_detection_yolox_2022nov.onnx`) when present so genuine
YOLO inference runs natively via cv2.dnn with zero PyTorch DLL requirements.
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .schemas import BoundingBox, Detection

# COCO 80-class indices relevant to rural roads and highways
ROAD_RELEVANT_CLASSES: dict[int, tuple[str, str]] = {
    0: ("person", "vru"),
    1: ("bicycle", "vru"),
    2: ("car", "vehicle"),
    3: ("motorcycle", "vehicle"),
    5: ("bus", "vehicle"),
    6: ("train", "vehicle"),
    7: ("truck", "vehicle"),
    9: ("traffic light", "signal"),
    10: ("fire hydrant", "other_road_relevant"),
    11: ("stop sign", "sign"),
    15: ("cat", "animal"),
    16: ("dog", "animal"),
    17: ("horse", "animal"),
    18: ("sheep", "animal"),
    19: ("cow", "animal"),
    20: ("elephant", "animal"),
    21: ("bear", "animal"),
}

# Indoor/non-road COCO class indices used only as negative scene-validation evidence.
# Existing road-detection output classes are completely unchanged.
INDOOR_SCENE_CLASS_IDS: dict[int, str] = {
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    78: "hair drier",
    79: "toothbrush",
}

COCO_CLASS_NAMES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

DEFAULT_YOLOX_ONNX_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "object_detection_yolox_2022nov.onnx"
)


class YOLOXOnnxDetector:
    """Thread-safe OpenCV DNN wrapper for the official OpenCV Zoo YOLOX ONNX model.

    Model source: https://huggingface.co/opencv/opencv_zoo (models/object_detection_yolox)
    License: Apache-2.0 (Megvii YOLOX & OpenCV Zoo)
    Input: 640x640 letterboxed BGR float32 [0..255] with 114 pad.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        input_size: int = 640,
    ) -> None:
        self.model_path = Path(
            model_path or os.getenv("SIGHTLINE_YOLOX_ONNX_PATH", str(DEFAULT_YOLOX_ONNX_PATH))
        )
        self.model_name = self.model_path.name
        self.engine_name = "opencv-dnn-yolox-onnx"
        self.model_license = "Apache-2.0"
        self.model_source = "opencv/opencv_zoo (Megvii YOLOX-S COCO pretrained)"
        self.conf_threshold = float(os.getenv("SIGHTLINE_CONF_THRESHOLD", str(conf_threshold)))
        self.nms_threshold = nms_threshold
        self.input_size = (input_size, input_size)
        self.strides = [8, 16, 32]
        self._net = None
        self._out_names: list[str] = []
        self._lock = threading.Lock()
        self.loaded: bool = False
        self._load_attempted: bool = False
        self.error: Optional[str] = None
        self.device: str = "cpu (opencv-dnn)"
        self.last_indoor_labels: list[str] = []
        self._grids, self._expanded_strides = self._generate_anchors()

    def _generate_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        grids = []
        expanded = []
        for stride in self.strides:
            hsize = self.input_size[0] // stride
            wsize = self.input_size[1] // stride
            xv, yv = np.meshgrid(np.arange(hsize), np.arange(wsize))
            grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
            grids.append(grid)
            expanded.append(np.full((*grid.shape[:2], 1), stride, dtype=np.float32))
        return np.concatenate(grids, axis=1).astype(np.float32), np.concatenate(expanded, axis=1).astype(np.float32)

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return True
        with self._lock:
            if self.loaded:
                return True
            if self._load_attempted and self.error is not None:
                return False
            self._load_attempted = True
            if not self.model_path.exists():
                self.loaded = False
                self.error = f"YOLOX ONNX model file not found: {self.model_path}"
                return False
            try:
                net = cv2.dnn.readNetFromONNX(str(self.model_path))
                self._net = net
                self._out_names = list(net.getUnconnectedOutLayersNames())
                self.loaded = True
                self.error = None
                return True
            except Exception as exc:
                self.loaded = False
                self.error = f"Failed to load YOLOX ONNX model '{self.model_name}': {exc}"
                return False

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        include_all_classes: bool = False,
    ) -> tuple[list[Detection], Optional[str]]:
        self.last_indoor_labels = []
        if not self.ensure_loaded() or self._net is None:
            return [], self.error

        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return [], "Invalid empty frame dimensions"

        conf = conf_threshold if conf_threshold is not None else self.conf_threshold
        ih, iw = self.input_size
        ratio = min(ih / h, iw / w)
        nh, nw = max(1, int(h * ratio)), max(1, int(w * ratio))

        padded = np.full((ih, iw, 3), 114, dtype=np.uint8)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded[:nh, :nw] = resized
        blob = np.transpose(padded.astype(np.float32), (2, 0, 1))[np.newaxis, :, :, :]

        try:
            with self._lock:
                self._net.setInput(blob)
                outs = self._net.forward(self._out_names)
        except Exception as exc:
            return [], f"YOLOX ONNX inference error: {exc}"

        if not outs:
            return [], None

        dets = outs[0][0].copy()
        dets[:, :2] = (dets[:, :2] + self._grids[0]) * self._expanded_strides[0]
        dets[:, 2:4] = np.exp(dets[:, 2:4]) * self._expanded_strides[0]

        scores = dets[:, 4:5] * dets[:, 5:]
        max_scores = np.amax(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        mask = max_scores >= conf
        if not np.any(mask):
            return [], None

        dets = dets[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        boxes_xyxy = np.empty((len(dets), 4), dtype=np.float32)
        boxes_xyxy[:, 0] = dets[:, 0] - dets[:, 2] / 2.0
        boxes_xyxy[:, 1] = dets[:, 1] - dets[:, 3] / 2.0
        boxes_xyxy[:, 2] = dets[:, 0] + dets[:, 2] / 2.0
        boxes_xyxy[:, 3] = dets[:, 1] + dets[:, 3] / 2.0

        # OpenCV NMSBoxesBatched expects [x, y, w, h] or xyxy; use explicit [x, y, w, h] for consistency
        boxes_xywh = np.empty_like(boxes_xyxy)
        boxes_xywh[:, 0] = boxes_xyxy[:, 0]
        boxes_xywh[:, 1] = boxes_xyxy[:, 1]
        boxes_xywh[:, 2] = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        boxes_xywh[:, 3] = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]

        keep = cv2.dnn.NMSBoxesBatched(
            boxes_xywh.tolist(),
            max_scores.tolist(),
            class_ids.tolist(),
            conf,
            self.nms_threshold,
        )
        if len(keep) == 0:
            return [], None

        detections: list[Detection] = []
        indoor_labels: list[str] = []
        for idx in np.asarray(keep).reshape(-1):
            cls_id = int(class_ids[idx])
            score = float(max_scores[idx])
            if cls_id in INDOOR_SCENE_CLASS_IDS and score >= max(conf, 0.30):
                indoor_labels.append(INDOOR_SCENE_CLASS_IDS[cls_id])
            if not include_all_classes and cls_id not in ROAD_RELEVANT_CLASSES:
                continue

            if cls_id in ROAD_RELEVANT_CLASSES:
                label, category = ROAD_RELEVANT_CLASSES[cls_id]
            else:
                label = COCO_CLASS_NAMES[cls_id] if 0 <= cls_id < len(COCO_CLASS_NAMES) else f"class_{cls_id}"
                category = "other_road_relevant"

            x1 = max(0.0, min(1.0, float(boxes_xyxy[idx, 0]) / ratio / w))
            y1 = max(0.0, min(1.0, float(boxes_xyxy[idx, 1]) / ratio / h))
            x2 = max(0.0, min(1.0, float(boxes_xyxy[idx, 2]) / ratio / w))
            y2 = max(0.0, min(1.0, float(boxes_xyxy[idx, 3]) / ratio / h))
            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                Detection(
                    id=f"det-{uuid.uuid4().hex[:8]}",
                    class_id=cls_id,
                    label=label,
                    category=category,  # type: ignore[arg-type]
                    confidence=round(score, 4),
                    bbox=BoundingBox(
                        x1=round(x1, 4),
                        y1=round(y1, 4),
                        x2=round(x2, 4),
                        y2=round(y2, 4),
                    ),
                    in_road_corridor=False,
                    epistemic_tier="detected",
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        self.last_indoor_labels = indoor_labels
        return detections, None


class YOLODetector:
    """Thread-safe lazy loader around Ultralytics YOLO."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        self.model_name = model_name or os.getenv("SIGHTLINE_YOLO_MODEL", "yolov8n.pt")
        self.engine_name = "ultralytics-yolo+opencv"
        self.model_license = "AGPL-3.0"
        self.model_source = "Ultralytics YOLOv8/11 COCO pretrained"
        self.conf_threshold = float(os.getenv("SIGHTLINE_CONF_THRESHOLD", str(conf_threshold)))
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self._model = None
        self._lock = threading.Lock()
        self.loaded: bool = False
        self._load_attempted: bool = False
        self.error: Optional[str] = None
        self.device: str = "cpu"
        self.last_indoor_labels: list[str] = []

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return True
        with self._lock:
            if self.loaded:
                return True
            if self._load_attempted and self.error is not None:
                return False
            self._load_attempted = True
            try:
                import torch
                from ultralytics import YOLO

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = YOLO(self.model_name)
                self.loaded = True
                self.error = None
                return True
            except Exception as exc:  # pragma: no cover - environment dependent
                self.loaded = False
                self.error = f"Failed to load YOLO model '{self.model_name}': {exc}"
                return False

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        include_all_classes: bool = False,
    ) -> tuple[list[Detection], Optional[str]]:
        """Run actual YOLO inference on a BGR OpenCV frame."""
        if not self.ensure_loaded() or self._model is None:
            return [], self.error

        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return [], "Invalid empty frame dimensions"

        conf = conf_threshold if conf_threshold is not None else self.conf_threshold
        try:
            with self._lock:
                results = self._model.predict(
                    source=frame_bgr,
                    conf=conf,
                    iou=self.iou_threshold,
                    imgsz=self.imgsz,
                    device=self.device,
                    verbose=False,
                )
        except Exception as exc:  # pragma: no cover
            return [], f"YOLO inference error: {exc}"

        detections: list[Detection] = []
        indoor_labels: list[str] = []
        if not results:
            self.last_indoor_labels = []
            return detections, None

        res = results[0]
        names = getattr(res, "names", {}) or {}
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            self.last_indoor_labels = []
            return detections, None

        for idx in range(len(boxes)):
            cls_id = int(boxes.cls[idx].item())
            score = float(boxes.conf[idx].item())
            if cls_id in INDOOR_SCENE_CLASS_IDS and score >= max(conf, 0.30):
                indoor_labels.append(INDOOR_SCENE_CLASS_IDS[cls_id])
            if not include_all_classes and cls_id not in ROAD_RELEVANT_CLASSES:
                continue

            if cls_id in ROAD_RELEVANT_CLASSES:
                label, category = ROAD_RELEVANT_CLASSES[cls_id]
            else:
                label = str(names.get(cls_id, f"class_{cls_id}"))
                category = "other_road_relevant"

            xyxy = boxes.xyxy[idx].tolist()
            x1 = max(0.0, min(1.0, xyxy[0] / w))
            y1 = max(0.0, min(1.0, xyxy[1] / h))
            x2 = max(0.0, min(1.0, xyxy[2] / w))
            y2 = max(0.0, min(1.0, xyxy[3] / h))

            detections.append(
                Detection(
                    id=f"det-{uuid.uuid4().hex[:8]}",
                    class_id=cls_id,
                    label=label,
                    category=category,  # type: ignore[arg-type]
                    confidence=round(score, 4),
                    bbox=BoundingBox(
                        x1=round(x1, 4),
                        y1=round(y1, 4),
                        x2=round(x2, 4),
                        y2=round(y2, 4),
                    ),
                    in_road_corridor=False,  # Filled by road-geometry stage
                    epistemic_tier="detected",
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        self.last_indoor_labels = indoor_labels
        return detections, None


def create_default_detector() -> YOLOXOnnxDetector | YOLODetector:
    """Select the active pretrained YOLO detector backend.

    Prefers Apache-2.0 OpenCV DNN YOLOX-S ONNX when weights exist (works on hosts
    where PyTorch native DLLs are blocked or unavailable), unless overridden via
    SIGHTLINE_DETECTOR_BACKEND=ultralytics.
    """
    preference = os.getenv("SIGHTLINE_DETECTOR_BACKEND", "auto").strip().lower()
    if preference == "ultralytics":
        return YOLODetector()
    if preference in ("yolox", "yolox_onnx", "onnx") or DEFAULT_YOLOX_ONNX_PATH.exists():
        return YOLOXOnnxDetector()
    return YOLODetector()
