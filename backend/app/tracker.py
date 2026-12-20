"""Lightweight deterministic IoU multi-object tracker for consecutive road-scene frames.

Maintains persistent `track_id` values and short history of bounding-box area &
optional ground-contact distance estimates so downstream traffic intelligence can
evaluate approach/recede trends without inventing velocities from single frames.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from .schemas import BoundingBox, Detection

MAX_TRACK_HISTORY = 12
DEFAULT_IOU_THRESHOLD = 0.28
DEFAULT_MAX_MISSED_FRAMES = 4
STALE_RESET_SECONDS = 3.0


def compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(0.0, (b.x2 - b.x1) * (b.y2 - b.y1))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _bbox_area(b: BoundingBox) -> float:
    return max(0.0, (b.x2 - b.x1) * (b.y2 - b.y1))


@dataclass
class TrackObservation:
    timestamp_s: float
    bbox: BoundingBox
    area: float
    cx: float
    bottom_y: float
    distance_m: Optional[float]


@dataclass
class TrackState:
    track_id: int
    label: str
    category: str
    age_frames: int = 1
    missed_frames: int = 0
    history: deque[TrackObservation] = field(default_factory=lambda: deque(maxlen=MAX_TRACK_HISTORY))

    def movement_trend(self) -> tuple[str, Optional[float]]:
        """Return (trend, closing_speed_mps) from real multi-frame observations.

        Returns ('uncertain', None) whenever track history is too short or stale.
        Never fabricates speeds from a single frame.
        """
        if len(self.history) < 2:
            return "uncertain", None
        first = self.history[0]
        last = self.history[-1]
        dt = last.timestamp_s - first.timestamp_s
        if dt < 0.08 or dt > STALE_RESET_SECONDS:
            return "uncertain", None

        # Prefer calibrated/estimated ground-contact distance change when both exist
        closing_speed_mps: Optional[float] = None
        if first.distance_m is not None and last.distance_m is not None:
            dd = first.distance_m - last.distance_m  # positive = approaching
            closing_speed_mps = dd / dt
            if closing_speed_mps >= 0.8:
                return "approaching", round(closing_speed_mps, 2)
            if closing_speed_mps <= -0.8:
                return "receding", round(closing_speed_mps, 2)
            if abs(closing_speed_mps) < 0.4 and abs(last.bottom_y - first.bottom_y) < 0.015:
                return "stationary", round(closing_speed_mps, 2)

        # Fallback: image-space scale & vertical ground-contact shift (dimensionless proxy)
        if first.area <= 1e-6:
            return "uncertain", None
        area_ratio = last.area / first.area
        dy = last.bottom_y - first.bottom_y  # positive = moving closer to bottom edge
        if area_ratio >= 1.12 or dy >= 0.025:
            return "approaching", closing_speed_mps
        if area_ratio <= 0.89 or dy <= -0.025:
            return "receding", closing_speed_mps
        if 0.96 <= area_ratio <= 1.04 and abs(dy) < 0.012:
            return "stationary", closing_speed_mps
        return "uncertain", closing_speed_mps


class SimpleIoUTracker:
    """Thread-safe greedy IoU tracker assigning persistent integer track IDs."""

    def __init__(
        self,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        max_missed_frames: int = DEFAULT_MAX_MISSED_FRAMES,
        stale_reset_seconds: float = STALE_RESET_SECONDS,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.stale_reset_seconds = stale_reset_seconds
        self._lock = threading.Lock()
        self._next_id = 1
        self._tracks: dict[int, TrackState] = {}
        self._last_ts: Optional[float] = None
        self._last_source_mode: Optional[str] = None
        self.id_switches_observed = 0

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._last_ts = None
            self._last_source_mode = None
            self._next_id = 1
            self.id_switches_observed = 0

    def update(
        self,
        detections: list[Detection],
        *,
        timestamp_s: Optional[float] = None,
        source_mode: Optional[str] = None,
    ) -> dict[int, TrackState]:
        now = timestamp_s if timestamp_s is not None else time.monotonic()
        with self._lock:
            if (
                (self._last_ts is not None and (now - self._last_ts > self.stale_reset_seconds or now < self._last_ts))
                or (source_mode is not None and self._last_source_mode is not None and source_mode != self._last_source_mode)
            ):
                self._tracks.clear()

            self._last_ts = now
            if source_mode is not None:
                self._last_source_mode = source_mode

            # Score all valid same-label pairs by IoU
            candidates: list[tuple[float, int, int]] = []
            track_ids = list(self._tracks.keys())
            for d_idx, det in enumerate(detections):
                for tid in track_ids:
                    tr = self._tracks[tid]
                    if tr.label != det.label or not tr.history:
                        continue
                    iou = compute_iou(det.bbox, tr.history[-1].bbox)
                    if iou >= self.iou_threshold:
                        candidates.append((iou, d_idx, tid))
            candidates.sort(key=lambda x: -x[0])

            matched_dets: set[int] = set()
            matched_tracks: set[int] = set()
            assigned: dict[int, TrackState] = {}

            for _, d_idx, tid in candidates:
                if d_idx in matched_dets or tid in matched_tracks:
                    continue
                det = detections[d_idx]
                tr = self._tracks[tid]
                tr.age_frames += 1
                tr.missed_frames = 0
                tr.history.append(
                    TrackObservation(
                        timestamp_s=now,
                        bbox=det.bbox,
                        area=_bbox_area(det.bbox),
                        cx=(det.bbox.x1 + det.bbox.x2) / 2.0,
                        bottom_y=det.bbox.y2,
                        distance_m=det.estimated_distance_m,
                    )
                )
                det.track_id = tid
                assigned[tid] = tr
                matched_dets.add(d_idx)
                matched_tracks.add(tid)

            # Create new tracks for unmatched detections
            for d_idx, det in enumerate(detections):
                if d_idx in matched_dets:
                    continue
                tid = self._next_id
                self._next_id += 1
                tr = TrackState(track_id=tid, label=det.label, category=det.category, age_frames=1, missed_frames=0)
                tr.history.append(
                    TrackObservation(
                        timestamp_s=now,
                        bbox=det.bbox,
                        area=_bbox_area(det.bbox),
                        cx=(det.bbox.x1 + det.bbox.x2) / 2.0,
                        bottom_y=det.bbox.y2,
                        distance_m=det.estimated_distance_m,
                    )
                )
                self._tracks[tid] = tr
                det.track_id = tid
                assigned[tid] = tr

            # Age & prune unmatched tracks
            to_remove: list[int] = []
            for tid, tr in self._tracks.items():
                if tid in matched_tracks:
                    continue
                tr.missed_frames += 1
                if tr.missed_frames > self.max_missed_frames:
                    to_remove.append(tid)
            for tid in to_remove:
                del self._tracks[tid]

            return dict(assigned)
