"""NIGHTGUARD — Night-Time Headlight Glare Detection, Event Store & Analytics API.

Integrates directly into SIGHTLINE without duplicating vehicle detection or risk engines:
- Reuses existing `RoadGeometry` lighting context from `geometry.py`.
- Reuses existing YOLOX `Detection[]` bounding boxes to corroborate approaching headlights.
- Persists real `moderate`/`severe` glare events in a dedicated `nightguard_events` table
  inside the existing SQLite database (`sightline.db`) with cooldown deduplication.
- Never fabricates events, hotspot locations, or confirmation statuses.

Protects and informs the ego driver only — cannot directly control oncoming headlights.
Thresholds are initial engineering heuristics requiring validation on genuine night footage.
"""

from __future__ import annotations

import base64
import math
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from .database import HazardDatabase
from .schemas import BoundingBox, Detection, RoadGeometry

GlareSeverity = Literal["none", "low", "moderate", "severe"]
EventVerification = Literal["detected", "confirmed_hazard", "dismissed"]

NIGHTGUARD_EVENT_COOLDOWN_S = 15.0


class GlareRegion(BaseModel):
    bbox: BoundingBox
    peak_brightness: float
    area_ratio: float
    contrast_ratio: float
    circularity: float
    linked_to_vehicle: bool = False
    is_neutral_white_yellow: bool = True
    glare_score: float


class NightGuardAnalysis(BaseModel):
    active: bool = False
    night_context: bool = False
    severity: GlareSeverity = "none"
    glare_score: float = Field(0.0, ge=0.0, le=100.0)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    peak_brightness: float = 0.0
    glare_area_ratio: float = 0.0
    candidate_regions_count: int = 0
    headlight_pairs_detected: int = 0
    linked_vehicle_count: int = 0
    regions: list[GlareRegion] = Field(default_factory=list)
    driver_recommendation: Optional[str] = None
    reasons: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "NIGHTGUARD informs the ego driver only and cannot control incoming vehicles' headlights. "
        "Heuristic thresholds require field validation on genuine night-time road video."
    )


class NightGuardEventRecord(BaseModel):
    id: int
    timestamp_iso: str
    source_mode: str
    severity: GlareSeverity
    glare_score: float
    confidence: float
    peak_brightness: float
    glare_area_ratio: float
    headlight_pairs_detected: int
    linked_vehicle_count: int
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    segment_id: Optional[str] = None
    verification_status: EventVerification = "detected"
    reviewer_note: Optional[str] = None
    has_snapshot: bool = False
    snapshot_data_url: Optional[str] = None


class NightGuardConfirmRequest(BaseModel):
    verification_status: EventVerification
    reviewer_note: Optional[str] = Field(None, max_length=300)


class NightGuardHotspot(BaseModel):
    cell_id: str
    latitude: float
    longitude: float
    event_count: int
    severe_count: int
    confirmed_count: int
    max_glare_score: float
    last_seen_iso: str


class NightGuardSummary(BaseModel):
    total_events: int
    by_severity: dict[str, int]
    by_verification: dict[str, int]
    by_segment: dict[str, int]
    hourly_trend: list[dict[str, int]]
    hotspots: list[NightGuardHotspot]
    note: str = (
        "All counts reflect actual persisted NIGHTGUARD events only. "
        "Detected events are distinct from officer-confirmed real-world hazards."
    )


def _point_in_bbox(cx: float, cy: float, box: BoundingBox, pad: float = 0.04) -> bool:
    return (box.x1 - pad) <= cx <= (box.x2 + pad) and (box.y1 - pad) <= cy <= (box.y2 + pad)


def _is_white_or_warm_yellow(bgr_patch: np.ndarray) -> bool:
    """Filter out strongly saturated colored neon/tail lights vs white/warm headlights."""
    if bgr_patch.size == 0:
        return True
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    bright_mask = hsv[:, :, 2] >= 200
    if not np.any(bright_mask):
        return True
    mean_sat = float(np.mean(hsv[:, :, 1][bright_mask]))
    mean_hue = float(np.mean(hsv[:, :, 0][bright_mask]))
    # Pure white/cool LED has low saturation; warm halogen yellow sits roughly hue 15..38
    if mean_sat <= 65.0:
        return True
    if 12.0 <= mean_hue <= 42.0 and mean_sat <= 135.0:
        return True
    return False


def analyze_nightguard(
    frame_bgr: np.ndarray,
    geometry: RoadGeometry,
    detections: list[Detection],
) -> NightGuardAnalysis:
    """Analyze a single frame for oncoming night-time headlight glare.

    Preserves daytime behavior: returns `active=False, severity='none'` on clear daylight scenes.
    Reuses existing YOLOX vehicle boxes (no duplicate detector).
    """
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return NightGuardAnalysis(reasons=["Empty frame."])

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    upper_lum = float(np.mean(gray[: max(1, int(h * 0.35)), :]))
    road_lum = (
        geometry.road_mean_luminance
        if geometry.road_mean_luminance is not None
        else float(np.mean(gray[int(h * 0.35) : max(int(h * 0.35) + 1, int(h * 0.95)), :]))
    )

    night_context = geometry.lighting_condition in (
        "night_low_light",
        "illuminated_night",
        "night_glare",
    ) or (upper_lum < 55.0 and road_lum < 90.0)

    if not night_context:
        return NightGuardAnalysis(
            active=False,
            night_context=False,
            severity="none",
            glare_score=0.0,
            confidence=0.0,
            reasons=["Daylight/bright surround — NIGHTGUARD headlight glare detector inactive."],
        )

    if geometry.road_scene_status == "non_road_or_invalid":
        return NightGuardAnalysis(
            active=False,
            night_context=True,
            severity="none",
            glare_score=0.0,
            confidence=0.0,
            reasons=["Scene rejected as non-road or obstructed — glare scoring withheld."],
        )

    # Forward road & approaching-headlight ROI (excludes deep sky top & hood bottom)
    y0 = int(h * 0.28)
    y1 = max(y0 + 1, int(h * 0.88))
    roi_gray = gray[y0:y1, :]
    roi_bgr = frame_bgr[y0:y1, :]
    roi_h, roi_w = roi_gray.shape[:2]
    roi_area = float(max(1, roi_h * roi_w))

    # Threshold very bright saturated spots (potential headlight cores + bloom)
    _, bright_mask = cv2.threshold(roi_gray, 232, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vehicle_boxes = [d.bbox for d in detections if d.category == "vehicle"]

    regions: list[GlareRegion] = []
    centers: list[tuple[float, float, float]] = []  # (cx_norm, cy_norm, area_ratio)
    total_glare_px = 0.0
    peak_overall = 0.0
    linked_count = 0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 6.0:
            continue
        area_ratio = area / roi_area
        # Reject huge flat washed-out sky/wall regions (> 25% of ROI)
        if area_ratio > 0.25:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        # Compactness / circularity helps distinguish round/blooming headlamps from long vertical poles/signs
        perim = float(cv2.arcLength(cnt, True))
        circularity = (4.0 * math.pi * area / (perim * perim)) if perim > 0 else 0.0
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > 4.5 and area_ratio < 0.01:
            continue

        patch_gray = roi_gray[y : y + bh, x : x + bw]
        patch_bgr = roi_bgr[y : y + bh, x : x + bw]
        peak_val = float(np.max(patch_gray))
        peak_overall = max(peak_overall, peak_val)

        # Halo contrast against surrounding ring (headlights stand out starkly against dark night road)
        pad_x = max(8, bw // 2)
        pad_y = max(8, bh // 2)
        hx0, hx1 = max(0, x - pad_x), min(roi_w, x + bw + pad_x)
        hy0, hy1 = max(0, y - pad_y), min(roi_h, y + bh + pad_y)
        halo_patch = roi_gray[hy0:hy1, hx0:hx1]
        halo_mean = float(np.mean(halo_patch))
        contrast_ratio = peak_val / max(15.0, halo_mean)

        # Reject weak ambient patches without real contrast bloom
        if contrast_ratio < 1.35 and area_ratio < 0.015:
            continue

        is_white_yellow = _is_white_or_warm_yellow(patch_bgr)
        if not is_white_yellow and area_ratio < 0.01:
            # Likely a small colored neon/tail/traffic light rather than oncoming headlamp
            continue

        norm_x1 = x / w
        norm_y1 = (y0 + y) / h
        norm_x2 = (x + bw) / w
        norm_y2 = (y0 + y + bh) / h
        cx_n = (norm_x1 + norm_x2) / 2.0
        cy_n = (norm_y1 + norm_y2) / 2.0

        linked = any(_point_in_bbox(cx_n, cy_n, vb) for vb in vehicle_boxes)
        if linked:
            linked_count += 1

        # Transparent per-region glare score [0..100]
        score = min(
            100.0,
            area_ratio * 950.0
            + max(0.0, contrast_ratio - 1.2) * 14.0
            + (14.0 if linked else 0.0)
            + (8.0 if circularity >= 0.45 else 0.0),
        )
        total_glare_px += area
        centers.append((cx_n, cy_n, area_ratio))
        regions.append(
            GlareRegion(
                bbox=BoundingBox(
                    x1=round(norm_x1, 4),
                    y1=round(norm_y1, 4),
                    x2=round(norm_x2, 4),
                    y2=round(norm_y2, 4),
                ),
                peak_brightness=round(peak_val, 1),
                area_ratio=round(area_ratio, 5),
                contrast_ratio=round(contrast_ratio, 2),
                circularity=round(circularity, 2),
                linked_to_vehicle=linked,
                is_neutral_white_yellow=is_white_yellow,
                glare_score=round(score, 1),
            )
        )

    # Detect horizontally paired headlight candidates (same vertical band & similar size)
    pairs = 0
    used: set[int] = set()
    for i in range(len(centers)):
        if i in used:
            continue
        x1, y1, a1 = centers[i]
        for j in range(i + 1, len(centers)):
            if j in used:
                continue
            x2, y2, a2 = centers[j]
            dy = abs(y1 - y2)
            dx = abs(x1 - x2)
            size_ratio = min(a1, a2) / max(1e-6, max(a1, a2))
            if dy <= 0.06 and 0.04 <= dx <= 0.42 and size_ratio >= 0.25:
                pairs += 1
                used.add(i)
                used.add(j)
                break

    total_area_ratio = total_glare_px / roi_area
    if not regions:
        return NightGuardAnalysis(
            active=True,
            night_context=True,
            severity="none",
            glare_score=0.0,
            confidence=0.25,
            peak_brightness=round(float(np.max(roi_gray)), 1),
            glare_area_ratio=0.0,
            reasons=["Night-time context detected; no localized headlight glare sources above threshold."],
        )

    regions.sort(key=lambda r: r.glare_score, reverse=True)
    max_region = regions[0].glare_score
    composite = min(
        100.0,
        max_region * 0.55
        + min(100.0, total_area_ratio * 1200.0) * 0.35
        + (12.0 if pairs > 0 else 0.0)
        + (10.0 if linked_count > 0 else 0.0),
    )

    if composite >= 70.0 or total_area_ratio >= 0.075:
        severity: GlareSeverity = "severe"
        recommendation = (
            "Severe glare detected: smoothly reduce speed, keep slightly left following the road edge, "
            "and avoid looking directly into oncoming headlights."
        )
    elif composite >= 42.0 or total_area_ratio >= 0.025 or pairs >= 1:
        severity = "moderate"
        recommendation = (
            "Moderate oncoming glare: ease off speed, focus gaze toward the left lane edge/shoulder, "
            "and maintain extra following distance."
        )
    elif composite >= 20.0:
        severity = "low"
        recommendation = "Minor bright light source detected in night view — remain attentive."
    else:
        severity = "none"
        recommendation = None

    conf = min(
        0.92,
        0.38
        + (0.22 if pairs > 0 else 0.0)
        + (0.18 if linked_count > 0 else 0.0)
        + (0.10 if total_area_ratio >= 0.015 else 0.0),
    )

    reasons = [
        f"{len(regions)} bright candidate region(s) in night road ROI (total glare area {total_area_ratio * 100:.1f}%, peak {peak_overall:.0f}/255).",
    ]
    if pairs > 0:
        reasons.append(f"{pairs} horizontally paired headlight pattern(s) detected.")
    if linked_count > 0:
        reasons.append(f"{linked_count} bright source(s) corroborated inside YOLOX vehicle bounding boxes.")
    else:
        reasons.append("No YOLOX vehicle box overlapped the glare core (uncorroborated light source; treat cautiously).")

    return NightGuardAnalysis(
        active=True,
        night_context=True,
        severity=severity,
        glare_score=round(composite, 1),
        confidence=round(conf, 2),
        peak_brightness=round(peak_overall, 1),
        glare_area_ratio=round(total_area_ratio, 5),
        candidate_regions_count=len(regions),
        headlight_pairs_detected=pairs,
        linked_vehicle_count=linked_count,
        regions=regions[:8],
        driver_recommendation=recommendation,
        reasons=reasons,
    )


def encode_glare_snapshot(frame_bgr: np.ndarray, max_width: int = 360) -> Optional[str]:
    try:
        h, w = frame_bgr.shape[:2]
        if w <= 0 or h <= 0:
            return None
        scale = min(1.0, max_width / float(w))
        resized = cv2.resize(frame_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        return None


class NightGuardEventStore:
    """Persistent SQLite table `nightguard_events` inside existing `sightline.db`."""

    def __init__(self, db_path: Path, cooldown_seconds: float = NIGHTGUARD_EVENT_COOLDOWN_S) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._last_saved: dict[str, float] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nightguard_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_iso TEXT NOT NULL,
                    source_mode TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    glare_score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    peak_brightness REAL NOT NULL,
                    glare_area_ratio REAL NOT NULL,
                    headlight_pairs_detected INTEGER NOT NULL DEFAULT 0,
                    linked_vehicle_count INTEGER NOT NULL DEFAULT 0,
                    latitude REAL,
                    longitude REAL,
                    segment_id TEXT,
                    verification_status TEXT NOT NULL DEFAULT 'detected',
                    reviewer_note TEXT,
                    snapshot_data_url TEXT
                )
                """
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row, include_snapshot: bool = False) -> NightGuardEventRecord:
        snap = row["snapshot_data_url"]
        return NightGuardEventRecord(
            id=int(row["id"]),
            timestamp_iso=row["timestamp_iso"],
            source_mode=row["source_mode"],
            severity=row["severity"],
            glare_score=float(row["glare_score"]),
            confidence=float(row["confidence"]),
            peak_brightness=float(row["peak_brightness"]),
            glare_area_ratio=float(row["glare_area_ratio"]),
            headlight_pairs_detected=int(row["headlight_pairs_detected"]),
            linked_vehicle_count=int(row["linked_vehicle_count"]),
            latitude=float(row["latitude"]) if row["latitude"] is not None else None,
            longitude=float(row["longitude"]) if row["longitude"] is not None else None,
            segment_id=row["segment_id"],
            verification_status=row["verification_status"],
            reviewer_note=row["reviewer_note"],
            has_snapshot=bool(snap),
            snapshot_data_url=snap if include_snapshot else None,
        )

    def maybe_record(
        self,
        analysis: NightGuardAnalysis,
        *,
        source_mode: str,
        frame_bgr: Optional[np.ndarray] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        segment_id: Optional[str] = None,
        bypass_cooldown: bool = False,
    ) -> Optional[NightGuardEventRecord]:
        if not analysis.active or analysis.severity not in ("moderate", "severe"):
            return None
        cell_key = (
            f"{analysis.severity}:{round(latitude / 0.001)}:{round(longitude / 0.001)}"
            if (latitude is not None and longitude is not None)
            else f"{analysis.severity}:{source_mode}"
        )
        now_mono = time.monotonic()
        with self._lock:
            last = self._last_saved.get(cell_key)
            if not bypass_cooldown and last is not None and (now_mono - last) < self.cooldown_seconds:
                return None
            self._last_saved[cell_key] = now_mono

        snap = encode_glare_snapshot(frame_bgr) if frame_bgr is not None else None
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO nightguard_events (
                    timestamp_iso, source_mode, severity, glare_score, confidence,
                    peak_brightness, glare_area_ratio, headlight_pairs_detected,
                    linked_vehicle_count, latitude, longitude, segment_id,
                    verification_status, snapshot_data_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'detected', ?)
                """,
                (
                    now_iso,
                    source_mode,
                    analysis.severity,
                    analysis.glare_score,
                    analysis.confidence,
                    analysis.peak_brightness,
                    analysis.glare_area_ratio,
                    analysis.headlight_pairs_detected,
                    analysis.linked_vehicle_count,
                    latitude,
                    longitude,
                    segment_id,
                    snap,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM nightguard_events WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_to_record(row, include_snapshot=True)

    def list_events(
        self,
        *,
        severity: Optional[str] = None,
        include_snapshot: bool = False,
        limit: int = 100,
    ) -> list[NightGuardEventRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM nightguard_events {where} ORDER BY timestamp_iso DESC LIMIT ?"
        params.append(limit)
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r, include_snapshot=include_snapshot) for r in rows]

    def update_verification(
        self,
        event_id: int,
        status: EventVerification,
        reviewer_note: Optional[str] = None,
    ) -> Optional[NightGuardEventRecord]:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE nightguard_events SET verification_status = ?, reviewer_note = ? WHERE id = ?",
                (status, reviewer_note, event_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM nightguard_events WHERE id = ?", (event_id,)).fetchone()
            return self._row_to_record(row, include_snapshot=True)

    def delete_event(self, event_id: int) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM nightguard_events WHERE id = ?", (event_id,))
            conn.commit()
            return cur.rowcount > 0

    def build_summary(self) -> NightGuardSummary:
        events = self.list_events(include_snapshot=False, limit=1000)
        by_sev: dict[str, int] = {"severe": 0, "moderate": 0, "low": 0}
        by_ver: dict[str, int] = {"detected": 0, "confirmed_hazard": 0, "dismissed": 0}
        by_seg: dict[str, int] = defaultdict(int)
        hourly = [0] * 24
        cells: dict[tuple[int, int], list[NightGuardEventRecord]] = defaultdict(list)

        for ev in events:
            if ev.verification_status == "dismissed":
                by_ver["dismissed"] += 1
                continue
            by_sev[ev.severity] = by_sev.get(ev.severity, 0) + 1
            by_ver[ev.verification_status] = by_ver.get(ev.verification_status, 0) + 1
            if ev.segment_id:
                by_seg[ev.segment_id] += 1
            try:
                dt = datetime.fromisoformat(ev.timestamp_iso.replace("Z", "+00:00"))
                hourly[dt.hour] += 1
            except Exception:
                pass
            if ev.latitude is not None and ev.longitude is not None:
                cells[(round(ev.latitude / 0.001), round(ev.longitude / 0.001))].append(ev)

        hotspots: list[NightGuardHotspot] = []
        for (cy, cx), items in cells.items():
            hotspots.append(
                NightGuardHotspot(
                    cell_id=f"ng-{cy}-{cx}",
                    latitude=round(sum(i.latitude or 0.0 for i in items) / len(items), 6),
                    longitude=round(sum(i.longitude or 0.0 for i in items) / len(items), 6),
                    event_count=len(items),
                    severe_count=sum(1 for i in items if i.severity == "severe"),
                    confirmed_count=sum(1 for i in items if i.verification_status == "confirmed_hazard"),
                    max_glare_score=round(max(i.glare_score for i in items), 1),
                    last_seen_iso=max(i.timestamp_iso for i in items),
                )
            )
        hotspots.sort(key=lambda h: (-h.event_count, -h.severe_count, -h.max_glare_score))

        return NightGuardSummary(
            total_events=sum(1 for e in events if e.verification_status != "dismissed"),
            by_severity=by_sev,
            by_verification=by_ver,
            by_segment=dict(by_seg),
            hourly_trend=[{"hour": hr, "count": hourly[hr]} for hr in range(24)],
            hotspots=hotspots[:15],
        )


def create_nightguard_router(
    *,
    hazard_db: Optional[HazardDatabase] = None,
    event_store: Optional[NightGuardEventStore] = None,
) -> APIRouter:
    db = hazard_db or HazardDatabase()
    store = event_store or NightGuardEventStore(db.db_path)
    router = APIRouter(prefix="/api/nightguard", tags=["NIGHTGUARD Glare Intelligence"])

    @router.get("/events", response_model=list[NightGuardEventRecord])
    def list_nightguard_events(
        severity: Optional[str] = Query(None),
        include_snapshot: bool = Query(True),
        limit: int = Query(50, ge=1, le=500),
    ) -> list[NightGuardEventRecord]:
        return store.list_events(severity=severity, include_snapshot=include_snapshot, limit=limit)

    @router.get("/summary", response_model=NightGuardSummary)
    def get_nightguard_summary() -> NightGuardSummary:
        return store.build_summary()

    @router.patch("/events/{event_id}/confirm", response_model=NightGuardEventRecord)
    def confirm_nightguard_event(event_id: int, req: NightGuardConfirmRequest) -> NightGuardEventRecord:
        updated = store.update_verification(event_id, req.verification_status, req.reviewer_note)
        if updated is None:
            raise HTTPException(status_code=404, detail="NIGHTGUARD event not found.")
        return updated

    @router.delete("/events/{event_id}")
    def delete_nightguard_event(event_id: int) -> dict:
        if not store.delete_event(event_id):
            raise HTTPException(status_code=404, detail="NIGHTGUARD event not found.")
        return {"deleted": True, "id": event_id}

    return router
