"""Advanced curve intelligence & map-predicted curve anticipation (Module 1).

Reuses `RoadGeometry` computed by existing `geometry.py` (zero duplicate HoughP).
Strictly distinguishes:
- `camera_detected`: directly estimated from the current validated camera view.
- `map_predicted`: anticipated ahead from real GPS + loaded OpenStreetMap segments.
Never claims the camera can see around a blind curve.
Never fabricates an arbitrary safe-speed limit when physical inputs are missing.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from .database import haversine_m
from .highway_schemas import HighwaySegment
from .schemas import RoadGeometry

CurveSeverity = Literal["straight", "gradual", "sharp", "hairpin", "unknown"]
CurveSource = Literal["camera_detected", "map_predicted", "combined", "unavailable"]


class MapPredictedCurve(BaseModel):
    segment_id: str
    label: str
    distance_ahead_m: float
    curvature_class: str
    estimated_curve_radius_m: Optional[float] = None
    max_bearing_change_deg: float


class CurveIntelligence(BaseModel):
    severity: CurveSeverity = "unknown"
    direction: Literal["straight", "left", "right", "unknown"] = "unknown"
    source: CurveSource = "unavailable"
    estimated_radius_m: Optional[float] = None
    approaching_curve: bool = False
    blind_curve_suspected: bool = False
    visibility_limitation_note: Optional[str] = None
    road_condition_risk_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=100.0,
        description="Transparent rule-based screening score [0..100] — NOT empirical accident probability.",
    )
    confidence_note: str = "Insufficient validated road evidence."
    map_predicted_curve: Optional[MapPredictedCurve] = None
    disclaimer: str = (
        "Camera cannot see beyond its visible field of view. Map-predicted curves originate "
        "strictly from loaded OpenStreetMap segments and validated device GPS."
    )


def _classify_radius(radius_m: Optional[float], bearing_deg: Optional[float] = None) -> CurveSeverity:
    if radius_m is not None:
        if radius_m < 45.0:
            return "hairpin"
        if radius_m < 100.0:
            return "sharp"
        if radius_m < 280.0:
            return "gradual"
        return "straight"
    if bearing_deg is not None:
        if bearing_deg >= 85.0:
            return "hairpin"
        if bearing_deg >= 35.0:
            return "sharp"
        if bearing_deg >= 10.0:
            return "gradual"
        return "straight"
    return "unknown"


def _find_upcoming_map_curve(
    gps_lat: Optional[float],
    gps_lon: Optional[float],
    segments: Optional[list[HighwaySegment]],
    max_distance_m: float = 500.0,
) -> Optional[MapPredictedCurve]:
    if gps_lat is None or gps_lon is None or not segments:
        return None
    best: Optional[tuple[float, HighwaySegment]] = None
    for seg in segments:
        if seg.curvature_class not in ("gentle", "moderate", "sharp"):
            continue
        dist = haversine_m(gps_lat, gps_lon, seg.midpoint.lat, seg.midpoint.lon)
        if dist <= max_distance_m and (best is None or dist < best[0]):
            best = (dist, seg)
    if best is None:
        return None
    dist, seg = best
    label = seg.road_ref or seg.road_name or seg.road_classification.replace("_", " ").title()
    return MapPredictedCurve(
        segment_id=seg.segment_id,
        label=label,
        distance_ahead_m=round(dist, 1),
        curvature_class=seg.curvature_class,
        estimated_curve_radius_m=seg.estimated_curve_radius_m,
        max_bearing_change_deg=seg.max_bearing_change_deg,
    )


def analyze_curve_intelligence(
    geometry: RoadGeometry,
    *,
    gps_lat: Optional[float] = None,
    gps_lon: Optional[float] = None,
    osm_segments: Optional[list[HighwaySegment]] = None,
) -> CurveIntelligence:
    """Fuse existing camera geometry with optional real OSM map-predicted curve ahead."""
    cam_valid = geometry.road_scene_status == "valid_road"
    cam_dir: Literal["straight", "left", "right", "unknown"] = (
        geometry.curvature_direction if cam_valid else "unknown"
    )
    cam_radius = geometry.estimated_curve_radius_m if cam_valid else None

    cam_severity: CurveSeverity = "unknown"
    if cam_valid:
        if cam_dir == "straight":
            cam_severity = "straight"
        elif cam_dir in ("left", "right"):
            if cam_radius is not None:
                cam_severity = _classify_radius(cam_radius)
            elif geometry.curvature_index is not None:
                idx = abs(geometry.curvature_index)
                cam_severity = "sharp" if idx >= 0.18 else "gradual"
            else:
                cam_severity = "gradual"

    map_curve = _find_upcoming_map_curve(gps_lat, gps_lon, osm_segments)
    map_severity: CurveSeverity = (
        _classify_radius(map_curve.estimated_curve_radius_m, map_curve.max_bearing_change_deg)
        if map_curve is not None
        else "unknown"
    )

    if cam_severity != "unknown" and map_curve is not None:
        source: CurveSource = "combined"
    elif cam_severity != "unknown":
        source = "camera_detected"
    elif map_curve is not None:
        source = "map_predicted"
    else:
        source = "unavailable"

    sev_rank = {"unknown": 0, "straight": 1, "gradual": 2, "sharp": 3, "hairpin": 4}
    effective_severity: CurveSeverity = (
        cam_severity if sev_rank[cam_severity] >= sev_rank[map_severity] else map_severity
    )
    effective_radius = cam_radius if cam_radius is not None else (map_curve.estimated_curve_radius_m if map_curve else None)

    approaching = (
        (cam_severity in ("gradual", "sharp", "hairpin"))
        or (map_curve is not None and map_severity in ("gradual", "sharp", "hairpin"))
    )

    blind_suspected = False
    vis_note: Optional[str] = None
    if effective_severity in ("sharp", "hairpin"):
        blind_suspected = True
        vis_note = "Sharp/hairpin bend restricts forward sight line; road beyond visible arc is unobservable."
    elif effective_severity == "gradual" and (
        geometry.visibility_status in ("reduced", "severely_restricted") or not geometry.visibility_reliable
    ):
        blind_suspected = True
        vis_note = (
            f"Curve combined with {geometry.visibility_status.replace('_', ' ')} visibility "
            "increases blind-zone risk beyond visible horizon."
        )
    elif cam_valid and cam_dir in ("left", "right"):
        vis_note = "Visible arc only — obstacles around the bend cannot be observed by the camera."

    # Transparent rule-based road-condition risk score (withheld if neither camera nor map is valid)
    risk_score: Optional[float] = None
    if source != "unavailable":
        base_map = {"straight": 12.0, "gradual": 38.0, "sharp": 68.0, "hairpin": 88.0, "unknown": 25.0}
        score = base_map[effective_severity]
        if geometry.visibility_status == "severely_restricted" or not geometry.visibility_reliable:
            score += 22.0
        elif geometry.visibility_status == "reduced":
            score += 12.0
        if geometry.lane_marking_visibility in ("poor", "unavailable") and cam_valid:
            score += 8.0
        if geometry.glare_detected:
            score += 10.0
        risk_score = round(min(100.0, max(0.0, score)), 1)

    if source == "combined":
        conf_note = (
            f"Camera ({geometry.measurement_status}) + OSM map prediction ({map_curve.distance_ahead_m:.0f} m ahead)."
            if map_curve
            else "Combined camera and map estimate."
        )
    elif source == "camera_detected":
        conf_note = f"Camera geometry only ({geometry.measurement_status}; monocular proxy)."
    elif source == "map_predicted" and map_curve is not None:
        conf_note = (
            f"OSM map-predicted curve ~{map_curve.distance_ahead_m:.0f} m ahead "
            f"(not yet confirmed by camera FOV)."
        )
    else:
        conf_note = "No validated camera lane curvature or loaded OSM curve ahead."

    return CurveIntelligence(
        severity=effective_severity,
        direction=cam_dir,
        source=source,
        estimated_radius_m=effective_radius,
        approaching_curve=approaching,
        blind_curve_suspected=blind_suspected,
        visibility_limitation_note=vis_note,
        road_condition_risk_score=risk_score,
        confidence_note=conf_note,
        map_predicted_curve=map_curve,
    )
