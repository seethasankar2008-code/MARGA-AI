"""Read-only hazard-to-segment snapping helper for SIGHTLINE 2.0.

Snaps persisted SQLite `HazardRecord` entries (excluding `dismissed`) to their
nearest `HighwaySegment` polyline within a configurable snap tolerance (default 50 m).
Uses deduplicated database rows without double-counting duplicate reports.
"""

from __future__ import annotations

import math
from typing import Optional

from .database import haversine_m
from .highway_schemas import HighwaySegment, LatLon
from .schemas import HazardRecord

DEFAULT_SNAP_TOLERANCE_M = 50.0


def _local_xy(origin: LatLon, point: LatLon) -> tuple[float, float]:
    earth_r = 6_371_000.0
    cos_lat = math.cos(math.radians(origin.lat))
    x = math.radians(point.lon - origin.lon) * earth_r * cos_lat
    y = math.radians(point.lat - origin.lat) * earth_r
    return x, y


def point_to_segment_distance_m(point: LatLon, a: LatLon, b: LatLon) -> float:
    """Minimum distance in metres from `point` to geodesic segment [a, b]."""
    px, py = _local_xy(a, point)
    bx, by = _local_xy(a, b)
    len_sq = bx * bx + by * by
    if len_sq <= 1e-6:
        return haversine_m(point.lat, point.lon, a.lat, a.lon)
    t = max(0.0, min(1.0, (px * bx + py * by) / len_sq))
    proj_x = t * bx
    proj_y = t * by
    return math.hypot(px - proj_x, py - proj_y)


def point_to_polyline_distance_m(point: LatLon, coords: list[LatLon]) -> float:
    if not coords:
        return float("inf")
    if len(coords) == 1:
        return haversine_m(point.lat, point.lon, coords[0].lat, coords[0].lon)
    return min(
        point_to_segment_distance_m(point, coords[i], coords[i + 1])
        for i in range(len(coords) - 1)
    )


def associate_hazards_with_segments(
    segments: list[HighwaySegment],
    hazards: list[HazardRecord],
    *,
    snap_tolerance_m: float = DEFAULT_SNAP_TOLERANCE_M,
) -> tuple[list[HighwaySegment], dict[str, list[HazardRecord]], int]:
    """Attach each non-dismissed hazard to its single nearest segment within tolerance.

    Returns:
        (updated_segments, hazards_by_segment_id, unmatched_count)
    """
    hazards_by_seg: dict[str, list[HazardRecord]] = {seg.segment_id: [] for seg in segments}
    unmatched = 0

    for h in hazards:
        if h.verification_status == "dismissed":
            continue
        pt = LatLon(lat=h.latitude, lon=h.longitude)
        best_seg_id: Optional[str] = None
        best_dist = float("inf")
        for seg in segments:
            d = point_to_polyline_distance_m(pt, seg.coordinates)
            if d < best_dist:
                best_dist = d
                best_seg_id = seg.segment_id
        if best_seg_id is not None and best_dist <= snap_tolerance_m:
            hazards_by_seg[best_seg_id].append(h)
        else:
            unmatched += 1

    updated: list[HighwaySegment] = []
    for seg in segments:
        matched = hazards_by_seg[seg.segment_id]
        if matched:
            updated.append(
                seg.model_copy(
                    update={
                        "associated_hazard_ids": [h.id for h in matched],
                        # Count unique deduplicated hazard records; note total report_count in explanation
                        "hazard_observation_count": len(matched),
                        "verified_hazard_count": sum(
                            1 for h in matched if h.verification_status == "verified"
                        ),
                    }
                )
            )
        else:
            updated.append(
                seg.model_copy(
                    update={
                        "associated_hazard_ids": [],
                        "hazard_observation_count": 0,
                        "verified_hazard_count": 0,
                    }
                )
            )
    return updated, hazards_by_seg, unmatched
