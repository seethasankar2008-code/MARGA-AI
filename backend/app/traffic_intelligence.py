"""Lane-aware oncoming traffic, wrong-way & overtaking risk intelligence (Module 2).

Uses tracked detections from `SimpleIoUTracker` + validated `RoadGeometry`.
Defaults to Indian left-hand traffic (`left_hand_traffic`, opposite lane on the RIGHT).
Strictly marks assessments as `uncertain` whenever road validation, lane visibility,
or tracking history is insufficient — avoids false alerts on every oncoming vehicle.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from .schemas import Detection, RoadGeometry
from .tracker import TrackState

TrafficSide = Literal["left_hand_traffic", "right_hand_traffic"]
LaneZone = Literal["ego_lane", "opposite_lane", "shoulder", "uncertain"]
MovementDirection = Literal["approaching", "receding", "stationary", "uncertain"]


class TrafficVehicleAssessment(BaseModel):
    track_id: Optional[int] = None
    label: str
    lane_zone: LaneZone = "uncertain"
    movement_direction: MovementDirection = "uncertain"
    estimated_distance_m: Optional[float] = None
    closing_speed_mps: Optional[float] = None
    time_to_collision_s: Optional[float] = None
    wrong_way_suspected: bool = False
    dangerous_overtaking_suspected: bool = False
    risk_reason: Optional[str] = None


class TrafficIntelligence(BaseModel):
    traffic_side: TrafficSide = "left_hand_traffic"
    analysis_reliable: bool = False
    unreliable_reason: Optional[str] = None
    ego_lane_vehicles: int = 0
    opposite_lane_vehicles: int = 0
    uncertain_vehicles: int = 0
    wrong_way_detected: bool = False
    dangerous_overtaking_detected: bool = False
    oncoming_risk_elevated: bool = False
    min_ttc_s: Optional[float] = None
    vehicles: list[TrafficVehicleAssessment] = Field(default_factory=list)
    disclaimer: str = (
        "Lane and movement estimates require validated lanes and multi-frame tracking. "
        "Single-frame images or uncalibrated cameras return uncertain status rather than false alerts."
    )


def _corridor_x_bounds_at_y(poly: list[list[float]], y: float) -> Optional[tuple[float, float]]:
    """Interpolate left/right X boundaries of a 4-point corridor trapezoid at row y."""
    if len(poly) < 4:
        return None
    # Expected ordering from geometry.py: [bl, tl, tr, br]
    bl, tl, tr, br = poly[0], poly[1], poly[2], poly[3]
    y_bot = max(bl[1], br[1])
    y_top = min(tl[1], tr[1])
    if y_bot <= y_top or y < y_top - 0.03 or y > y_bot + 0.03:
        return None
    t = max(0.0, min(1.0, (y - y_top) / max(1e-5, y_bot - y_top)))
    left_x = tl[0] + t * (bl[0] - tl[0])
    right_x = tr[0] + t * (br[0] - tr[0])
    if right_x <= left_x:
        return None
    return left_x, right_x


def analyze_traffic_intelligence(
    detections: list[Detection],
    tracks: dict[int, TrackState],
    geometry: RoadGeometry,
    *,
    vehicle_speed_kmh: Optional[float] = None,
    traffic_side: TrafficSide = "left_hand_traffic",
) -> TrafficIntelligence:
    """Assess lane placement, movement direction, wrong-way, overtaking & TTC."""
    vehicle_dets = [d for d in detections if d.category == "vehicle"]
    if geometry.road_scene_status != "valid_road" or not geometry.corridor_polygon:
        return TrafficIntelligence(
            traffic_side=traffic_side,
            analysis_reliable=False,
            unreliable_reason=(
                "Road scene is not validated or corridor polygon is unavailable — lane-aware analysis marked uncertain."
            ),
            uncertain_vehicles=len(vehicle_dets),
        )

    lanes_reliable = geometry.lane_marking_visibility in ("good", "partial")
    ego_count = 0
    opp_count = 0
    unc_count = 0
    wrong_way_any = False
    overtake_any = False
    oncoming_elevated = False
    min_ttc: Optional[float] = None
    assessments: list[TrafficVehicleAssessment] = []

    ego_speed_ms = (vehicle_speed_kmh / 3.6) if (vehicle_speed_kmh is not None and vehicle_speed_kmh >= 0) else None

    for det in vehicle_dets:
        cx = (det.bbox.x1 + det.bbox.x2) / 2.0
        by = det.bbox.y2
        bounds = _corridor_x_bounds_at_y(geometry.corridor_polygon, by)

        lane_zone: LaneZone = "uncertain"
        if bounds is not None and lanes_reliable:
            lx, rx = bounds
            width = rx - lx
            if cx < lx - width * 0.15 or cx > rx + width * 0.15:
                lane_zone = "shoulder"
            else:
                rel_x = (cx - lx) / max(1e-5, width)  # 0=left edge, 1=right edge
                if traffic_side == "left_hand_traffic":
                    # India: ego lane on left-center, oncoming lane on right side
                    lane_zone = "ego_lane" if rel_x <= 0.56 else "opposite_lane"
                else:
                    lane_zone = "ego_lane" if rel_x >= 0.44 else "opposite_lane"
        elif not lanes_reliable:
            lane_zone = "uncertain"

        if lane_zone == "ego_lane":
            ego_count += 1
        elif lane_zone == "opposite_lane":
            opp_count += 1
        else:
            unc_count += 1

        movement: MovementDirection = "uncertain"
        closing_mps: Optional[float] = None
        track_age = 0
        if det.track_id is not None and det.track_id in tracks:
            tr = tracks[det.track_id]
            track_age = tr.age_frames
            mv, cs = tr.movement_trend()
            movement = mv  # type: ignore[assignment]
            closing_mps = cs

        # Compute TTC ONLY when distance and real closing speed are both positive
        ttc_s: Optional[float] = None
        if det.estimated_distance_m is not None and closing_mps is not None and closing_mps > 0.5:
            ttc_val = det.estimated_distance_m / closing_mps
            if 0.1 <= ttc_val <= 30.0:
                ttc_s = round(ttc_val, 2)
                if min_ttc is None or ttc_s < min_ttc:
                    min_ttc = ttc_s

        wrong_way = False
        overtaking = False
        reason: Optional[str] = None

        # Wrong-way driving: ONLY when reliably tracked >= 3 frames, inside ego_lane, and approaching
        # faster than plausible ego coasting closure (or approaching while ego speed is known low/stationary)
        if lane_zone == "ego_lane" and track_age >= 3 and movement == "approaching":
            if (
                closing_mps is not None
                and ego_speed_ms is not None
                and closing_mps > ego_speed_ms + 3.5
            ) or (closing_mps is not None and ego_speed_ms is not None and ego_speed_ms < 1.5 and closing_mps > 2.5):
                wrong_way = True
                wrong_way_any = True
                reason = (
                    f"Tracked {det.label} in ego lane closing at ~{closing_mps:.1f} m/s "
                    f"(above ego speed ~{ego_speed_ms:.1f} m/s) — potential wrong-way vehicle."
                )

        # Dangerous overtaking: opposite-lane approaching vehicle ONLY when close / low TTC
        # (never treats every opposite-direction vehicle as a danger!)
        if lane_zone == "opposite_lane" and track_age >= 2 and movement == "approaching":
            if (ttc_s is not None and ttc_s <= 4.0) or (
                det.estimated_distance_m is not None and det.estimated_distance_m <= 22.0
            ):
                oncoming_elevated = True
                # Flag potential overtaking conflict if vehicle is near the center dividing zone
                if bounds is not None:
                    lx, rx = bounds
                    rel_x = (cx - lx) / max(1e-5, rx - lx)
                    if 0.45 <= rel_x <= 0.72:
                        overtaking = True
                        overtake_any = True
                        reason = (
                            f"Approaching {det.label} near lane divider"
                            + (f" (TTC ~{ttc_s:.1f} s)" if ttc_s is not None else "")
                            + " — potential overtaking conflict."
                        )
                if reason is None:
                    reason = (
                        f"Approaching {det.label} in opposite lane at close range"
                        + (f" (TTC ~{ttc_s:.1f} s)" if ttc_s is not None else "")
                        + "."
                    )

        # Annotate detection in place (additive optional fields)
        det.lane_zone = lane_zone
        det.movement_direction = movement
        det.ttc_s = ttc_s

        assessments.append(
            TrafficVehicleAssessment(
                track_id=det.track_id,
                label=det.label,
                lane_zone=lane_zone,
                movement_direction=movement,
                estimated_distance_m=det.estimated_distance_m,
                closing_speed_mps=closing_mps,
                time_to_collision_s=ttc_s,
                wrong_way_suspected=wrong_way,
                dangerous_overtaking_suspected=overtaking,
                risk_reason=reason,
            )
        )

    return TrafficIntelligence(
        traffic_side=traffic_side,
        analysis_reliable=lanes_reliable,
        unreliable_reason=(
            None
            if lanes_reliable
            else "Lane markings are poor or unavailable — ego/opposite lane assignment marked uncertain."
        ),
        ego_lane_vehicles=ego_count,
        opposite_lane_vehicles=opp_count,
        uncertain_vehicles=unc_count,
        wrong_way_detected=wrong_way_any,
        dangerous_overtaking_detected=overtake_any,
        oncoming_risk_elevated=oncoming_elevated,
        min_ttc_s=min_ttc,
        vehicles=assessments,
    )
