"""Dynamic safe-speed advisory module for SIGHTLINE 2.0.

Reuses the existing SI-unit stopping & curve physics engine (`backend/app/physics.py`).
- Never recommends a speed above a verified OSM/official posted speed limit.
- Returns `available=False` and `advisory_speed_kmh=None` when essential physical inputs
  (curve radius or sight distance) are unavailable.
- Clearly distinguishes a conservative advisory speed from an officially notified speed limit.
"""

from __future__ import annotations

from typing import Literal, Optional

from .highway_schemas import HighwaySegment, SegmentSafeSpeedResponse
from .physics import GRAVITY_MPS2, SURFACE_FRICTION_TABLE, calculate_risk, kmh_to_ms
from .schemas import RiskRequest

DEFAULT_REACTION_TIME_S = 1.5
DEFAULT_LATERAL_ACCEL_LIMIT_MPS2 = 2.5
DEFAULT_SAFETY_FACTOR = 1.2

_UNPAVED = {"unpaved", "gravel", "dirt", "earth", "mud", "sand", "ground", "grass", "compacted"}
_PAVED = {"asphalt", "concrete", "paved", "bitumen", "tarmac", "concrete:plates"}


def _infer_surface_condition(
    segment: HighwaySegment,
    weather_condition: Optional[str],
) -> tuple[Literal["dry", "wet", "gravel", "unknown"], str]:
    if weather_condition and weather_condition.strip().lower() in ("rain", "heavy_rain", "night_rain", "wet"):
        return "wet", f"Weather '{weather_condition}' supplied → conservative wet friction assumed."
    if segment.surface:
        s = segment.surface.lower()
        if s in _UNPAVED:
            return "gravel", f"OSM tag surface={segment.surface} → conservative gravel friction assumed."
        if s in _PAVED:
            return "dry", f"OSM tag surface={segment.surface} (dry assumed; weather feed not connected)."
    return "unknown", "Surface unmapped & weather feed not connected → conservative blended μ assumed."


def compute_segment_safe_speed(
    segment: HighwaySegment,
    *,
    available_sight_distance_m: Optional[float] = None,
    weather_condition: Optional[str] = None,
    reaction_time_s: float = DEFAULT_REACTION_TIME_S,
    lateral_accel_limit_mps2: float = DEFAULT_LATERAL_ACCEL_LIMIT_MPS2,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> SegmentSafeSpeedResponse:
    surface_cond, surface_note = _infer_surface_condition(segment, weather_condition)
    mu, mu_note = SURFACE_FRICTION_TABLE[surface_cond]
    a_braking = mu * GRAVITY_MPS2

    missing_inputs: list[str] = []
    reasons: list[str] = [surface_note]

    if segment.estimated_curve_radius_m is None:
        missing_inputs.append("Estimated curve radius (straight or insufficient curvature geometry)")
    if available_sight_distance_m is None:
        missing_inputs.append("Validated sight distance (requires camera/field visibility measurement)")
    if segment.posted_speed_limit_kmh is None:
        missing_inputs.append("Official posted speed limit (not mapped in OSM)")

    # Delegate core physics directly to existing `physics.calculate_risk()`
    req = RiskRequest(
        vehicle_speed_kmh=None,
        speed_source="unavailable",
        available_sight_distance_m=available_sight_distance_m,
        estimated_curve_radius_m=segment.estimated_curve_radius_m,
        posted_speed_limit_kmh=segment.posted_speed_limit_kmh,
        surface_condition=surface_cond,
        reaction_time_s=reaction_time_s,
        lateral_accel_limit_mps2=lateral_accel_limit_mps2,
        safety_factor=safety_factor,
    )
    risk = calculate_risk(req)

    curve_cap = risk.curve_advisory_speed_kmh
    sight_cap = risk.sight_advisory_speed_kmh
    official_limit = segment.posted_speed_limit_kmh

    candidates: list[tuple[float, str]] = []
    if curve_cap is not None:
        candidates.append((curve_cap, f"curve radius ~{segment.estimated_curve_radius_m:.0f} m (lateral comfort)"))
    if sight_cap is not None:
        candidates.append((sight_cap, f"available sight distance {available_sight_distance_m:.0f} m (stopping)"))

    if not candidates:
        reasons.append(
            "No physical curve-radius or sight-distance constraint is available to justify a numeric advisory speed."
        )
        return SegmentSafeSpeedResponse(
            segment_id=segment.segment_id,
            available=False,
            official_speed_limit_kmh=official_limit,
            advisory_speed_kmh=None,
            curve_speed_cap_kmh=None,
            sight_speed_cap_kmh=None,
            limiting_factor="insufficient_physical_inputs",
            surface_condition=surface_cond,
            reaction_time_s=reaction_time_s,
            stopping_distance_at_advisory_m=None,
            reasons=reasons,
            missing_inputs=missing_inputs,
            assumptions={
                "friction_mu": mu,
                "friction_note": mu_note,
                "lateral_accel_limit_mps2": lateral_accel_limit_mps2,
                "safety_factor": safety_factor,
                "effective_deceleration_mps2": round(a_braking, 3),
            },
        )

    if official_limit is not None:
        candidates.append((official_limit, f"official posted speed limit ({official_limit:.0f} km/h)"))

    advisory_raw, limiting_factor = min(candidates, key=lambda x: x[0])
    # Round down conservatively to nearest 5 km/h for practical road signage advisory
    advisory_kmh = max(10.0, float(int(advisory_raw // 5) * 5)) if advisory_raw >= 10.0 else round(advisory_raw, 1)
    if official_limit is not None:
        advisory_kmh = min(advisory_kmh, official_limit)

    v_ms = kmh_to_ms(advisory_kmh)
    stop_dist = round(v_ms * reaction_time_s + (v_ms * v_ms) / (2.0 * a_braking), 1)

    if curve_cap is not None:
        reasons.append(
            f"Lateral-comfort curve cap: {curve_cap:.1f} km/h (a_lat ≤ {lateral_accel_limit_mps2:.1f} m/s²)."
        )
    if sight_cap is not None:
        reasons.append(
            f"Stopping-distance sight cap: {sight_cap:.1f} km/h (safety factor {safety_factor:.1f}, t_r={reaction_time_s:.1f} s)."
        )
    if official_limit is not None:
        reasons.append(f"Capped to never exceed mapped legal speed limit ({official_limit:.0f} km/h).")

    return SegmentSafeSpeedResponse(
        segment_id=segment.segment_id,
        available=True,
        official_speed_limit_kmh=official_limit,
        advisory_speed_kmh=advisory_kmh,
        curve_speed_cap_kmh=curve_cap,
        sight_speed_cap_kmh=sight_cap,
        limiting_factor=limiting_factor,
        surface_condition=surface_cond,
        reaction_time_s=reaction_time_s,
        stopping_distance_at_advisory_m=stop_dist,
        reasons=reasons,
        missing_inputs=missing_inputs,
        assumptions={
            "friction_mu": mu,
            "friction_note": mu_note,
            "lateral_accel_limit_mps2": lateral_accel_limit_mps2,
            "safety_factor": safety_factor,
            "effective_deceleration_mps2": round(a_braking, 3),
        },
    )
