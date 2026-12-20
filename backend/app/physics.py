"""Transparent SI-unit physics engine for stopping distance & dynamic speed-risk."""

from __future__ import annotations

import math
from typing import Optional

from .schemas import RiskAssessment, RiskAssumptions, RiskRequest

GRAVITY_MPS2 = 9.81

# Conservative engineering reference ranges for longitudinal friction (μ).
# Never claimed to represent exact real-time pavement grip.
SURFACE_FRICTION_TABLE: dict[str, tuple[float, str]] = {
    "dry": (0.70, "Assumed dry asphalt/concrete μ=0.70 (typical range 0.65–0.85; unmeasured)"),
    "wet": (0.40, "Assumed wet pavement μ=0.40 (typical range 0.30–0.50; unmeasured)"),
    "gravel": (0.35, "Assumed loose/rural gravel μ=0.35 (typical range 0.25–0.45; unmeasured)"),
    "unknown": (0.45, "Surface unmeasured — conservative blended μ=0.45 assumed (between wet & dry)"),
}


def kmh_to_ms(kmh: float) -> float:
    return kmh / 3.6


def ms_to_kmh(ms: float) -> float:
    return ms * 3.6


def solve_safe_speed_for_distance(
    available_distance_m: float,
    reaction_time_s: float,
    deceleration_mps2: float,
    safety_factor: float,
) -> float:
    """Solve v * t_r + v^2 / (2 * a_b) = d_avail / safety_factor for v >= 0 (m/s)."""
    d_target = max(0.0, available_distance_m / max(1.0, safety_factor))
    if d_target <= 0.0 or deceleration_mps2 <= 0.0:
        return 0.0
    # (1 / (2a)) v^2 + t_r v - d_target = 0
    coeff_a = 1.0 / (2.0 * deceleration_mps2)
    discriminant = reaction_time_s * reaction_time_s + 4.0 * coeff_a * d_target
    v_ms = (-reaction_time_s + math.sqrt(max(0.0, discriminant))) / (2.0 * coeff_a)
    return max(0.0, v_ms)


def calculate_risk(req: RiskRequest) -> RiskAssessment:
    mu, mu_note = SURFACE_FRICTION_TABLE[req.surface_condition]
    a_braking = mu * GRAVITY_MPS2 * req.brake_efficiency

    assumptions = RiskAssumptions(
        reaction_time_s=req.reaction_time_s,
        surface_condition=req.surface_condition,
        friction_coefficient_mu=mu,
        friction_range_note=mu_note,
        brake_efficiency=req.brake_efficiency,
        effective_deceleration_mps2=round(a_braking, 3),
        lateral_accel_limit_mps2=req.lateral_accel_limit_mps2,
        safety_factor=req.safety_factor,
    )

    missing_inputs: list[str] = []
    reasons: list[str] = []

    speed_available = req.vehicle_speed_kmh is not None and req.speed_source != "unavailable"
    if not speed_available:
        missing_inputs.append("Vehicle speed (GPS speed unavailable and no manual test speed set)")

    # Determine effective available stopping distance & conservative bound
    candidate_distances: list[tuple[float, str]] = []
    if req.available_sight_distance_m is not None:
        uncertainty = req.sight_distance_uncertainty_m or 0.0
        conservative_sight = max(2.0, req.available_sight_distance_m - uncertainty)
        candidate_distances.append((conservative_sight, "available visible sight distance (lower bound)"))

    if req.nearest_obstacle_distance_m is not None and req.nearest_obstacle_in_corridor:
        label = req.nearest_obstacle_label or "obstacle"
        candidate_distances.append((req.nearest_obstacle_distance_m, f"in-corridor {label}"))

    available_distance_m: Optional[float] = None
    conservative_available_m: Optional[float] = None
    limiting_constraint = "none"

    if candidate_distances:
        conservative_available_m, limiting_constraint = min(candidate_distances, key=lambda x: x[0])
        if (
            req.available_sight_distance_m is not None
            and limiting_constraint.startswith("available visible sight")
        ):
            available_distance_m = req.available_sight_distance_m
        else:
            available_distance_m = conservative_available_m
    else:
        missing_inputs.append("Reliable available sight distance or calibrated obstacle distance")

    # Curve advisory speed (independent of current speed)
    curve_advisory_kmh: Optional[float] = None
    if req.estimated_curve_radius_m is not None:
        v_curve_ms = math.sqrt(req.lateral_accel_limit_mps2 * req.estimated_curve_radius_m)
        curve_advisory_kmh = round(ms_to_kmh(v_curve_ms), 1)
        reasons.append(
            f"Estimated curve radius ~{req.estimated_curve_radius_m:.0f} m yields lateral-comfort "
            f"limit {curve_advisory_kmh:.0f} km/h (a_lat={req.lateral_accel_limit_mps2:.1f} m/s²)."
        )

    # Sight-distance advisory speed (independent of current speed when distance exists)
    sight_advisory_kmh: Optional[float] = None
    if conservative_available_m is not None:
        v_sight_ms = solve_safe_speed_for_distance(
            conservative_available_m,
            req.reaction_time_s,
            a_braking,
            req.safety_factor,
        )
        sight_advisory_kmh = round(ms_to_kmh(v_sight_ms), 1)

    # Combined conservative advisory speed (only when sight or curve constraint exists)
    advisory_candidates: list[tuple[float, str]] = []
    if sight_advisory_kmh is not None:
        advisory_candidates.append((sight_advisory_kmh, f"stopping within {limiting_constraint}"))
    if curve_advisory_kmh is not None:
        advisory_candidates.append((curve_advisory_kmh, "curve lateral-acceleration comfort"))
    if req.posted_speed_limit_kmh is not None and advisory_candidates:
        advisory_candidates.append((req.posted_speed_limit_kmh, "entered posted speed limit"))

    advisory_speed_kmh: Optional[float] = None
    if advisory_candidates:
        advisory_speed_kmh = round(min(advisory_candidates, key=lambda x: x[0])[0], 1)

    if not speed_available or conservative_available_m is None:
        if req.visibility_status in ("reduced", "severely_restricted"):
            reasons.append(f"Visual clarity is {req.visibility_status.replace('_', ' ')}.")
        if req.nearest_obstacle_in_corridor and req.nearest_obstacle_label:
            reasons.append(f"{req.nearest_obstacle_label.capitalize()} detected inside the visible road corridor.")
        reasons.append(
            "Insufficient validated inputs to compute a complete stopping-distance risk classification."
        )
        return RiskAssessment(
            risk_level="INSUFFICIENT_DATA",
            speed_available=speed_available,
            speed_source=req.speed_source,
            vehicle_speed_ms=round(kmh_to_ms(req.vehicle_speed_kmh), 3) if speed_available and req.vehicle_speed_kmh is not None else None,
            vehicle_speed_kmh=round(req.vehicle_speed_kmh, 1) if speed_available and req.vehicle_speed_kmh is not None else None,
            available_distance_m=round(available_distance_m, 1) if available_distance_m is not None else None,
            conservative_available_distance_m=round(conservative_available_m, 1) if conservative_available_m is not None else None,
            curve_advisory_speed_kmh=curve_advisory_kmh,
            sight_advisory_speed_kmh=sight_advisory_kmh,
            advisory_speed_kmh=None,  # Do not manufacture a speed advisory when core inputs are missing
            limiting_constraint=limiting_constraint if conservative_available_m is not None else "insufficient_data",
            reasons=reasons,
            missing_inputs=missing_inputs,
            assumptions=assumptions,
        )

    assert req.vehicle_speed_kmh is not None
    v_ms = kmh_to_ms(req.vehicle_speed_kmh)
    d_reaction = v_ms * req.reaction_time_s
    d_braking = (v_ms * v_ms) / (2.0 * a_braking)
    d_total = d_reaction + d_braking
    margin_m = conservative_available_m - d_total
    ratio = d_total / conservative_available_m if conservative_available_m > 0 else float("inf")

    if req.speed_source == "manual_test":
        reasons.append(f"Using MANUAL TEST speed input ({req.vehicle_speed_kmh:.1f} km/h), not live GPS.")

    reasons.append(
        f"At {req.vehicle_speed_kmh:.1f} km/h ({v_ms:.1f} m/s): reaction {d_reaction:.1f} m + "
        f"braking {d_braking:.1f} m = {d_total:.1f} m required vs {conservative_available_m:.1f} m "
        f"conservative {limiting_constraint}."
    )

    if req.posted_speed_limit_kmh is not None and advisory_speed_kmh is not None:
        if advisory_speed_kmh < req.posted_speed_limit_kmh:
            reasons.append(
                f"Dynamic advisory ({advisory_speed_kmh:.0f} km/h) is lower than posted limit "
                f"({req.posted_speed_limit_kmh:.0f} km/h) due to observed road conditions."
            )

    # Risk classification
    vru_close_critical = (
        req.nearest_obstacle_in_corridor
        and req.nearest_obstacle_is_vru
        and req.nearest_obstacle_distance_m is not None
        and req.nearest_obstacle_distance_m <= max(d_total * 1.05, 8.0)
    )
    vru_close_high = (
        req.nearest_obstacle_in_corridor
        and req.nearest_obstacle_is_vru
        and req.nearest_obstacle_distance_m is not None
        and req.nearest_obstacle_distance_m <= d_total * 1.5
    )

    if ratio > 1.15 or vru_close_critical:
        risk_level = "CRITICAL"
        reasons.append("Required stopping distance significantly exceeds conservative available distance.")
    elif ratio > 0.90 or vru_close_high or req.visibility_status == "severely_restricted" or (
        curve_advisory_kmh is not None and req.vehicle_speed_kmh > curve_advisory_kmh * 1.15
    ):
        risk_level = "HIGH"
        if vru_close_high:
            reasons.append(f"Vulnerable road user ({req.nearest_obstacle_label}) in corridor within 1.5× stopping distance.")
        elif req.visibility_status == "severely_restricted":
            reasons.append("Visibility proxy is severely restricted — stopping confidence degraded.")
        elif ratio > 0.90:
            reasons.append("Stopping margin is dangerously narrow (ratio > 0.90).")
    elif ratio > 0.65 or req.visibility_status == "reduced" or (
        curve_advisory_kmh is not None and req.vehicle_speed_kmh > curve_advisory_kmh
    ):
        risk_level = "MODERATE"
        if req.visibility_status == "reduced":
            reasons.append("Visibility proxy is reduced.")
    else:
        risk_level = "LOW"
        reasons.append("Stopping envelope fits comfortably within the conservative visible road corridor.")

    return RiskAssessment(
        risk_level=risk_level,
        speed_available=True,
        speed_source=req.speed_source,
        vehicle_speed_ms=round(v_ms, 3),
        vehicle_speed_kmh=round(req.vehicle_speed_kmh, 1),
        reaction_distance_m=round(d_reaction, 2),
        braking_distance_m=round(d_braking, 2),
        total_stopping_distance_m=round(d_total, 2),
        available_distance_m=round(available_distance_m, 1) if available_distance_m is not None else None,
        conservative_available_distance_m=round(conservative_available_m, 1),
        stopping_margin_m=round(margin_m, 2),
        stopping_ratio=round(ratio, 3),
        curve_advisory_speed_kmh=curve_advisory_kmh,
        sight_advisory_speed_kmh=sight_advisory_kmh,
        advisory_speed_kmh=advisory_speed_kmh,
        limiting_constraint=limiting_constraint,
        reasons=reasons,
        missing_inputs=[],
        assumptions=assumptions,
    )
