"""Unit tests for the transparent SI-unit physics speed-risk engine."""

from __future__ import annotations

import math

from app.physics import calculate_risk, kmh_to_ms, solve_safe_speed_for_distance
from app.schemas import RiskRequest


def test_stopping_distance_exact_si_formula() -> None:
    req = RiskRequest(
        vehicle_speed_kmh=72.0,  # 20.0 m/s
        speed_source="gps",
        available_sight_distance_m=100.0,
        sight_distance_uncertainty_m=0.0,
        reaction_time_s=1.5,
        surface_condition="dry",  # mu = 0.70
        brake_efficiency=1.0,
    )
    res = calculate_risk(req)
    v = kmh_to_ms(72.0)
    assert math.isclose(v, 20.0, rel_tol=1e-6)
    expected_reaction = 20.0 * 1.5  # 30.0 m
    expected_braking = (20.0 ** 2) / (2 * 0.70 * 9.81)  # ~29.125 m
    expected_total = expected_reaction + expected_braking

    assert res.risk_level == "LOW"
    assert math.isclose(res.reaction_distance_m, expected_reaction, abs_tol=0.05)
    assert math.isclose(res.braking_distance_m, expected_braking, abs_tol=0.05)
    assert math.isclose(res.total_stopping_distance_m, expected_total, abs_tol=0.05)
    assert res.advisory_speed_kmh is not None


def test_missing_speed_returns_insufficient_data_without_fake_advisory() -> None:
    req = RiskRequest(
        vehicle_speed_kmh=None,
        speed_source="unavailable",
        available_sight_distance_m=45.0,
    )
    res = calculate_risk(req)
    assert res.risk_level == "INSUFFICIENT_DATA"
    assert res.advisory_speed_kmh is None
    assert res.reaction_distance_m is None
    assert res.braking_distance_m is None
    assert res.total_stopping_distance_m is None
    assert res.stopping_margin_m is None
    assert res.speed_data_status == "unavailable"
    assert res.stopping_distance_status == "unavailable"
    assert res.available_distance_status == "estimated"
    assert len(res.missing_inputs) >= 1


def test_missing_sight_distance_still_computes_stopping_distance() -> None:
    req = RiskRequest(
        vehicle_speed_kmh=72.0,  # 20.0 m/s
        speed_source="manual_test",
        available_sight_distance_m=None,
        reaction_time_s=1.5,
        surface_condition="dry",  # mu = 0.70
        brake_efficiency=1.0,
    )
    res = calculate_risk(req)
    expected_reaction = 30.0
    expected_braking = (20.0 ** 2) / (2 * 0.70 * 9.81)
    assert res.risk_level == "INSUFFICIENT_DATA"
    assert res.advisory_speed_kmh is None
    assert res.speed_available is True
    assert res.speed_data_status == "manual_test"
    assert res.stopping_distance_status == "estimated"
    assert res.available_distance_status == "unavailable"
    assert math.isclose(res.reaction_distance_m, expected_reaction, abs_tol=0.05)
    assert math.isclose(res.braking_distance_m, expected_braking, abs_tol=0.05)
    assert math.isclose(res.total_stopping_distance_m, expected_reaction + expected_braking, abs_tol=0.05)
    assert res.stopping_margin_m is None
    assert res.stopping_ratio is None
    assert any("withheld without reliable available sight distance" in r for r in res.reasons)


def test_zero_speed_and_speed_source_distinctions() -> None:
    r_gps = calculate_risk(RiskRequest(vehicle_speed_kmh=0.0, speed_source="gps", available_sight_distance_m=None))
    assert r_gps.speed_data_status == "measured_gps"
    assert r_gps.reaction_distance_m == 0.0
    assert r_gps.braking_distance_m == 0.0
    assert r_gps.total_stopping_distance_m == 0.0
    assert r_gps.risk_level == "INSUFFICIENT_DATA"

    r_der = calculate_risk(RiskRequest(vehicle_speed_kmh=54.0, speed_source="gps_derived", available_sight_distance_m=None))
    assert r_der.speed_data_status == "estimated_gps_derived"
    assert r_der.total_stopping_distance_m is not None and r_der.total_stopping_distance_m > 0


def test_road_surfaces_produce_expected_braking_ordering() -> None:
    totals: dict[str, float] = {}
    for surface in ("dry", "unknown", "wet", "gravel"):
        res = calculate_risk(
            RiskRequest(
                vehicle_speed_kmh=60.0,
                speed_source="manual_test",
                available_sight_distance_m=None,
                surface_condition=surface,  # type: ignore[arg-type]
                brake_efficiency=1.0,
                reaction_time_s=1.5,
            )
        )
        assert res.total_stopping_distance_m is not None
        totals[surface] = res.total_stopping_distance_m
    assert totals["dry"] < totals["unknown"] < totals["wet"] < totals["gravel"]


def test_invalid_inputs_fail_safely_without_fabricated_numbers() -> None:
    neg_speed = RiskRequest.model_construct(
        vehicle_speed_kmh=-20.0,
        speed_source="manual_test",
        available_sight_distance_m=50.0,
        reaction_time_s=1.5,
        surface_condition="dry",
        brake_efficiency=0.85,
        lateral_accel_limit_mps2=2.0,
        safety_factor=1.25,
        visibility_status="clear",
        nearest_obstacle_in_corridor=False,
        nearest_obstacle_is_vru=False,
        nearest_obstacle_distance_m=None,
        nearest_obstacle_label=None,
        estimated_curve_radius_m=None,
        posted_speed_limit_kmh=None,
        sight_distance_uncertainty_m=None,
    )
    res_neg = calculate_risk(neg_speed)
    assert res_neg.risk_level == "INSUFFICIENT_DATA"
    assert res_neg.speed_available is False
    assert res_neg.total_stopping_distance_m is None
    assert res_neg.speed_data_status == "unavailable"

    zero_tr = RiskRequest.model_construct(
        vehicle_speed_kmh=60.0,
        speed_source="manual_test",
        available_sight_distance_m=50.0,
        reaction_time_s=0.0,
        surface_condition="dry",
        brake_efficiency=0.85,
        lateral_accel_limit_mps2=2.0,
        safety_factor=1.25,
        visibility_status="clear",
        nearest_obstacle_in_corridor=False,
        nearest_obstacle_is_vru=False,
        nearest_obstacle_distance_m=None,
        nearest_obstacle_label=None,
        estimated_curve_radius_m=None,
        posted_speed_limit_kmh=None,
        sight_distance_uncertainty_m=None,
    )
    res_tr = calculate_risk(zero_tr)
    assert res_tr.risk_level == "INSUFFICIENT_DATA"
    assert res_tr.reaction_distance_m is None
    assert res_tr.braking_distance_m is not None  # physically computable even without valid t_r
    assert res_tr.total_stopping_distance_m is None
    assert res_tr.stopping_margin_m is None

    nan_speed = RiskRequest.model_construct(
        vehicle_speed_kmh=float("nan"),
        speed_source="gps",
        available_sight_distance_m=50.0,
        reaction_time_s=1.5,
        surface_condition="dry",
        brake_efficiency=0.85,
        lateral_accel_limit_mps2=2.0,
        safety_factor=1.25,
        visibility_status="clear",
        nearest_obstacle_in_corridor=False,
        nearest_obstacle_is_vru=False,
        nearest_obstacle_distance_m=None,
        nearest_obstacle_label=None,
        estimated_curve_radius_m=None,
        posted_speed_limit_kmh=None,
        sight_distance_uncertainty_m=None,
    )
    res_nan = calculate_risk(nan_speed)
    assert res_nan.risk_level == "INSUFFICIENT_DATA"
    assert res_nan.total_stopping_distance_m is None

    zero_brake = RiskRequest.model_construct(
        vehicle_speed_kmh=60.0,
        speed_source="manual_test",
        available_sight_distance_m=50.0,
        reaction_time_s=1.5,
        surface_condition="dry",
        brake_efficiency=0.0,
        lateral_accel_limit_mps2=2.0,
        safety_factor=1.25,
        visibility_status="clear",
        nearest_obstacle_in_corridor=False,
        nearest_obstacle_is_vru=False,
        nearest_obstacle_distance_m=None,
        nearest_obstacle_label=None,
        estimated_curve_radius_m=None,
        posted_speed_limit_kmh=None,
        sight_distance_uncertainty_m=None,
    )
    res_brk = calculate_risk(zero_brake)
    assert res_brk.risk_level == "INSUFFICIENT_DATA"
    assert res_brk.reaction_distance_m is not None  # physically computable even without valid braking
    assert res_brk.braking_distance_m is None
    assert res_brk.total_stopping_distance_m is None
    assert res_brk.advisory_speed_kmh is None


def test_critical_risk_when_stopping_exceeds_sight() -> None:
    req = RiskRequest(
        vehicle_speed_kmh=100.0,
        speed_source="gps",
        available_sight_distance_m=40.0,
        surface_condition="wet",
        reaction_time_s=1.5,
    )
    res = calculate_risk(req)
    assert res.risk_level == "CRITICAL"
    assert res.stopping_margin_m is not None and res.stopping_margin_m < 0
    assert res.advisory_speed_kmh is not None and res.advisory_speed_kmh < 100.0


def test_curve_lateral_limit_caps_advisory_below_posted_limit() -> None:
    req = RiskRequest(
        vehicle_speed_kmh=70.0,
        speed_source="manual_test",
        available_sight_distance_m=150.0,
        estimated_curve_radius_m=50.0,  # sqrt(2.0 * 50) = 10 m/s = 36 km/h
        lateral_accel_limit_mps2=2.0,
        posted_speed_limit_kmh=80.0,
    )
    res = calculate_risk(req)
    assert res.curve_advisory_speed_kmh is not None
    assert math.isclose(res.curve_advisory_speed_kmh, 36.0, abs_tol=0.2)
    assert res.advisory_speed_kmh is not None
    assert res.advisory_speed_kmh <= 36.1
    assert res.risk_level in ("HIGH", "CRITICAL")


def test_advisory_solver_roundtrip() -> None:
    avail = 60.0
    t_r = 1.5
    a_b = 5.0
    sf = 1.25
    v = solve_safe_speed_for_distance(avail, t_r, a_b, sf)
    d = v * t_r + (v * v) / (2.0 * a_b)
    assert math.isclose(d, avail / sf, abs_tol=0.01)


def test_vru_in_corridor_escalates_risk() -> None:
    req = RiskRequest(
        vehicle_speed_kmh=50.0,
        speed_source="gps",
        available_sight_distance_m=120.0,
        nearest_obstacle_distance_m=22.0,
        nearest_obstacle_label="person",
        nearest_obstacle_in_corridor=True,
        nearest_obstacle_is_vru=True,
        surface_condition="dry",
    )
    res = calculate_risk(req)
    assert res.risk_level in ("HIGH", "CRITICAL")
