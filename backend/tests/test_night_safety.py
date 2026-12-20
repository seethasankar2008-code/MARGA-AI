"""Automated logic & refusal tests for night-time visibility, glare, shadows, and warnings.

NOTE: Passing these deterministic unit tests verifies refusal logic and warning contracts,
NOT real-world night-time object-detection accuracy or road certification.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.geometry import analyze_road_geometry
from app.physics import calculate_risk
from app.schemas import BoundingBox, CameraCalibration, Detection, RiskRequest
from app.warnings import WarningEngine


def _make_lane_frame(bg_lum: int = 90, sky_lum: int | None = None, lane_lum: int = 235) -> np.ndarray:
    img = np.full((480, 640, 3), bg_lum, dtype=np.uint8)
    if sky_lum is not None:
        img[:190, :, :] = sky_lum
    cv2.line(img, (100, 470), (295, 250), (lane_lum, lane_lum, lane_lum), 6)
    cv2.line(img, (540, 470), (345, 250), (lane_lum, lane_lum, lane_lum), 6)
    return img


def test_dark_unlit_road_withholds_sight_distance_and_returns_insufficient_data() -> None:
    # Dark unlit road even WITH a detected car must refuse numeric sight distance
    img = np.full((480, 640, 3), 18, dtype=np.uint8)
    rng = np.random.default_rng(1)
    img[220:, :, :] = rng.integers(8, 28, size=(260, 640, 3), dtype=np.uint8)
    car = Detection(
        id="c1",
        class_id=2,
        label="car",
        category="vehicle",
        confidence=0.72,
        bbox=BoundingBox(x1=0.42, y1=0.52, x2=0.58, y2=0.72),
        in_road_corridor=True,
    )
    cal = CameraCalibration(status="calibrated")
    geo, sight = analyze_road_geometry(img, cal, detections=[car])
    assert geo.lighting_condition == "night_low_light"
    assert geo.visibility_reliable is False
    assert sight.estimated_distance_m is None
    assert sight.measurement_status == "unavailable"
    assert sight.unavailable_reason is not None

    risk = calculate_risk(
        RiskRequest(
            vehicle_speed_kmh=60.0,
            speed_source="manual_test",
            available_sight_distance_m=sight.estimated_distance_m,
            visibility_status=geo.visibility_status,
        )
    )
    assert risk.risk_level == "INSUFFICIENT_DATA"
    assert risk.advisory_speed_kmh is None


def test_illuminated_highway_at_night_distinguished_from_unlit_road() -> None:
    # Dark night sky above, well-lit asphalt surface with crisp lane markings below
    img = _make_lane_frame(bg_lum=82, sky_lum=18, lane_lum=230)
    rng = np.random.default_rng(2)
    noise = rng.integers(-12, 13, size=(290, 640, 3), dtype=np.int16)
    img[190:, :, :] = np.clip(img[190:, :, :].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.line(img, (100, 470), (295, 250), (235, 235, 235), 6)
    cv2.line(img, (540, 470), (345, 250), (235, 235, 235), 6)
    cal = CameraCalibration(status="calibrated")
    geo, sight = analyze_road_geometry(img, cal)
    assert geo.lighting_condition == "illuminated_night"
    assert geo.visibility_reliable is True
    assert geo.road_scene_status == "valid_road"
    assert sight.estimated_distance_m is not None


def test_headlight_glare_detected_and_severe_glare_withholds_sight_distance() -> None:
    img = _make_lane_frame(bg_lum=28, sky_lum=12, lane_lum=190)
    # Bright oncoming high-beam glare occupying ~12% of road/mid-frame ROI (>8% severe threshold)
    cv2.circle(img, (250, 275), 72, (255, 255, 255), -1)
    cv2.circle(img, (380, 275), 72, (255, 255, 255), -1)
    cal = CameraCalibration(status="calibrated")
    geo, sight = analyze_road_geometry(img, cal)
    assert geo.lighting_condition == "night_glare"
    assert geo.glare_detected is True
    assert geo.local_glare_ratio is not None and geo.local_glare_ratio >= 0.08
    assert geo.visibility_reliable is False
    assert sight.estimated_distance_m is None

    risk = calculate_risk(
        RiskRequest(
            vehicle_speed_kmh=55.0,
            speed_source="manual_test",
            available_sight_distance_m=sight.estimated_distance_m,
            visibility_status=geo.visibility_status,
        )
    )
    warns = WarningEngine(cooldown_seconds=0.0).evaluate([], geo, sight, risk)
    codes = [w.code for w in warns]
    assert "HEADLIGHT_GLARE" in codes
    # Must NOT emit duplicate generic RESTRICTED_VISIBILITY alongside HEADLIGHT_GLARE
    assert "RESTRICTED_VISIBILITY" not in codes


def test_poorly_lit_rural_road_extreme_shadows_flags_unreliable() -> None:
    # Mix of deep pitch-black shadows and bright blown-out patch inside road ROI -> high dark ratio + high std
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[180:460, :400, :] = 10
    img[180:460, 400:, :] = 225
    cal = CameraCalibration(status="assumed_defaults")
    geo, sight = analyze_road_geometry(img, cal)
    assert geo.dark_pixel_ratio is not None and geo.dark_pixel_ratio > 0.50
    assert geo.visibility_reliable is False
    assert sight.estimated_distance_m is None
    assert len(geo.visibility_limitation_reasons) >= 1


def test_pedestrian_at_night_emits_night_vru_warning_without_duplicate() -> None:
    img = _make_lane_frame(bg_lum=44, sky_lum=15, lane_lum=210)
    person = Detection(
        id="p1",
        class_id=0,
        label="person",
        category="vru",
        confidence=0.81,
        bbox=BoundingBox(x1=0.45, y1=0.50, x2=0.55, y2=0.78),
        in_road_corridor=True,
    )
    cal = CameraCalibration(status="assumed_defaults")
    geo, sight = analyze_road_geometry(img, cal, detections=[person])
    assert geo.lighting_condition in ("night_low_light", "night_glare", "illuminated_night")

    risk = calculate_risk(
        RiskRequest(
            vehicle_speed_kmh=40.0,
            speed_source="manual_test",
            available_sight_distance_m=sight.estimated_distance_m,
            nearest_obstacle_distance_m=15.0,
            nearest_obstacle_label="person",
            nearest_obstacle_in_corridor=True,
            nearest_obstacle_is_vru=True,
            visibility_status=geo.visibility_status,
        )
    )
    warns = WarningEngine(cooldown_seconds=0.0).evaluate([person], geo, sight, risk)
    codes = [w.code for w in warns]
    assert "NIGHT_VRU_HAZARD" in codes
    assert "CORRIDOR_VRU" not in codes


def test_daytime_road_and_pedestrian_preserve_daylight_behavior() -> None:
    img = _make_lane_frame(bg_lum=125, sky_lum=200, lane_lum=245)
    person = Detection(
        id="p2",
        class_id=0,
        label="person",
        category="vru",
        confidence=0.90,
        bbox=BoundingBox(x1=0.45, y1=0.50, x2=0.55, y2=0.78),
        in_road_corridor=True,
    )
    cal = CameraCalibration(status="calibrated")
    geo, sight = analyze_road_geometry(img, cal, detections=[person])
    assert geo.lighting_condition == "daylight"
    assert geo.glare_detected is False
    assert geo.visibility_reliable is True
    assert sight.estimated_distance_m is not None

    risk = calculate_risk(
        RiskRequest(
            vehicle_speed_kmh=40.0,
            speed_source="gps",
            available_sight_distance_m=sight.estimated_distance_m,
            visibility_status=geo.visibility_status,
        )
    )
    warns = WarningEngine(cooldown_seconds=0.0).evaluate([person], geo, sight, risk)
    codes = [w.code for w in warns]
    # Must NOT mislabel a daytime pedestrian as a night hazard
    assert "CORRIDOR_VRU" in codes
    assert "NIGHT_VRU_HAZARD" not in codes


def test_physics_escalates_severely_restricted_visibility_to_high() -> None:
    res = calculate_risk(
        RiskRequest(
            vehicle_speed_kmh=30.0,
            speed_source="gps",
            available_sight_distance_m=100.0,
            visibility_status="severely_restricted",
            surface_condition="dry",
        )
    )
    assert res.risk_level == "HIGH"
