"""Unit tests for OpenCV road-scene validation, geometry, sight-distance refusal, and HazardDatabase."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from app.database import HazardDatabase, haversine_m
from app.geometry import analyze_road_geometry
from app.physics import calculate_risk
from app.schemas import BoundingBox, CameraCalibration, Detection, HazardCreate, RiskRequest
from app.warnings import WarningEngine


def test_uncalibrated_camera_refuses_to_invent_distance() -> None:
    img = np.full((480, 640, 3), 90, dtype=np.uint8)
    cv2.line(img, (100, 470), (295, 250), (240, 240, 240), 6)
    cv2.line(img, (540, 470), (345, 250), (240, 240, 240), 6)
    cal = CameraCalibration(status="uncalibrated")
    _geo, sight = analyze_road_geometry(img, cal)
    assert sight.estimated_distance_m is None
    assert sight.measurement_status == "unavailable"
    assert sight.unavailable_reason is not None


def test_blank_wall_is_rejected_as_non_road() -> None:
    img = np.full((360, 640, 3), 165, dtype=np.uint8)
    cal = CameraCalibration(status="assumed_defaults")
    geo, sight = analyze_road_geometry(img, cal)
    assert geo.road_scene_status == "non_road_or_invalid"
    assert geo.estimated_curve_radius_m is None
    assert sight.estimated_distance_m is None
    assert sight.measurement_status == "unavailable"


def test_dark_frame_flags_night_and_withholds_distance() -> None:
    img = np.full((360, 640, 3), 12, dtype=np.uint8)
    cal = CameraCalibration(status="assumed_defaults")
    geo, sight = analyze_road_geometry(img, cal)
    assert geo.lighting_condition == "night_low_light"
    assert geo.visibility_status == "severely_restricted"
    assert geo.road_scene_status == "non_road_or_invalid"
    assert geo.estimated_curve_radius_m is None
    assert sight.estimated_distance_m is None
    assert sight.unavailable_reason is not None


def test_indoor_scene_with_stray_edges_produces_insufficient_data() -> None:
    img = np.full((480, 640, 3), 110, dtype=np.uint8)
    # Add diagonal desk/wall lines that previously tricked curvature into ~184 m
    cv2.line(img, (100, 470), (210, 250), (235, 235, 235), 4)
    cv2.line(img, (540, 470), (260, 250), (235, 235, 235), 4)
    cal = CameraCalibration(status="assumed_defaults")
    geo, sight = analyze_road_geometry(
        img,
        cal,
        detections=[],
        indoor_object_labels=["chair", "laptop"],
    )
    assert geo.road_scene_status == "non_road_or_invalid"
    assert geo.estimated_curve_radius_m is None
    assert geo.corridor_polygon == []
    assert sight.estimated_distance_m is None

    # Downstream physics engine automatically produces INSUFFICIENT_DATA
    risk = calculate_risk(
        RiskRequest(
            vehicle_speed_kmh=50.0,
            speed_source="manual_test",
            available_sight_distance_m=sight.estimated_distance_m,
            estimated_curve_radius_m=geo.estimated_curve_radius_m,
        )
    )
    assert risk.risk_level == "INSUFFICIENT_DATA"
    assert risk.advisory_speed_kmh is None

    # Warnings suppress CURVE_AHEAD on non-road frames
    warns = WarningEngine(cooldown_seconds=0.0).evaluate([], geo, sight, risk)
    codes = {w.code for w in warns}
    assert "CURVE_AHEAD" not in codes
    assert "SCENE_NOT_VALID" in codes


def test_empty_straight_road_without_vehicles_is_valid() -> None:
    img = np.full((480, 640, 3), 90, dtype=np.uint8)
    cv2.line(img, (100, 470), (295, 250), (240, 240, 240), 6)
    cv2.line(img, (540, 470), (345, 250), (240, 240, 240), 6)
    cal = CameraCalibration(status="calibrated", camera_height_m=1.25, vertical_fov_deg=48.0)
    geo, sight = analyze_road_geometry(img, cal, detections=[])
    assert geo.road_scene_status == "valid_road"
    assert geo.left_lane_detected is True
    assert geo.right_lane_detected is True
    assert geo.lane_marking_visibility == "good"
    assert geo.curvature_direction == "straight"
    assert geo.estimated_curve_radius_m is None
    assert sight.measurement_status == "validated"
    assert sight.estimated_distance_m is not None


def test_curved_road_with_validated_lanes_estimates_proxy_radius() -> None:
    img = np.full((480, 640, 3), 90, dtype=np.uint8)
    # Shifted converging trapezoid (vanishing point right of center)
    cv2.line(img, (120, 475), (380, 255), (245, 245, 245), 6)
    cv2.line(img, (560, 475), (435, 255), (245, 245, 245), 6)
    cal = CameraCalibration(status="assumed_defaults", camera_height_m=1.25, vertical_fov_deg=48.0)
    geo, sight = analyze_road_geometry(img, cal)
    assert geo.road_scene_status == "valid_road"
    assert geo.curvature_direction == "right"
    assert geo.estimated_curve_radius_m is not None
    assert geo.curve_radius_reliable is False  # assumed defaults => not validated calibrated radius
    assert sight.measurement_status == "estimated_uncertain"
    assert sight.estimated_distance_m is not None


def test_unmarked_empty_rural_road_reports_uncertain_not_fake_metrics() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Bright sky above, textured muted rural road below, no lane markings or vehicles
    img[:210, :, :] = 205
    rng = np.random.default_rng(42)
    img[210:, :, :] = rng.integers(60, 125, size=(270, 640, 3), dtype=np.uint8)
    cal = CameraCalibration(status="assumed_defaults")
    geo, sight = analyze_road_geometry(img, cal, detections=[])
    assert geo.road_scene_status == "uncertain_road"
    assert geo.estimated_curve_radius_m is None
    assert sight.estimated_distance_m is None
    assert sight.measurement_status == "unavailable"


def test_unmarked_road_with_vehicle_allows_road_scene_without_fake_radius() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:210, :, :] = 200
    rng = np.random.default_rng(7)
    img[210:, :, :] = rng.integers(60, 125, size=(270, 640, 3), dtype=np.uint8)
    car = Detection(
        id="det-1",
        class_id=2,
        label="car",
        category="vehicle",
        confidence=0.88,
        bbox=BoundingBox(x1=0.40, y1=0.48, x2=0.60, y2=0.72),
        in_road_corridor=True,
    )
    cal = CameraCalibration(status="assumed_defaults")
    geo, sight = analyze_road_geometry(img, cal, detections=[car])
    assert geo.road_scene_status == "valid_road"
    assert geo.estimated_curve_radius_m is None  # no validated lane pair => never invent radius
    assert sight.measurement_status == "estimated_uncertain"
    assert sight.estimated_distance_m is not None


def test_hazard_database_deduplication_verification_and_recommendations() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = HazardDatabase(str(Path(tmp) / "test.db"))
        assert db.list_hazards() == []
        assert db.generate_infrastructure_recommendations() == []

        h1, dedup1 = db.create_or_deduplicate(
            HazardCreate(
                latitude=12.9716,
                longitude=77.5946,
                gps_accuracy_m=8.0,
                category="restricted_visibility",
                description="Low sight-line near vegetation bend",
                confidence=0.78,
                source_mode="live",
                evidence_summary="Contrast score 0.24",
            )
        )
        assert dedup1 is False
        assert h1.report_count == 1
        assert h1.verification_status == "unverified"

        h2, dedup2 = db.create_or_deduplicate(
            HazardCreate(
                latitude=12.9717,
                longitude=77.59465,
                gps_accuracy_m=6.0,
                category="restricted_visibility",
                description="Repeated observation",
                confidence=0.84,
                source_mode="live",
                evidence_summary="Contrast score 0.22",
            )
        )
        assert dedup2 is True
        assert h2.id == h1.id
        assert h2.report_count == 2
        assert h2.confidence == 0.84

        verified = db.verify_hazard(h1.id, "verified", "Confirmed by field engineer")
        assert verified is not None and verified.verification_status == "verified"

        nearby = db.find_nearby(12.9720, 77.5946, radius_m=200.0)
        assert len(nearby) == 1
        assert nearby[0].distance_from_user_m is not None
        assert haversine_m(12.9716, 77.5946, 12.9720, 77.5946) < 100.0

        recs = db.generate_infrastructure_recommendations()
        assert len(recs) == 1
        assert recs[0].linked_hazard_ids == [h1.id]
        assert recs[0].requires_human_verification is True
