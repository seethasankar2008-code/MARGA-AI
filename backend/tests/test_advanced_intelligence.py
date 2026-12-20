"""Tests for SIGHTLINE advanced road intelligence modules (Modules 1–6).

Covers curve intelligence (camera vs map-predicted, straight/gradual/sharp/hairpin/blind),
multi-object IoU tracking, lane-aware oncoming/wrong-way/overtaking/TTC logic,
prioritized driver warnings, and persistent authority action-tracking API.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.action_tracking import create_authority_router
from app.curve_intelligence import analyze_curve_intelligence
from app.database import HazardDatabase
from app.highway_schemas import HighwaySegment, LatLon
from app.schemas import BoundingBox, Detection, RiskAssessment, RiskAssumptions, RoadGeometry, SightDistanceEstimate
from app.traffic_intelligence import analyze_traffic_intelligence
from app.tracker import SimpleIoUTracker, compute_iou
from app.warnings import WarningEngine


def _make_geometry(
    *,
    scene: str = "valid_road",
    direction: str = "straight",
    radius_m: float | None = None,
    vis: str = "clear",
    vis_reliable: bool = True,
    lane_vis: str = "good",
) -> RoadGeometry:
    return RoadGeometry(
        corridor_polygon=[[0.15, 0.98], [0.38, 0.56], [0.62, 0.56], [0.85, 0.98]] if scene == "valid_road" else [],
        lane_marking_visibility=lane_vis,  # type: ignore[arg-type]
        curvature_direction=direction,  # type: ignore[arg-type]
        estimated_curve_radius_m=radius_m,
        mean_luminance=130.0,
        contrast_score=0.7,
        glare_ratio=0.01,
        visibility_index=0.8 if vis == "clear" else 0.3,
        visibility_status=vis,  # type: ignore[arg-type]
        visibility_reliable=vis_reliable,
        road_scene_status=scene,  # type: ignore[arg-type]
        measurement_status="estimated_uncertain" if scene == "valid_road" else "unavailable",
    )


def _make_risk(level: str = "INSUFFICIENT_DATA") -> RiskAssessment:
    return RiskAssessment(
        risk_level=level,  # type: ignore[arg-type]
        speed_available=False,
        speed_source="unavailable",
        limiting_constraint="insufficient_data",
        assumptions=RiskAssumptions(
            reaction_time_s=1.5,
            surface_condition="dry",
            friction_coefficient_mu=0.7,
            friction_range_note="test",
            brake_efficiency=0.85,
            effective_deceleration_mps2=5.8,
            lateral_accel_limit_mps2=2.0,
            safety_factor=1.25,
        ),
    )


def _make_det(
    det_id: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label: str = "car",
    cat: str = "vehicle",
    dist_m: float | None = None,
    in_corr: bool = True,
) -> Detection:
    return Detection(
        id=det_id,
        class_id=2,
        label=label,
        category=cat,  # type: ignore[arg-type]
        confidence=0.88,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        in_road_corridor=in_corr,
        estimated_distance_m=dist_m,
    )


def test_curve_intelligence_classifies_severities_and_map_prediction() -> None:
    assert analyze_curve_intelligence(_make_geometry(direction="straight")).severity == "straight"
    assert analyze_curve_intelligence(_make_geometry(direction="left", radius_m=160.0)).severity == "gradual"

    sharp = analyze_curve_intelligence(_make_geometry(direction="right", radius_m=70.0))
    assert sharp.severity == "sharp"
    assert sharp.blind_curve_suspected is True
    assert sharp.source == "camera_detected"

    hairpin = analyze_curve_intelligence(_make_geometry(direction="left", radius_m=32.0))
    assert hairpin.severity == "hairpin"
    assert hairpin.blind_curve_suspected is True

    # Non-road frame stays unknown with zero fabricated score
    non_road = analyze_curve_intelligence(_make_geometry(scene="non_road_or_invalid"))
    assert non_road.severity == "unknown"
    assert non_road.source == "unavailable"
    assert non_road.road_condition_risk_score is None

    # Map-predicted curve ahead when GPS + real OSM segment are supplied on non-visible road
    osm_seg = HighwaySegment(
        segment_id="osm-77-seg-000",
        road_ref="NH-44",
        road_classification="trunk",
        start=LatLon(lat=17.400, lon=78.400),
        end=LatLon(lat=17.403, lon=78.400),
        midpoint=LatLon(lat=17.4015, lon=78.400),
        coordinates=[LatLon(lat=17.400, lon=78.400), LatLon(lat=17.403, lon=78.400)],
        length_m=330.0,
        max_bearing_change_deg=48.0,
        estimated_curve_radius_m=62.0,
        curvature_class="sharp",
    )
    mp = analyze_curve_intelligence(
        _make_geometry(scene="uncertain_road"),
        gps_lat=17.3995,
        gps_lon=78.400,
        osm_segments=[osm_seg],
    )
    assert mp.source == "map_predicted"
    assert mp.severity == "sharp"
    assert mp.map_predicted_curve is not None
    assert "not yet confirmed by camera" in mp.confidence_note.lower()


def test_tracker_maintains_persistent_ids_and_detects_wrong_way_and_ttc() -> None:
    tracker = SimpleIoUTracker()
    geom = _make_geometry(scene="valid_road", direction="straight", lane_vis="good")

    # Frame 1: single vehicle inside left ego lane (LHT) -> uncertain on single frame
    d1 = [_make_det("f1", 0.30, 0.55, 0.42, 0.72, dist_m=40.0)]
    t1 = tracker.update(d1, timestamp_s=1.0, source_mode="live")
    tid = d1[0].track_id
    assert tid is not None
    ti1 = analyze_traffic_intelligence(d1, t1, geom, vehicle_speed_kmh=36.0)
    assert ti1.ego_lane_vehicles == 1
    assert ti1.wrong_way_detected is False
    assert ti1.vehicles[0].movement_direction == "uncertain"

    # Frame 2 & 3: same vehicle closing rapidly in ego lane (~20 m/s > ego 10 m/s)
    d2 = [_make_det("f2", 0.30, 0.56, 0.43, 0.74, dist_m=30.0)]
    tracker.update(d2, timestamp_s=1.5, source_mode="live")
    assert d2[0].track_id == tid

    d3 = [_make_det("f3", 0.29, 0.57, 0.44, 0.76, dist_m=20.0)]
    t3 = tracker.update(d3, timestamp_s=2.0, source_mode="live")
    assert d3[0].track_id == tid

    ti3 = analyze_traffic_intelligence(d3, t3, geom, vehicle_speed_kmh=36.0)
    assert ti3.wrong_way_detected is True
    assert ti3.min_ttc_s is not None and 0.5 <= ti3.min_ttc_s <= 2.0

    # Opposite-lane vehicle far away & slow should NOT trigger danger alert
    tr_opp = SimpleIoUTracker()
    o1 = [_make_det("o1", 0.62, 0.56, 0.72, 0.68, dist_m=65.0)]
    tr_opp.update(o1, timestamp_s=1.0, source_mode="live")
    o2 = [_make_det("o2", 0.62, 0.56, 0.72, 0.685, dist_m=62.0)]
    to2 = tr_opp.update(o2, timestamp_s=1.5, source_mode="live")
    ti_opp = analyze_traffic_intelligence(o2, to2, geom, vehicle_speed_kmh=36.0)
    assert ti_opp.opposite_lane_vehicles == 1
    assert ti_opp.wrong_way_detected is False
    assert ti_opp.oncoming_risk_elevated is False

    # Poor lane markings -> lane_zone marked uncertain
    unc_geom = _make_geometry(scene="valid_road", lane_vis="poor")
    ti_unc = analyze_traffic_intelligence(o2, to2, unc_geom, vehicle_speed_kmh=36.0)
    assert ti_unc.analysis_reliable is False
    assert ti_unc.uncertain_vehicles == 1

    # IoU sanity
    assert compute_iou(BoundingBox(x1=0, y1=0, x2=1, y2=1), BoundingBox(x1=0, y1=0, x2=1, y2=1)) == 1.0
    assert compute_iou(BoundingBox(x1=0, y1=0, x2=0.2, y2=0.2), BoundingBox(x1=0.8, y1=0.8, x2=1, y2=1)) == 0.0


def test_driver_warnings_prioritize_critical_wrong_way_and_blind_curve() -> None:
    we = WarningEngine(cooldown_seconds=6.0)
    geom = _make_geometry(scene="valid_road", direction="left", radius_m=38.0)
    sight = SightDistanceEstimate(
        estimated_distance_m=28.0,
        method="test",
        calibration_status="assumed_defaults",
        limiting_factor="curve",
    )
    curve = analyze_curve_intelligence(geom)

    tracker = SimpleIoUTracker()
    for i, dist in enumerate((40.0, 30.0, 20.0)):
        dets = [_make_det(f"d{i}", 0.30, 0.56, 0.43, 0.74 + i * 0.01, dist_m=dist)]
        tr = tracker.update(dets, timestamp_s=1.0 + i * 0.5)
    traffic = analyze_traffic_intelligence(dets, tr, geom, vehicle_speed_kmh=30.0)

    emitted = we.evaluate(dets, geom, sight, _make_risk(), curve_intel=curve, traffic_intel=traffic)
    codes = [w.code for w in emitted]
    assert "WRONG_WAY_VEHICLE" in codes
    assert "BLIND_CURVE_AHEAD" in codes
    assert emitted[0].severity == "critical"


def test_authority_action_tracking_lifecycle_and_published_alerts(tmp_path: Path) -> None:
    db = HazardDatabase(str(tmp_path / "auth_test.db"))
    app = FastAPI()
    app.include_router(create_authority_router(hazard_db=db))
    client = TestClient(app)

    assert client.get("/api/authority/actions").json() == []
    assert client.get("/api/authority/alerts/active").json() == []

    created = client.post(
        "/api/authority/actions",
        json={
            "title": "Install chevron curve boards",
            "action_type": "curve_warning_signs",
            "priority": "high",
            "priority_reason": "Sharp curve radius ~62 m with poor visibility",
            "evidence_summary": "OSM segment osm-77-seg-000",
            "segment_id": "osm-77-seg-000",
        },
    )
    assert created.status_code == 200
    aid = created.json()["id"]
    assert created.json()["status"] == "pending_inspection"
    assert created.json()["driver_alert_published"] is False

    # Publish driver alert and override priority
    patched = client.patch(
        f"/api/authority/actions/{aid}",
        json={
            "status": "under_review",
            "priority": "critical",
            "officer_name": "Officer A",
            "driver_alert_published": True,
            "driver_alert_message": "Sharp bend ahead — reduce speed",
        },
    )
    assert patched.status_code == 200
    assert patched.json()["priority"] == "critical"
    assert len(client.get("/api/authority/alerts/active").json()) == 1

    # Resolving removes it from active driver alerts
    resolved = client.patch(f"/api/authority/actions/{aid}", json={"status": "resolved"})
    assert resolved.status_code == 200
    assert client.get("/api/authority/alerts/active").json() == []

    assert client.delete(f"/api/authority/actions/{aid}").status_code == 200
    assert client.get("/api/authority/actions").json() == []
