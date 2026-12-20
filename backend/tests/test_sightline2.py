"""Unit and integration tests for SIGHTLINE 2.0 backend modules.

NOTE: Uses deterministic synthetic Overpass JSON fixtures strictly for offline automated
testing. These fixtures are NOT loaded by the live application.
"""

from __future__ import annotations

import math
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.data_provenance import get_provenance_registry
from app.database import HazardDatabase, haversine_m
from app.hazard_association import associate_hazards_with_segments, point_to_segment_distance_m
from app.highway_router import create_highway_router
from app.highway_schemas import HighwaySegment, LatLon
from app.intervention_engine import recommend_interventions
from app.osm_service import OSMService, build_overpass_query, validate_bbox
from app.priority_engine import rank_segments_for_priority
from app.risk_explanation import build_risk_explanation
from app.road_segmentation import (
    compute_curvature_metrics,
    parse_lanes,
    parse_lit,
    parse_maxspeed_kmh,
    parse_width_m,
    polyline_length_m,
    segment_osm_data,
    slice_polyline,
)
from app.safe_speed import compute_segment_safe_speed
from app.schemas import HazardCreate
from app.segment_risk import RiskModelProtocol, WeightedBaselineRiskModel


def _make_straight_coords(start_lat: float, start_lon: float, length_m: float, steps: int = 10) -> list[dict[str, float]]:
    """Generate a straight north-south test polyline (fixture only)."""
    dlat_total = length_m / 111_320.0
    return [
        {"lat": round(start_lat + dlat_total * (i / steps), 7), "lon": start_lon}
        for i in range(steps + 1)
    ]


def _make_curved_coords(start_lat: float, start_lon: float, radius_m: float = 55.0) -> list[dict[str, float]]:
    """Generate a 90-degree circular arc test polyline (fixture only)."""
    cos_lat = math.cos(math.radians(start_lat))
    pts: list[dict[str, float]] = []
    for deg in range(0, 95, 10):
        rad = math.radians(deg)
        dx = radius_m * math.sin(rad)
        dy = radius_m * (1.0 - math.cos(rad))
        pts.append(
            {
                "lat": round(start_lat + dy / 111_320.0, 7),
                "lon": round(start_lon + dx / (111_320.0 * cos_lat), 7),
            }
        )
    return pts


def _fixture_overpass_payload() -> dict[str, Any]:
    straight_geom = _make_straight_coords(17.4000, 78.4000, 1100.0, steps=11)
    curve_geom = _make_curved_coords(17.4100, 78.4000, radius_m=55.0)
    # Branching side road sharing node 1005 to form a real topological junction
    junction_pt = straight_geom[5]
    side_geom = [
        junction_pt,
        {"lat": junction_pt["lat"], "lon": round(junction_pt["lon"] + 0.002, 7)},
    ]
    return {
        "version": 0.6,
        "elements": [
            {
                "type": "way",
                "id": 1001,
                "nodes": [1000 + i for i in range(len(straight_geom))],
                "tags": {
                    "highway": "trunk",
                    "ref": "NH-65",
                    "name": "Test Corridor Main",
                    "maxspeed": "80",
                    "surface": "asphalt",
                    "lit": "yes",
                    "lanes": "4",
                },
                "geometry": straight_geom,
            },
            {
                "type": "way",
                "id": 1002,
                "nodes": [2000 + i for i in range(len(curve_geom))],
                "tags": {
                    "highway": "tertiary",
                    "name": "Test Bend Road",
                    "surface": "gravel",
                    "lit": "no",
                    "width": "4.8 m",
                    # maxspeed & lanes intentionally missing
                },
                "geometry": curve_geom,
            },
            {
                "type": "way",
                "id": 1003,
                "nodes": [1005, 3001],
                "tags": {"highway": "unclassified"},
                "geometry": side_geom,
            },
            {
                "type": "node",
                "id": 5001,
                "lat": straight_geom[5]["lat"] + 0.001,
                "lon": straight_geom[5]["lon"] + 0.001,
                "tags": {"place": "village", "name": "Fixture Village"},
            },
        ],
    }


def test_provenance_registry_is_valid_and_honest() -> None:
    entries = get_provenance_registry(osm_mode="on_demand", hazard_count=0)
    by_id = {e.source_id: e for e in entries}
    assert by_id["osm_overpass"].connection_status == "on_demand"
    assert by_id["osm_overpass"].mode == "unavailable"
    assert by_id["irad_crash_records"].connection_status == "not_connected"
    assert by_id["irad_crash_records"].mode == "unavailable"
    assert by_id["weather_traffic_feeds"].connection_status == "not_connected"
    assert by_id["weather_traffic_feeds"].mode == "unavailable"


def test_osm_service_bbox_validation_cache_and_offline_fallback(tmp_path: Path) -> None:
    assert validate_bbox(17.5, 78.4, 17.4, 78.5) is not None
    assert validate_bbox(17.0, 78.0, 17.6, 78.5) is not None
    assert validate_bbox(17.4, 78.4, 17.45, 78.45) is None
    q = build_overpass_query(17.4, 78.4, 17.45, 78.45)
    assert "way[\"highway\"" in q
    assert "out body geom qt;" in q

    svc = OSMService(cache_dir=tmp_path)
    fixture = _fixture_overpass_payload()

    # 1. Live fetch writes cache
    with patch.object(svc, "_execute_http_query", return_value=fixture) as mock_http:
        res1 = svc.fetch_corridor(17.4, 78.4, 17.43, 78.43)
        assert res1.source_status == "live_osm"
        assert res1.cache_hit is False
        assert mock_http.call_count == 1

    # 2. Second fetch hits disk cache without HTTP
    with patch.object(svc, "_execute_http_query") as mock_http2:
        res2 = svc.fetch_corridor(17.4, 78.4, 17.43, 78.43)
        assert res2.source_status == "cached_osm"
        assert res2.cache_hit is True
        assert mock_http2.call_count == 0

    # 3. Forced refresh offline falls back gracefully to cached response
    with patch.object(svc, "_execute_http_query", side_effect=urllib.error.URLError("offline")):
        res3 = svc.fetch_corridor(17.4, 78.4, 17.43, 78.43, force_refresh=True)
        assert res3.source_status == "cached_osm"
        assert res3.cache_hit is True
        assert res3.error_message is not None and "cached" in res3.error_message.lower()

    # 4. Uncached bbox offline returns unavailable with zero fake data
    with patch.object(svc, "_execute_http_query", side_effect=urllib.error.URLError("offline")):
        res4 = svc.fetch_corridor(17.5, 78.5, 17.52, 78.52)
        assert res4.source_status == "unavailable"
        assert res4.data is None
        assert res4.error_message is not None


def test_road_segmentation_slicing_curvature_and_tags() -> None:
    assert parse_maxspeed_kmh("60 km/h") == 60.0
    assert parse_maxspeed_kmh("50 mph") == pytest.approx(80.5, abs=0.2)
    assert parse_maxspeed_kmh("signals") is None
    assert parse_width_m("7.5 m") == 7.5
    assert parse_width_m("20 ft") == pytest.approx(6.1, abs=0.05)
    assert parse_lanes("4") == 4
    assert parse_lanes("invalid") is None
    assert parse_lit("yes") is True
    assert parse_lit("no") is False
    assert parse_lit("maybe") is None

    # Slicing a 1100 m polyline into 400 m chunks yields 3 segments
    straight = [LatLon(lat=p["lat"], lon=p["lon"]) for p in _make_straight_coords(17.4, 78.4, 1100.0, 11)]
    chunks = slice_polyline(straight, 400.0)
    assert len(chunks) == 3
    total_sliced = sum(polyline_length_m(c) for c in chunks)
    assert total_sliced == pytest.approx(polyline_length_m(straight), rel=0.01)

    # Curvature of a 55 m radius arc should detect sharp curve & reasonable radius
    arc = [LatLon(lat=p["lat"], lon=p["lon"]) for p in _make_curved_coords(17.41, 78.4, radius_m=55.0)]
    max_chg, total_chg, r_est, cls = compute_curvature_metrics(arc)
    assert max_chg >= 8.0
    assert total_chg >= 60.0
    assert r_est is not None and 35.0 <= r_est <= 75.0
    assert cls in ("sharp", "moderate")

    segs = segment_osm_data(_fixture_overpass_payload(), segment_length_m=400.0)
    way_1001 = [s for s in segs if s.osm_way_id == 1001]
    way_1002 = [s for s in segs if s.osm_way_id == 1002]
    assert len(way_1001) == 3
    assert len(way_1002) == 1
    assert way_1001[0].posted_speed_limit_kmh == 80.0
    assert "road_width_m" in way_1001[0].missing_attributes
    assert way_1002[0].posted_speed_limit_kmh is None
    assert "posted_speed_limit_kmh" in way_1002[0].missing_attributes
    assert "lanes" in way_1002[0].missing_attributes
    assert any((s.nearest_junction_m or 9999.0) < 100.0 for s in way_1001)
    assert any(s.nearest_settlement_name == "Fixture Village" for s in way_1001)


def test_hazard_association_snaps_without_double_counting(tmp_path: Path) -> None:
    db = HazardDatabase(str(tmp_path / "test_hazards.db"))
    segs = segment_osm_data(_fixture_overpass_payload(), segment_length_m=500.0)
    target = segs[0]

    # Log one real hazard directly on target midpoint and one far away
    db.create_or_deduplicate(
        HazardCreate(
            latitude=target.midpoint.lat,
            longitude=target.midpoint.lon,
            gps_accuracy_m=10.0,
            category="restricted_visibility",
            description="Fog bank observed on straight corridor",
            confidence=0.85,
            source_mode="live",
            evidence_summary="Low visibility frame",
        )
    )
    # Duplicate inside 40m merges into same record (still 1 unique row)
    db.create_or_deduplicate(
        HazardCreate(
            latitude=target.midpoint.lat + 0.00005,
            longitude=target.midpoint.lon,
            gps_accuracy_m=10.0,
            category="restricted_visibility",
            description="Repeated fog observation",
            confidence=0.90,
            source_mode="live",
            evidence_summary="Low visibility frame 2",
        )
    )
    # Far hazard outside snap tolerance
    db.create_or_deduplicate(
        HazardCreate(
            latitude=17.5000,
            longitude=78.5000,
            gps_accuracy_m=12.0,
            category="obstacle",
            description="Distant hazard",
            confidence=0.80,
            source_mode="live",
            evidence_summary="Far road",
        )
    )
    # Dismissed hazard should be ignored
    dismissed_rec, _ = db.create_or_deduplicate(
        HazardCreate(
            latitude=target.midpoint.lat,
            longitude=target.midpoint.lon,
            gps_accuracy_m=10.0,
            category="animal_on_road",
            description="False alarm",
            confidence=0.5,
            source_mode="live",
            evidence_summary="Dismissed",
        )
    )
    db.verify_hazard(dismissed_rec.id, "dismissed", "Test dismissal")

    assert point_to_segment_distance_m(target.midpoint, target.start, target.end) < 20.0
    updated, by_seg, unmatched = associate_hazards_with_segments(segs, db.list_hazards())
    matched_target = next(s for s in updated if s.segment_id == target.segment_id)
    assert matched_target.hazard_observation_count == 1
    assert len(by_seg[target.segment_id]) == 1
    assert unmatched == 1


def test_risk_explanation_safe_speed_interventions_and_priority() -> None:
    model: RiskModelProtocol = WeightedBaselineRiskModel()
    segs = segment_osm_data(_fixture_overpass_payload(), segment_length_m=500.0)
    curved = next(s for s in segs if s.osm_way_id == 1002)
    straight = next(s for s in segs if s.osm_way_id == 1001)

    curved_risk = model.assess_segment(curved)
    straight_risk = model.assess_segment(straight)
    assert curved_risk.risk_score is not None and straight_risk.risk_score is not None
    assert curved_risk.risk_score > straight_risk.risk_score
    assert any(f.dimension == "historical_crash" and f.evidence_tier == "missing" for f in curved_risk.factors)

    # Low completeness segment returns INSUFFICIENT_DATA
    bare_seg = HighwaySegment(
        segment_id="bare-001",
        road_classification="unclassified",
        start=LatLon(lat=17.4, lon=78.4),
        end=LatLon(lat=17.402, lon=78.4),
        midpoint=LatLon(lat=17.401, lon=78.4),
        coordinates=[LatLon(lat=17.4, lon=78.4)],
        length_m=200.0,
        curvature_class="unknown",
    )
    bare_risk = model.assess_segment(bare_seg)
    assert bare_risk.risk_category == "INSUFFICIENT_DATA"
    assert bare_risk.risk_score is None

    # Explainability makes zero fabricated crash claims
    expl = build_risk_explanation(curved, curved_risk)
    assert "not an empirically calibrated crash probability" in " ".join(expl.uncertainty_notes).lower()
    assert "zero claims about past accidents" in " ".join(expl.uncertainty_notes).lower()

    # Safe speed: unavailable when both curve radius & sight distance missing
    ss_straight = compute_segment_safe_speed(straight)
    assert ss_straight.available is False
    assert ss_straight.advisory_speed_kmh is None

    # Safe speed: curved segment produces advisory speed; capped by official speed limit if present
    ss_curved = compute_segment_safe_speed(curved)
    assert ss_curved.available is True
    assert ss_curved.advisory_speed_kmh is not None and 10.0 <= ss_curved.advisory_speed_kmh <= 60.0

    capped_seg = curved.model_copy(update={"posted_speed_limit_kmh": 30.0})
    ss_capped = compute_segment_safe_speed(capped_seg)
    assert ss_capped.advisory_speed_kmh is not None and ss_capped.advisory_speed_kmh <= 30.0

    # Interventions & priority
    curved_ints = recommend_interventions(curved, curved_risk)
    assert len(curved_ints) >= 1
    assert all(i.estimated_cost_inr is None for i in curved_ints)
    bare_ints = recommend_interventions(bare_seg, bare_risk)
    assert bare_ints[0].target_risk_dimension == "data_completeness"

    # Trunk road gets high-speed calming caveat
    high_risk_trunk = straight.model_copy(update={"curvature_class": "sharp", "max_bearing_change_deg": 50.0, "estimated_curve_radius_m": 60.0})
    hr_trunk_risk = model.assess_segment(high_risk_trunk)
    trunk_ints = recommend_interventions(high_risk_trunk, hr_trunk_risk)
    assert any("avoid abrupt speed humps" in i.road_class_applicability.lower() for i in trunk_ints)

    ranked = rank_segments_for_priority(
        [straight, bare_seg, curved],
        {straight.segment_id: straight_risk, bare_seg.segment_id: bare_risk, curved.segment_id: curved_risk},
        {straight.segment_id: [], bare_seg.segment_id: bare_ints, curved.segment_id: curved_ints},
        top_n=10,
    )
    assert ranked[0].segment_id == curved.segment_id
    assert ranked[-1].segment_id == bare_seg.segment_id
    assert ranked[-1].priority_score is None


def test_highway_router_end_to_end_with_mocked_overpass(tmp_path: Path) -> None:
    db = HazardDatabase(str(tmp_path / "router_hazards.db"))
    osm = OSMService(cache_dir=tmp_path / "osm_cache")
    app = FastAPI()
    app.include_router(create_highway_router(hazard_db=db, osm_service=osm))
    client = TestClient(app)

    # Initial health state before any analysis
    h0 = client.get("/api/system/health")
    assert h0.status_code == 200
    assert h0.json()["corridor_loaded"] is False
    assert h0.json()["segments_count"] == 0

    # 404 on unknown segment
    assert client.get("/api/roads/segments/nonexistent").status_code == 404

    # Run corridor analysis using mocked Overpass response
    with patch.object(osm, "_execute_http_query", return_value=_fixture_overpass_payload()):
        r = client.post(
            "/api/roads/segments/analyze",
            json={"south": 17.395, "west": 78.395, "north": 17.415, "east": 78.410, "segment_length_m": 500.0},
        )
    assert r.status_code == 200
    summary = r.json()
    assert summary["source_status"] == "live_osm"
    assert summary["total_segments"] >= 4

    segs = client.get("/api/roads/segments").json()
    assert len(segs) == summary["total_segments"]
    seg_id = segs[0]["segment_id"]

    assert client.get(f"/api/roads/segments/{seg_id}").status_code == 200
    risks = client.get("/api/risk/segments").json()
    assert len(risks) == len(segs)

    expl = client.get(f"/api/risk/segments/{seg_id}/explanation")
    assert expl.status_code == 200
    assert "narrative" in expl.json()

    speed = client.get(f"/api/speed/segments/{seg_id}?available_sight_distance_m=60&weather_condition=rain")
    assert speed.status_code == 200
    assert speed.json()["available"] is True
    assert speed.json()["surface_condition"] == "wet"

    prio = client.get("/api/interventions/priority?top_n=5")
    assert prio.status_code == 200
    assert 1 <= len(prio.json()) <= 5

    ints = client.get(f"/api/interventions/segments/{seg_id}")
    assert ints.status_code == 200

    haz = client.get("/api/monitoring/hazards")
    assert haz.status_code == 200
    assert haz.json() == []

    h1 = client.get("/api/system/health").json()
    assert h1["corridor_loaded"] is True
    assert h1["segments_count"] == len(segs)
    assert h1["last_osm_source_status"] == "live_osm"

    # Offline uncached bbox returns unavailable cleanly and clears corridor state
    with patch.object(osm, "_execute_http_query", side_effect=urllib.error.URLError("no network")):
        r_off = client.post(
            "/api/roads/segments/analyze",
            json={"south": 17.50, "west": 78.50, "north": 17.52, "east": 78.52, "segment_length_m": 500.0},
        )
    assert r_off.status_code == 200
    assert r_off.json()["source_status"] == "unavailable"
    assert r_off.json()["total_segments"] == 0
    assert client.get("/api/roads/segments").json() == []


def test_geocode_location_clamping_padding_and_offline_handling(tmp_path: Path) -> None:
    osm = OSMService(cache_dir=tmp_path / "osm_cache")
    app = FastAPI()
    app.include_router(create_highway_router(osm_service=osm))
    client = TestClient(app)

    fake_nominatim = [
        {
            "place_id": 101,
            "display_name": "Fixture Large District",
            "category": "boundary",
            "type": "administrative",
            "lat": "18.0",
            "lon": "79.0",
            "boundingbox": ["17.5", "18.5", "78.4", "79.6"],  # 1.0° x 1.2° > 0.25°
        },
        {
            "place_id": 102,
            "display_name": "Fixture Highway Junction",
            "category": "highway",
            "type": "motorway_junction",
            "lat": "17.44",
            "lon": "78.38",
            "boundingbox": ["17.4399", "17.4401", "78.3799", "78.3801"],  # tiny point
        },
    ]

    with patch.object(osm, "_execute_nominatim_query", return_value=fake_nominatim):
        r = client.get("/api/roads/geocode?q=Fixture")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert len(data["results"]) == 2
    large = data["results"][0]
    assert large["bbox_adjusted"] is True
    assert (large["north"] - large["south"]) <= 0.25
    assert (large["east"] - large["west"]) <= 0.25
    assert "exceeds 0.25° limit" in (large["adjustment_note"] or "")
    small = data["results"][1]
    assert small["bbox_adjusted"] is True
    assert (small["north"] - small["south"]) >= 0.019

    with patch.object(osm, "_execute_nominatim_query", return_value=[]):
        r_empty = client.get("/api/roads/geocode?q=NowherePlaceXYZ")
    assert r_empty.status_code == 200
    assert r_empty.json()["status"] == "no_results"

    with patch.object(osm, "_execute_nominatim_query", side_effect=urllib.error.URLError("offline")):
        r_down = client.get("/api/roads/geocode?q=Warangal")
    assert r_down.status_code == 200
    assert r_down.json()["status"] == "unavailable"
    assert r_down.json()["results"] == []
