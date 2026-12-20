"""Unit & API tests for NIGHTGUARD night-time headlight glare integration.

NOTE: Uses synthetic dark/glare/daylight test frames strictly for deterministic logic
verification. Does NOT claim field-validated night-time detection accuracy.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.database import HazardDatabase
from app.geometry import analyze_road_geometry
from app.nightguard import NightGuardEventStore, analyze_nightguard, create_nightguard_router
from app.schemas import BoundingBox, CameraCalibration, Detection, RiskAssessment, RiskAssumptions, SightDistanceEstimate
from app.warnings import WarningEngine


def _make_night_glare_frame(paired: bool = True, colored_neon: bool = False) -> np.ndarray:
    """Synthetic dark night frame (480x640) with bright approaching headlight pair(s)."""
    frame = np.full((480, 640, 3), 14, dtype=np.uint8)
    # Faint road edges
    cv2.line(frame, (100, 479), (260, 260), (65, 65, 65), 3)
    cv2.line(frame, (540, 479), (380, 260), (65, 65, 65), 3)
    color = (0, 0, 255) if colored_neon else (255, 255, 245)
    halo = (0, 0, 120) if colored_neon else (140, 140, 125)
    if paired:
        cv2.circle(frame, (265, 290), 42, halo, -1)
        cv2.circle(frame, (265, 290), 22, color, -1)
        cv2.circle(frame, (375, 290), 42, halo, -1)
        cv2.circle(frame, (375, 290), 22, color, -1)
    else:
        cv2.circle(frame, (320, 290), 12, color, -1)
    return cv2.GaussianBlur(frame, (9, 9), 0)


def _make_daylight_frame() -> np.ndarray:
    frame = np.full((480, 640, 3), 155, dtype=np.uint8)
    # Bright sky + white car roof should NOT trigger NIGHTGUARD
    frame[:180, :] = 235
    cv2.rectangle(frame, (260, 280), (380, 350), (250, 250, 250), -1)
    return frame


def test_daylight_scene_keeps_nightguard_inactive() -> None:
    frame = _make_daylight_frame()
    geo, _ = analyze_road_geometry(frame, CameraCalibration())
    ng = analyze_nightguard(frame, geo, [])
    assert ng.active is False
    assert ng.night_context is False
    assert ng.severity == "none"
    assert ng.glare_score == 0.0


def test_night_paired_headlight_glare_detected_and_corroborated() -> None:
    frame = _make_night_glare_frame(paired=True, colored_neon=False)
    # Supply synthetic vehicle box overlapping approaching headlights
    veh = Detection(
        id="v1",
        class_id=2,
        label="car",
        category="vehicle",
        confidence=0.86,
        bbox=BoundingBox(x1=0.36, y1=0.52, x2=0.64, y2=0.72),
        in_road_corridor=True,
        estimated_distance_m=28.0,
    )
    geo, sight = analyze_road_geometry(frame, CameraCalibration(), detections=[veh])
    ng = analyze_nightguard(frame, geo, [veh])
    assert ng.active is True
    assert ng.night_context is True
    assert ng.severity in ("moderate", "severe")
    assert ng.headlight_pairs_detected >= 1
    assert ng.linked_vehicle_count >= 1
    assert ng.driver_recommendation is not None
    assert "cannot control" in ng.disclaimer.lower()

    # Check non-duplicate enriched HEADLIGHT_GLARE warning with cooldown
    risk = RiskAssessment(
        risk_level="INSUFFICIENT_DATA",
        speed_available=False,
        speed_source="unavailable",
        limiting_constraint="insufficient_data",
        assumptions=RiskAssumptions(
            reaction_time_s=1.5,
            surface_condition="unknown",
            friction_coefficient_mu=0.45,
            friction_range_note="test",
            brake_efficiency=0.85,
            effective_deceleration_mps2=3.75,
            lateral_accel_limit_mps2=2.0,
            safety_factor=1.25,
        ),
    )
    we = WarningEngine(cooldown_seconds=6.0)
    w1 = we.evaluate([veh], geo, sight, risk, nightguard=ng)
    glare_alerts = [w for w in w1 if w.code == "HEADLIGHT_GLARE"]
    assert len(glare_alerts) == 1
    assert "NIGHTGUARD" in glare_alerts[0].message
    assert glare_alerts[0].speakable is True
    # Cooldown prevents repeated announcement on immediately subsequent frame
    w2 = we.evaluate([veh], geo, sight, risk, nightguard=ng)
    assert all(w.code != "HEADLIGHT_GLARE" for w in w2)


def test_colored_neon_spots_filtered_out_vs_white_headlights() -> None:
    frame = _make_night_glare_frame(paired=True, colored_neon=True)
    geo, _ = analyze_road_geometry(frame, CameraCalibration())
    ng = analyze_nightguard(frame, geo, [])
    # Red saturated spots fail white/yellow headlamp color filter
    assert ng.headlight_pairs_detected == 0
    assert ng.severity in ("none", "low")


def test_nightguard_store_and_authority_api_lifecycle(tmp_path: Path) -> None:
    db = HazardDatabase(str(tmp_path / "ng_test.db"))
    store = NightGuardEventStore(db.db_path, cooldown_seconds=15.0)
    app = FastAPI()
    app.include_router(create_nightguard_router(hazard_db=db, event_store=store))
    client = TestClient(app)

    assert client.get("/api/nightguard/events").json() == []
    assert client.get("/api/nightguard/summary").json()["total_events"] == 0

    frame = _make_night_glare_frame(paired=True, colored_neon=False)
    veh = Detection(
        id="v1",
        class_id=2,
        label="car",
        category="vehicle",
        confidence=0.86,
        bbox=BoundingBox(x1=0.36, y1=0.52, x2=0.64, y2=0.72),
        in_road_corridor=True,
    )
    geo, _ = analyze_road_geometry(frame, CameraCalibration(), detections=[veh])
    ng = analyze_nightguard(frame, geo, [veh])

    rec1 = store.maybe_record(ng, source_mode="live", frame_bgr=frame, latitude=17.441, longitude=78.382, segment_id="osm-1-seg-000")
    assert rec1 is not None and rec1.has_snapshot is True
    # Cooldown deduplicates immediate repeat
    rec_dup = store.maybe_record(ng, source_mode="live", frame_bgr=frame, latitude=17.441, longitude=78.382, segment_id="osm-1-seg-000")
    assert rec_dup is None

    events = client.get("/api/nightguard/events?include_snapshot=true").json()
    assert len(events) == 1
    assert events[0]["verification_status"] == "detected"
    assert events[0]["snapshot_data_url"].startswith("data:image/jpeg;base64,")

    summary = client.get("/api/nightguard/summary").json()
    assert summary["total_events"] == 1
    assert summary["by_verification"]["detected"] == 1
    assert summary["by_verification"]["confirmed_hazard"] == 0
    assert len(summary["hotspots"]) == 1
    assert summary["by_segment"]["osm-1-seg-000"] == 1
    assert len(summary["hourly_trend"]) == 24

    conf = client.patch(f"/api/nightguard/events/{rec1.id}/confirm", json={"verification_status": "confirmed_hazard", "reviewer_note": "Verified glare corridor"})
    assert conf.status_code == 200
    assert conf.json()["verification_status"] == "confirmed_hazard"
    assert client.get("/api/nightguard/summary").json()["by_verification"]["confirmed_hazard"] == 1

    assert client.delete(f"/api/nightguard/events/{rec1.id}").status_code == 200
    assert client.get("/api/nightguard/events").json() == []
