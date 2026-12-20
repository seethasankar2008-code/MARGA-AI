"""End-to-end tests for MARGA AI Authority Portal & driver-to-authority event pipeline."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.action_tracking import SpeedRiskEventStore, create_authority_router
from app.database import HazardDatabase
from app.nightguard import NightGuardAnalysis, NightGuardEventStore
from app.physics import calculate_risk
from app.schemas import HazardCreate, RiskRequest


def test_driver_to_authority_end_to_end_overview_and_report(tmp_path: Path) -> None:
    db = HazardDatabase(str(tmp_path / "portal.db"))
    sp_store = SpeedRiskEventStore(db.db_path, cooldown_seconds=0.0)
    ng_store = NightGuardEventStore(db.db_path, cooldown_seconds=0.0)

    app = FastAPI()
    app.include_router(
        create_authority_router(
            hazard_db=db,
            speed_store=sp_store,
            nightguard_store=ng_store,
        )
    )
    client = TestClient(app)

    # Empty state: strictly zero fabricated metrics
    ov0 = client.get("/api/authority/overview").json()
    assert ov0["kpis"]["speed_risk_events"] == 0
    assert ov0["kpis"]["glare_risk_events"] == 0
    assert ov0["kpis"]["hazard_reports"] == 0
    assert ov0["kpis"]["total_monitored_segments"] == 0

    # 1. Driver-side CRITICAL speed-risk event (anonymized ~110 m grid)
    risk = calculate_risk(
        RiskRequest(
            vehicle_speed_kmh=95.0,
            speed_source="manual_test",
            available_sight_distance_m=35.0,
            surface_condition="wet",
            reaction_time_s=1.5,
        )
    )
    assert risk.risk_level == "CRITICAL"
    sp_rec = sp_store.maybe_record(risk, source_mode="live", latitude=17.441234, longitude=78.382789, segment_id="osm-9-seg-000")
    assert sp_rec is not None
    assert sp_rec.approx_latitude == 17.441  # Rounded for privacy
    assert sp_rec.approx_longitude == 78.383

    # 2. NIGHTGUARD severe glare event
    ng = NightGuardAnalysis(
        active=True,
        night_context=True,
        severity="severe",
        glare_score=78.5,
        confidence=0.82,
        peak_brightness=255.0,
        glare_area_ratio=0.08,
        headlight_pairs_detected=1,
        linked_vehicle_count=1,
    )
    ng_store.maybe_record(ng, source_mode="live", latitude=17.4412, longitude=78.3828, segment_id="osm-9-seg-000")

    # 3. Hazard report
    db.create_or_deduplicate(
        HazardCreate(
            latitude=17.4412,
            longitude=78.3828,
            gps_accuracy_m=15.0,
            category="restricted_visibility",
            description="Heavy glare curve",
            confidence=0.85,
            source_mode="live",
            evidence_summary="Field check",
        )
    )

    # 4. Authority overview aggregates all 3 real pipelines cleanly
    ov1 = client.get("/api/authority/overview").json()
    assert ov1["kpis"]["speed_risk_events"] == 1
    assert ov1["kpis"]["glare_risk_events"] == 1
    assert ov1["kpis"]["hazard_reports"] == 1
    assert ov1["speed_risk_patterns"]["critical_count"] == 1
    assert len(ov1["speed_hotspots"]) == 1
    assert sum(b["speed_risk"] + b["glare"] + b["hazards"] for b in ov1["hourly_trend"]) == 3

    # 5. Export report endpoint includes real counts & honest disclaimer
    rep = client.get("/api/authority/report")
    assert rep.status_code == 200
    body = rep.json()
    assert body["report_title"].startswith("MARGA AI")
    assert body["kpis"]["speed_risk_events"] == 1
    assert "not connected to or endorsed by" in body["affiliation_notice"].lower()

    # 6. Speed event endpoint & cleanup
    assert len(client.get("/api/authority/speed-events").json()) == 1
    assert len(client.get("/api/authority/speed-events/hotspots").json()) == 1
    assert client.delete(f"/api/authority/speed-events/{sp_rec.id}").status_code == 200
    assert client.get("/api/authority/speed-events").json() == []


def test_authority_rbac_enforces_api_key_when_configured(tmp_path: Path) -> None:
    db = HazardDatabase(str(tmp_path / "rbac.db"))
    app = FastAPI()
    app.include_router(create_authority_router(hazard_db=db, authority_api_key="test-secret-key"))
    client = TestClient(app)

    policy = client.get("/api/authority/access-policy").json()
    assert policy["auth_mode"] == "api_key_enforced"
    assert policy["rbac_enforced"] is True

    # Missing or wrong key blocked with HTTP 403
    assert client.get("/api/authority/report").status_code == 403
    assert client.post(
        "/api/authority/actions",
        json={
            "title": "Blocked action",
            "action_type": "road_markings",
            "priority": "high",
            "priority_reason": "Testing RBAC",
            "evidence_summary": "Unit test",
        },
        headers={"X-Authority-Key": "wrong-key"},
    ).status_code == 403

    # Valid key succeeds
    ok = client.post(
        "/api/authority/actions",
        json={
            "title": "Authorized action",
            "action_type": "road_markings",
            "priority": "high",
            "priority_reason": "Testing RBAC",
            "evidence_summary": "Unit test",
        },
        headers={"X-Authority-Key": "test-secret-key"},
    )
    assert ok.status_code == 200
    aid = ok.json()["id"]
    assert client.get("/api/authority/report", headers={"X-Authority-Key": "test-secret-key"}).status_code == 200
    assert client.delete(f"/api/authority/actions/{aid}", headers={"X-Authority-Key": "test-secret-key"}).status_code == 200
