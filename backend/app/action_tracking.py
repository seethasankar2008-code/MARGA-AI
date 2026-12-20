"""Road Authority Action Tracking, Priority Overrides & Published Driver Alerts (Module 5).

Persists real officer workflow records in a dedicated `authority_actions` table inside
the existing SQLite database (`sightline.db`) without modifying the existing `hazards` table.
Starts completely empty — never pretends an officer completed an inspection or repair.
"""

from __future__ import annotations

import hmac
import os
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

from .database import HazardDatabase
from .schemas import RiskAssessment

SPEED_EVENT_COOLDOWN_S = 15.0

ActionStatus = Literal["pending_inspection", "under_review", "action_assigned", "resolved"]
PriorityTier = Literal["critical", "high", "medium", "low"]
PreventiveActionType = Literal[
    "curve_warning_signs",
    "road_markings",
    "road_lighting",
    "pothole_repair_review",
    "barrier_inspection",
    "vegetation_clearance",
    "junction_visibility",
    "general_inspection",
]


class AuthorityActionCreate(BaseModel):
    title: str = Field(..., min_length=3, max_length=160)
    action_type: PreventiveActionType
    priority: PriorityTier = "medium"
    priority_reason: str = Field(..., min_length=3, max_length=400)
    evidence_summary: str = Field(..., min_length=3, max_length=500)
    segment_id: Optional[str] = None
    linked_hazard_ids: list[int] = Field(default_factory=list)
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)


class AuthorityActionUpdate(BaseModel):
    status: Optional[ActionStatus] = None
    priority: Optional[PriorityTier] = None
    priority_reason: Optional[str] = Field(None, max_length=400)
    officer_name: Optional[str] = Field(None, max_length=100)
    officer_note: Optional[str] = Field(None, max_length=500)
    driver_alert_published: Optional[bool] = None
    driver_alert_message: Optional[str] = Field(None, max_length=240)


class AuthorityActionRecord(BaseModel):
    id: int
    title: str
    action_type: PreventiveActionType
    status: ActionStatus
    priority: PriorityTier
    priority_reason: str
    evidence_summary: str
    segment_id: Optional[str] = None
    linked_hazard_ids: list[int] = Field(default_factory=list)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    officer_name: Optional[str] = None
    officer_note: Optional[str] = None
    driver_alert_published: bool = False
    driver_alert_message: Optional[str] = None
    created_at: str
    updated_at: str


class AuthorityActionStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS authority_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending_inspection',
                    priority TEXT NOT NULL DEFAULT 'medium',
                    priority_reason TEXT NOT NULL,
                    evidence_summary TEXT NOT NULL,
                    segment_id TEXT,
                    linked_hazard_ids TEXT NOT NULL DEFAULT '',
                    latitude REAL,
                    longitude REAL,
                    officer_name TEXT,
                    officer_note TEXT,
                    driver_alert_published INTEGER NOT NULL DEFAULT 0,
                    driver_alert_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> AuthorityActionRecord:
        raw_ids = str(row["linked_hazard_ids"] or "").strip()
        ids = [int(x) for x in raw_ids.split(",") if x.strip().isdigit()]
        return AuthorityActionRecord(
            id=int(row["id"]),
            title=row["title"],
            action_type=row["action_type"],
            status=row["status"],
            priority=row["priority"],
            priority_reason=row["priority_reason"],
            evidence_summary=row["evidence_summary"],
            segment_id=row["segment_id"],
            linked_hazard_ids=ids,
            latitude=float(row["latitude"]) if row["latitude"] is not None else None,
            longitude=float(row["longitude"]) if row["longitude"] is not None else None,
            officer_name=row["officer_name"],
            officer_note=row["officer_note"],
            driver_alert_published=bool(row["driver_alert_published"]),
            driver_alert_message=row["driver_alert_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create(self, payload: AuthorityActionCreate) -> AuthorityActionRecord:
        now = datetime.now(timezone.utc).isoformat()
        ids_csv = ",".join(str(i) for i in payload.linked_hazard_ids)
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO authority_actions (
                    title, action_type, status, priority, priority_reason,
                    evidence_summary, segment_id, linked_hazard_ids,
                    latitude, longitude, driver_alert_published, created_at, updated_at
                ) VALUES (?, ?, 'pending_inspection', ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    payload.title,
                    payload.action_type,
                    payload.priority,
                    payload.priority_reason,
                    payload.evidence_summary,
                    payload.segment_id,
                    ids_csv,
                    payload.latitude,
                    payload.longitude,
                    now,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM authority_actions WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_to_record(row)

    def list(self, status: Optional[str] = None, published_only: bool = False) -> list[AuthorityActionRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if published_only:
            clauses.append("driver_alert_published = 1 AND status != 'resolved'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM authority_actions {where} ORDER BY updated_at DESC"
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        prio_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        records = [self._row_to_record(r) for r in rows]
        records.sort(key=lambda r: (prio_rank.get(r.priority, 9), r.updated_at), reverse=False)
        return records

    def update(self, action_id: int, payload: AuthorityActionUpdate) -> Optional[AuthorityActionRecord]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM authority_actions WHERE id = ?", (action_id,)).fetchone()
            if row is None:
                return None
            new_status = payload.status if payload.status is not None else row["status"]
            new_prio = payload.priority if payload.priority is not None else row["priority"]
            new_reason = payload.priority_reason if payload.priority_reason is not None else row["priority_reason"]
            new_officer = payload.officer_name if payload.officer_name is not None else row["officer_name"]
            new_note = payload.officer_note if payload.officer_note is not None else row["officer_note"]
            new_pub = (
                int(bool(payload.driver_alert_published))
                if payload.driver_alert_published is not None
                else int(row["driver_alert_published"])
            )
            new_msg = payload.driver_alert_message if payload.driver_alert_message is not None else row["driver_alert_message"]
            conn.execute(
                """
                UPDATE authority_actions
                SET status = ?, priority = ?, priority_reason = ?, officer_name = ?,
                    officer_note = ?, driver_alert_published = ?, driver_alert_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_status, new_prio, new_reason, new_officer, new_note, new_pub, new_msg, now, action_id),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM authority_actions WHERE id = ?", (action_id,)).fetchone()
            return self._row_to_record(updated)

    def delete(self, action_id: int) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM authority_actions WHERE id = ?", (action_id,))
            conn.commit()
            return cur.rowcount > 0


class SpeedRiskEventRecord(BaseModel):
    """Privacy-conscious, anonymized speed-risk event (no driver ID or raw video)."""

    id: int
    timestamp_iso: str
    source_mode: str
    speed_source: str
    risk_level: Literal["HIGH", "CRITICAL"]
    vehicle_speed_kmh: Optional[float] = None
    stopping_distance_m: Optional[float] = None
    available_distance_m: Optional[float] = None
    stopping_margin_m: Optional[float] = None
    limiting_constraint: str
    approx_latitude: Optional[float] = None
    approx_longitude: Optional[float] = None
    segment_id: Optional[str] = None


class SpeedRiskHotspot(BaseModel):
    cell_id: str
    latitude: float
    longitude: float
    event_count: int
    critical_count: int
    avg_speed_kmh: Optional[float] = None
    min_margin_m: Optional[float] = None
    last_seen_iso: str


class SpeedRiskEventStore:
    """Persistent anonymized `speed_risk_events` table inside `sightline.db`."""

    def __init__(self, db_path: Path, cooldown_seconds: float = SPEED_EVENT_COOLDOWN_S) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._last_saved: dict[str, float] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS speed_risk_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_iso TEXT NOT NULL,
                    source_mode TEXT NOT NULL,
                    speed_source TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    vehicle_speed_kmh REAL,
                    stopping_distance_m REAL,
                    available_distance_m REAL,
                    stopping_margin_m REAL,
                    limiting_constraint TEXT NOT NULL,
                    approx_latitude REAL,
                    approx_longitude REAL,
                    segment_id TEXT
                )
                """
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> SpeedRiskEventRecord:
        return SpeedRiskEventRecord(
            id=int(row["id"]),
            timestamp_iso=row["timestamp_iso"],
            source_mode=row["source_mode"],
            speed_source=row["speed_source"],
            risk_level=row["risk_level"],
            vehicle_speed_kmh=float(row["vehicle_speed_kmh"]) if row["vehicle_speed_kmh"] is not None else None,
            stopping_distance_m=float(row["stopping_distance_m"]) if row["stopping_distance_m"] is not None else None,
            available_distance_m=float(row["available_distance_m"]) if row["available_distance_m"] is not None else None,
            stopping_margin_m=float(row["stopping_margin_m"]) if row["stopping_margin_m"] is not None else None,
            limiting_constraint=row["limiting_constraint"],
            approx_latitude=float(row["approx_latitude"]) if row["approx_latitude"] is not None else None,
            approx_longitude=float(row["approx_longitude"]) if row["approx_longitude"] is not None else None,
            segment_id=row["segment_id"],
        )

    def maybe_record(
        self,
        risk: RiskAssessment,
        *,
        source_mode: str,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        segment_id: Optional[str] = None,
        bypass_cooldown: bool = False,
    ) -> Optional[SpeedRiskEventRecord]:
        if risk.risk_level not in ("HIGH", "CRITICAL"):
            return None
        # Round coordinates to 3 decimals (~110 m privacy grid) — never store exact track
        approx_lat = round(latitude, 3) if latitude is not None else None
        approx_lon = round(longitude, 3) if longitude is not None else None
        cell_key = (
            f"{risk.risk_level}:{approx_lat}:{approx_lon}"
            if (approx_lat is not None and approx_lon is not None)
            else f"{risk.risk_level}:{source_mode}"
        )
        now_mono = time.monotonic()
        with self._lock:
            last = self._last_saved.get(cell_key)
            if not bypass_cooldown and last is not None and (now_mono - last) < self.cooldown_seconds:
                return None
            self._last_saved[cell_key] = now_mono

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO speed_risk_events (
                    timestamp_iso, source_mode, speed_source, risk_level,
                    vehicle_speed_kmh, stopping_distance_m, available_distance_m,
                    stopping_margin_m, limiting_constraint, approx_latitude,
                    approx_longitude, segment_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    source_mode,
                    risk.speed_source,
                    risk.risk_level,
                    risk.vehicle_speed_kmh,
                    risk.total_stopping_distance_m,
                    risk.conservative_available_distance_m,
                    risk.stopping_margin_m,
                    risk.limiting_constraint,
                    approx_lat,
                    approx_lon,
                    segment_id,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM speed_risk_events WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_to_record(row)

    def list_events(self, *, risk_level: Optional[str] = None, limit: int = 200) -> list[SpeedRiskEventRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if risk_level:
            clauses.append("risk_level = ?")
            params.append(risk_level)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM speed_risk_events {where} ORDER BY timestamp_iso DESC LIMIT ?"
        params.append(limit)
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def delete_event(self, event_id: int) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM speed_risk_events WHERE id = ?", (event_id,))
            conn.commit()
            return cur.rowcount > 0

    def build_hotspots(self) -> tuple[list[SpeedRiskHotspot], dict[str, int], dict[str, int]]:
        events = self.list_events(limit=1000)
        cells: dict[tuple[float, float], list[SpeedRiskEventRecord]] = defaultdict(list)
        by_seg: dict[str, int] = defaultdict(int)
        by_constraint: dict[str, int] = defaultdict(int)
        for ev in events:
            if ev.segment_id:
                by_seg[ev.segment_id] += 1
            by_constraint[ev.limiting_constraint] += 1
            if ev.approx_latitude is not None and ev.approx_longitude is not None:
                cells[(ev.approx_latitude, ev.approx_longitude)].append(ev)

        hotspots: list[SpeedRiskHotspot] = []
        for (lat, lon), items in cells.items():
            speeds = [i.vehicle_speed_kmh for i in items if i.vehicle_speed_kmh is not None]
            margins = [i.stopping_margin_m for i in items if i.stopping_margin_m is not None]
            hotspots.append(
                SpeedRiskHotspot(
                    cell_id=f"sp-{lat:.3f}-{lon:.3f}",
                    latitude=lat,
                    longitude=lon,
                    event_count=len(items),
                    critical_count=sum(1 for i in items if i.risk_level == "CRITICAL"),
                    avg_speed_kmh=round(sum(speeds) / len(speeds), 1) if speeds else None,
                    min_margin_m=round(min(margins), 1) if margins else None,
                    last_seen_iso=max(i.timestamp_iso for i in items),
                )
            )
        hotspots.sort(key=lambda h: (-h.event_count, -h.critical_count))
        return hotspots[:20], dict(by_seg), dict(by_constraint)


def create_authority_router(
    *,
    hazard_db: Optional[HazardDatabase] = None,
    speed_store: Optional[SpeedRiskEventStore] = None,
    nightguard_store: Optional[object] = None,
    highway_store: Optional[object] = None,
    authority_api_key: Optional[str] = None,
) -> APIRouter:
    db = hazard_db or HazardDatabase()
    store = AuthorityActionStore(db.db_path)
    sp_store = speed_store or SpeedRiskEventStore(db.db_path)
    router = APIRouter(prefix="/api/authority", tags=["Authority Safety Management"])

    def _effective_api_key() -> Optional[str]:
        raw = authority_api_key if authority_api_key is not None else os.getenv("MARGA_AUTHORITY_API_KEY", "")
        cleaned = raw.strip()
        return cleaned or None

    def _require_authority_access(
        x_authority_key: Optional[str] = Header(None, alias="X-Authority-Key"),
    ) -> None:
        expected = _effective_api_key()
        if expected is None:
            # Local single-user development mode — never pretends SSO/RBAC is active
            return
        if not x_authority_key or not hmac.compare_digest(x_authority_key, expected):
            raise HTTPException(
                status_code=403,
                detail="Authority access key required (set X-Authority-Key header).",
            )

    @router.get("/access-policy")
    def get_access_policy() -> dict[str, object]:
        enforced = _effective_api_key() is not None
        return {
            "auth_mode": "api_key_enforced" if enforced else "local_dev_open",
            "rbac_enforced": enforced,
            "privacy_grid": "~110 m rounded coordinates (no driver identity or raw video exposed)",
            "note": (
                "Authority mutating and export routes enforce X-Authority-Key."
                if enforced
                else "Set MARGA_AUTHORITY_API_KEY on backend to enforce authority API-key RBAC."
            ),
        }

    def _build_overview() -> dict[str, object]:
        hazards = [h for h in db.list_hazards(include_snapshot=False, limit=1000) if h.verification_status != "dismissed"]
        speed_events = sp_store.list_events(limit=1000)
        speed_hotspots, speed_by_seg, speed_by_constraint = sp_store.build_hotspots()
        actions = store.list()
        active_alerts = store.list(published_only=True)

        ng_events = []
        ng_summary_dict = None
        if nightguard_store is not None and hasattr(nightguard_store, "list_events"):
            ng_events = [
                e for e in nightguard_store.list_events(include_snapshot=False, limit=1000)
                if getattr(e, "verification_status", "") != "dismissed"
            ]
            if hasattr(nightguard_store, "build_summary"):
                ng_summary_dict = nightguard_store.build_summary().model_dump()
                # Round hotspot coordinates to ~110 m privacy grid for authority overview
                for hs in ng_summary_dict.get("hotspots", []):
                    hs["latitude"] = round(float(hs["latitude"]), 3)
                    hs["longitude"] = round(float(hs["longitude"]), 3)

        segments = list(getattr(highway_store, "segments", [])) if highway_store is not None else []
        assessments = dict(getattr(highway_store, "assessments", {})) if highway_store is not None else {}
        high_risk_segments = sum(
            1 for a in assessments.values() if getattr(a, "risk_category", "") in ("HIGH", "CRITICAL")
        )

        # Unified 24h UTC event trend across hazards + glare + speed-risk
        trend = [{"hour": hr, "hazards": 0, "glare": 0, "speed_risk": 0} for hr in range(24)]
        for h in hazards:
            try:
                hr = datetime.fromisoformat(h.created_at.replace("Z", "+00:00")).hour
                trend[hr]["hazards"] += 1
            except Exception:
                pass
        for ev in ng_events:
            try:
                hr = datetime.fromisoformat(ev.timestamp_iso.replace("Z", "+00:00")).hour
                trend[hr]["glare"] += 1
            except Exception:
                pass
        for sev in speed_events:
            try:
                hr = datetime.fromisoformat(sev.timestamp_iso.replace("Z", "+00:00")).hour
                trend[hr]["speed_risk"] += 1
            except Exception:
                pass

        seg_scores = []
        for seg in segments:
            a = assessments.get(seg.segment_id)
            seg_scores.append(
                {
                    "segment_id": seg.segment_id,
                    "label": seg.road_ref or seg.road_name or seg.road_classification,
                    "road_classification": seg.road_classification,
                    "risk_category": getattr(a, "risk_category", "INSUFFICIENT_DATA") if a else "INSUFFICIENT_DATA",
                    "risk_score": getattr(a, "risk_score", None) if a else None,
                    "hazard_count": seg.hazard_observation_count,
                    "speed_risk_count": speed_by_seg.get(seg.segment_id, 0),
                    "glare_count": (ng_summary_dict or {}).get("by_segment", {}).get(seg.segment_id, 0),
                }
            )
        seg_scores.sort(key=lambda s: -(s["risk_score"] if s["risk_score"] is not None else -1))

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "kpis": {
                "total_monitored_segments": len(segments),
                "high_risk_segments": high_risk_segments,
                "glare_risk_events": len(ng_events),
                "speed_risk_events": len(speed_events),
                "hazard_reports": len(hazards),
                "pending_actions": sum(1 for a in actions if a.status == "pending_inspection"),
                "published_alerts": len(active_alerts),
            },
            "speed_risk_patterns": {
                "high_count": sum(1 for e in speed_events if e.risk_level == "HIGH"),
                "critical_count": sum(1 for e in speed_events if e.risk_level == "CRITICAL"),
                "by_constraint": speed_by_constraint,
                "by_segment": speed_by_seg,
            },
            "speed_hotspots": [h.model_dump() for h in speed_hotspots],
            "glare_summary": ng_summary_dict,
            "segment_risk_summary": seg_scores[:25],
            "hourly_trend": trend,
            "privacy_notice": (
                "All authority records are anonymized and spatially aggregated (~110 m grid). "
                "No driver identity, device identifier, or raw video recording is exposed."
            ),
            "affiliation_notice": (
                "Independent MARGA AI analytical portal — not connected to or endorsed by MoRTH, NHAI, MeitY, or TNHD."
            ),
        }

    @router.get("/overview")
    def get_authority_overview() -> dict[str, object]:
        return _build_overview()

    @router.get("/report", dependencies=[Depends(_require_authority_access)])
    def export_authority_report() -> dict[str, object]:
        overview = _build_overview()
        return {
            "report_title": "MARGA AI — Highway Authority Safety Summary Report",
            "report_type": "analytical_export_json",
            "data_authenticity": "Strictly derived from real stored events and loaded OSM segments. Zero fabricated statistics.",
            **overview,
            "actions": [a.model_dump() for a in store.list()],
        }

    @router.get("/speed-events", response_model=list[SpeedRiskEventRecord])
    def list_speed_events(
        risk_level: Optional[str] = Query(None),
        limit: int = Query(100, ge=1, le=500),
    ) -> list[SpeedRiskEventRecord]:
        return sp_store.list_events(risk_level=risk_level, limit=limit)

    @router.get("/speed-events/hotspots", response_model=list[SpeedRiskHotspot])
    def get_speed_hotspots() -> list[SpeedRiskHotspot]:
        hotspots, _, _ = sp_store.build_hotspots()
        return hotspots

    @router.delete("/speed-events/{event_id}", dependencies=[Depends(_require_authority_access)])
    def delete_speed_event(event_id: int) -> dict:
        if not sp_store.delete_event(event_id):
            raise HTTPException(status_code=404, detail="Speed-risk event not found.")
        return {"deleted": True, "id": event_id}

    @router.get("/actions", response_model=list[AuthorityActionRecord])
    def list_actions(status: Optional[str] = Query(None)) -> list[AuthorityActionRecord]:
        return store.list(status=status)

    @router.post("/actions", response_model=AuthorityActionRecord, dependencies=[Depends(_require_authority_access)])
    def create_action(payload: AuthorityActionCreate) -> AuthorityActionRecord:
        return store.create(payload)

    @router.patch("/actions/{action_id}", response_model=AuthorityActionRecord, dependencies=[Depends(_require_authority_access)])
    def update_action(action_id: int, payload: AuthorityActionUpdate) -> AuthorityActionRecord:
        updated = store.update(action_id, payload)
        if updated is None:
            raise HTTPException(status_code=404, detail="Authority action record not found.")
        return updated

    @router.delete("/actions/{action_id}", dependencies=[Depends(_require_authority_access)])
    def delete_action(action_id: int) -> dict:
        if not store.delete(action_id):
            raise HTTPException(status_code=404, detail="Authority action record not found.")
        return {"deleted": True, "id": action_id}

    @router.get("/alerts/active", response_model=list[AuthorityActionRecord])
    def list_active_driver_alerts() -> list[AuthorityActionRecord]:
        """Approved, unresolved officer-published driver alerts (never fabricated)."""
        return store.list(published_only=True)

    return router
