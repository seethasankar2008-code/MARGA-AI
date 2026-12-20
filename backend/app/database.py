"""Persistent SQLite Road Hazard Memory & Evidence-Linked Infrastructure Intelligence.

Zero fabricated/seeded markers. Starts empty until real hazards are recorded.
Compatible with swapping to PostgreSQL/Supabase via DATABASE_URL in production.
"""

from __future__ import annotations

import math
import os
import sqlite3
import threading
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from .schemas import (
    HazardCreate,
    HazardRecord,
    InfrastructureRecommendation,
    VerificationStatus,
)

EARTH_RADIUS_M = 6_371_000.0
DUPLICATE_RADIUS_M = 40.0
DUPLICATE_WINDOW_MINUTES = 5


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


class HazardDatabase:
    def __init__(self, db_path: Optional[str] = None) -> None:
        default_path = Path(__file__).resolve().parent.parent / "data" / "sightline.db"
        self.db_path = Path(db_path or os.getenv("SIGHTLINE_DB_PATH", str(default_path)))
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
                CREATE TABLE IF NOT EXISTS hazards (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    gps_accuracy_m REAL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    source_mode TEXT NOT NULL,
                    evidence_summary TEXT NOT NULL,
                    snapshot_data_url TEXT,
                    verification_status TEXT NOT NULL DEFAULT 'unverified',
                    reviewer_note TEXT,
                    report_count INTEGER NOT NULL DEFAULT 1,
                    model_label TEXT,
                    estimated_distance_m REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hazards_cat ON hazards(category)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hazards_status ON hazards(verification_status)")
            conn.commit()

    def _row_to_record(
        self, row: sqlite3.Row, include_snapshot: bool = False, dist_m: Optional[float] = None
    ) -> HazardRecord:
        snap = row["snapshot_data_url"]
        return HazardRecord(
            id=int(row["id"]),
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            gps_accuracy_m=float(row["gps_accuracy_m"]) if row["gps_accuracy_m"] is not None else None,
            category=row["category"],
            description=row["description"],
            confidence=float(row["confidence"]),
            source_mode=row["source_mode"],
            evidence_summary=row["evidence_summary"],
            has_snapshot=bool(snap),
            snapshot_data_url=snap if include_snapshot else None,
            verification_status=row["verification_status"],
            report_count=int(row["report_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            model_label=row["model_label"],
            estimated_distance_m=(
                float(row["estimated_distance_m"]) if row["estimated_distance_m"] is not None else None
            ),
            distance_from_user_m=round(dist_m, 1) if dist_m is not None else None,
        )

    def create_or_deduplicate(self, payload: HazardCreate) -> tuple[HazardRecord, bool]:
        """Insert a hazard, or merge into an existing matching report within 40 m & 5 min."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        cutoff_iso = (now_dt - timedelta(minutes=DUPLICATE_WINDOW_MINUTES)).isoformat()
        snapshot = payload.snapshot_data_url if payload.privacy_notice_confirmed else None

        with self._lock, closing(self._connect()) as conn:
            candidates = conn.execute(
                """
                SELECT * FROM hazards
                WHERE category = ? AND updated_at >= ?
                ORDER BY updated_at DESC
                """,
                (payload.category, cutoff_iso),
            ).fetchall()

            for row in candidates:
                dist = haversine_m(
                    payload.latitude,
                    payload.longitude,
                    float(row["latitude"]),
                    float(row["longitude"]),
                )
                if dist <= DUPLICATE_RADIUS_M:
                    new_count = int(row["report_count"]) + 1
                    best_conf = max(float(row["confidence"]), payload.confidence)
                    conn.execute(
                        """
                        UPDATE hazards
                        SET report_count = ?, confidence = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (new_count, best_conf, now_iso, int(row["id"])),
                    )
                    conn.commit()
                    updated = conn.execute("SELECT * FROM hazards WHERE id = ?", (int(row["id"]),)).fetchone()
                    return self._row_to_record(updated, include_snapshot=True), True

            cur = conn.execute(
                """
                INSERT INTO hazards (
                    latitude, longitude, gps_accuracy_m, category, description,
                    confidence, source_mode, evidence_summary, snapshot_data_url,
                    verification_status, report_count, model_label, estimated_distance_m,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'unverified', 1, ?, ?, ?, ?)
                """,
                (
                    payload.latitude,
                    payload.longitude,
                    payload.gps_accuracy_m,
                    payload.category,
                    payload.description,
                    payload.confidence,
                    payload.source_mode,
                    payload.evidence_summary,
                    snapshot,
                    payload.model_label,
                    payload.estimated_distance_m,
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()
            new_row = conn.execute("SELECT * FROM hazards WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return self._row_to_record(new_row, include_snapshot=True), False

    def list_hazards(
        self,
        category: Optional[str] = None,
        status: Optional[str] = None,
        include_snapshot: bool = False,
        limit: int = 200,
    ) -> list[HazardRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if category:
            clauses.append("category = ?")
            params.append(category)
        if status:
            clauses.append("verification_status = ?")
            params.append(status)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM hazards {where} ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r, include_snapshot=include_snapshot) for r in rows]

    def verify_hazard(
        self, hazard_id: int, status: VerificationStatus, reviewer_note: Optional[str] = None
    ) -> Optional[HazardRecord]:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                UPDATE hazards
                SET verification_status = ?, reviewer_note = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, reviewer_note, now_iso, hazard_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM hazards WHERE id = ?", (hazard_id,)).fetchone()
            return self._row_to_record(row, include_snapshot=True)

    def delete_hazard(self, hazard_id: int) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM hazards WHERE id = ?", (hazard_id,))
            conn.commit()
            return cur.rowcount > 0

    def find_nearby(
        self, lat: float, lon: float, radius_m: float = 250.0, include_unverified: bool = True
    ) -> list[HazardRecord]:
        hazards = self.list_hazards(include_snapshot=False, limit=500)
        results: list[HazardRecord] = []
        for h in hazards:
            if h.verification_status == "dismissed":
                continue
            if not include_unverified and h.verification_status != "verified":
                continue
            dist = haversine_m(lat, lon, h.latitude, h.longitude)
            if dist <= radius_m:
                h.distance_from_user_m = round(dist, 1)
                results.append(h)
        results.sort(key=lambda r: r.distance_from_user_m or 99999.0)
        return results

    def generate_infrastructure_recommendations(self) -> list[InfrastructureRecommendation]:
        """Derive evidence-linked road-authority recommendations strictly from stored hazards."""
        hazards = [h for h in self.list_hazards(limit=500) if h.verification_status != "dismissed"]
        if not hazards:
            return []

        # Cluster spatially (~100 m grid cells) per category
        clusters: dict[tuple[str, int, int], list[HazardRecord]] = defaultdict(list)
        for h in hazards:
            cell_lat = round(h.latitude / 0.001)
            cell_lon = round(h.longitude / 0.001)
            clusters[(h.category, cell_lat, cell_lon)].append(h)

        action_map: dict[str, tuple[str, str, str]] = {
            "restricted_visibility": (
                "Visibility & Vegetation Inspection",
                "Inspect sight-line obstruction / clear roadside vegetation",
                "Repeated reduced-visibility observations recorded in this segment. Recommend field sight-distance audit and nighttime delineation check.",
            ),
            "sharp_curve": (
                "Curve Signage & Delineation",
                "Evaluate chevron curve-warning signage and rumble strips",
                "Curve-related observations clustered at this coordinate cell. Consider advisory speed signage after engineering curvature survey.",
            ),
            "missing_lane_markings": (
                "Road-Marking Maintenance",
                "Repaint lane boundaries and evaluate retroreflective studs",
                "Poor or absent lane-marking visibility reported. Recommend IRC-compliant thermoplastic striping inspection.",
            ),
            "pedestrian_crossing": (
                "VRU Safety Audit",
                "Review pedestrian crossing visibility, lighting, and calming",
                "Pedestrian hazard observations recorded within the corridor. Assess need for crosswalks, lighting, or speed tables.",
            ),
            "cyclist_hazard": (
                "Shoulder & VRU Infrastructure",
                "Inspect road shoulder width and cyclist warning signage",
                "Cyclist corridor conflict observations reported. Consider shoulder widening or dedicated lane markings.",
            ),
            "animal_on_road": (
                "Wildlife/Stray Warning Audit",
                "Assess roadside fencing and animal-crossing warning signs",
                "Animal-on-road observations clustered here. Recommend local hazard signage and night-time lighting review.",
            ),
            "stopped_vehicle": (
                "Breakdown Bay / Enforcement Review",
                "Inspect shoulder stopping clearance and sight lines",
                "Stopped-vehicle corridor obstructions reported. Evaluate pull-off bay availability.",
            ),
            "obstacle": (
                "Roadway Obstruction Audit",
                "Dispatch engineering inspection for persistent roadway hazard",
                "General corridor obstacle observations recorded. Field inspection required to verify cause and remediation.",
            ),
        }

        recs: list[InfrastructureRecommendation] = []
        for (cat, cell_lat, cell_lon), items in clusters.items():
            total_obs = sum(i.report_count for i in items)
            verified_obs = sum(i.report_count for i in items if i.verification_status == "verified")
            avg_lat = sum(i.latitude for i in items) / len(items)
            avg_lon = sum(i.longitude for i in items) / len(items)
            action_type, title, base_rationale = action_map.get(
                cat,
                (
                    "Engineering Inspection",
                    "Perform road-safety field inspection",
                    "Observations recorded in this corridor require human verification.",
                ),
            )
            priority = "high" if (verified_obs >= 2 or total_obs >= 4) else ("medium" if total_obs >= 2 else "low")
            recs.append(
                InfrastructureRecommendation(
                    id=f"rec-{cat}-{cell_lat}-{cell_lon}",
                    priority=priority,  # type: ignore[arg-type]
                    action_type=action_type,
                    title=title,
                    rationale=f"{base_rationale} ({total_obs} observation(s), {verified_obs} verified).",
                    latitude=round(avg_lat, 6),
                    longitude=round(avg_lon, 6),
                    linked_hazard_ids=[i.id for i in items],
                    total_observations=total_obs,
                    verified_observations=verified_obs,
                )
            )

        prio_order = {"high": 0, "medium": 1, "low": 2}
        recs.sort(key=lambda r: (prio_order[r.priority], -r.total_observations))
        return recs
