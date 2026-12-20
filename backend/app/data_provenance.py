"""Data source provenance registry for SIGHTLINE 2.0.

Explicitly distinguishes connected live/local sources from unavailable external
government databases (e.g. iRAD crash records, live weather APIs) — never pretends
an inaccessible dataset is connected.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .highway_schemas import DataProvenanceEntry


def get_provenance_registry(
    *,
    osm_last_retrieved: Optional[str] = None,
    osm_mode: str = "on_demand",
    hazard_count: int = 0,
    idd_report_exists: Optional[bool] = None,
) -> list[DataProvenanceEntry]:
    now_iso = datetime.now(timezone.utc).isoformat()
    if idd_report_exists is None:
        idd_report_exists = (
            Path(__file__).resolve().parent.parent / "eval" / "idd_lite_val_report.json"
        ).exists()

    osm_valid_mode = osm_mode if osm_mode in ("live", "cached", "unavailable") else "unavailable"
    osm_conn_status = (
        "connected" if osm_valid_mode in ("live", "cached") else "on_demand"
    )
    return [
        DataProvenanceEntry(
            source_id="osm_overpass",
            source_name="OpenStreetMap (Overpass API)",
            data_type="Road geometry, highway classification, junctions, settlements, mapped speed limits/width/surface",
            connection_status=osm_conn_status,  # type: ignore[arg-type]
            mode=osm_valid_mode,  # type: ignore[arg-type]
            retrieval_date=osm_last_retrieved,
            geographic_coverage="Global / user-selected district corridor bounding box",
            limitations=[
                "Community-mapped tags such as maxspeed, width, lanes, and lit are often missing on rural Indian roads.",
                "Overpass API may rate-limit or be unreachable offline; cached responses are served with timestamp.",
            ],
        ),
        DataProvenanceEntry(
            source_id="sightline_cv_yolox",
            source_name="MARGA AI Live Camera + YOLOX-S ONNX (OpenCV Zoo, Apache-2.0)",
            data_type="Real-time vehicle, motorcycle, bus, truck, bicycle, and pedestrian detections + road visibility heuristics",
            connection_status="connected",
            mode="live",
            retrieval_date=now_iso,
            geographic_coverage="Camera field-of-view only (cannot see around blind curves)",
            limitations=[
                "Pretrained COCO weights do not detect potholes, surface friction, or auto-rickshaws as a distinct class.",
                "Night-time heuristics are initial engineering thresholds, not field-certified photometric measurements.",
            ],
        ),
        DataProvenanceEntry(
            source_id="sightline_hazard_db",
            source_name="MARGA AI Road Hazard Memory (SQLite)",
            data_type=f"User-logged GPS-verified road hazard observations ({hazard_count} record(s) stored)",
            connection_status="connected",
            mode="live",
            retrieval_date=now_iso,
            geographic_coverage="Locations explicitly logged with validated device geolocation",
            limitations=[
                "Starts empty until real observations are recorded; human verification required for authority actions.",
            ],
        ),
        DataProvenanceEntry(
            source_id="idd_20k_lite",
            source_name="IDD-20k Lite (IIIT Hyderabad)",
            data_type="Coarse 7-class Indian road-scene semantic segmentation benchmark (offline CV evaluation)",
            connection_status="local_file" if idd_report_exists else "not_connected",
            mode="historical" if idd_report_exists else "unavailable",
            retrieval_date=now_iso if idd_report_exists else None,
            geographic_coverage="Indian driving dataset validation split (204 images, 320x227)",
            limitations=[
                "Frame-level coarse category agreement only — not instance-level COCO mAP or road certification.",
            ],
        ),
        DataProvenanceEntry(
            source_id="irad_crash_records",
            source_name="Official Crash Records / iRAD (MoRTH)",
            data_type="Verified historical road-crash records",
            connection_status="not_connected",
            mode="unavailable",
            retrieval_date=None,
            geographic_coverage="Requires authorized government API/CSV export",
            limitations=[
                "NOT connected. Historical crash risk dimension is explicitly marked missing until verified records are supplied.",
            ],
        ),
        DataProvenanceEntry(
            source_id="weather_traffic_feeds",
            source_name="Official Weather & Traffic Exposure Feeds",
            data_type="Live precipitation, fog, wind, and AADT traffic volume",
            connection_status="not_connected",
            mode="unavailable",
            retrieval_date=None,
            geographic_coverage="Requires authorized API key / district traffic survey CSV",
            limitations=[
                "NOT connected. Weather and traffic exposure dimensions are marked missing unless manually supplied.",
            ],
        ),
    ]
