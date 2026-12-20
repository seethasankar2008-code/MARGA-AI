"""MARGA AI FastAPI backend — REST + WebSocket real-time highway safety inference."""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .action_tracking import SpeedRiskEventStore, create_authority_router
from .curve_intelligence import analyze_curve_intelligence
from .database import HazardDatabase
from .detector import create_default_detector
from .geometry import analyze_road_geometry, build_epistemic_summary, enrich_detections_with_geometry
from .highway_router import HighwayIntelligenceStore, create_highway_router
from .nightguard import NightGuardEventStore, analyze_nightguard, create_nightguard_router
from .physics import calculate_risk
from .traffic_intelligence import analyze_traffic_intelligence
from .tracker import SimpleIoUTracker
from .schemas import (
    AnalysisResponse,
    CameraCalibration,
    HazardCreate,
    HazardRecord,
    HazardVerifyRequest,
    InfrastructureRecommendation,
    LatencyBreakdown,
    LocationValidationRequest,
    LocationValidationResponse,
    RiskAssessment,
    RiskRequest,
    SourceMode,
)
from .warnings import WarningEngine

app = FastAPI(
    title="MARGA AI Highway Safety Intelligence API",
    version="1.0.0",
    description="AI-powered highway safety intelligence, curve & oncoming-traffic analytics, NIGHTGUARD glare detection, and SI physics speed-risk engine.",
)

origins = [o.strip() for o in os.getenv("SIGHTLINE_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = create_default_detector()
warning_engine = WarningEngine(cooldown_seconds=6.0)
hazard_db = HazardDatabase()
highway_store = HighwayIntelligenceStore()
nightguard_store = NightGuardEventStore(hazard_db.db_path)
speed_risk_store = SpeedRiskEventStore(hazard_db.db_path)
object_tracker = SimpleIoUTracker()
app.include_router(create_highway_router(hazard_db=hazard_db, store=highway_store))
app.include_router(
    create_authority_router(
        hazard_db=hazard_db,
        speed_store=speed_risk_store,
        nightguard_store=nightguard_store,
        highway_store=highway_store,
    )
)
app.include_router(create_nightguard_router(hazard_db=hazard_db, event_store=nightguard_store))

# Rolling window of REAL processed frame latencies (no fabricated numbers)
latency_history: deque[dict] = deque(maxlen=120)
total_frames_processed = 0


def _decode_image_bytes(raw: bytes) -> Optional[np.ndarray]:
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


def _run_pipeline(
    frame_bgr: np.ndarray,
    *,
    source_mode: SourceMode,
    calibration: CameraCalibration,
    vehicle_speed_kmh: Optional[float],
    speed_source: str,
    posted_speed_limit_kmh: Optional[float],
    reaction_time_s: float,
    surface_condition: str,
    brake_efficiency: float,
    lateral_accel_limit_mps2: float,
    safety_factor: float,
    conf_threshold: float,
    decode_ms: float,
    gps_lat: Optional[float] = None,
    gps_lon: Optional[float] = None,
) -> AnalysisResponse:
    global total_frames_processed
    t0 = time.perf_counter()

    # 1. Real YOLO detection
    t_det_start = time.perf_counter()
    detections, model_error = detector.detect(frame_bgr, conf_threshold=conf_threshold)
    det_ms = (time.perf_counter() - t_det_start) * 1000.0

    # 2. Road geometry, scene validation, visibility & sight distance
    t_geo_start = time.perf_counter()
    indoor_labels = getattr(detector, "last_indoor_labels", [])
    geometry, sight = analyze_road_geometry(
        frame_bgr,
        calibration,
        detections=detections,
        indoor_object_labels=indoor_labels,
    )
    detections = enrich_detections_with_geometry(detections, geometry, calibration)
    geo_ms = (time.perf_counter() - t_geo_start) * 1000.0

    # Identify nearest relevant in-corridor obstacle with estimated distance
    corridor_obs = [
        d for d in detections if d.in_road_corridor and d.estimated_distance_m is not None
    ]
    nearest = min(corridor_obs, key=lambda d: d.estimated_distance_m or 9999.0) if corridor_obs else None

    # 3. Physics-based dynamic speed-risk calculation
    t_risk_start = time.perf_counter()
    risk_req = RiskRequest(
        vehicle_speed_kmh=vehicle_speed_kmh,
        speed_source=speed_source if vehicle_speed_kmh is not None else "unavailable",  # type: ignore[arg-type]
        available_sight_distance_m=sight.estimated_distance_m,
        sight_distance_uncertainty_m=sight.uncertainty_m,
        nearest_obstacle_distance_m=nearest.estimated_distance_m if nearest else None,
        nearest_obstacle_label=nearest.label if nearest else None,
        nearest_obstacle_in_corridor=nearest is not None,
        nearest_obstacle_is_vru=(nearest.category in ("vru", "animal")) if nearest else False,
        estimated_curve_radius_m=geometry.estimated_curve_radius_m,
        posted_speed_limit_kmh=posted_speed_limit_kmh,
        reaction_time_s=reaction_time_s,
        surface_condition=surface_condition,  # type: ignore[arg-type]
        brake_efficiency=brake_efficiency,
        lateral_accel_limit_mps2=lateral_accel_limit_mps2,
        safety_factor=safety_factor,
        visibility_status=geometry.visibility_status,
    )
    risk = calculate_risk(risk_req)
    risk_ms = (time.perf_counter() - t_risk_start) * 1000.0

    # 4. Multi-object tracking, NIGHTGUARD glare, curve/traffic intelligence & warnings
    t_warn_start = time.perf_counter()
    active_tracks = object_tracker.update(detections, source_mode=source_mode)
    nightguard_res = analyze_nightguard(frame_bgr, geometry, detections)

    matched_seg_id: Optional[str] = None
    if gps_lat is not None and gps_lon is not None and highway_store.segments:
        from .database import haversine_m
        nearest_seg = min(
            highway_store.segments,
            key=lambda s: haversine_m(gps_lat, gps_lon, s.midpoint.lat, s.midpoint.lon),
        )
        if haversine_m(gps_lat, gps_lon, nearest_seg.midpoint.lat, nearest_seg.midpoint.lon) <= 150.0:
            matched_seg_id = nearest_seg.segment_id

    if nightguard_res.active and nightguard_res.severity in ("moderate", "severe"):
        nightguard_store.maybe_record(
            nightguard_res,
            source_mode=source_mode,
            frame_bgr=frame_bgr,
            latitude=gps_lat,
            longitude=gps_lon,
            segment_id=matched_seg_id,
        )

    if risk.risk_level in ("HIGH", "CRITICAL"):
        speed_risk_store.maybe_record(
            risk,
            source_mode=source_mode,
            latitude=gps_lat,
            longitude=gps_lon,
            segment_id=matched_seg_id,
        )

    curve_intel = analyze_curve_intelligence(
        geometry,
        gps_lat=gps_lat,
        gps_lon=gps_lon,
        osm_segments=highway_store.segments,
    )
    traffic_intel = analyze_traffic_intelligence(
        detections,
        active_tracks,
        geometry,
        vehicle_speed_kmh=vehicle_speed_kmh if speed_source != "unavailable" else None,
    )
    warnings = warning_engine.evaluate(
        detections,
        geometry,
        sight,
        risk,
        curve_intel=curve_intel,
        traffic_intel=traffic_intel,
        nightguard=nightguard_res,
    )
    epistemic = build_epistemic_summary(detections, geometry, sight)

    # Concise driver-facing response summary (prioritizes immediate action)
    if traffic_intel.wrong_way_detected:
        driver_response = "Slow immediately, prepare to yield or move safely left — potential wrong-way vehicle."
    elif risk.risk_level == "CRITICAL":
        driver_response = "Reduce speed immediately — stopping distance exceeds available visibility."
    elif nightguard_res.severity == "severe" and nightguard_res.driver_recommendation:
        driver_response = nightguard_res.driver_recommendation
    elif traffic_intel.dangerous_overtaking_detected or traffic_intel.oncoming_risk_elevated:
        driver_response = "Hold lane and reduce speed — oncoming traffic conflict ahead."
    elif curve_intel.severity in ("hairpin", "sharp") or curve_intel.blind_curve_suspected:
        driver_response = "Decelerate before curve entry and keep left — restricted visibility ahead."
    elif nightguard_res.severity == "moderate" and nightguard_res.driver_recommendation:
        driver_response = nightguard_res.driver_recommendation
    elif risk.risk_level == "HIGH":
        driver_response = "Ease off accelerator and increase following gap."
    elif risk.risk_level == "MODERATE":
        driver_response = "Proceed cautiously and stay alert for changing visibility."
    elif risk.risk_level == "LOW":
        driver_response = "Maintain safe speed and monitor visible corridor."
    else:
        driver_response = "Drive attentively — insufficient validated inputs for automated speed advisory."
    warn_ms = (time.perf_counter() - t_warn_start) * 1000.0

    total_ms = decode_ms + (time.perf_counter() - t0) * 1000.0
    latency = LatencyBreakdown(
        decode_ms=round(decode_ms, 2),
        detection_ms=round(det_ms, 2),
        geometry_ms=round(geo_ms, 2),
        risk_ms=round(risk_ms, 2),
        warning_ms=round(warn_ms, 2),
        total_ms=round(total_ms, 2),
    )

    total_frames_processed += 1
    latency_history.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "decode_ms": latency.decode_ms,
            "detection_ms": latency.detection_ms,
            "geometry_ms": latency.geometry_ms,
            "risk_ms": latency.risk_ms,
            "total_ms": latency.total_ms,
            "detection_count": len(detections),
            "source_mode": source_mode,
        }
    )

    h, w = frame_bgr.shape[:2]
    return AnalysisResponse(
        frame_id=uuid.uuid4().hex[:10],
        timestamp_iso=datetime.now(timezone.utc).isoformat(),
        source_mode=source_mode,
        engine=detector.engine_name,
        model_name=detector.model_name,
        model_loaded=detector.loaded,
        model_error=model_error,
        image_width=w,
        image_height=h,
        detections=detections,
        road_geometry=geometry,
        sight_distance=sight,
        risk=risk,
        warnings=warnings,
        epistemic_summary=epistemic,
        latency=latency,
        curve_intelligence=curve_intel.model_dump(),
        traffic_intelligence=traffic_intel.model_dump(),
        nightguard=nightguard_res.model_dump(),
        driver_response_summary=driver_response,
    )


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "sightline-backend",
        "version": "1.0.0",
        "engine": detector.engine_name,
        "model_name": detector.model_name,
        "model_license": detector.model_license,
        "model_source": detector.model_source,
        "model_loaded": detector.loaded,
        "model_error": detector.error,
        "device": detector.device,
        "frames_processed": total_frames_processed,
        "db_path": str(hazard_db.db_path),
        "timestamp_iso": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/api/model/warmup")
def warmup_model() -> dict:
    ok = detector.ensure_loaded()
    return {
        "model_name": detector.model_name,
        "model_loaded": ok,
        "device": detector.device,
        "error": detector.error,
    }


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_frame(
    file: UploadFile = File(...),
    metadata: str = Form("{}"),
) -> AnalysisResponse:
    t_dec = time.perf_counter()
    raw = await file.read()
    frame = _decode_image_bytes(raw)
    decode_ms = (time.perf_counter() - t_dec) * 1000.0
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image frame.")

    try:
        meta = json.loads(metadata) if metadata else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid metadata JSON: {exc}") from exc

    cal_raw = meta.get("calibration") or {}
    calibration = CameraCalibration(**cal_raw)
    return _run_pipeline(
        frame,
        source_mode=meta.get("source_mode", "live"),
        calibration=calibration,
        vehicle_speed_kmh=meta.get("vehicle_speed_kmh"),
        speed_source=meta.get("speed_source", "unavailable"),
        posted_speed_limit_kmh=meta.get("posted_speed_limit_kmh"),
        reaction_time_s=float(meta.get("reaction_time_s", 1.5)),
        surface_condition=meta.get("surface_condition", "unknown"),
        brake_efficiency=float(meta.get("brake_efficiency", 0.85)),
        lateral_accel_limit_mps2=float(meta.get("lateral_accel_limit_mps2", 2.0)),
        safety_factor=float(meta.get("safety_factor", 1.25)),
        conf_threshold=float(meta.get("conf_threshold", 0.30)),
        decode_ms=decode_ms,
        gps_lat=meta.get("gps_lat"),
        gps_lon=meta.get("gps_lon"),
    )


@app.websocket("/ws/analyze")
async def websocket_analyze(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            msg_text = await ws.receive_text()
            t_dec = time.perf_counter()
            try:
                payload = json.loads(msg_text)
                img_b64 = payload.get("image_base64", "")
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                raw = base64.b64decode(img_b64)
                frame = _decode_image_bytes(raw)
                decode_ms = (time.perf_counter() - t_dec) * 1000.0
                if frame is None:
                    await ws.send_json({"error": "Invalid frame image data."})
                    continue

                cal_raw = payload.get("calibration") or {}
                calibration = CameraCalibration(**cal_raw)
                res = _run_pipeline(
                    frame,
                    source_mode=payload.get("source_mode", "live"),
                    calibration=calibration,
                    vehicle_speed_kmh=payload.get("vehicle_speed_kmh"),
                    speed_source=payload.get("speed_source", "unavailable"),
                    posted_speed_limit_kmh=payload.get("posted_speed_limit_kmh"),
                    reaction_time_s=float(payload.get("reaction_time_s", 1.5)),
                    surface_condition=payload.get("surface_condition", "unknown"),
                    brake_efficiency=float(payload.get("brake_efficiency", 0.85)),
                    lateral_accel_limit_mps2=float(payload.get("lateral_accel_limit_mps2", 2.0)),
                    safety_factor=float(payload.get("safety_factor", 1.25)),
                    conf_threshold=float(payload.get("conf_threshold", 0.30)),
                    decode_ms=decode_ms,
                    gps_lat=payload.get("gps_lat"),
                    gps_lon=payload.get("gps_lon"),
                )
                await ws.send_json(res.model_dump())
            except Exception as exc:
                await ws.send_json({"error": str(exc)})
    except WebSocketDisconnect:
        return


@app.post("/api/risk/calculate", response_model=RiskAssessment)
def risk_calculate(req: RiskRequest) -> RiskAssessment:
    return calculate_risk(req)


@app.get("/api/hazards", response_model=list[HazardRecord])
def list_hazards(
    category: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    include_snapshot: bool = Query(False),
) -> list[HazardRecord]:
    return hazard_db.list_hazards(category=category, status=status, include_snapshot=include_snapshot)


MAX_GPS_ACCURACY_M = float(os.getenv("SIGHTLINE_MAX_GPS_ACCURACY_M", "250.0"))
MAX_GPS_AGE_MS = int(os.getenv("SIGHTLINE_MAX_GPS_AGE_MS", "60000"))


def _evaluate_location_fix(
    latitude: float,
    longitude: float,
    accuracy_m: float,
    timestamp_ms: int,
    max_accuracy_m: Optional[float] = None,
    max_age_ms: Optional[int] = None,
) -> LocationValidationResponse:
    eff_max_acc = max_accuracy_m if max_accuracy_m is not None else MAX_GPS_ACCURACY_M
    eff_max_age = max_age_ms if max_age_ms is not None else MAX_GPS_AGE_MS
    now_ms = int(time.time() * 1000)
    age_ms = now_ms - timestamp_ms
    reasons: list[str] = []

    if age_ms < -15000:
        reasons.append(f"Coordinate timestamp is {abs(age_ms)} ms in the future.")
        return LocationValidationResponse(
            valid=False,
            status="rejected_future",
            reasons=reasons,
            latitude=latitude,
            longitude=longitude,
            accuracy_m=accuracy_m,
            age_ms=age_ms,
            max_accuracy_m=eff_max_acc,
            max_age_ms=eff_max_age,
        )
    if age_ms > eff_max_age:
        reasons.append(f"Coordinate fix is stale (age {age_ms / 1000:.1f}s > limit {eff_max_age / 1000:.0f}s).")
        return LocationValidationResponse(
            valid=False,
            status="rejected_stale",
            reasons=reasons,
            latitude=latitude,
            longitude=longitude,
            accuracy_m=accuracy_m,
            age_ms=age_ms,
            max_accuracy_m=eff_max_acc,
            max_age_ms=eff_max_age,
        )
    if accuracy_m > eff_max_acc:
        reasons.append(
            f"Location accuracy ±{accuracy_m:.1f} m exceeds configured limit ±{eff_max_acc:.0f} m."
        )
        return LocationValidationResponse(
            valid=False,
            status="rejected_inaccurate",
            reasons=reasons,
            latitude=latitude,
            longitude=longitude,
            accuracy_m=accuracy_m,
            age_ms=age_ms,
            max_accuracy_m=eff_max_acc,
            max_age_ms=eff_max_age,
        )

    return LocationValidationResponse(
        valid=True,
        status="accepted",
        reasons=[f"Validated within ±{eff_max_acc:.0f} m accuracy and {eff_max_age / 1000:.0f}s freshness window."],
        latitude=latitude,
        longitude=longitude,
        accuracy_m=accuracy_m,
        age_ms=age_ms,
        max_accuracy_m=eff_max_acc,
        max_age_ms=eff_max_age,
    )


@app.post("/api/location/validate", response_model=LocationValidationResponse)
def validate_location(req: LocationValidationRequest) -> LocationValidationResponse:
    return _evaluate_location_fix(
        latitude=req.latitude,
        longitude=req.longitude,
        accuracy_m=req.accuracy_m,
        timestamp_ms=req.timestamp_ms,
        max_accuracy_m=req.max_accuracy_m,
        max_age_ms=req.max_age_ms,
    )


@app.post("/api/hazards", response_model=dict)
def create_hazard(payload: HazardCreate) -> dict:
    if payload.gps_accuracy_m is not None and payload.gps_accuracy_m > MAX_GPS_ACCURACY_M:
        raise HTTPException(
            status_code=422,
            detail=(
                f"GPS accuracy ±{payload.gps_accuracy_m:.1f} m exceeds maximum allowed "
                f"±{MAX_GPS_ACCURACY_M:.0f} m. Move to an open area or adjust SIGHTLINE_MAX_GPS_ACCURACY_M."
            ),
        )
    if payload.gps_timestamp_ms is not None:
        age_ms = int(time.time() * 1000) - payload.gps_timestamp_ms
        if age_ms > MAX_GPS_AGE_MS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"GPS coordinate fix is stale (age {age_ms / 1000:.1f}s > limit "
                    f"{MAX_GPS_AGE_MS / 1000:.0f}s). Refresh GPS before recording a hazard."
                ),
            )
        if age_ms < -15000:
            raise HTTPException(
                status_code=422,
                detail="GPS coordinate timestamp is invalid (in the future).",
            )
    record, deduplicated = hazard_db.create_or_deduplicate(payload)
    return {"hazard": record.model_dump(), "deduplicated": deduplicated}


@app.patch("/api/hazards/{hazard_id}/verify", response_model=HazardRecord)
def verify_hazard(hazard_id: int, req: HazardVerifyRequest) -> HazardRecord:
    updated = hazard_db.verify_hazard(hazard_id, req.status, req.reviewer_note)
    if updated is None:
        raise HTTPException(status_code=404, detail="Hazard record not found.")
    return updated


@app.delete("/api/hazards/{hazard_id}")
def delete_hazard(hazard_id: int) -> dict:
    deleted = hazard_db.delete_hazard(hazard_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Hazard record not found.")
    return {"deleted": True, "id": hazard_id}


@app.get("/api/hazards/nearby", response_model=list[HazardRecord])
def nearby_hazards(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    radius_m: float = Query(300.0, ge=25.0, le=5000.0),
) -> list[HazardRecord]:
    return hazard_db.find_nearby(lat=lat, lon=lon, radius_m=radius_m)


@app.get("/api/infrastructure/recommendations", response_model=list[InfrastructureRecommendation])
def infrastructure_recommendations() -> list[InfrastructureRecommendation]:
    return hazard_db.generate_infrastructure_recommendations()


@app.get("/api/metrics")
def runtime_metrics() -> dict:
    samples = list(latency_history)
    if samples:
        totals = [s["total_ms"] for s in samples]
        dets = [s["detection_ms"] for s in samples]
        geos = [s["geometry_ms"] for s in samples]
        summary = {
            "sample_count": len(samples),
            "avg_total_ms": round(sum(totals) / len(totals), 2),
            "p95_total_ms": round(sorted(totals)[min(len(totals) - 1, int(len(totals) * 0.95))], 2),
            "avg_detection_ms": round(sum(dets) / len(dets), 2),
            "avg_geometry_ms": round(sum(geos) / len(geos), 2),
            "avg_fps": round(1000.0 / max(1.0, sum(totals) / len(totals)), 2),
        }
    else:
        summary = None

    eval_report_path = Path(__file__).resolve().parent.parent / "eval" / "latest_eval_report.json"
    eval_report = None
    if eval_report_path.exists():
        try:
            eval_report = json.loads(eval_report_path.read_text(encoding="utf-8"))
        except Exception:
            eval_report = None

    idd_report_path = Path(__file__).resolve().parent.parent / "eval" / "idd_lite_val_report.json"
    idd_report = None
    if idd_report_path.exists():
        try:
            idd_report = json.loads(idd_report_path.read_text(encoding="utf-8"))
        except Exception:
            idd_report = None

    return {
        "frames_processed_total": total_frames_processed,
        "latency_summary": summary,
        "recent_samples": samples[-30:],
        "evaluation_report": eval_report,
        "idd_lite_report": idd_report,
        "note": "Metrics reflect only actual processed frames. No fabricated accuracy or latency numbers.",
    }
