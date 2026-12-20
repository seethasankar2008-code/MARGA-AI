"""Standalone FastAPI APIRouter for SIGHTLINE 2.0 District-Level Highway Intelligence.

Zero modifications to existing `main.py` are performed here. This router can be
tested independently via FastAPI `TestClient` and mounted later with 2 lines in `main.py`
once explicitly approved by the user.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from .data_provenance import get_provenance_registry
from .database import HazardDatabase
from .hazard_association import associate_hazards_with_segments
from .highway_schemas import (
    GeocodeResponse,
    HighwayAnalysisRequest,
    HighwayAnalysisSummary,
    HighwaySegment,
    InterventionItem,
    PrioritySegmentItem,
    SegmentRiskAssessment,
    SegmentRiskExplanation,
    SegmentSafeSpeedResponse,
)
from .intervention_engine import recommend_interventions
from .osm_service import OSMService
from .priority_engine import rank_segments_for_priority
from .risk_explanation import build_risk_explanation
from .road_segmentation import segment_osm_data
from .safe_speed import compute_segment_safe_speed
from .schemas import HazardRecord
from .segment_risk import WeightedBaselineRiskModel


@dataclass
class HighwayIntelligenceStore:
    """Holds the latest real analyzed corridor state in memory (starts empty — zero fake data)."""

    segments: list[HighwaySegment] = field(default_factory=list)
    segment_map: dict[str, HighwaySegment] = field(default_factory=dict)
    assessments: dict[str, SegmentRiskAssessment] = field(default_factory=dict)
    explanations: dict[str, SegmentRiskExplanation] = field(default_factory=dict)
    safe_speeds: dict[str, SegmentSafeSpeedResponse] = field(default_factory=dict)
    interventions: dict[str, list[InterventionItem]] = field(default_factory=dict)
    hazards_by_seg: dict[str, list[HazardRecord]] = field(default_factory=dict)
    last_summary: Optional[HighwayAnalysisSummary] = None
    last_osm_mode: str = "unavailable"
    last_retrieved_at: Optional[str] = None
    unmatched_hazard_count: int = 0

    def reset(self) -> None:
        self.segments = []
        self.segment_map = {}
        self.assessments = {}
        self.explanations = {}
        self.safe_speeds = {}
        self.interventions = {}
        self.hazards_by_seg = {}
        self.last_summary = None


def create_highway_router(
    *,
    hazard_db: Optional[HazardDatabase] = None,
    osm_service: Optional[OSMService] = None,
    risk_model: Optional[WeightedBaselineRiskModel] = None,
    store: Optional[HighwayIntelligenceStore] = None,
) -> APIRouter:
    """Factory returning a self-contained APIRouter with injectable dependencies for testing."""
    db = hazard_db or HazardDatabase()
    osm = osm_service or OSMService()
    model = risk_model or WeightedBaselineRiskModel()
    state = store or HighwayIntelligenceStore()

    router = APIRouter(tags=["MARGA AI Highway Intelligence"])

    def _recompute_intelligence(raw_segments: list[HighwaySegment]) -> None:
        hazards = db.list_hazards(include_snapshot=False, limit=1000)
        enriched_segs, hazards_by_seg, unmatched = associate_hazards_with_segments(raw_segments, hazards)

        assessments: dict[str, SegmentRiskAssessment] = {}
        explanations: dict[str, SegmentRiskExplanation] = {}
        safe_speeds: dict[str, SegmentSafeSpeedResponse] = {}
        interventions: dict[str, list[InterventionItem]] = {}

        for seg in enriched_segs:
            seg_haz = hazards_by_seg.get(seg.segment_id, [])
            assess = model.assess_segment(seg, seg_haz)
            assessments[seg.segment_id] = assess
            explanations[seg.segment_id] = build_risk_explanation(seg, assess)
            safe_speeds[seg.segment_id] = compute_segment_safe_speed(seg)
            interventions[seg.segment_id] = recommend_interventions(seg, assess)

        state.segments = enriched_segs
        state.segment_map = {s.segment_id: s for s in enriched_segs}
        state.hazards_by_seg = hazards_by_seg
        state.assessments = assessments
        state.explanations = explanations
        state.safe_speeds = safe_speeds
        state.interventions = interventions
        state.unmatched_hazard_count = unmatched

    def _get_segment_or_404(segment_id: str) -> HighwaySegment:
        seg = state.segment_map.get(segment_id)
        if seg is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Segment '{segment_id}' not found. Run POST /api/roads/segments/analyze "
                    "for a real bounding box first."
                ),
            )
        return seg

    @router.get("/api/roads/geocode", response_model=GeocodeResponse)
    def geocode_road_location(
        q: str = Query(..., min_length=2, max_length=120),
        limit: int = Query(5, ge=1, le=10),
    ) -> GeocodeResponse:
        res = osm.geocode_location(q, limit=limit)
        return GeocodeResponse(**res)

    @router.post("/api/roads/segments/analyze", response_model=HighwayAnalysisSummary)
    def analyze_corridor(payload: HighwayAnalysisRequest) -> HighwayAnalysisSummary:
        fetch = osm.fetch_corridor(
            payload.south,
            payload.west,
            payload.north,
            payload.east,
            force_refresh=payload.force_refresh,
        )
        state.last_retrieved_at = fetch.retrieved_at
        if fetch.source_status == "live_osm":
            state.last_osm_mode = "live"
        elif fetch.source_status == "cached_osm":
            state.last_osm_mode = "cached"
        else:
            state.last_osm_mode = "unavailable"

        hazards_count = len(db.list_hazards(include_snapshot=False, limit=1000))
        provenance = get_provenance_registry(
            osm_last_retrieved=state.last_retrieved_at,
            osm_mode=state.last_osm_mode,
            hazard_count=hazards_count,
        )

        if fetch.data is None or fetch.source_status == "unavailable":
            state.reset()
            summary = HighwayAnalysisSummary(
                bbox={
                    "south": payload.south,
                    "west": payload.west,
                    "north": payload.north,
                    "east": payload.east,
                },
                segment_length_m=payload.segment_length_m,
                total_segments=0,
                cache_hit=False,
                retrieved_at=fetch.retrieved_at,
                source_status="unavailable",
                error_message=fetch.error_message,
                provenance=provenance,
            )
            state.last_summary = summary
            return summary

        source_label = (
            "OpenStreetMap Overpass API (live)"
            if fetch.source_status == "live_osm"
            else f"OpenStreetMap Overpass API (cached {fetch.retrieved_at})"
        )
        raw_segments = segment_osm_data(
            fetch.data,
            segment_length_m=payload.segment_length_m,
            data_source=source_label,
        )
        _recompute_intelligence(raw_segments)

        summary = HighwayAnalysisSummary(
            bbox={
                "south": payload.south,
                "west": payload.west,
                "north": payload.north,
                "east": payload.east,
            },
            segment_length_m=payload.segment_length_m,
            total_segments=len(state.segments),
            cache_hit=fetch.cache_hit,
            retrieved_at=fetch.retrieved_at,
            source_status=fetch.source_status,
            error_message=fetch.error_message,
            provenance=provenance,
        )
        state.last_summary = summary
        return summary

    @router.get("/api/roads/segments", response_model=list[HighwaySegment])
    def list_segments() -> list[HighwaySegment]:
        return state.segments

    @router.get("/api/roads/segments/{segment_id}", response_model=HighwaySegment)
    def get_segment(segment_id: str) -> HighwaySegment:
        return _get_segment_or_404(segment_id)

    @router.get("/api/risk/segments", response_model=list[SegmentRiskAssessment])
    def list_risk_assessments() -> list[SegmentRiskAssessment]:
        return [state.assessments[s.segment_id] for s in state.segments if s.segment_id in state.assessments]

    @router.get("/api/risk/segments/{segment_id}/explanation", response_model=SegmentRiskExplanation)
    def get_risk_explanation(segment_id: str) -> SegmentRiskExplanation:
        _get_segment_or_404(segment_id)
        return state.explanations[segment_id]

    @router.get("/api/speed/segments/{segment_id}", response_model=SegmentSafeSpeedResponse)
    def get_segment_safe_speed(
        segment_id: str,
        available_sight_distance_m: Optional[float] = Query(None, gt=0.0, le=2000.0),
        weather_condition: Optional[str] = Query(None, max_length=32),
    ) -> SegmentSafeSpeedResponse:
        seg = _get_segment_or_404(segment_id)
        if available_sight_distance_m is None and weather_condition is None:
            return state.safe_speeds[segment_id]
        return compute_segment_safe_speed(
            seg,
            available_sight_distance_m=available_sight_distance_m,
            weather_condition=weather_condition,
        )

    @router.get("/api/interventions/priority", response_model=list[PrioritySegmentItem])
    def get_priority_segments(top_n: int = Query(10, ge=1, le=100)) -> list[PrioritySegmentItem]:
        if not state.segments:
            return []
        return rank_segments_for_priority(
            state.segments,
            state.assessments,
            state.interventions,
            top_n=top_n,
        )

    @router.get("/api/interventions/segments/{segment_id}", response_model=list[InterventionItem])
    def get_segment_interventions(segment_id: str) -> list[InterventionItem]:
        _get_segment_or_404(segment_id)
        return state.interventions.get(segment_id, [])

    @router.get("/api/monitoring/hazards", response_model=list[HazardRecord])
    def get_monitoring_hazards(
        category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = Query(200, ge=1, le=1000),
    ) -> list[HazardRecord]:
        return db.list_hazards(category=category, status=status, include_snapshot=False, limit=limit)

    @router.get("/api/system/health")
    def get_system_health() -> dict[str, object]:
        hazards_count = len(db.list_hazards(include_snapshot=False, limit=1000))
        provenance = get_provenance_registry(
            osm_last_retrieved=state.last_retrieved_at,
            osm_mode=state.last_osm_mode,
            hazard_count=hazards_count,
        )
        return {
            "status": "ok",
            "service": "sightline-2.0-highway-intelligence",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "corridor_loaded": len(state.segments) > 0,
            "segments_count": len(state.segments),
            "hazards_count": hazards_count,
            "unmatched_hazards_count": state.unmatched_hazard_count,
            "last_osm_source_status": state.last_summary.source_status if state.last_summary else "unavailable",
            "last_osm_retrieved_at": state.last_retrieved_at,
            "provenance": [p.model_dump() for p in provenance],
        }

    return router
