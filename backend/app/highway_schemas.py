"""Pydantic v2 contracts for SIGHTLINE 2.0 District-Level Highway Intelligence.

Kept strictly separate from existing `schemas.py` to preserve backward compatibility.
Never invents missing road attributes, crash history, or unverified cost savings.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

DataMode = Literal["live", "historical", "cached", "manual", "demo", "unavailable"]
SegmentRiskCategory = Literal["LOW", "MODERATE", "HIGH", "CRITICAL", "INSUFFICIENT_DATA"]
EvidenceTier = Literal["observed", "rule_based_estimate", "model_prediction", "missing"]


class LatLon(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class DataProvenanceEntry(BaseModel):
    source_id: str
    source_name: str
    data_type: str
    connection_status: Literal["connected", "local_file", "on_demand", "not_connected"]
    mode: DataMode
    retrieval_date: Optional[str] = None
    geographic_coverage: str
    limitations: list[str] = Field(default_factory=list)


class HighwaySegment(BaseModel):
    segment_id: str
    osm_way_id: Optional[int] = None
    road_name: Optional[str] = None
    road_ref: Optional[str] = None
    road_classification: str = "unclassified"
    start: LatLon
    end: LatLon
    midpoint: LatLon
    coordinates: list[LatLon]
    length_m: float = Field(..., gt=0.0)
    # Geometry attributes computed directly from real polyline coordinates
    max_bearing_change_deg: float = 0.0
    total_bearing_change_deg: float = 0.0
    estimated_curve_radius_m: Optional[float] = None
    curvature_class: Literal["straight", "gentle", "moderate", "sharp", "unknown"] = "unknown"
    # Optional OSM attributes — explicitly None when unmapped
    posted_speed_limit_kmh: Optional[float] = None
    road_width_m: Optional[float] = None
    lanes: Optional[int] = None
    surface: Optional[str] = None
    lit: Optional[bool] = None
    # Proximity attributes derived from real OSM nodes
    junction_count_nearby: Optional[int] = None
    nearest_junction_m: Optional[float] = None
    nearest_settlement_m: Optional[float] = None
    nearest_settlement_name: Optional[str] = None
    # Associated real SQLite hazard observations
    associated_hazard_ids: list[int] = Field(default_factory=list)
    hazard_observation_count: int = 0
    verified_hazard_count: int = 0
    missing_attributes: list[str] = Field(default_factory=list)
    data_source: str = "OpenStreetMap Overpass API"


class RiskFactorDetail(BaseModel):
    dimension: str
    weight: float = Field(..., ge=0.0, le=1.0)
    score: Optional[float] = Field(None, ge=0.0, le=100.0)
    weighted_contribution: Optional[float] = None
    evidence_tier: EvidenceTier
    available: bool
    summary: str
    evidence_items: list[str] = Field(default_factory=list)


class SegmentRiskAssessment(BaseModel):
    segment_id: str
    risk_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=100.0,
        description="Transparent rule-based composite index [0..100] — NOT empirical crash probability.",
    )
    risk_category: SegmentRiskCategory
    model_type: str = "rule_based_weighted_baseline_v1"
    factors: list[RiskFactorDetail]
    data_completeness: float = Field(..., ge=0.0, le=1.0)
    data_confidence: Literal["high", "moderate", "low", "insufficient"]
    missing_data_indicators: list[str] = Field(default_factory=list)
    assessed_at: str
    disclaimer: str = (
        "Composite rule-based risk index for engineering screening only. "
        "Does NOT represent an empirically calibrated crash probability."
    )


class SegmentRiskExplanation(BaseModel):
    segment_id: str
    segment_label: str
    risk_category: SegmentRiskCategory
    risk_score: Optional[float] = None
    headline: str
    contributing_factors: list[str] = Field(default_factory=list)
    evidence_summary: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    missing_data_indicators: list[str] = Field(default_factory=list)
    narrative: str


class SegmentSafeSpeedResponse(BaseModel):
    segment_id: str
    available: bool
    official_speed_limit_kmh: Optional[float] = None
    advisory_speed_kmh: Optional[float] = None
    curve_speed_cap_kmh: Optional[float] = None
    sight_speed_cap_kmh: Optional[float] = None
    limiting_factor: str
    surface_condition: str
    reaction_time_s: float
    stopping_distance_at_advisory_m: Optional[float] = None
    reasons: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    assumptions: dict[str, object] = Field(default_factory=dict)
    advisory_vs_legal_note: str = (
        "Advisory speed is a conservative engineering estimate and never replaces "
        "or exceeds officially notified speed limits."
    )


class InterventionItem(BaseModel):
    intervention_id: str
    segment_id: str
    target_risk_dimension: str
    identified_problem: str
    suggested_intervention: str
    reason: str
    road_class_applicability: str
    expected_benefit_qualitative: str
    estimated_cost_inr: Optional[str] = None
    cost_model_note: str = (
        "Cost omitted unless supported by a verified state/district Schedule of Rates (SoR) model."
    )
    confidence: Literal["high", "moderate", "low"]
    requires_engineering_audit: bool = True


class PrioritySegmentItem(BaseModel):
    rank: int
    segment_id: str
    segment_label: str
    road_classification: str
    length_m: float
    midpoint: LatLon
    priority_score: Optional[float] = Field(None, ge=0.0, le=100.0)
    risk_score: Optional[float] = None
    risk_category: SegmentRiskCategory
    evidence_completeness: float = Field(..., ge=0.0, le=1.0)
    priority_confidence: Literal["high", "moderate", "low", "insufficient"]
    hazard_observation_count: int = 0
    ranking_reasons: list[str] = Field(default_factory=list)
    top_recommended_action: Optional[str] = None


class HighwayAnalysisRequest(BaseModel):
    south: float = Field(..., ge=-90.0, le=90.0)
    west: float = Field(..., ge=-180.0, le=180.0)
    north: float = Field(..., ge=-90.0, le=90.0)
    east: float = Field(..., ge=-180.0, le=180.0)
    segment_length_m: float = Field(500.0, ge=200.0, le=1000.0)
    force_refresh: bool = False


class HighwayAnalysisSummary(BaseModel):
    bbox: dict[str, float]
    segment_length_m: float
    total_segments: int
    cache_hit: bool
    retrieved_at: str
    source_status: Literal["live_osm", "cached_osm", "unavailable"]
    error_message: Optional[str] = None
    provenance: list[DataProvenanceEntry] = Field(default_factory=list)


class GeocodeCandidate(BaseModel):
    place_id: str
    display_name: str
    category: Optional[str] = None
    place_type: Optional[str] = None
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    south: float = Field(..., ge=-90.0, le=90.0)
    west: float = Field(..., ge=-180.0, le=180.0)
    north: float = Field(..., ge=-90.0, le=90.0)
    east: float = Field(..., ge=-180.0, le=180.0)
    raw_span_lat_deg: float
    raw_span_lon_deg: float
    bbox_adjusted: bool = False
    adjustment_note: Optional[str] = None


class GeocodeResponse(BaseModel):
    query: str
    status: Literal["ok", "no_results", "unavailable"]
    results: list[GeocodeCandidate] = Field(default_factory=list)
    error_message: Optional[str] = None
    source: str = "OpenStreetMap Nominatim"
