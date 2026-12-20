/** TypeScript mirrors of backend/app/highway_schemas.py (MARGA AI). */

export type DataMode = 'live' | 'historical' | 'cached' | 'manual' | 'demo' | 'unavailable';
export type SegmentRiskCategory = 'LOW' | 'MODERATE' | 'HIGH' | 'CRITICAL' | 'INSUFFICIENT_DATA';
export type EvidenceTier = 'observed' | 'rule_based_estimate' | 'model_prediction' | 'missing';
export type OsmSourceStatus = 'live_osm' | 'cached_osm' | 'unavailable';

export interface LatLon {
  lat: number;
  lon: number;
}

export interface DataProvenanceEntry {
  source_id: string;
  source_name: string;
  data_type: string;
  connection_status: 'connected' | 'local_file' | 'on_demand' | 'not_connected';
  mode: DataMode;
  retrieval_date: string | null;
  geographic_coverage: string;
  limitations: string[];
}

export interface HighwaySegment {
  segment_id: string;
  osm_way_id: number | null;
  road_name: string | null;
  road_ref: string | null;
  road_classification: string;
  start: LatLon;
  end: LatLon;
  midpoint: LatLon;
  coordinates: LatLon[];
  length_m: number;
  max_bearing_change_deg: number;
  total_bearing_change_deg: number;
  estimated_curve_radius_m: number | null;
  curvature_class: 'straight' | 'gentle' | 'moderate' | 'sharp' | 'unknown';
  posted_speed_limit_kmh: number | null;
  road_width_m: number | null;
  lanes: number | null;
  surface: string | null;
  lit: boolean | null;
  junction_count_nearby: number | null;
  nearest_junction_m: number | null;
  nearest_settlement_m: number | null;
  nearest_settlement_name: string | null;
  associated_hazard_ids: number[];
  hazard_observation_count: number;
  verified_hazard_count: number;
  missing_attributes: string[];
  data_source: string;
}

export interface RiskFactorDetail {
  dimension: string;
  weight: number;
  score: number | null;
  weighted_contribution: number | null;
  evidence_tier: EvidenceTier;
  available: boolean;
  summary: string;
  evidence_items: string[];
}

export interface SegmentRiskAssessment {
  segment_id: string;
  risk_score: number | null;
  risk_category: SegmentRiskCategory;
  model_type: string;
  factors: RiskFactorDetail[];
  data_completeness: number;
  data_confidence: 'high' | 'moderate' | 'low' | 'insufficient';
  missing_data_indicators: string[];
  assessed_at: string;
  disclaimer: string;
}

export interface SegmentRiskExplanation {
  segment_id: string;
  segment_label: string;
  risk_category: SegmentRiskCategory;
  risk_score: number | null;
  headline: string;
  contributing_factors: string[];
  evidence_summary: string[];
  uncertainty_notes: string[];
  missing_data_indicators: string[];
  narrative: string;
}

export interface SegmentSafeSpeedResponse {
  segment_id: string;
  available: boolean;
  official_speed_limit_kmh: number | null;
  advisory_speed_kmh: number | null;
  curve_speed_cap_kmh: number | null;
  sight_speed_cap_kmh: number | null;
  limiting_factor: string;
  surface_condition: string;
  reaction_time_s: number;
  stopping_distance_at_advisory_m: number | null;
  reasons: string[];
  missing_inputs: string[];
  assumptions: Record<string, unknown>;
  advisory_vs_legal_note: string;
}

export interface InterventionItem {
  intervention_id: string;
  segment_id: string;
  target_risk_dimension: string;
  identified_problem: string;
  suggested_intervention: string;
  reason: string;
  road_class_applicability: string;
  expected_benefit_qualitative: string;
  estimated_cost_inr: string | null;
  cost_model_note: string;
  confidence: 'high' | 'moderate' | 'low';
  requires_engineering_audit: boolean;
}

export interface PrioritySegmentItem {
  rank: number;
  segment_id: string;
  segment_label: string;
  road_classification: string;
  length_m: number;
  midpoint: LatLon;
  priority_score: number | null;
  risk_score: number | null;
  risk_category: SegmentRiskCategory;
  evidence_completeness: number;
  priority_confidence: 'high' | 'moderate' | 'low' | 'insufficient';
  hazard_observation_count: number;
  ranking_reasons: string[];
  top_recommended_action: string | null;
}

export interface HighwayAnalysisRequest {
  south: number;
  west: number;
  north: number;
  east: number;
  segment_length_m: number;
  force_refresh?: boolean;
}

export interface HighwayAnalysisSummary {
  bbox: { south: number; west: number; north: number; east: number };
  segment_length_m: number;
  total_segments: number;
  cache_hit: boolean;
  retrieved_at: string;
  source_status: OsmSourceStatus;
  error_message: string | null;
  provenance: DataProvenanceEntry[];
}

export interface SystemHealthResponse {
  status: string;
  service: string;
  timestamp: string;
  corridor_loaded: boolean;
  segments_count: number;
  hazards_count: number;
  unmatched_hazards_count: number;
  last_osm_source_status: OsmSourceStatus;
  last_osm_retrieved_at: string | null;
  provenance: DataProvenanceEntry[];
}

export interface GeocodeCandidate {
  place_id: string;
  display_name: string;
  category: string | null;
  place_type: string | null;
  lat: number;
  lon: number;
  south: number;
  west: number;
  north: number;
  east: number;
  raw_span_lat_deg: number;
  raw_span_lon_deg: number;
  bbox_adjusted: boolean;
  adjustment_note: string | null;
}

export interface GeocodeResponse {
  query: string;
  status: 'ok' | 'no_results' | 'unavailable';
  results: GeocodeCandidate[];
  error_message: string | null;
  source: string;
}
