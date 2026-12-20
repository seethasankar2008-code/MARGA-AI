export type EpistemicTier = 'detected' | 'geometric' | 'estimated' | 'undeterminable';
export type RiskLevel = 'LOW' | 'MODERATE' | 'HIGH' | 'CRITICAL' | 'INSUFFICIENT_DATA';
export type SurfaceCondition = 'dry' | 'wet' | 'gravel' | 'unknown';
export type CalibrationStatus = 'calibrated' | 'assumed_defaults' | 'uncalibrated';
export type RoadSceneStatus = 'valid_road' | 'uncertain_road' | 'non_road_or_invalid';
export type MeasurementReliability = 'validated' | 'estimated_uncertain' | 'unavailable';
export type SourceMode = 'live' | 'recorded_video';
export type InferenceMode = 'backend_yolo' | 'browser_edge';
export type HazardCategory =
  | 'pedestrian_crossing'
  | 'cyclist_hazard'
  | 'animal_on_road'
  | 'stopped_vehicle'
  | 'restricted_visibility'
  | 'sharp_curve'
  | 'missing_lane_markings'
  | 'obstacle';
export type VerificationStatus = 'unverified' | 'verified' | 'dismissed';

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  id: string;
  class_id: number;
  label: string;
  category: 'vehicle' | 'vru' | 'animal' | 'sign' | 'signal' | 'other_road_relevant';
  confidence: number;
  bbox: BoundingBox;
  in_road_corridor: boolean;
  estimated_distance_m: number | null;
  distance_uncertainty_m: number | null;
  distance_method: string | null;
  epistemic_tier: EpistemicTier;
  track_id?: number | null;
  lane_zone?: 'ego_lane' | 'opposite_lane' | 'shoulder' | 'uncertain' | null;
  movement_direction?: 'approaching' | 'receding' | 'stationary' | 'uncertain' | null;
  ttc_s?: number | null;
}

export interface CameraCalibration {
  camera_height_m: number;
  vertical_fov_deg: number;
  pitch_deg: number;
  horizon_ratio: number | null;
  status: CalibrationStatus;
}

export interface LaneLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  side: 'left' | 'right' | 'center';
}

export interface RoadGeometry {
  corridor_polygon: number[][];
  lane_lines: LaneLine[];
  lane_marking_visibility: 'good' | 'partial' | 'poor' | 'unavailable';
  left_lane_detected: boolean;
  right_lane_detected: boolean;
  vanishing_point: number[] | null;
  curvature_direction: 'straight' | 'left' | 'right' | 'unknown';
  curvature_index: number | null;
  estimated_curve_radius_m: number | null;
  lighting_condition: 'daylight' | 'dim' | 'night_low_light' | 'illuminated_night' | 'night_glare' | 'glare';
  mean_luminance: number;
  road_mean_luminance?: number | null;
  dark_pixel_ratio?: number | null;
  contrast_score: number;
  glare_ratio: number;
  local_glare_ratio?: number | null;
  sharpness_score?: number | null;
  glare_detected?: boolean;
  visibility_index: number;
  visibility_status: 'clear' | 'reduced' | 'severely_restricted' | 'unknown';
  visibility_reliable?: boolean;
  visibility_limitation_reasons?: string[];
  road_scene_status?: RoadSceneStatus;
  road_scene_reasons?: string[];
  indoor_object_labels?: string[];
  curve_radius_reliable?: boolean;
  measurement_status?: MeasurementReliability;
  epistemic_tier: EpistemicTier;
  notes: string[];
}

export interface SightDistanceEstimate {
  estimated_distance_m: number | null;
  lower_bound_m: number | null;
  upper_bound_m: number | null;
  uncertainty_m: number | null;
  confidence: number | null;
  method: string;
  calibration_status: CalibrationStatus;
  measurement_status?: MeasurementReliability;
  limiting_factor: string;
  horizon_pixel_ratio: number | null;
  epistemic_tier: EpistemicTier;
  unavailable_reason: string | null;
}

export interface EpistemicSummary {
  directly_detected: string[];
  geometrically_estimated: string[];
  estimated_depth_visibility: string[];
  undeterminable: string[];
}

export interface RiskAssumptions {
  reaction_time_s: number;
  surface_condition: SurfaceCondition;
  friction_coefficient_mu: number;
  friction_range_note: string;
  brake_efficiency: number;
  effective_deceleration_mps2: number;
  lateral_accel_limit_mps2: number;
  safety_factor: number;
  gravity_mps2: number;
}

export interface RiskAssessment {
  risk_level: RiskLevel;
  speed_available: boolean;
  speed_source: string;
  speed_data_status?: 'measured_gps' | 'estimated_gps_derived' | 'manual_test' | 'unavailable';
  vehicle_speed_ms: number | null;
  vehicle_speed_kmh: number | null;
  reaction_distance_m: number | null;
  braking_distance_m: number | null;
  total_stopping_distance_m: number | null;
  stopping_distance_status?: 'estimated' | 'unavailable';
  available_distance_m: number | null;
  conservative_available_distance_m: number | null;
  available_distance_status?: 'estimated' | 'unavailable';
  stopping_margin_m: number | null;
  stopping_ratio: number | null;
  curve_advisory_speed_kmh: number | null;
  sight_advisory_speed_kmh: number | null;
  advisory_speed_kmh: number | null;
  limiting_constraint: string;
  reasons: string[];
  missing_inputs: string[];
  assumptions: RiskAssumptions;
}

export interface WarningItem {
  id: string;
  severity: 'info' | 'caution' | 'warning' | 'critical';
  code: string;
  message: string;
  reason: string;
  timestamp_iso: string;
  speakable: boolean;
  estimated_distance_m: number | null;
}

export interface LatencyBreakdown {
  decode_ms: number;
  detection_ms: number;
  geometry_ms: number;
  risk_ms: number;
  warning_ms?: number;
  total_ms: number;
}

export interface CurveIntelligence {
  severity: 'straight' | 'gradual' | 'sharp' | 'hairpin' | 'unknown';
  direction: 'straight' | 'left' | 'right' | 'unknown';
  source: 'camera_detected' | 'map_predicted' | 'combined' | 'unavailable';
  estimated_radius_m: number | null;
  approaching_curve: boolean;
  blind_curve_suspected: boolean;
  visibility_limitation_note: string | null;
  road_condition_risk_score: number | null;
  confidence_note: string;
  map_predicted_curve: {
    segment_id: string;
    label: string;
    distance_ahead_m: number;
    curvature_class: string;
    estimated_curve_radius_m: number | null;
    max_bearing_change_deg: number;
  } | null;
}

export interface TrafficIntelligence {
  traffic_side: 'left_hand_traffic' | 'right_hand_traffic';
  analysis_reliable: boolean;
  unreliable_reason: string | null;
  ego_lane_vehicles: number;
  opposite_lane_vehicles: number;
  uncertain_vehicles: number;
  wrong_way_detected: boolean;
  dangerous_overtaking_detected: boolean;
  oncoming_risk_elevated: boolean;
  min_ttc_s: number | null;
  vehicles?: Array<{
    track_id: number | null;
    label: string;
    lane_zone: 'ego_lane' | 'opposite_lane' | 'shoulder' | 'uncertain';
    movement_direction: 'approaching' | 'receding' | 'stationary' | 'uncertain';
    estimated_distance_m: number | null;
    closing_speed_mps: number | null;
    time_to_collision_s: number | null;
    wrong_way_suspected: boolean;
    dangerous_overtaking_suspected: boolean;
    risk_reason: string | null;
  }>;
}

export type ActionStatus = 'pending_inspection' | 'under_review' | 'action_assigned' | 'resolved';
export type PriorityTier = 'critical' | 'high' | 'medium' | 'low';
export type PreventiveActionType =
  | 'curve_warning_signs'
  | 'road_markings'
  | 'road_lighting'
  | 'pothole_repair_review'
  | 'barrier_inspection'
  | 'vegetation_clearance'
  | 'junction_visibility'
  | 'general_inspection';

export interface AuthorityActionRecord {
  id: number;
  title: string;
  action_type: PreventiveActionType;
  status: ActionStatus;
  priority: PriorityTier;
  priority_reason: string;
  evidence_summary: string;
  segment_id: string | null;
  linked_hazard_ids: number[];
  latitude: number | null;
  longitude: number | null;
  officer_name: string | null;
  officer_note: string | null;
  driver_alert_published: boolean;
  driver_alert_message: string | null;
  created_at: string;
  updated_at: string;
}

export type GlareSeverity = 'none' | 'low' | 'moderate' | 'severe';
export type NightGuardVerification = 'detected' | 'confirmed_hazard' | 'dismissed';

export interface NightGuardRegion {
  bbox: BoundingBox;
  peak_brightness: number;
  area_ratio: number;
  contrast_ratio: number;
  circularity: number;
  linked_to_vehicle: boolean;
  is_neutral_white_yellow: boolean;
  glare_score: number;
}

export interface NightGuardAnalysis {
  active: boolean;
  night_context: boolean;
  severity: GlareSeverity;
  glare_score: number;
  confidence: number;
  peak_brightness: number;
  glare_area_ratio: number;
  candidate_regions_count: number;
  headlight_pairs_detected: number;
  linked_vehicle_count: number;
  regions: NightGuardRegion[];
  driver_recommendation: string | null;
  reasons: string[];
  disclaimer: string;
}

export interface NightGuardEventRecord {
  id: number;
  timestamp_iso: string;
  source_mode: string;
  severity: GlareSeverity;
  glare_score: number;
  confidence: number;
  peak_brightness: number;
  glare_area_ratio: number;
  headlight_pairs_detected: number;
  linked_vehicle_count: number;
  latitude: number | null;
  longitude: number | null;
  segment_id: string | null;
  verification_status: NightGuardVerification;
  reviewer_note: string | null;
  has_snapshot: boolean;
  snapshot_data_url: string | null;
}

export interface NightGuardHotspot {
  cell_id: string;
  latitude: number;
  longitude: number;
  event_count: number;
  severe_count: number;
  confirmed_count: number;
  max_glare_score: number;
  last_seen_iso: string;
}

export interface NightGuardSummary {
  total_events: number;
  by_severity: Record<string, number>;
  by_verification: Record<string, number>;
  by_segment: Record<string, number>;
  hourly_trend: Array<{ hour: number; count: number }>;
  hotspots: NightGuardHotspot[];
  note: string;
}

export interface SpeedRiskEventRecord {
  id: number;
  timestamp_iso: string;
  source_mode: string;
  speed_source: string;
  risk_level: 'HIGH' | 'CRITICAL';
  vehicle_speed_kmh: number | null;
  stopping_distance_m: number | null;
  available_distance_m: number | null;
  stopping_margin_m: number | null;
  limiting_constraint: string;
  approx_latitude: number | null;
  approx_longitude: number | null;
  segment_id: string | null;
}

export interface SpeedRiskHotspot {
  cell_id: string;
  latitude: number;
  longitude: number;
  event_count: number;
  critical_count: number;
  avg_speed_kmh: number | null;
  min_margin_m: number | null;
  last_seen_iso: string;
}

export interface AuthorityOverviewResponse {
  generated_at: string;
  kpis: {
    total_monitored_segments: number;
    high_risk_segments: number;
    glare_risk_events: number;
    speed_risk_events: number;
    hazard_reports: number;
    pending_actions: number;
    published_alerts: number;
  };
  speed_risk_patterns: {
    high_count: number;
    critical_count: number;
    by_constraint: Record<string, number>;
    by_segment: Record<string, number>;
  };
  speed_hotspots: SpeedRiskHotspot[];
  glare_summary: NightGuardSummary | null;
  segment_risk_summary: Array<{
    segment_id: string;
    label: string;
    road_classification: string;
    risk_category: string;
    risk_score: number | null;
    hazard_count: number;
    speed_risk_count: number;
    glare_count: number;
  }>;
  hourly_trend: Array<{ hour: number; hazards: number; glare: number; speed_risk: number }>;
  privacy_notice: string;
  affiliation_notice: string;
}

export interface AnalysisResponse {
  frame_id: string;
  timestamp_iso: string;
  source_mode: SourceMode;
  engine: string;
  model_name: string;
  model_loaded: boolean;
  model_error: string | null;
  image_width: number;
  image_height: number;
  detections: Detection[];
  road_geometry: RoadGeometry;
  sight_distance: SightDistanceEstimate;
  risk: RiskAssessment;
  warnings: WarningItem[];
  epistemic_summary: EpistemicSummary;
  latency: LatencyBreakdown;
  curve_intelligence?: CurveIntelligence | null;
  traffic_intelligence?: TrafficIntelligence | null;
  nightguard?: NightGuardAnalysis | null;
  driver_response_summary?: string | null;
  disclaimer: string;
}

export interface HazardRecord {
  id: number;
  latitude: number;
  longitude: number;
  gps_accuracy_m: number | null;
  category: HazardCategory;
  description: string;
  confidence: number;
  source_mode: SourceMode;
  evidence_summary: string;
  has_snapshot: boolean;
  snapshot_data_url: string | null;
  verification_status: VerificationStatus;
  report_count: number;
  created_at: string;
  updated_at: string;
  model_label: string | null;
  estimated_distance_m: number | null;
  distance_from_user_m: number | null;
}

export interface InfrastructureRecommendation {
  id: string;
  priority: 'high' | 'medium' | 'low';
  action_type: string;
  title: string;
  rationale: string;
  latitude: number;
  longitude: number;
  linked_hazard_ids: number[];
  total_observations: number;
  verified_observations: number;
  requires_human_verification: boolean;
  disclaimer: string;
}

export type GpsDisplayStatus =
  | 'GPS ACTIVE'
  | 'GPS SEARCHING'
  | 'GPS PERMISSION DENIED'
  | 'GPS UNAVAILABLE';

export interface GpsState {
  status: 'idle' | 'searching' | 'active' | 'denied' | 'unavailable' | 'error';
  display_status: GpsDisplayStatus;
  latitude: number | null;
  longitude: number | null;
  accuracy_m: number | null;
  location_valid: boolean;
  validation_reason: string | null;
  speed_kmh: number | null;
  speed_source: 'gps' | 'gps_derived' | 'unavailable';
  speed_confidence: 'high' | 'moderate' | 'low' | 'unavailable';
  heading_deg: number | null;
  timestamp: number | null;
  error_message: string | null;
  max_accuracy_m: number;
  max_age_ms: number;
  backend_validation?: {
    valid: boolean;
    status: string;
    reasons: string[];
    age_ms: number;
    source_note: string;
  } | null;
}

export interface BackendHealth {
  status: string;
  service: string;
  version: string;
  engine?: string;
  model_name: string;
  model_license?: string;
  model_source?: string;
  model_loaded: boolean;
  model_error: string | null;
  device: string;
  frames_processed: number;
  db_path: string;
}

export interface RiskConfig {
  reaction_time_s: number;
  surface_condition: SurfaceCondition;
  brake_efficiency: number;
  lateral_accel_limit_mps2: number;
  safety_factor: number;
  posted_speed_limit_kmh: number | null;
  manual_test_speed_kmh: number | null;
  conf_threshold: number;
}

export interface MetricsResponse {
  frames_processed_total: number;
  latency_summary: {
    sample_count: number;
    avg_total_ms: number;
    p95_total_ms: number;
    avg_detection_ms: number;
    avg_geometry_ms: number;
    avg_fps: number;
  } | null;
  recent_samples: Array<{
    timestamp: string;
    decode_ms: number;
    detection_ms: number;
    geometry_ms: number;
    risk_ms: number;
    total_ms: number;
    detection_count: number;
    source_mode: SourceMode;
  }>;
  evaluation_report: {
    generated_at: string;
    model_name: string;
    split: string;
    condition: string;
    images_evaluated: number;
    iou_threshold: number;
    conf_threshold: number;
    counts: { tp: number; fp: number; fn: number };
    metrics: {
      precision: number;
      recall: number;
      f1: number;
      avg_latency_ms: number | null;
      distance_mae_m: number | null;
      distance_rmse_m: number | null;
      distance_samples: number;
    };
    disclaimer: string;
  } | null;
  idd_lite_report?: {
    generated_at: string;
    dataset: string;
    split: string;
    images_evaluated: number;
    engine: string;
    model_name: string;
    model_license: string;
    conf_threshold: number;
    latency_ms: {
      avg_detection_ms: number | null;
      p95_detection_ms: number | null;
      avg_geometry_ms: number | null;
    };
    detections_by_class: Record<string, number>;
    total_detections: number;
    frame_level_presence: {
      vehicles_gt_id_3: { tp: number; fp: number; fn: number; precision: number; recall: number; f1: number };
      living_things_gt_id_2: { tp: number; fp: number; fn: number; precision: number; recall: number; f1: number };
    };
    box_mask_sanity_check: {
      boxes_checked: number;
      boxes_with_gt_overlap_ge_15pct: number;
      hit_rate: number | null;
    };
    geometry_stats: {
      visibility_status: Record<string, number>;
      lighting_condition: Record<string, number>;
      lane_marking_visibility: Record<string, number>;
    };
    limitations: string[];
  } | null;
  note: string;
}
