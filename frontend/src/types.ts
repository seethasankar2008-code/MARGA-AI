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
  vehicle_speed_ms: number | null;
  vehicle_speed_kmh: number | null;
  reaction_distance_m: number | null;
  braking_distance_m: number | null;
  total_stopping_distance_m: number | null;
  available_distance_m: number | null;
  conservative_available_distance_m: number | null;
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
  total_ms: number;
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
