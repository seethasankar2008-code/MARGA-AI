from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

EpistemicTier = Literal["detected", "geometric", "estimated", "undeterminable"]
RiskLevel = Literal["LOW", "MODERATE", "HIGH", "CRITICAL", "INSUFFICIENT_DATA"]
SurfaceCondition = Literal["dry", "wet", "gravel", "unknown"]
CalibrationStatus = Literal["calibrated", "assumed_defaults", "uncalibrated"]
RoadSceneStatus = Literal["valid_road", "uncertain_road", "non_road_or_invalid"]
MeasurementReliability = Literal["validated", "estimated_uncertain", "unavailable"]
HazardCategory = Literal[
    "pedestrian_crossing",
    "cyclist_hazard",
    "animal_on_road",
    "stopped_vehicle",
    "restricted_visibility",
    "sharp_curve",
    "missing_lane_markings",
    "obstacle",
]
VerificationStatus = Literal["unverified", "verified", "dismissed"]
SourceMode = Literal["live", "recorded_video"]


class BoundingBox(BaseModel):
    x1: float = Field(..., description="Normalized [0..1] or pixel x1 depending on normalized flag")
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    id: str
    class_id: int
    label: str
    category: Literal["vehicle", "vru", "animal", "sign", "signal", "other_road_relevant"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox = Field(..., description="Normalized [0..1] image coordinates")
    in_road_corridor: bool
    estimated_distance_m: Optional[float] = None
    distance_uncertainty_m: Optional[float] = None
    distance_method: Optional[str] = None
    epistemic_tier: EpistemicTier = "detected"
    track_id: Optional[int] = None
    lane_zone: Optional[Literal["ego_lane", "opposite_lane", "shoulder", "uncertain"]] = None
    movement_direction: Optional[Literal["approaching", "receding", "stationary", "uncertain"]] = None
    ttc_s: Optional[float] = None


class CameraCalibration(BaseModel):
    camera_height_m: float = Field(1.25, gt=0.3, le=4.0, description="Mounting height above road surface in metres")
    vertical_fov_deg: float = Field(48.0, gt=15.0, le=120.0, description="Camera vertical field of view in degrees")
    pitch_deg: float = Field(0.0, ge=-25.0, le=25.0, description="Camera pitch downward positive in degrees")
    horizon_ratio: Optional[float] = Field(
        None, ge=0.15, le=0.85, description="Optional user-calibrated horizon Y fraction [0..1]"
    )
    status: CalibrationStatus = "assumed_defaults"


class LaneLine(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    side: Literal["left", "right", "center"]


class RoadGeometry(BaseModel):
    corridor_polygon: list[list[float]] = Field(
        default_factory=list, description="Normalized [[x,y],...] visible road corridor polygon"
    )
    lane_lines: list[LaneLine] = Field(default_factory=list)
    lane_marking_visibility: Literal["good", "partial", "poor", "unavailable"] = "unavailable"
    left_lane_detected: bool = False
    right_lane_detected: bool = False
    vanishing_point: Optional[list[float]] = None
    curvature_direction: Literal["straight", "left", "right", "unknown"] = "unknown"
    curvature_index: Optional[float] = Field(
        None, description="Dimensionless horizontal deviation proxy from road slices"
    )
    estimated_curve_radius_m: Optional[float] = None
    lighting_condition: Literal[
        "daylight", "dim", "night_low_light", "illuminated_night", "night_glare", "glare"
    ] = "daylight"
    mean_luminance: float
    road_mean_luminance: Optional[float] = None
    dark_pixel_ratio: Optional[float] = None
    contrast_score: float = Field(..., description="Normalized edge/contrast clarity score [0..1]")
    glare_ratio: float = Field(..., ge=0.0, le=1.0)
    local_glare_ratio: Optional[float] = Field(None, ge=0.0, le=1.0)
    sharpness_score: Optional[float] = Field(None, description="Laplacian variance sharpness proxy")
    glare_detected: bool = False
    visibility_index: float = Field(..., ge=0.0, le=1.0, description="Heuristic image clarity proxy [0..1]")
    visibility_status: Literal["clear", "reduced", "severely_restricted", "unknown"] = "unknown"
    visibility_reliable: bool = True
    visibility_limitation_reasons: list[str] = Field(default_factory=list)
    road_scene_status: RoadSceneStatus = "uncertain_road"
    road_scene_reasons: list[str] = Field(default_factory=list)
    indoor_object_labels: list[str] = Field(default_factory=list)
    curve_radius_reliable: bool = False
    measurement_status: MeasurementReliability = "unavailable"
    epistemic_tier: EpistemicTier = "geometric"
    notes: list[str] = Field(default_factory=list)


class SightDistanceEstimate(BaseModel):
    estimated_distance_m: Optional[float] = None
    lower_bound_m: Optional[float] = None
    upper_bound_m: Optional[float] = None
    uncertainty_m: Optional[float] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    method: str
    calibration_status: CalibrationStatus
    measurement_status: MeasurementReliability = "unavailable"
    limiting_factor: str
    horizon_pixel_ratio: Optional[float] = None
    epistemic_tier: EpistemicTier = "estimated"
    unavailable_reason: Optional[str] = None


class EpistemicSummary(BaseModel):
    directly_detected: list[str] = Field(default_factory=list)
    geometrically_estimated: list[str] = Field(default_factory=list)
    estimated_depth_visibility: list[str] = Field(default_factory=list)
    undeterminable: list[str] = Field(default_factory=list)


class RiskRequest(BaseModel):
    vehicle_speed_kmh: Optional[float] = Field(None, ge=0.0, le=260.0)
    speed_source: Literal["gps", "gps_derived", "manual_test", "unavailable"] = "unavailable"
    available_sight_distance_m: Optional[float] = Field(None, gt=0.0, le=1000.0)
    nearest_obstacle_distance_m: Optional[float] = Field(None, gt=0.0, le=1000.0)
    nearest_obstacle_label: Optional[str] = None
    nearest_obstacle_in_corridor: bool = False
    nearest_obstacle_is_vru: bool = False
    estimated_curve_radius_m: Optional[float] = Field(None, gt=5.0, le=5000.0)
    posted_speed_limit_kmh: Optional[float] = Field(None, gt=0.0, le=200.0)
    reaction_time_s: float = Field(1.5, ge=0.5, le=4.0)
    surface_condition: SurfaceCondition = "unknown"
    brake_efficiency: float = Field(0.85, ge=0.3, le=1.0)
    lateral_accel_limit_mps2: float = Field(2.0, ge=0.8, le=4.0)
    safety_factor: float = Field(1.25, ge=1.0, le=2.0)
    visibility_status: Literal["clear", "reduced", "severely_restricted", "unknown"] = "unknown"
    sight_distance_uncertainty_m: Optional[float] = Field(None, ge=0.0, le=500.0)


class RiskAssumptions(BaseModel):
    reaction_time_s: float
    surface_condition: SurfaceCondition
    friction_coefficient_mu: float
    friction_range_note: str
    brake_efficiency: float
    effective_deceleration_mps2: float
    lateral_accel_limit_mps2: float
    safety_factor: float
    gravity_mps2: float = 9.81


class RiskAssessment(BaseModel):
    risk_level: RiskLevel
    speed_available: bool
    speed_source: str
    speed_data_status: Literal["measured_gps", "estimated_gps_derived", "manual_test", "unavailable"] = "unavailable"
    vehicle_speed_ms: Optional[float] = None
    vehicle_speed_kmh: Optional[float] = None
    reaction_distance_m: Optional[float] = None
    braking_distance_m: Optional[float] = None
    total_stopping_distance_m: Optional[float] = None
    stopping_distance_status: Literal["estimated", "unavailable"] = "unavailable"
    available_distance_m: Optional[float] = None
    conservative_available_distance_m: Optional[float] = None
    available_distance_status: Literal["estimated", "unavailable"] = "unavailable"
    stopping_margin_m: Optional[float] = None
    stopping_ratio: Optional[float] = None
    curve_advisory_speed_kmh: Optional[float] = None
    sight_advisory_speed_kmh: Optional[float] = None
    advisory_speed_kmh: Optional[float] = None
    limiting_constraint: str
    reasons: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    assumptions: RiskAssumptions


class WarningItem(BaseModel):
    id: str
    severity: Literal["info", "caution", "warning", "critical"]
    code: str
    message: str
    reason: str
    timestamp_iso: str
    speakable: bool = True
    estimated_distance_m: Optional[float] = None


class LatencyBreakdown(BaseModel):
    decode_ms: float
    detection_ms: float
    geometry_ms: float
    risk_ms: float
    warning_ms: float = 0.0
    total_ms: float


class AnalysisResponse(BaseModel):
    frame_id: str
    timestamp_iso: str
    source_mode: SourceMode
    engine: str
    model_name: str
    model_loaded: bool
    model_error: Optional[str] = None
    image_width: int
    image_height: int
    detections: list[Detection]
    road_geometry: RoadGeometry
    sight_distance: SightDistanceEstimate
    risk: RiskAssessment
    warnings: list[WarningItem]
    epistemic_summary: EpistemicSummary
    latency: LatencyBreakdown
    curve_intelligence: Optional[dict] = None
    traffic_intelligence: Optional[dict] = None
    nightguard: Optional[dict] = None
    driver_response_summary: Optional[str] = None
    disclaimer: str = (
        "Research prototype only — not a certified ADAS/AEB system. "
        "Cannot detect hazards hidden around blind curves or guarantee accident prevention."
    )


class HazardCreate(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    gps_accuracy_m: Optional[float] = Field(None, ge=0.0, le=5000.0)
    gps_timestamp_ms: Optional[int] = Field(
        None, ge=0, description="Epoch milliseconds from browser GeolocationPosition.timestamp"
    )
    category: HazardCategory
    description: str = Field(..., min_length=3, max_length=500)
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_mode: SourceMode = "live"
    evidence_summary: str = Field(..., max_length=600)
    snapshot_data_url: Optional[str] = Field(
        None, max_length=400_000, description="Optional small JPEG data URL stored only with user confirmation"
    )
    privacy_notice_confirmed: bool = False
    model_label: Optional[str] = None
    estimated_distance_m: Optional[float] = None


class LocationValidationRequest(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    accuracy_m: float = Field(..., ge=0.0, le=50000.0)
    timestamp_ms: int = Field(..., ge=0, description="Epoch ms from GeolocationPosition.timestamp")
    max_accuracy_m: Optional[float] = Field(None, gt=0.0, le=5000.0)
    max_age_ms: Optional[int] = Field(None, ge=1000, le=600000)


class LocationValidationResponse(BaseModel):
    valid: bool
    status: Literal["accepted", "rejected_inaccurate", "rejected_stale", "rejected_future"]
    reasons: list[str] = Field(default_factory=list)
    latitude: float
    longitude: float
    accuracy_m: float
    age_ms: int
    max_accuracy_m: float
    max_age_ms: int
    source_note: str = (
        "Browser Geolocation API reading (Windows laptops typically use Wi-Fi/network positioning, "
        "not satellite GPS). Vehicle speed is tracked separately."
    )


class HazardRecord(BaseModel):
    id: int
    latitude: float
    longitude: float
    gps_accuracy_m: Optional[float]
    category: HazardCategory
    description: str
    confidence: float
    source_mode: SourceMode
    evidence_summary: str
    has_snapshot: bool
    snapshot_data_url: Optional[str] = None
    verification_status: VerificationStatus
    report_count: int
    created_at: str
    updated_at: str
    model_label: Optional[str] = None
    estimated_distance_m: Optional[float] = None
    distance_from_user_m: Optional[float] = None


class HazardVerifyRequest(BaseModel):
    status: VerificationStatus
    reviewer_note: Optional[str] = Field(None, max_length=300)


class InfrastructureRecommendation(BaseModel):
    id: str
    priority: Literal["high", "medium", "low"]
    action_type: str
    title: str
    rationale: str
    latitude: float
    longitude: float
    linked_hazard_ids: list[int]
    total_observations: int
    verified_observations: int
    requires_human_verification: bool = True
    disclaimer: str = "Evidence-linked suggestion requiring site inspection by qualified road engineers."
