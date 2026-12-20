"""OpenCV road geometry, visibility proxy, and pinhole sight-distance estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .schemas import (
    CameraCalibration,
    Detection,
    EpistemicSummary,
    LaneLine,
    RoadGeometry,
    SightDistanceEstimate,
)


@dataclass(frozen=True)
class VisibilityHeuristics:
    """Configurable initial engineering heuristics for night/glare/blur/shadow gating.

    IMPORTANT LIMITATION: These thresholds are unvalidated starting heuristics derived
    from image-signal reasoning, NOT scientifically validated photometric standards and
    NOT certified on real night-time road datasets. Re-tune on genuine labelled night
    footage (e.g. BDD100K night split) before relying on them in field studies.
    """

    road_roi_y_start: float = 0.35
    road_roi_y_end: float = 0.95
    dark_pixel_level: int = 30
    glare_pixel_level: int = 245
    night_upper_sky_lum: float = 50.0
    night_road_lum_low: float = 50.0
    night_road_lum_extreme: float = 30.0
    illuminated_road_min_lum: float = 55.0
    local_glare_detect_ratio: float = 0.015
    local_glare_severe_ratio: float = 0.08
    dark_ratio_unreliable: float = 0.72
    shadow_dark_ratio: float = 0.50
    shadow_extreme_std: float = 75.0
    blur_sharpness_min: float = 18.0
    daytime_sky_glare_ratio: float = 0.14


DEFAULT_VISIBILITY_HEURISTICS = VisibilityHeuristics()


def _line_intersection(
    l1: tuple[float, float, float, float],
    l2: tuple[float, float, float, float],
) -> Optional[tuple[float, float]]:
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return px, py


def _point_in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    if len(poly) < 3:
        return False
    pts = np.array(poly, dtype=np.float32)
    return cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0


def _pinhole_ground_distance(
    y_norm: float,
    calibration: CameraCalibration,
) -> Optional[float]:
    """Estimate flat-road longitudinal distance from image row fraction y_norm (0=top, 1=bottom).

    Formula (pinhole camera, flat road plane assumption):
        f_y = 0.5 / tan(vFOV / 2)
        alpha = atan((y_norm - 0.5) / f_y)  [positive downward below optical axis]
        total_depression = pitch_rad + alpha
        d = h_cam / tan(total_depression)
    """
    if calibration.status == "uncalibrated":
        return None

    vfov_rad = math.radians(calibration.vertical_fov_deg)
    f_norm = 0.5 / math.tan(vfov_rad / 2.0)

    if calibration.horizon_ratio is not None:
        # Override pitch from user-calibrated horizon pixel row
        pitch_rad = -math.atan((calibration.horizon_ratio - 0.5) / f_norm)
    else:
        pitch_rad = math.radians(calibration.pitch_deg)

    alpha = math.atan((y_norm - 0.5) / f_norm)
    depression = pitch_rad + alpha

    # Above or practically on the horizon -> distance diverges / invalid
    if depression <= math.radians(0.8):
        return None

    dist = calibration.camera_height_m / math.tan(depression)
    if dist < 1.0 or dist > 250.0:
        return None
    return dist


def analyze_road_geometry(
    frame_bgr: np.ndarray,
    calibration: CameraCalibration,
    detections: Optional[list[Detection]] = None,
    indoor_object_labels: Optional[list[str]] = None,
    heuristics: VisibilityHeuristics = DEFAULT_VISIBILITY_HEURISTICS,
) -> tuple[RoadGeometry, SightDistanceEstimate]:
    """Analyze lane markings, validate road-scene plausibility, and estimate sight distance.

    Never presents indoor walls, desks, blank frames, or unvalidated/unreliable low-light
    or glare frames as confirmed road curve-radius or sight-distance measurements.
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    det_list = detections or []
    indoor_list = sorted(set(indoor_object_labels or []))
    cfg = heuristics

    # 1. Lighting, localized glare, shadow & blur analysis (Tier C initial heuristics)
    mean_lum = float(np.mean(gray))
    glare_ratio = float(np.mean(gray >= cfg.glare_pixel_level))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Road / mid-lower ROI separates headlight glare & lit highways from black night sky or bright daytime sky
    road_y0 = int(h * cfg.road_roi_y_start)
    road_y1 = max(road_y0 + 1, int(h * cfg.road_roi_y_end))
    road_mid_gray = gray[road_y0:road_y1, :]
    road_mean_lum = float(np.mean(road_mid_gray))
    dark_pixel_ratio = float(np.mean(road_mid_gray < cfg.dark_pixel_level))
    local_glare_ratio = float(np.mean(road_mid_gray >= cfg.glare_pixel_level))

    # Road-plane texture region (lower half)
    road_gray = gray[int(h * 0.45) :, :]
    road_std = float(np.std(road_gray))
    upper_gray = gray[: int(h * 0.35), :]
    upper_lum = float(np.mean(upper_gray))
    lower_lum = float(np.mean(gray[int(h * 0.55) :, :]))

    # Normalize contrast proxy [0..1]
    contrast_norm = min(1.0, (road_std / 58.0) * 0.65 + (min(laplacian_var, 400.0) / 400.0) * 0.35)

    # Distinguish localized night headlight glare vs shady daytime asphalt / bright sky saturation.
    # Require genuinely dark overall frame or dark upper sky so sunlit white cars on shady daytime
    # roads are never misclassified as oncoming night-time headlight glare.
    is_night_sky = upper_lum < cfg.night_upper_sky_lum
    is_low_light_surround = (is_night_sky or mean_lum < 70.0) and (
        road_mean_lum < 85.0 or dark_pixel_ratio > 0.35
    )
    night_glare_detected = is_low_light_surround and local_glare_ratio >= cfg.local_glare_detect_ratio
    glare_detected = night_glare_detected or (local_glare_ratio > cfg.daytime_sky_glare_ratio)

    if night_glare_detected:
        lighting = "night_glare"
    elif is_night_sky and road_mean_lum >= cfg.illuminated_road_min_lum and contrast_norm >= 0.32:
        lighting = "illuminated_night"
    elif mean_lum < 58 or (is_night_sky and road_mean_lum < cfg.night_road_lum_low):
        lighting = "night_low_light"
    elif local_glare_ratio > cfg.daytime_sky_glare_ratio:
        lighting = "glare"
    elif mean_lum < 95:
        lighting = "dim"
    else:
        lighting = "daylight"

    # Penalize darkness, localized glare, and low contrast (fog/haze/blur proxy).
    # Clear daytime scenes (mean_lum >= 95, low road glare) keep original daytime behavior.
    lum_factor = 1.0
    if lighting == "night_low_light" or road_mean_lum < 45:
        lum_factor = 0.35 if road_mean_lum < 45 else 0.55
    elif lighting == "illuminated_night":
        lum_factor = 0.68
    elif lighting == "night_glare":
        lum_factor = 0.40
    elif mean_lum < 80:
        lum_factor = 0.65
    elif mean_lum > 225:
        lum_factor = 0.72
    effective_glare_for_penalty = local_glare_ratio if is_low_light_surround else glare_ratio
    glare_penalty = max(0.40, 1.0 - effective_glare_for_penalty * 2.6)

    visibility_index = float(max(0.05, min(1.0, contrast_norm * lum_factor * glare_penalty)))
    if visibility_index >= 0.58:
        vis_status = "clear"
    elif visibility_index >= 0.34:
        vis_status = "reduced"
    else:
        vis_status = "severely_restricted"

    # Identify specific visibility reliability failures (triggers honest sight-distance refusal)
    visibility_limitation_reasons: list[str] = []
    if road_mean_lum < cfg.night_road_lum_extreme or dark_pixel_ratio > cfg.dark_ratio_unreliable:
        visibility_limitation_reasons.append(
            f"Extreme low-light darkness in road zone (road lum {road_mean_lum:.1f}/255, dark pixels {dark_pixel_ratio:.0%})."
        )
    if night_glare_detected and local_glare_ratio >= cfg.local_glare_severe_ratio:
        visibility_limitation_reasons.append(
            f"Severe localized glare in road/mid-frame region ({local_glare_ratio:.1%} saturated pixels under low light)."
        )
    elif night_glare_detected:
        visibility_limitation_reasons.append(
            f"Localized glare detected under low light ({local_glare_ratio:.1%} saturated pixels); contrast near glare source unreliable."
        )
    if laplacian_var < cfg.blur_sharpness_min and road_std >= 14.0:
        visibility_limitation_reasons.append(
            f"Severe blur/defocus or low sharpness (Laplacian variance {laplacian_var:.1f} < {cfg.blur_sharpness_min:.0f})."
        )
    if dark_pixel_ratio > cfg.shadow_dark_ratio and road_std > cfg.shadow_extreme_std:
        visibility_limitation_reasons.append(
            f"Extreme harsh shadow/highlight dynamic range (dark pixels {dark_pixel_ratio:.0%}, road std {road_std:.1f})."
        )

    # Hard refusal only on severe darkness, severe localized glare, severe blur, or extreme shadow clipping.
    # Moderate glare/dimness keeps visibility_reliable=True with reduced confidence & wider uncertainty.
    visibility_reliable = not (
        road_mean_lum < cfg.night_road_lum_extreme
        or dark_pixel_ratio > cfg.dark_ratio_unreliable
        or (night_glare_detected and local_glare_ratio >= cfg.local_glare_severe_ratio)
        or (laplacian_var < cfg.blur_sharpness_min and road_std >= 14.0)
        or (dark_pixel_ratio > cfg.shadow_dark_ratio and road_std > cfg.shadow_extreme_std)
    )

    # 2. Lane marking detection in lower trapezoidal ROI (Tier B geometric)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)
    roi_pts = np.array(
        [
            [int(w * 0.04), h],
            [int(w * 0.96), h],
            [int(w * 0.68), int(h * 0.48)],
            [int(w * 0.32), int(h * 0.48)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [roi_pts], 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    min_line_len = max(25, int(w * 0.055))
    lines = cv2.HoughLinesP(
        masked_edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=28,
        minLineLength=min_line_len,
        maxLineGap=max(18, int(w * 0.04)),
    )

    left_segments: list[tuple[float, float, float, float, float]] = []
    right_segments: list[tuple[float, float, float, float, float]] = []
    lane_lines: list[LaneLine] = []

    if lines is not None and len(lines) > 0:
        for seg in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 1e-3:
                continue
            slope = dy / dx
            # Ignore nearly horizontal lines
            if abs(slope) < 0.32 or abs(slope) > 4.5:
                continue
            length = math.hypot(dx, dy)
            mid_x = (x1 + x2) / 2.0
            if slope < 0 and mid_x < w * 0.56:
                left_segments.append((x1, y1, x2, y2, length))
                lane_lines.append(
                    LaneLine(
                        x1=round(x1 / w, 4),
                        y1=round(y1 / h, 4),
                        x2=round(x2 / w, 4),
                        y2=round(y2 / h, 4),
                        side="left",
                    )
                )
            elif slope > 0 and mid_x > w * 0.44:
                right_segments.append((x1, y1, x2, y2, length))
                lane_lines.append(
                    LaneLine(
                        x1=round(x1 / w, 4),
                        y1=round(y1 / h, 4),
                        x2=round(x2 / w, 4),
                        y2=round(y2 / h, 4),
                        side="right",
                    )
                )

    def fit_line_endpoints(
        segments: list[tuple[float, float, float, float, float]],
        y_bottom: float,
        y_top: float,
    ) -> Optional[tuple[float, float, float, float]]:
        if not segments:
            return None
        xs, ys, weights = [], [], []
        for x1, y1, x2, y2, length in segments:
            xs.extend([x1, x2])
            ys.extend([y1, y2])
            weights.extend([length, length])
        xs_arr = np.array(xs, dtype=np.float64)
        ys_arr = np.array(ys, dtype=np.float64)
        w_arr = np.array(weights, dtype=np.float64)
        try:
            # Fit x = m*y + b (robust for steep lane lines)
            poly = np.polyfit(ys_arr, xs_arr, 1, w=w_arr)
            m, b = float(poly[0]), float(poly[1])
            xb = max(0.0, min(float(w), m * y_bottom + b))
            xt = max(0.0, min(float(w), m * y_top + b))
            return xb, y_bottom, xt, y_top
        except Exception:
            return None

    def _side_support_span(segments: list[tuple[float, float, float, float, float]]) -> tuple[int, float]:
        if not segments:
            return 0, 0.0
        total_len = sum(s[4] for s in segments)
        return len(segments), total_len

    y_bot = float(h * 0.99)
    y_top_fit = float(h * 0.52)
    left_fit = fit_line_endpoints(left_segments, y_bot, y_top_fit)
    right_fit = fit_line_endpoints(right_segments, y_bot, y_top_fit)

    left_count, left_len = _side_support_span(left_segments)
    right_count, right_len = _side_support_span(right_segments)
    min_side_span = max(36.0, float(h) * 0.16)

    # Strict per-side lane support (avoid treating a single stray indoor edge as a road lane)
    left_ok = left_fit is not None and (left_count >= 2 or left_len >= min_side_span)
    right_ok = right_fit is not None and (right_count >= 2 or right_len >= min_side_span)
    notes: list[str] = []

    # Validate converging trapezoid geometry when both sides exist
    vp_norm: Optional[list[float]] = None
    horizon_px_ratio: Optional[float] = calibration.horizon_ratio
    trapezoid_valid = False

    if left_fit and right_fit and left_ok and right_ok:
        bottom_w = right_fit[0] - left_fit[0]
        top_w = right_fit[2] - left_fit[2]
        inter = _line_intersection(left_fit, right_fit)
        vp_in_bounds = False
        if inter is not None:
            ix, iy = inter
            if 0.08 * w <= ix <= 0.92 * w and 0.15 * h <= iy <= 0.70 * h:
                vp_in_bounds = True
                vp_norm = [round(ix / w, 4), round(iy / h, 4)]
                if horizon_px_ratio is None:
                    horizon_px_ratio = iy / h
        if bottom_w >= 0.25 * w and top_w >= 0.02 * w and bottom_w >= 1.25 * top_w and vp_in_bounds:
            trapezoid_valid = True
        else:
            notes.append(
                "Candidate lane segments failed converging road-trapezoid checks; geometry not validated."
            )

    if trapezoid_valid:
        lane_vis = "good"
    elif left_ok or right_ok:
        lane_vis = "partial"
        notes.append("Only partial lane boundary evidence detected.")
    else:
        lane_vis = "poor" if contrast_norm > 0.25 else "unavailable"
        notes.append("No validated lane markings detected.")

    # Corridor polygon (only emit fitted polygon when trapezoid passes validation)
    if trapezoid_valid and left_fit and right_fit:
        corridor_poly = [
            [round(left_fit[0] / w, 4), round(left_fit[1] / h, 4)],
            [round(left_fit[2] / w, 4), round(left_fit[3] / h, 4)],
            [round(right_fit[2] / w, 4), round(right_fit[3] / h, 4)],
            [round(right_fit[0] / w, 4), round(right_fit[1] / h, 4)],
        ]
    else:
        corridor_poly = [
            [0.14, 0.99],
            [0.39, 0.56],
            [0.61, 0.56],
            [0.86, 0.99],
        ]

    # 3. Road-scene validation gate (prevents indoor walls/desks/blank frames producing fake road metrics)
    outdoor_road_dets = [
        d for d in det_list if d.category in ("vehicle", "sign", "signal") or d.label == "bicycle"
    ]
    has_outdoor_evidence = len(outdoor_road_dets) > 0
    has_indoor_evidence = len(indoor_list) > 0
    is_dark_obstructed = mean_lum < 25.0 and road_std < 12.0
    is_blank_uniform = road_std < 14.0 and laplacian_var < 25.0
    has_sky_horizon_contrast = (upper_lum - lower_lum) >= 22.0 and road_std >= 14.0

    road_scene_reasons: list[str] = []
    if is_dark_obstructed:
        road_scene_status = "non_road_or_invalid"
        road_scene_reasons.append(
            f"Frame is extremely dark or obstructed (mean luminance {mean_lum:.1f}/255, texture std {road_std:.1f})."
        )
    elif is_blank_uniform and not has_outdoor_evidence:
        road_scene_status = "non_road_or_invalid"
        road_scene_reasons.append(
            f"Low-texture/uniform surface detected (std {road_std:.1f}, sharpness {laplacian_var:.1f}); resembles blank wall or lens cover."
        )
    elif has_indoor_evidence and not has_outdoor_evidence:
        road_scene_status = "non_road_or_invalid"
        road_scene_reasons.append(
            f"Indoor/non-road object(s) detected ({', '.join(indoor_list[:5])}) with no outdoor road vehicles or signs."
        )
    elif trapezoid_valid:
        road_scene_status = "valid_road"
        road_scene_reasons.append(
            "Converging left/right lane boundaries passed road-trapezoid and vanishing-point checks."
        )
    elif has_outdoor_evidence:
        road_scene_status = "valid_road"
        labels = sorted({d.label for d in outdoor_road_dets})
        road_scene_reasons.append(
            f"Outdoor road objects detected ({', '.join(labels[:5])}); unmarked/partial road allowed."
        )
    elif has_sky_horizon_contrast:
        # Empty rural road support: no vehicles required when open sky-over-road contrast exists
        road_scene_status = "uncertain_road"
        road_scene_reasons.append(
            "Possible empty/unmarked road (sky-over-ground brightness gradient observed), but no lane boundaries or vehicles confirmed."
        )
    else:
        road_scene_status = "uncertain_road"
        road_scene_reasons.append(
            "Insufficient road-scene evidence (no validated lane pair, outdoor vehicles, or clear horizon contrast)."
        )

    # Clear unvalidated lane/VP outputs when scene is non-road so overlays & UI stay honest
    if road_scene_status == "non_road_or_invalid":
        lane_lines = []
        left_ok = False
        right_ok = False
        lane_vis = "unavailable"
        vp_norm = None
        corridor_poly = []

    # 4. Curvature proxy — NEVER emit curve radius from unvalidated road geometry
    curvature_dir = "unknown"
    curvature_idx: Optional[float] = None
    curve_radius_m: Optional[float] = None
    curve_radius_reliable = False

    if road_scene_status == "valid_road" and trapezoid_valid and vp_norm is not None:
        offset = vp_norm[0] - 0.5
        curvature_idx = round(offset, 4)
        if abs(offset) < 0.055:
            curvature_dir = "straight"
        elif offset < 0:
            curvature_dir = "left"
            if 0.14 <= vp_norm[0] <= 0.86 and 0.20 <= vp_norm[1] <= 0.68:
                curve_radius_m = round(max(25.0, min(600.0, 26.0 / max(abs(offset), 0.04))), 1)
                curve_radius_reliable = calibration.status == "calibrated"
                notes.append(
                    "Curve radius is a monocular geometric proxy (calibrated assumptions)."
                    if curve_radius_reliable
                    else "Curve radius is an uncalibrated monocular estimate (assumed camera defaults) — not surveyed curvature."
                )
        else:
            curvature_dir = "right"
            if 0.14 <= vp_norm[0] <= 0.86 and 0.20 <= vp_norm[1] <= 0.68:
                curve_radius_m = round(max(25.0, min(600.0, 26.0 / max(abs(offset), 0.04))), 1)
                curve_radius_reliable = calibration.status == "calibrated"
                notes.append(
                    "Curve radius is a monocular geometric proxy (calibrated assumptions)."
                    if curve_radius_reliable
                    else "Curve radius is an uncalibrated monocular estimate (assumed camera defaults) — not surveyed curvature."
                )
    elif road_scene_status == "valid_road":
        # Unmarked road with valid outdoor vehicles: direction proxy allowed only with clear edge shift, radius strictly None
        slice_low = masked_edges[int(h * 0.72) : int(h * 0.95), :]
        slice_high = masked_edges[int(h * 0.50) : int(h * 0.68), :]
        ys_l, xs_l = np.where(slice_low > 0)
        ys_h, xs_h = np.where(slice_high > 0)
        if len(xs_l) > 80 and len(xs_h) > 50:
            shift = (float(np.mean(xs_h)) - float(np.mean(xs_l))) / w
            curvature_idx = round(shift, 4)
            if abs(shift) < 0.05:
                curvature_dir = "straight"
            elif shift < 0:
                curvature_dir = "left"
                notes.append("Unmarked road edge trend shifts left; curve radius withheld without validated lane pair.")
            else:
                curvature_dir = "right"
                notes.append("Unmarked road edge trend shifts right; curve radius withheld without validated lane pair.")
        else:
            notes.append("Insufficient edge texture on road to estimate curvature direction.")
    else:
        notes.append(
            "Road curve radius withheld because scene is not validated as a road with reliable lane geometry."
        )

    geo_reliability = (
        "validated"
        if (road_scene_status == "valid_road" and trapezoid_valid and calibration.status == "calibrated")
        else ("estimated_uncertain" if road_scene_status == "valid_road" else "unavailable")
    )

    geometry = RoadGeometry(
        corridor_polygon=corridor_poly,
        lane_lines=lane_lines[:40],  # cap payload size
        lane_marking_visibility=lane_vis,  # type: ignore[arg-type]
        left_lane_detected=left_ok,
        right_lane_detected=right_ok,
        vanishing_point=vp_norm,
        curvature_direction=curvature_dir,  # type: ignore[arg-type]
        curvature_index=curvature_idx,
        estimated_curve_radius_m=curve_radius_m,
        lighting_condition=lighting,  # type: ignore[arg-type]
        mean_luminance=round(mean_lum, 1),
        road_mean_luminance=round(road_mean_lum, 1),
        dark_pixel_ratio=round(dark_pixel_ratio, 4),
        contrast_score=round(contrast_norm, 3),
        glare_ratio=round(glare_ratio, 4),
        local_glare_ratio=round(local_glare_ratio, 4),
        sharpness_score=round(laplacian_var, 1),
        glare_detected=glare_detected,
        visibility_index=round(visibility_index, 3),
        visibility_status=vis_status,  # type: ignore[arg-type]
        visibility_reliable=visibility_reliable,
        visibility_limitation_reasons=visibility_limitation_reasons,
        road_scene_status=road_scene_status,  # type: ignore[arg-type]
        road_scene_reasons=road_scene_reasons,
        indoor_object_labels=indoor_list,
        curve_radius_reliable=curve_radius_reliable,
        measurement_status=geo_reliability,  # type: ignore[arg-type]
        epistemic_tier="geometric",
        notes=notes,
    )

    # 5. Sight-distance estimation (Tier C pinhole + strict road-scene validation gate)
    sight = _estimate_sight_distance(geometry, calibration, horizon_px_ratio, trapezoid_valid=trapezoid_valid)
    return geometry, sight


def _estimate_sight_distance(
    geometry: RoadGeometry,
    calibration: CameraCalibration,
    horizon_px_ratio: Optional[float],
    *,
    trapezoid_valid: bool = False,
) -> SightDistanceEstimate:
    if calibration.status == "uncalibrated":
        return SightDistanceEstimate(
            estimated_distance_m=None,
            method="pinhole_flat_road_plane",
            calibration_status="uncalibrated",
            measurement_status="unavailable",
            limiting_factor="Camera is marked uncalibrated",
            horizon_pixel_ratio=round(horizon_px_ratio, 4) if horizon_px_ratio is not None else None,
            epistemic_tier="estimated",
            unavailable_reason="Camera calibration disabled; distance intentionally hidden to avoid fabrication.",
        )

    if geometry.road_scene_status != "valid_road":
        reason = (
            "Scene does not appear to be a valid road (indoor, blank, or obstructed frame); sight distance withheld."
            if geometry.road_scene_status == "non_road_or_invalid"
            else "Road scene is uncertain (insufficient lane or outdoor road evidence); sight distance withheld."
        )
        return SightDistanceEstimate(
            estimated_distance_m=None,
            method="pinhole_flat_road_plane",
            calibration_status=calibration.status,
            measurement_status="unavailable",
            limiting_factor=f"Road scene status: {geometry.road_scene_status}",
            horizon_pixel_ratio=round(horizon_px_ratio, 4) if horizon_px_ratio is not None else None,
            epistemic_tier="estimated",
            unavailable_reason=reason,
        )

    if not geometry.visibility_reliable:
        lim_text = (
            "; ".join(geometry.visibility_limitation_reasons)
            if geometry.visibility_limitation_reasons
            else f"Insufficient visibility under {geometry.lighting_condition.replace('_', ' ')}."
        )
        return SightDistanceEstimate(
            estimated_distance_m=None,
            method="pinhole_flat_road_plane",
            calibration_status=calibration.status,
            measurement_status="unavailable",
            limiting_factor=f"Unreliable visibility ({geometry.lighting_condition.replace('_', ' ')})",
            horizon_pixel_ratio=round(horizon_px_ratio, 4) if horizon_px_ratio is not None else None,
            epistemic_tier="estimated",
            unavailable_reason=f"Sight distance withheld due to unreliable visibility: {lim_text}",
        )

    # Sample the highest visible row slightly below the horizon within the corridor
    effective_horizon = horizon_px_ratio if horizon_px_ratio is not None else 0.50
    sample_row = min(0.90, max(effective_horizon + 0.04, 0.53))
    base_dist = _pinhole_ground_distance(sample_row, calibration)

    if base_dist is None:
        return SightDistanceEstimate(
            estimated_distance_m=None,
            method="pinhole_flat_road_plane",
            calibration_status=calibration.status,
            measurement_status="unavailable",
            limiting_factor="Horizon geometry outside valid ground-plane projection",
            horizon_pixel_ratio=round(effective_horizon, 4),
            epistemic_tier="estimated",
            unavailable_reason="Pinhole depression angle too shallow to compute reliable flat-road distance.",
        )

    # Attenuate by visual clarity proxy & curve occlusion limitation
    limiting_factor = "flat-road camera geometry"
    est_dist = base_dist
    conf = 0.72 if calibration.status == "calibrated" else 0.45

    if geometry.visibility_status == "severely_restricted":
        est_dist *= 0.45
        conf *= 0.55
        limiting_factor = f"severely restricted visibility ({geometry.lighting_condition.replace('_', ' ')})"
    elif geometry.visibility_status == "reduced":
        est_dist *= 0.72
        conf *= 0.75
        limiting_factor = f"reduced visual clarity ({geometry.lighting_condition.replace('_', ' ')})"

    if geometry.curvature_direction in ("left", "right"):
        est_dist = min(est_dist, 65.0)
        conf *= 0.80
        limiting_factor = f"visible arc on {geometry.curvature_direction} curve (beyond curve unknown)"

    if not geometry.left_lane_detected and not geometry.right_lane_detected:
        conf *= 0.75

    # Explicit uncertainty fraction widens when relying on defaults or unmarked lanes
    unc_frac = 0.18 if (calibration.status == "calibrated" and trapezoid_valid) else 0.35
    if geometry.visibility_status != "clear":
        unc_frac += 0.12
    uncertainty_m = round(max(4.0, est_dist * unc_frac), 1)
    est_dist = round(max(5.0, min(180.0, est_dist)), 1)
    lower_m = round(max(3.0, est_dist - uncertainty_m), 1)
    upper_m = round(min(220.0, est_dist + uncertainty_m), 1)
    reliability = (
        "validated"
        if (calibration.status == "calibrated" and trapezoid_valid)
        else "estimated_uncertain"
    )

    return SightDistanceEstimate(
        estimated_distance_m=est_dist,
        lower_bound_m=lower_m,
        upper_bound_m=upper_m,
        uncertainty_m=uncertainty_m,
        confidence=round(max(0.15, min(0.95, conf)), 2),
        method=(
            f"pinhole_flat_road (h={calibration.camera_height_m:.2f}m, "
            f"vFOV={calibration.vertical_fov_deg:.0f}°, pitch={calibration.pitch_deg:.1f}°)"
        ),
        calibration_status=calibration.status,
        measurement_status=reliability,  # type: ignore[arg-type]
        limiting_factor=limiting_factor,
        horizon_pixel_ratio=round(effective_horizon, 4),
        epistemic_tier="estimated",
    )


def enrich_detections_with_geometry(
    detections: list[Detection],
    geometry: RoadGeometry,
    calibration: CameraCalibration,
) -> list[Detection]:
    """Check corridor membership and attach pinhole ground-contact distance estimates."""
    unc_frac = 0.18 if calibration.status == "calibrated" else 0.35
    for det in detections:
        if geometry.road_scene_status == "non_road_or_invalid" or not geometry.corridor_polygon:
            det.in_road_corridor = False
            det.estimated_distance_m = None
            det.distance_uncertainty_m = None
            det.distance_method = "unavailable_non_road_scene"
            continue

        cx = (det.bbox.x1 + det.bbox.x2) / 2.0
        by = det.bbox.y2
        det.in_road_corridor = _point_in_polygon(cx, by, geometry.corridor_polygon)

        # Ground-contact distance is meaningful only for validated/plausible outdoor road views
        if geometry.road_scene_status == "valid_road" and det.category in ("vehicle", "vru", "animal"):
            dist = _pinhole_ground_distance(by, calibration)
            if dist is not None:
                det.estimated_distance_m = round(dist, 1)
                det.distance_uncertainty_m = round(max(2.0, dist * unc_frac), 1)
                det.distance_method = (
                    "pinhole_ground_contact_calibrated"
                    if calibration.status == "calibrated"
                    else "pinhole_ground_contact_assumed_defaults"
                )
            else:
                det.estimated_distance_m = None
                det.distance_uncertainty_m = None
                det.distance_method = "unavailable"
        else:
            det.estimated_distance_m = None
            det.distance_uncertainty_m = None
            det.distance_method = "unavailable"
    return detections


def build_epistemic_summary(
    detections: list[Detection],
    geometry: RoadGeometry,
    sight: SightDistanceEstimate,
) -> EpistemicSummary:
    tier_a = (
        [f"{len(detections)} object(s) directly detected by YOLO weights"]
        if detections
        else ["No road-relevant objects detected above confidence threshold"]
    )
    tier_b = [
        f"Road scene status: {geometry.road_scene_status} ({geometry.measurement_status})",
        f"Lane markings: {geometry.lane_marking_visibility} (L:{geometry.left_lane_detected}, R:{geometry.right_lane_detected})",
        f"Road curvature direction: {geometry.curvature_direction}",
        (
            f"Curve radius proxy: ~{geometry.estimated_curve_radius_m:.0f} m ({'calibrated proxy' if geometry.curve_radius_reliable else 'uncalibrated estimate'})"
            if geometry.estimated_curve_radius_m is not None
            else "Curve radius: unavailable (unvalidated road geometry)"
        ),
    ]
    tier_c = [
        f"Visual clarity proxy: {geometry.visibility_status} ({geometry.visibility_index:.2f})",
        f"Lighting condition: {geometry.lighting_condition}",
        (
            f"Sight distance: ~{sight.estimated_distance_m:.0f} m ± {sight.uncertainty_m:.0f} m ({sight.measurement_status}, {sight.calibration_status})"
            if sight.estimated_distance_m is not None
            else f"Sight distance: unavailable ({sight.unavailable_reason or 'insufficient geometry'})"
        ),
    ]
    tier_d = [
        "Road surface friction (μ), oil, gravel depth, and tyre/brake condition",
        "Hazards occluded behind curves, crests, vegetation, or lead vehicles",
        "Potholes, cracks, and road-surface defects (requires specialized trained model)",
    ]
    return EpistemicSummary(
        directly_detected=tier_a,
        geometrically_estimated=tier_b,
        estimated_depth_visibility=tier_c,
        undeterminable=tier_d,
    )
