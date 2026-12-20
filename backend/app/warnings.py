"""Cooldown-gated, deduplicated predictive warning engine."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Optional

from .schemas import Detection, RiskAssessment, RoadGeometry, SightDistanceEstimate, WarningItem


class WarningEngine:
    """Prevents alert spam by tracking cooldown per warning code."""

    def __init__(self, cooldown_seconds: float = 6.0) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._last_emitted: dict[str, float] = {}

    def _can_emit(self, key: str, now: float) -> bool:
        last = self._last_emitted.get(key)
        if last is None or (now - last) >= self.cooldown_seconds:
            self._last_emitted[key] = now
            return True
        return False

    def reset(self) -> None:
        self._last_emitted.clear()

    def evaluate(
        self,
        detections: list[Detection],
        geometry: RoadGeometry,
        sight: SightDistanceEstimate,
        risk: RiskAssessment,
        *,
        curve_intel: Optional[object] = None,
        traffic_intel: Optional[object] = None,
        nightguard: Optional[object] = None,
    ) -> list[WarningItem]:
        now_mono = time.monotonic()
        ts_iso = datetime.now(timezone.utc).isoformat()
        emitted: list[WarningItem] = []

        def push(
            key: str,
            severity: str,
            code: str,
            message: str,
            reason: str,
            speakable: bool = True,
            dist: Optional[float] = None,
        ) -> None:
            if self._can_emit(key, now_mono):
                emitted.append(
                    WarningItem(
                        id=str(uuid.uuid4())[:8],
                        severity=severity,  # type: ignore[arg-type]
                        code=code,
                        message=message,
                        reason=reason,
                        timestamp_iso=ts_iso,
                        speakable=speakable,
                        estimated_distance_m=dist,
                    )
                )

        # 0. Scene validity notice (prevents misleading indoor road alerts)
        if geometry.road_scene_status == "non_road_or_invalid":
            push(
                "scene_not_valid",
                "caution",
                "SCENE_NOT_VALID",
                "NOTICE: Scene not validated as a road — curve radius and sight distance withheld.",
                "; ".join(geometry.road_scene_reasons) if geometry.road_scene_reasons else "Non-road or obstructed view.",
                speakable=False,
            )
        elif geometry.road_scene_status == "uncertain_road":
            push(
                "scene_uncertain",
                "info",
                "SCENE_UNCERTAIN",
                "INSUFFICIENT ROAD EVIDENCE: Unmarked or unclear road — geometric estimates withheld.",
                "; ".join(geometry.road_scene_reasons) if geometry.road_scene_reasons else "Insufficient lane/road cues.",
                speakable=False,
            )

        # 1. Critical/High stopping-distance risk
        if risk.risk_level == "CRITICAL":
            push(
                "risk_critical",
                "critical",
                "STOPPING_EXCEEDED",
                "CRITICAL: Estimated stopping distance exceeds available visible distance.",
                risk.reasons[0] if risk.reasons else "Stopping envelope exceeded.",
                speakable=True,
                dist=risk.conservative_available_distance_m,
            )
        elif risk.risk_level == "HIGH":
            push(
                "risk_high",
                "warning",
                "HIGH_SPEED_RISK",
                "WARNING: Current approach speed leaves an insufficient stopping margin.",
                risk.reasons[0] if risk.reasons else "Stopping margin narrow.",
                speakable=True,
                dist=risk.conservative_available_distance_m,
            )

        # 2. Vulnerable road users & animals in the visible corridor
        # Avoid duplicate/contradictory alerts: escalate to NIGHT_VRU_HAZARD only when
        # BOTH the detection AND night-time lighting evidence support it.
        is_night_lighting = geometry.lighting_condition in (
            "night_low_light",
            "night_glare",
            "illuminated_night",
        )
        corridor_vru = [d for d in detections if d.in_road_corridor and d.category in ("vru", "animal")]
        if corridor_vru:
            nearest = min(
                corridor_vru,
                key=lambda d: d.estimated_distance_m if d.estimated_distance_m is not None else 9999.0,
            )
            dist_txt = f" (~{nearest.estimated_distance_m:.0f} m)" if nearest.estimated_distance_m else ""
            if is_night_lighting:
                push(
                    f"night_vru_{nearest.label}",
                    "warning" if risk.risk_level != "CRITICAL" else "critical",
                    "NIGHT_VRU_HAZARD",
                    f"WARNING: Night/low-light {nearest.label} detected in road corridor{dist_txt}.",
                    (
                        f"Detection conf {nearest.confidence:.0%} (Tier A) under "
                        f"{geometry.lighting_condition.replace('_', ' ')} (road lum {geometry.road_mean_luminance or geometry.mean_luminance:.0f}/255)."
                    ),
                    speakable=True,
                    dist=nearest.estimated_distance_m,
                )
            else:
                push(
                    f"vru_{nearest.label}",
                    "warning" if risk.risk_level != "CRITICAL" else "critical",
                    "CORRIDOR_VRU",
                    f"WARNING: {nearest.label.capitalize()} detected in the visible road corridor{dist_txt}.",
                    f"Object detector confidence {nearest.confidence:.0%} (Tier A directly detected).",
                    speakable=True,
                    dist=nearest.estimated_distance_m,
                )

        # 3. Vehicle in corridor close
        corridor_vehicles = [
            d for d in detections if d.in_road_corridor and d.category == "vehicle" and d.estimated_distance_m is not None
        ]
        if corridor_vehicles:
            nearest_veh = min(corridor_vehicles, key=lambda d: d.estimated_distance_m or 9999.0)
            if (
                risk.total_stopping_distance_m is not None
                and nearest_veh.estimated_distance_m is not None
                and nearest_veh.estimated_distance_m <= risk.total_stopping_distance_m * 1.15
            ):
                push(
                    f"veh_close_{nearest_veh.label}",
                    "warning",
                    "VEHICLE_AHEAD_CLOSE",
                    f"WARNING: {nearest_veh.label.capitalize()} ahead within braking envelope (~{nearest_veh.estimated_distance_m:.0f} m).",
                    "Estimated distance compared with current stopping distance.",
                    speakable=True,
                    dist=nearest_veh.estimated_distance_m,
                )

        # 4. Headlight glare & restricted visibility (non-duplicate: merges NIGHTGUARD evidence cleanly)
        ng_active = bool(nightguard is not None and getattr(nightguard, "active", False))
        ng_sev = getattr(nightguard, "severity", "none") if ng_active else "none"
        ng_score = float(getattr(nightguard, "glare_score", 0.0)) if ng_active else 0.0
        ng_pairs = int(getattr(nightguard, "headlight_pairs_detected", 0)) if ng_active else 0
        ng_rec = getattr(nightguard, "driver_recommendation", None) if ng_active else None

        if ng_sev in ("moderate", "severe"):
            sev = "warning" if ng_sev == "severe" else "caution"
            pair_txt = f", {ng_pairs} headlight pair(s)" if ng_pairs > 0 else ""
            msg = (
                f"WARNING: Severe oncoming headlight glare (NIGHTGUARD {ng_score:.0f}/100) — reduce speed smoothly."
                if ng_sev == "severe"
                else f"CAUTION: Moderate headlight glare detected (NIGHTGUARD {ng_score:.0f}/100)."
            )
            push(
                "headlight_glare",
                sev,
                "HEADLIGHT_GLARE",
                msg,
                f"{ng_rec or 'Avoid looking directly into oncoming beams.'} (score {ng_score:.0f}/100{pair_txt})",
                speakable=True,
                dist=sight.estimated_distance_m,
            )
        elif geometry.glare_detected and geometry.lighting_condition in ("night_glare", "glare"):
            gl_pct = (geometry.local_glare_ratio if geometry.local_glare_ratio is not None else geometry.glare_ratio) * 100.0
            sev = "warning" if not geometry.visibility_reliable else "caution"
            push(
                "headlight_glare",
                sev,
                "HEADLIGHT_GLARE",
                (
                    "WARNING: Severe glare detected — visibility unreliable, sight distance withheld."
                    if not geometry.visibility_reliable
                    else "CAUTION: Localized glare detected — forward visibility may be impaired."
                ),
                f"Saturated road/mid-frame pixels: {gl_pct:.1f}% ({geometry.lighting_condition.replace('_', ' ')} heuristic).",
                speakable=(sev == "warning"),
                dist=sight.estimated_distance_m,
            )
        elif geometry.visibility_status in ("reduced", "severely_restricted") or not geometry.visibility_reliable:
            sev = "warning" if (geometry.visibility_status == "severely_restricted" or not geometry.visibility_reliable) else "caution"
            reason_txt = (
                "; ".join(geometry.visibility_limitation_reasons)
                if geometry.visibility_limitation_reasons
                else f"Contrast score {geometry.contrast_score:.2f}, luminance {geometry.mean_luminance:.0f}/255 (Tier C estimate)."
            )
            push(
                f"vis_{geometry.visibility_status}_{'unrel' if not geometry.visibility_reliable else 'rel'}",
                sev,
                "RESTRICTED_VISIBILITY",
                (
                    f"WARNING: Visibility unreliable ({geometry.lighting_condition.replace('_', ' ')}) — sight distance withheld."
                    if not geometry.visibility_reliable
                    else f"CAUTION: {geometry.visibility_status.replace('_', ' ').capitalize()} road visibility detected ({geometry.lighting_condition.replace('_', ' ')})."
                ),
                reason_txt,
                speakable=(sev == "warning"),
                dist=sight.estimated_distance_m,
            )

        # 5. Detected or map-predicted curve intelligence (suppresses false alerts on non-road scenes)
        curve_handled = False
        if curve_intel is not None:
            c_sev = getattr(curve_intel, "severity", "unknown")
            c_dir = getattr(curve_intel, "direction", "unknown")
            c_src = getattr(curve_intel, "source", "unavailable")
            c_blind = bool(getattr(curve_intel, "blind_curve_suspected", False))
            c_rad = getattr(curve_intel, "estimated_radius_m", None)
            map_c = getattr(curve_intel, "map_predicted_curve", None)
            src_label = (
                "Map-predicted (OSM)"
                if c_src == "map_predicted"
                else ("Camera + OSM" if c_src == "combined" else "Camera-detected")
            )
            ahead_txt = f" ~{map_c.distance_ahead_m:.0f} m ahead" if (map_c is not None and c_src in ("map_predicted", "combined")) else ""
            rad_txt = f" (~{c_rad:.0f} m radius est.)" if c_rad is not None else ""

            if c_sev in ("sharp", "hairpin"):
                curve_handled = True
                code = "BLIND_CURVE_AHEAD" if c_blind else "SHARP_CURVE_AHEAD"
                label_txt = "Hairpin bend" if c_sev == "hairpin" else "Sharp curve"
                push(
                    f"curve_severe_{c_sev}_{c_src}",
                    "warning",
                    code,
                    f"WARNING: {label_txt} ahead{ahead_txt}{rad_txt} — reduce speed before entry.",
                    f"Source: {src_label}. Road beyond visible arc cannot be observed by the camera.",
                    speakable=True,
                    dist=(map_c.distance_ahead_m if (map_c is not None and c_src == "map_predicted") else sight.estimated_distance_m),
                )
            elif c_blind and c_sev == "gradual":
                curve_handled = True
                push(
                    f"curve_blind_{c_src}",
                    "warning",
                    "BLIND_CURVE_AHEAD",
                    f"WARNING: Blind curve risk ({c_dir} bend with restricted visibility){ahead_txt}.",
                    f"Source: {src_label}. Limited sight line beyond visible curve.",
                    speakable=True,
                    dist=sight.estimated_distance_m,
                )

        if not curve_handled and geometry.road_scene_status == "valid_road" and geometry.curvature_direction in ("left", "right"):
            r_txt = f" (~{geometry.estimated_curve_radius_m:.0f} m radius est.)" if geometry.estimated_curve_radius_m else ""
            push(
                f"curve_{geometry.curvature_direction}",
                "caution",
                "CURVE_AHEAD",
                f"CAUTION: Road appears to curve {geometry.curvature_direction}{r_txt}; blind region beyond visible arc is unknown.",
                "Geometric corridor curvature estimate (Tier B). Hidden obstacles cannot be seen.",
                speakable=False,
                dist=sight.estimated_distance_m,
            )

        # 5b. Lane-aware oncoming / wrong-way / overtaking alerts (ONLY when tracking & lanes are reliable)
        if traffic_intel is not None:
            if getattr(traffic_intel, "wrong_way_detected", False):
                ww = next(
                    (v for v in getattr(traffic_intel, "vehicles", []) if getattr(v, "wrong_way_suspected", False)),
                    None,
                )
                push(
                    "wrong_way_vehicle",
                    "critical",
                    "WRONG_WAY_VEHICLE",
                    "CRITICAL: Potential wrong-way vehicle detected closing in ego lane.",
                    getattr(ww, "risk_reason", None) or "Multi-frame tracked vehicle closing faster than ego speed.",
                    speakable=True,
                    dist=getattr(ww, "estimated_distance_m", None),
                )
            elif getattr(traffic_intel, "dangerous_overtaking_detected", False) or getattr(
                traffic_intel, "oncoming_risk_elevated", False
            ):
                ov = next(
                    (
                        v
                        for v in getattr(traffic_intel, "vehicles", [])
                        if getattr(v, "dangerous_overtaking_suspected", False)
                        or (getattr(v, "lane_zone", "") == "opposite_lane" and getattr(v, "risk_reason", None))
                    ),
                    None,
                )
                push(
                    "oncoming_traffic_risk",
                    "warning",
                    "ONCOMING_TRAFFIC_RISK",
                    (
                        "WARNING: Approaching oncoming vehicle conflict near lane divider."
                        if getattr(traffic_intel, "dangerous_overtaking_detected", False)
                        else "WARNING: Close approaching oncoming traffic detected."
                    ),
                    getattr(ov, "risk_reason", None) or "Multi-frame tracked opposite-lane approach.",
                    speakable=True,
                    dist=getattr(ov, "estimated_distance_m", None),
                )

        # 5c. Non-VRU/non-vehicle obstacle in lane
        lane_obstacles = [
            d for d in detections if d.in_road_corridor and d.category == "other_road_relevant"
        ]
        if lane_obstacles:
            obs = lane_obstacles[0]
            push(
                f"hazard_in_lane_{obs.label}",
                "caution",
                "HAZARD_IN_LANE",
                f"CAUTION: Potential hazard ({obs.label}) detected inside visible road corridor.",
                f"Detector confidence {obs.confidence:.0%} (note: potholes require specialized model).",
                speakable=False,
                dist=obs.estimated_distance_m,
            )

        # 6. Insufficient data notice (info level, non-intrusive)
        if risk.risk_level == "INSUFFICIENT_DATA":
            push(
                "insufficient_data",
                "info",
                "INSUFFICIENT_DATA",
                "INSUFFICIENT DATA: Reliable speed advisory cannot be calculated.",
                "; ".join(risk.missing_inputs) if risk.missing_inputs else "Required sensor inputs unavailable.",
                speakable=False,
            )

        # Prioritize most urgent warnings first (critical -> warning -> caution -> info)
        sev_order = {"critical": 0, "warning": 1, "caution": 2, "info": 3}
        emitted.sort(key=lambda w: sev_order.get(w.severity, 9))
        return emitted
