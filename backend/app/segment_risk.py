"""Transparent, configurable 8-dimension segment risk engine for SIGHTLINE 2.0.

Uses a weighted rule-based baseline model and exposes `RiskModelProtocol` so a
trained ML model can be dropped in later once verified labelled crash data exists.

Does NOT claim scores are empirically calibrated crash probabilities.
Returns `INSUFFICIENT_DATA` whenever data completeness falls below the threshold.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Protocol

from .highway_schemas import HighwaySegment, RiskFactorDetail, SegmentRiskAssessment, SegmentRiskCategory
from .schemas import HazardRecord

# Baseline weights across 8 dimensions (sum = 1.00). Configurable via override dict.
DEFAULT_WEIGHTS: dict[str, float] = {
    "geometry": 0.22,
    "junction": 0.16,
    "visibility_lighting": 0.14,
    "weather": 0.08,
    "historical_crash": 0.14,
    "traffic_exposure": 0.06,
    "live_hazards": 0.12,
    "road_condition": 0.08,
}

MIN_DATA_COMPLETENESS = 0.25

_UNPAVED_SURFACES = {"unpaved", "gravel", "dirt", "earth", "mud", "sand", "ground", "grass", "compacted"}
_FAIR_SURFACES = {"cobblestone", "sett", "paving_stones", "chipseal", "fine_gravel"}
_GOOD_SURFACES = {"asphalt", "concrete", "paved", "bitumen", "tarmac", "concrete:plates"}


class RiskModelProtocol(Protocol):
    """Interface allowing future replacement of the baseline with a trained ML model."""

    def assess_segment(
        self,
        segment: HighwaySegment,
        hazards: Optional[list[HazardRecord]] = None,
        *,
        weather_condition: Optional[str] = None,
        historical_crash_index: Optional[float] = None,
        traffic_exposure_index: Optional[float] = None,
    ) -> SegmentRiskAssessment:
        ...


def _categorize(score: float) -> SegmentRiskCategory:
    if score >= 75.0:
        return "CRITICAL"
    if score >= 55.0:
        return "HIGH"
    if score >= 30.0:
        return "MODERATE"
    return "LOW"


def _confidence_from_completeness(completeness: float) -> str:
    if completeness >= 0.70:
        return "high"
    if completeness >= 0.45:
        return "moderate"
    if completeness >= MIN_DATA_COMPLETENESS:
        return "low"
    return "insufficient"


class WeightedBaselineRiskModel:
    """Deterministic, explainable 8-dimension baseline risk scorer."""

    def __init__(self, weights: Optional[dict[str, float]] = None) -> None:
        raw = dict(DEFAULT_WEIGHTS)
        if weights:
            for k, v in weights.items():
                if k in raw and v >= 0.0:
                    raw[k] = float(v)
        total = sum(raw.values())
        if total <= 0.0:
            raise ValueError("Risk model weights must sum to a positive value.")
        self.weights = {k: v / total for k, v in raw.items()}

    def assess_segment(
        self,
        segment: HighwaySegment,
        hazards: Optional[list[HazardRecord]] = None,
        *,
        weather_condition: Optional[str] = None,
        historical_crash_index: Optional[float] = None,
        traffic_exposure_index: Optional[float] = None,
    ) -> SegmentRiskAssessment:
        hazards = hazards or []
        factors: list[RiskFactorDetail] = []
        missing_indicators: list[str] = []

        # 1. Road geometry risk (derived from real OSM polyline coordinates)
        geom_evidence: list[str] = []
        if segment.curvature_class != "unknown" and len(segment.coordinates) >= 2:
            if segment.curvature_class == "sharp":
                geom_score = 88.0
            elif segment.curvature_class == "moderate":
                geom_score = 62.0
            elif segment.curvature_class == "gentle":
                geom_score = 32.0
            else:
                geom_score = 12.0

            geom_evidence.append(
                f"Curvature class: {segment.curvature_class} "
                f"(max bearing change {segment.max_bearing_change_deg:.1f}°)"
            )
            if segment.estimated_curve_radius_m is not None:
                geom_evidence.append(f"Estimated min curve radius: ~{segment.estimated_curve_radius_m:.0f} m")
                if segment.estimated_curve_radius_m < 60.0:
                    geom_score = max(geom_score, 92.0)

            if segment.road_width_m is not None:
                geom_evidence.append(f"OSM mapped width: {segment.road_width_m:.1f} m")
                if segment.road_width_m < 5.5:
                    geom_score = min(100.0, geom_score + 12.0)
            else:
                missing_indicators.append("Road width not mapped in OSM")

            factors.append(
                RiskFactorDetail(
                    dimension="geometry",
                    weight=round(self.weights["geometry"], 4),
                    score=round(geom_score, 1),
                    evidence_tier="observed",
                    available=True,
                    summary=f"{segment.curvature_class.capitalize()} alignment derived from OSM geometry",
                    evidence_items=geom_evidence,
                )
            )
        else:
            missing_indicators.append("Road geometry curvature unavailable")
            factors.append(
                RiskFactorDetail(
                    dimension="geometry",
                    weight=round(self.weights["geometry"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="Insufficient polyline points to estimate road curvature",
                )
            )

        # 2. Junction and intersection risk (derived from shared OSM nodes)
        if segment.nearest_junction_m is not None:
            j_dist = segment.nearest_junction_m
            j_cnt = segment.junction_count_nearby or 0
            if j_dist <= 30.0:
                j_score = 78.0
            elif j_dist <= 75.0:
                j_score = 55.0
            elif j_dist <= 150.0:
                j_score = 35.0
            else:
                j_score = 12.0
            if j_cnt >= 3:
                j_score = min(100.0, j_score + 15.0)
            elif j_cnt == 2:
                j_score = min(100.0, j_score + 8.0)

            j_ev = [
                f"Nearest shared OSM highway junction: {j_dist:.0f} m from segment",
                f"Junctions within 150 m: {j_cnt}",
            ]
            if segment.nearest_settlement_name and segment.nearest_settlement_m is not None:
                j_ev.append(
                    f"Nearest mapped settlement: {segment.nearest_settlement_name} ({segment.nearest_settlement_m:.0f} m)"
                )
                if segment.nearest_settlement_m <= 500.0:
                    j_score = min(100.0, j_score + 10.0)

            factors.append(
                RiskFactorDetail(
                    dimension="junction",
                    weight=round(self.weights["junction"], 4),
                    score=round(j_score, 1),
                    evidence_tier="observed",
                    available=True,
                    summary=f"Nearest junction {j_dist:.0f} m ({j_cnt} within 150 m)",
                    evidence_items=j_ev,
                )
            )
        else:
            missing_indicators.append("Junction proximity unmapped within selected bounding box")
            factors.append(
                RiskFactorDetail(
                    dimension="junction",
                    weight=round(self.weights["junction"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="No mapped highway intersection nodes inside the bounding box",
                )
            )

        # 3. Visibility and lighting risk (from OSM `lit` tag and/or visibility hazards)
        vis_hazards = [h for h in hazards if h.category == "restricted_visibility"]
        if segment.lit is not None or vis_hazards:
            ev: list[str] = []
            if segment.lit is False:
                v_score = 68.0
                ev.append("OSM tag lit=no (unlit roadway)")
            elif segment.lit is True:
                v_score = 20.0
                ev.append("OSM tag lit=yes (street lighting mapped)")
            else:
                v_score = 50.0
            if vis_hazards:
                v_score = min(100.0, v_score + min(30.0, 15.0 * len(vis_hazards)))
                ev.append(f"{len(vis_hazards)} restricted-visibility hazard record(s) linked")
            factors.append(
                RiskFactorDetail(
                    dimension="visibility_lighting",
                    weight=round(self.weights["visibility_lighting"], 4),
                    score=round(v_score, 1),
                    evidence_tier="observed" if segment.lit is not None else "rule_based_estimate",
                    available=True,
                    summary="Lighting tag and/or recorded visibility hazards present",
                    evidence_items=ev,
                )
            )
        else:
            missing_indicators.append("Street lighting (OSM lit tag) and verified visibility surveys unavailable")
            factors.append(
                RiskFactorDetail(
                    dimension="visibility_lighting",
                    weight=round(self.weights["visibility_lighting"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="No lighting tag or visibility hazard records available",
                )
            )

        # 4. Weather-related risk (explicitly missing unless supplied)
        if weather_condition:
            wc = weather_condition.strip().lower()
            w_map = {
                "clear": 10.0,
                "dry": 10.0,
                "rain": 65.0,
                "heavy_rain": 85.0,
                "fog": 85.0,
                "mist": 60.0,
                "night_rain": 90.0,
            }
            if wc in w_map:
                factors.append(
                    RiskFactorDetail(
                        dimension="weather",
                        weight=round(self.weights["weather"], 4),
                        score=w_map[wc],
                        evidence_tier="rule_based_estimate",
                        available=True,
                        summary=f"Manual/supplied weather condition: {wc}",
                        evidence_items=[f"Supplied weather state: {wc} (live official weather feed not connected)"],
                    )
                )
            else:
                missing_indicators.append(f"Unrecognized weather condition '{weather_condition}'")
                factors.append(
                    RiskFactorDetail(
                        dimension="weather",
                        weight=round(self.weights["weather"], 4),
                        score=None,
                        evidence_tier="missing",
                        available=False,
                        summary="Live weather feed not connected",
                    )
                )
        else:
            missing_indicators.append("Live weather data not connected")
            factors.append(
                RiskFactorDetail(
                    dimension="weather",
                    weight=round(self.weights["weather"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="Official weather feed not connected",
                )
            )

        # 5. Historical crash risk (never fabricated; only scored if verified data supplied)
        if historical_crash_index is not None:
            clamped = max(0.0, min(100.0, float(historical_crash_index)))
            factors.append(
                RiskFactorDetail(
                    dimension="historical_crash",
                    weight=round(self.weights["historical_crash"], 4),
                    score=round(clamped, 1),
                    evidence_tier="observed",
                    available=True,
                    summary="Verified historical crash record index supplied",
                    evidence_items=[f"Supplied historical crash index: {clamped:.1f}/100"],
                )
            )
        else:
            missing_indicators.append("Verified historical crash records (e.g. iRAD) not connected")
            factors.append(
                RiskFactorDetail(
                    dimension="historical_crash",
                    weight=round(self.weights["historical_crash"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="No verified crash database connected (never fabricated)",
                )
            )

        # 6. Traffic exposure (explicitly missing unless supplied)
        if traffic_exposure_index is not None:
            clamped = max(0.0, min(100.0, float(traffic_exposure_index)))
            factors.append(
                RiskFactorDetail(
                    dimension="traffic_exposure",
                    weight=round(self.weights["traffic_exposure"], 4),
                    score=round(clamped, 1),
                    evidence_tier="observed",
                    available=True,
                    summary="Traffic exposure index supplied",
                    evidence_items=[f"Supplied traffic exposure index: {clamped:.1f}/100"],
                )
            )
        else:
            missing_indicators.append("Traffic volume / AADT exposure data unavailable")
            factors.append(
                RiskFactorDetail(
                    dimension="traffic_exposure",
                    weight=round(self.weights["traffic_exposure"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="No traffic exposure survey connected",
                )
            )

        # 7. Real-time / persisted camera-GPS hazard observations
        if hazards:
            verified = sum(1 for h in hazards if h.verification_status == "verified")
            total_reports = sum(h.report_count for h in hazards)
            h_score = min(100.0, 28.0 + 18.0 * len(hazards) + 12.0 * verified)
            cats = sorted({h.category for h in hazards})
            factors.append(
                RiskFactorDetail(
                    dimension="live_hazards",
                    weight=round(self.weights["live_hazards"], 4),
                    score=round(h_score, 1),
                    evidence_tier="observed",
                    available=True,
                    summary=f"{len(hazards)} hazard record(s) snapped ({verified} verified)",
                    evidence_items=[
                        f"Hazard IDs: {[h.id for h in hazards]}",
                        f"Categories: {', '.join(cats)} (total deduplicated reports: {total_reports})",
                    ],
                )
            )
        else:
            # Absence of logged hazards does NOT prove a road is hazard-free; treat as missing coverage
            missing_indicators.append("No MARGA AI field hazard observations logged on this segment yet")
            factors.append(
                RiskFactorDetail(
                    dimension="live_hazards",
                    weight=round(self.weights["live_hazards"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="No logged hazard observations on this segment (unmonitored ≠ safe)",
                )
            )

        # 8. Road condition / surface indicator (from OSM `surface` tag)
        if segment.surface:
            surf = segment.surface.lower()
            if surf in _UNPAVED_SURFACES:
                c_score = 72.0
            elif surf in _FAIR_SURFACES:
                c_score = 45.0
            elif surf in _GOOD_SURFACES:
                c_score = 18.0
            else:
                c_score = 40.0
            factors.append(
                RiskFactorDetail(
                    dimension="road_condition",
                    weight=round(self.weights["road_condition"], 4),
                    score=round(c_score, 1),
                    evidence_tier="observed",
                    available=True,
                    summary=f"OSM mapped surface: {segment.surface}",
                    evidence_items=[f"OSM tag surface={segment.surface} (live pavement distress unmeasured)"],
                )
            )
        else:
            missing_indicators.append("Road surface tag unavailable in OSM")
            factors.append(
                RiskFactorDetail(
                    dimension="road_condition",
                    weight=round(self.weights["road_condition"], 4),
                    score=None,
                    evidence_tier="missing",
                    available=False,
                    summary="Surface condition unmapped (no pothole claim made)",
                )
            )

        available_factors = [f for f in factors if f.available and f.score is not None]
        completeness = round(sum(f.weight for f in available_factors), 4)
        now_iso = datetime.now(timezone.utc).isoformat()

        if completeness < MIN_DATA_COMPLETENESS:
            return SegmentRiskAssessment(
                segment_id=segment.segment_id,
                risk_score=None,
                risk_category="INSUFFICIENT_DATA",
                model_type="rule_based_weighted_baseline_v1",
                factors=factors,
                data_completeness=completeness,
                data_confidence="insufficient",
                missing_data_indicators=missing_indicators,
                assessed_at=now_iso,
            )

        # Re-normalize weights over available dimensions only
        weighted_sum = sum(f.weight * (f.score or 0.0) for f in available_factors)
        composite = round(weighted_sum / completeness, 1)

        enriched_factors: list[RiskFactorDetail] = []
        for f in factors:
            if f.available and f.score is not None:
                contrib = round((f.weight / completeness) * f.score, 2)
                enriched_factors.append(f.model_copy(update={"weighted_contribution": contrib}))
            else:
                enriched_factors.append(f)

        return SegmentRiskAssessment(
            segment_id=segment.segment_id,
            risk_score=composite,
            risk_category=_categorize(composite),
            model_type="rule_based_weighted_baseline_v1",
            factors=enriched_factors,
            data_completeness=completeness,
            data_confidence=_confidence_from_completeness(completeness),  # type: ignore[arg-type]
            missing_data_indicators=missing_indicators,
            assessed_at=now_iso,
        )
