"""Explainable intervention priority ranking engine for SIGHTLINE 2.0.

Ranks highway segments for district road-authority review using:
- Rule-based risk severity
- Evidence completeness
- Logged real hazard observations
- Visibility / lighting flags
- Optional traffic exposure (if supplied)

Does NOT equate priority score with empirically verified crash probability.
"""

from __future__ import annotations

from typing import Optional

from .highway_schemas import (
    HighwaySegment,
    InterventionItem,
    PrioritySegmentItem,
    SegmentRiskAssessment,
)
from .risk_explanation import format_segment_label


def rank_segments_for_priority(
    segments: list[HighwaySegment],
    assessments: dict[str, SegmentRiskAssessment],
    interventions_by_seg: dict[str, list[InterventionItem]],
    *,
    traffic_exposure_by_seg: Optional[dict[str, float]] = None,
    top_n: int = 10,
) -> list[PrioritySegmentItem]:
    """Return top-N ranked segments sorted by transparent screening priority score."""
    traffic_exposure_by_seg = traffic_exposure_by_seg or {}
    items: list[PrioritySegmentItem] = []

    for seg in segments:
        assess = assessments.get(seg.segment_id)
        if assess is None:
            continue
        seg_ints = interventions_by_seg.get(seg.segment_id, [])
        top_action = seg_ints[0].suggested_intervention if seg_ints else None

        if assess.risk_score is None or assess.risk_category == "INSUFFICIENT_DATA":
            items.append(
                PrioritySegmentItem(
                    rank=0,
                    segment_id=seg.segment_id,
                    segment_label=format_segment_label(seg),
                    road_classification=seg.road_classification,
                    length_m=seg.length_m,
                    midpoint=seg.midpoint,
                    priority_score=None,
                    risk_score=None,
                    risk_category="INSUFFICIENT_DATA",
                    evidence_completeness=assess.data_completeness,
                    priority_confidence="insufficient",
                    hazard_observation_count=seg.hazard_observation_count,
                    ranking_reasons=[
                        "Withheld from numeric ranking due to insufficient input evidence.",
                    ],
                    top_recommended_action=top_action,
                )
            )
            continue

        # Weighted screening priority:
        # 60% risk severity + 20% evidence completeness + 10% logged hazards + 10% visibility flag
        # (If traffic exposure is supplied, shift 10% weight from evidence completeness.)
        hazard_norm = min(100.0, seg.hazard_observation_count * 25.0 + seg.verified_hazard_count * 15.0)
        vis_flag = 0.0
        for f in assess.factors:
            if f.dimension == "visibility_lighting" and f.available and f.score is not None:
                vis_flag = f.score
                break
        comp_norm = assess.data_completeness * 100.0
        traffic_val = traffic_exposure_by_seg.get(seg.segment_id)

        reasons: list[str] = [
            f"Risk index {assess.risk_score:.1f}/100 ({assess.risk_category})",
            f"Evidence completeness {comp_norm:.0f}%",
        ]
        if traffic_val is not None:
            t_norm = max(0.0, min(100.0, float(traffic_val)))
            priority = 0.55 * assess.risk_score + 0.15 * comp_norm + 0.10 * hazard_norm + 0.10 * vis_flag + 0.10 * t_norm
            reasons.append(f"Supplied traffic exposure index {t_norm:.0f}/100")
        else:
            priority = 0.60 * assess.risk_score + 0.20 * comp_norm + 0.10 * hazard_norm + 0.10 * vis_flag

        if seg.hazard_observation_count > 0:
            reasons.append(
                f"{seg.hazard_observation_count} logged hazard(s) ({seg.verified_hazard_count} verified)"
            )
        if vis_flag >= 50.0:
            reasons.append("Visibility/lighting concern present")

        items.append(
            PrioritySegmentItem(
                rank=0,
                segment_id=seg.segment_id,
                segment_label=format_segment_label(seg),
                road_classification=seg.road_classification,
                length_m=seg.length_m,
                midpoint=seg.midpoint,
                priority_score=round(min(100.0, max(0.0, priority)), 1),
                risk_score=assess.risk_score,
                risk_category=assess.risk_category,
                evidence_completeness=assess.data_completeness,
                priority_confidence=assess.data_confidence,  # type: ignore[arg-type]
                hazard_observation_count=seg.hazard_observation_count,
                ranking_reasons=reasons,
                top_recommended_action=top_action,
            )
        )

    items.sort(
        key=lambda x: (
            x.priority_score is None,
            -(x.priority_score or 0.0),
            -x.evidence_completeness,
            x.segment_id,
        )
    )
    limited = items[: max(1, top_n)]
    return [item.model_copy(update={"rank": idx + 1}) for idx, item in enumerate(limited)]
