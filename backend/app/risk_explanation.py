"""Deterministic Explainable AI narrative builder for SIGHTLINE 2.0.

Generates human-readable explanations citing exact OSM geometry, junction distances,
and real persisted hazard IDs. Explicitly communicates uncertainty and missing data.
Never invents crash history or claims a segment has repeated accidents without records.
"""

from __future__ import annotations

from .highway_schemas import HighwaySegment, SegmentRiskAssessment, SegmentRiskExplanation


def format_segment_label(segment: HighwaySegment) -> str:
    base = segment.road_ref or segment.road_name or segment.road_classification.replace("_", " ").title()
    return f"{base} – {segment.segment_id}"


def build_risk_explanation(
    segment: HighwaySegment,
    assessment: SegmentRiskAssessment,
) -> SegmentRiskExplanation:
    label = format_segment_label(segment)
    available = [f for f in assessment.factors if f.available and f.score is not None]
    available_sorted = sorted(available, key=lambda f: (f.score or 0.0), reverse=True)

    contributing_factors: list[str] = []
    evidence_summary: list[str] = []
    for f in available_sorted:
        if (f.score or 0.0) >= 35.0:
            contributing_factors.append(
                f"{f.dimension.replace('_', ' ').title()}: {f.summary} (score {f.score:.0f}/100, {f.evidence_tier})"
            )
        for item in f.evidence_items:
            evidence_summary.append(f"[{f.dimension}] {item}")

    uncertainty_notes: list[str] = [
        "Composite score is a rule-based engineering screening index — NOT an empirically calibrated crash probability.",
        f"Data completeness is {assessment.data_completeness * 100:.0f}% ({assessment.data_confidence} confidence).",
    ]
    if assessment.risk_category == "INSUFFICIENT_DATA":
        headline = f"{label}: INSUFFICIENT DATA to classify segment risk reliably."
        narrative = (
            f"Only {assessment.data_completeness * 100:.0f}% of weighted risk dimensions are available for {label}. "
            "MARGA AI withholds a risk rating instead of fabricating missing road, crash, or visibility records."
        )
    else:
        assert assessment.risk_score is not None
        top_names = [f.dimension.replace("_", " ") for f in available_sorted[:2] if (f.score or 0.0) >= 35.0]
        if top_names:
            driver_text = " and ".join(top_names)
            headline = (
                f"{label}: {assessment.risk_category} screening risk "
                f"({assessment.risk_score:.1f}/100), primarily driven by {driver_text}."
            )
        else:
            headline = (
                f"{label}: {assessment.risk_category} screening risk "
                f"({assessment.risk_score:.1f}/100) based on available indicators."
            )

        narrative_parts = [headline]
        if evidence_summary:
            narrative_parts.append("Key evidence: " + "; ".join(evidence_summary[:4]) + ".")
        if assessment.missing_data_indicators:
            narrative_parts.append(
                f"{len(assessment.missing_data_indicators)} data input(s) are missing "
                "(e.g., no verified historical crash records are connected); unmeasured factors are never assumed safe."
            )
        narrative = " ".join(narrative_parts)

    if any("historical crash" in m.lower() for m in assessment.missing_data_indicators):
        uncertainty_notes.append(
            "No verified crash records (e.g. iRAD) are connected; this explanation makes zero claims about past accidents."
        )

    return SegmentRiskExplanation(
        segment_id=segment.segment_id,
        segment_label=label,
        risk_category=assessment.risk_category,
        risk_score=assessment.risk_score,
        headline=headline,
        contributing_factors=contributing_factors,
        evidence_summary=evidence_summary,
        uncertainty_notes=uncertainty_notes,
        missing_data_indicators=list(assessment.missing_data_indicators),
        narrative=narrative,
    )
