"""Evidence-linked road authority intervention recommendation engine for SIGHTLINE 2.0.

Maps observed/estimated risk dimensions to engineering interventions while respecting
road classification constraints and standards caveats (e.g. IRC signage/calming audits).
Omits monetary costs unless a verified state/district Schedule of Rates (SoR) model is loaded.
Expected safety benefits are strictly qualitative unless empirically validated.
"""

from __future__ import annotations

from .highway_schemas import HighwaySegment, InterventionItem, SegmentRiskAssessment

_HIGH_SPEED_CLASSES = {"motorway", "trunk", "primary", "motorway_link", "trunk_link"}
_RURAL_LOCAL_CLASSES = {"tertiary", "unclassified", "residential", "tertiary_link"}


def _road_applicability(road_class: str, category: str) -> str:
    if category == "speed_calming" and road_class in _HIGH_SPEED_CLASSES:
        return (
            f"Caution on {road_class} highways: avoid abrupt speed humps; evaluate transverse "
            "bar markings / rumble strips per IRC guidelines."
        )
    return f"Applicable to {road_class} roads subject to field geometry & IRC standards audit."


def recommend_interventions(
    segment: HighwaySegment,
    assessment: SegmentRiskAssessment,
) -> list[InterventionItem]:
    """Generate actionable, traceable engineering review items for a road segment."""
    items: list[InterventionItem] = []
    factor_map = {f.dimension: f for f in assessment.factors if f.available and f.score is not None}

    def _conf(tier: str) -> str:
        return "moderate" if tier == "observed" else "low"

    # 1. Geometry / curve interventions
    geom = factor_map.get("geometry")
    if geom is not None and (geom.score or 0.0) >= 55.0:
        radius_txt = (
            f" (estimated radius ~{segment.estimated_curve_radius_m:.0f} m)"
            if segment.estimated_curve_radius_m is not None
            else ""
        )
        items.append(
            InterventionItem(
                intervention_id=f"int-{segment.segment_id}-chevron",
                segment_id=segment.segment_id,
                target_risk_dimension="geometry",
                identified_problem=f"{segment.curvature_class.capitalize()} horizontal curve{radius_txt}",
                suggested_intervention="Chevron alignment boards, curve-warning signage & reflective road studs",
                reason=f"OSM polyline shows max bearing change of {segment.max_bearing_change_deg:.1f}°{radius_txt}.",
                road_class_applicability=_road_applicability(segment.road_classification, "signage"),
                expected_benefit_qualitative="Improves curve delineation and advance driver speed anticipation (unquantified).",
                confidence=_conf(geom.evidence_tier),  # type: ignore[arg-type]
            )
        )
        if segment.road_classification in _HIGH_SPEED_CLASSES or (geom.score or 0.0) >= 80.0:
            items.append(
                InterventionItem(
                    intervention_id=f"int-{segment.segment_id}-rumble",
                    segment_id=segment.segment_id,
                    target_risk_dimension="geometry",
                    identified_problem="Elevated approach-speed risk entering sharp/moderate bend",
                    suggested_intervention="Approach rumble strips / transverse bar markings & advisory speed plate",
                    reason="Alerts drivers entering constrained horizontal alignment without physical barrier hazards.",
                    road_class_applicability=_road_applicability(segment.road_classification, "speed_calming"),
                    expected_benefit_qualitative="Encourages pre-curve deceleration (qualitative screening estimate).",
                    confidence="low",
                )
            )

    # 2. Junction & settlement interventions
    junc = factor_map.get("junction")
    if junc is not None and (junc.score or 0.0) >= 50.0:
        dist_txt = f"{segment.nearest_junction_m:.0f} m" if segment.nearest_junction_m is not None else "nearby"
        items.append(
            InterventionItem(
                intervention_id=f"int-{segment.segment_id}-junction",
                segment_id=segment.segment_id,
                target_risk_dimension="junction",
                identified_problem=f"Proximity to shared highway junction ({dist_txt})",
                suggested_intervention="Junction visibility splay audit, warning signage & vegetation clearance",
                reason=(
                    f"OSM topology indicates {segment.junction_count_nearby or 0} junction(s) within 150 m "
                    "of this segment."
                ),
                road_class_applicability=_road_applicability(segment.road_classification, "junction"),
                expected_benefit_qualitative="Extends stopping sight distance at merging/crossing conflict points.",
                confidence=_conf(junc.evidence_tier),  # type: ignore[arg-type]
            )
        )
        if (
            segment.nearest_settlement_m is not None
            and segment.nearest_settlement_m <= 500.0
            and segment.road_classification in _RURAL_LOCAL_CLASSES
        ):
            items.append(
                InterventionItem(
                    intervention_id=f"int-{segment.segment_id}-calming",
                    segment_id=segment.segment_id,
                    target_risk_dimension="junction",
                    identified_problem=f"Settlement proximity ({segment.nearest_settlement_name}, {segment.nearest_settlement_m:.0f} m)",
                    suggested_intervention="Pedestrian-crossing visibility audit & IRC-compliant speed-calming review",
                    reason="Rural/local roads adjacent to settlements often experience mixed VRU traffic.",
                    road_class_applicability=_road_applicability(segment.road_classification, "speed_calming"),
                    expected_benefit_qualitative="Supports lower operating speeds near vulnerable road users (unquantified).",
                    confidence="low",
                )
            )

    # 3. Lighting & visibility interventions
    vis = factor_map.get("visibility_lighting")
    if vis is not None and (vis.score or 0.0) >= 50.0:
        items.append(
            InterventionItem(
                intervention_id=f"int-{segment.segment_id}-lighting",
                segment_id=segment.segment_id,
                target_risk_dimension="visibility_lighting",
                identified_problem="Unlit roadway (lit=no) or logged restricted-visibility hazard",
                suggested_intervention="Solar/grid road lighting assessment, reflective edge markers & vegetation clearing",
                reason="; ".join(vis.evidence_items) if vis.evidence_items else vis.summary,
                road_class_applicability=_road_applicability(segment.road_classification, "lighting"),
                expected_benefit_qualitative="Enhances night-time road boundary & obstacle detection distance.",
                confidence=_conf(vis.evidence_tier),  # type: ignore[arg-type]
            )
        )

    # 4. Road surface / marking maintenance
    cond = factor_map.get("road_condition")
    if cond is not None and (cond.score or 0.0) >= 55.0:
        items.append(
            InterventionItem(
                intervention_id=f"int-{segment.segment_id}-surface",
                segment_id=segment.segment_id,
                target_risk_dimension="road_condition",
                identified_problem=f"Unpaved / lower-grip mapped surface ({segment.surface})",
                suggested_intervention="Surface condition survey, shoulder stabilization & edge delineation audit",
                reason=f"OSM tag surface={segment.surface} indicates reduced assumed longitudinal friction.",
                road_class_applicability=_road_applicability(segment.road_classification, "surface"),
                expected_benefit_qualitative="Supports more predictable braking performance (subject to field survey).",
                confidence="low",
            )
        )

    # 5. Live / persisted hazard cluster follow-up
    haz = factor_map.get("live_hazards")
    if haz is not None and segment.hazard_observation_count > 0:
        items.append(
            InterventionItem(
                intervention_id=f"int-{segment.segment_id}-hazard-audit",
                segment_id=segment.segment_id,
                target_risk_dimension="live_hazards",
                identified_problem=f"{segment.hazard_observation_count} real hazard observation(s) linked to segment",
                suggested_intervention="Dispatch field inspection & verify logged MARGA AI hazard records",
                reason=f"Linked SQLite hazard IDs: {segment.associated_hazard_ids} ({segment.verified_hazard_count} verified).",
                road_class_applicability=_road_applicability(segment.road_classification, "audit"),
                expected_benefit_qualitative="Enables targeted remediation grounded in field-captured evidence.",
                confidence="high" if segment.verified_hazard_count > 0 else "moderate",
            )
        )

    # If segment has insufficient data, recommend an engineering data-collection survey instead
    if assessment.risk_category == "INSUFFICIENT_DATA" and not items:
        items.append(
            InterventionItem(
                intervention_id=f"int-{segment.segment_id}-survey",
                segment_id=segment.segment_id,
                target_risk_dimension="data_completeness",
                identified_problem="Insufficient mapped attributes / observations for risk screening",
                suggested_intervention="Conduct baseline field inventory (speed limit, width, lighting, markings)",
                reason="MARGA AI does not manufacture engineering interventions without observed evidence.",
                road_class_applicability=_road_applicability(segment.road_classification, "survey"),
                expected_benefit_qualitative="Reduces blind spots in district-level safety screening.",
                confidence="low",
            )
        )

    return items
