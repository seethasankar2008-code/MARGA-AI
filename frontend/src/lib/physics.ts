import type { RiskAssessment, RiskLevel, SurfaceCondition } from '../types';

export const GRAVITY_MPS2 = 9.81;

export const SURFACE_FRICTION_TABLE: Record<SurfaceCondition, [number, string]> = {
  dry: [0.7, 'Assumed dry asphalt/concrete μ=0.70 (typical range 0.65–0.85; unmeasured)'],
  wet: [0.4, 'Assumed wet pavement μ=0.40 (typical range 0.30–0.50; unmeasured)'],
  gravel: [0.35, 'Assumed loose/rural gravel μ=0.35 (typical range 0.25–0.45; unmeasured)'],
  unknown: [0.45, 'Surface unmeasured — conservative blended μ=0.45 assumed (between wet & dry)'],
};

export function solveSafeSpeedMs(
  availableDistanceM: number,
  reactionTimeS: number,
  decelerationMps2: number,
  safetyFactor: number,
): number {
  const dTarget = Math.max(0, availableDistanceM / Math.max(1, safetyFactor));
  if (dTarget <= 0 || decelerationMps2 <= 0) return 0;
  const coeffA = 1 / (2 * decelerationMps2);
  const disc = reactionTimeS * reactionTimeS + 4 * coeffA * dTarget;
  return Math.max(0, (-reactionTimeS + Math.sqrt(Math.max(0, disc))) / (2 * coeffA));
}

export interface LocalRiskInput {
  vehicle_speed_kmh: number | null;
  speed_source: 'gps' | 'gps_derived' | 'manual_test' | 'unavailable';
  available_sight_distance_m: number | null;
  sight_distance_uncertainty_m: number | null;
  nearest_obstacle_distance_m: number | null;
  nearest_obstacle_label: string | null;
  nearest_obstacle_in_corridor: boolean;
  nearest_obstacle_is_vru: boolean;
  estimated_curve_radius_m: number | null;
  posted_speed_limit_kmh: number | null;
  reaction_time_s: number;
  surface_condition: SurfaceCondition;
  brake_efficiency: number;
  lateral_accel_limit_mps2: number;
  safety_factor: number;
  visibility_status: 'clear' | 'reduced' | 'severely_restricted' | 'unknown';
}

function resolveSpeedDataStatus(
  speedAvailable: boolean,
  speedSource: LocalRiskInput['speed_source'],
): NonNullable<RiskAssessment['speed_data_status']> {
  if (!speedAvailable) return 'unavailable';
  if (speedSource === 'gps') return 'measured_gps';
  if (speedSource === 'gps_derived') return 'estimated_gps_derived';
  if (speedSource === 'manual_test') return 'manual_test';
  return 'unavailable';
}

export function calculateRiskClient(req: LocalRiskInput): RiskAssessment {
  const [mu, muNote] = SURFACE_FRICTION_TABLE[req.surface_condition] ?? SURFACE_FRICTION_TABLE.unknown;
  const aBraking = mu * GRAVITY_MPS2 * req.brake_efficiency;

  const assumptions = {
    reaction_time_s: req.reaction_time_s,
    surface_condition: req.surface_condition,
    friction_coefficient_mu: mu,
    friction_range_note: muNote,
    brake_efficiency: req.brake_efficiency,
    effective_deceleration_mps2: Number.isFinite(aBraking) ? Number(aBraking.toFixed(3)) : 0,
    lateral_accel_limit_mps2: req.lateral_accel_limit_mps2,
    safety_factor: req.safety_factor,
    gravity_mps2: GRAVITY_MPS2,
  };

  const missing: string[] = [];
  const reasons: string[] = [];

  const rawSpeed = req.vehicle_speed_kmh;
  const speedValidNumber = rawSpeed !== null && Number.isFinite(rawSpeed) && rawSpeed >= 0;
  const speedAvailable = speedValidNumber && req.speed_source !== 'unavailable';
  const speedDataStatus = resolveSpeedDataStatus(speedAvailable, req.speed_source);
  if (!speedAvailable) {
    if (rawSpeed !== null && !speedValidNumber) {
      missing.push('Vehicle speed is invalid (must be a finite non-negative number)');
    } else {
      missing.push('Vehicle speed (GPS speed unavailable and no manual test speed set)');
    }
  }

  const reactionValid = Number.isFinite(req.reaction_time_s) && req.reaction_time_s > 0;
  if (!reactionValid) {
    missing.push('Valid positive reaction time t_r (seconds)');
  }

  const brakingValid =
    Number.isFinite(req.brake_efficiency) &&
    req.brake_efficiency > 0 &&
    Number.isFinite(aBraking) &&
    aBraking > 0;
  if (!brakingValid) {
    missing.push('Valid positive braking deceleration assumptions (μ and brake efficiency)');
  }

  // Physical stopping distances depend ONLY on speed, reaction time, and braking deceleration —
  // independent of whether reliable road sight distance is available.
  let vMs: number | null = null;
  let dReaction: number | null = null;
  let dBraking: number | null = null;
  let dTotal: number | null = null;
  if (speedAvailable && rawSpeed !== null) {
    vMs = rawSpeed / 3.6;
    if (reactionValid) dReaction = vMs * req.reaction_time_s;
    if (brakingValid) dBraking = (vMs * vMs) / (2 * aBraking);
    if (dReaction !== null && dBraking !== null) dTotal = dReaction + dBraking;
  }
  const stoppingDistanceStatus: NonNullable<RiskAssessment['stopping_distance_status']> =
    dTotal !== null ? 'estimated' : 'unavailable';

  const candidates: Array<[number, string]> = [];
  if (
    req.available_sight_distance_m !== null &&
    Number.isFinite(req.available_sight_distance_m) &&
    req.available_sight_distance_m > 0
  ) {
    const unc =
      req.sight_distance_uncertainty_m !== null &&
      Number.isFinite(req.sight_distance_uncertainty_m) &&
      req.sight_distance_uncertainty_m >= 0
        ? req.sight_distance_uncertainty_m
        : 0;
    candidates.push([Math.max(2, req.available_sight_distance_m - unc), 'available visible sight distance (lower bound)']);
  }
  if (
    req.nearest_obstacle_distance_m !== null &&
    req.nearest_obstacle_in_corridor &&
    Number.isFinite(req.nearest_obstacle_distance_m) &&
    req.nearest_obstacle_distance_m > 0
  ) {
    candidates.push([req.nearest_obstacle_distance_m, `in-corridor ${req.nearest_obstacle_label ?? 'obstacle'}`]);
  }

  let availableDistanceM: number | null = null;
  let conservativeAvailM: number | null = null;
  let limitingConstraint = 'none';

  if (candidates.length > 0) {
    candidates.sort((a, b) => a[0] - b[0]);
    [conservativeAvailM, limitingConstraint] = candidates[0];
    availableDistanceM =
      req.available_sight_distance_m !== null && limitingConstraint.startsWith('available visible sight')
        ? req.available_sight_distance_m
        : conservativeAvailM;
  } else {
    missing.push('Reliable available sight distance or calibrated obstacle distance');
  }
  const availableDistanceStatus: NonNullable<RiskAssessment['available_distance_status']> =
    conservativeAvailM !== null ? 'estimated' : 'unavailable';

  let curveAdvisoryKmh: number | null = null;
  if (
    req.estimated_curve_radius_m !== null &&
    Number.isFinite(req.estimated_curve_radius_m) &&
    req.estimated_curve_radius_m > 0 &&
    Number.isFinite(req.lateral_accel_limit_mps2) &&
    req.lateral_accel_limit_mps2 > 0
  ) {
    curveAdvisoryKmh = Number((Math.sqrt(req.lateral_accel_limit_mps2 * req.estimated_curve_radius_m) * 3.6).toFixed(1));
    reasons.push(
      `Estimated curve radius ~${req.estimated_curve_radius_m.toFixed(0)} m yields lateral-comfort limit ${curveAdvisoryKmh.toFixed(0)} km/h.`,
    );
  }

  let sightAdvisoryKmh: number | null = null;
  if (conservativeAvailM !== null && reactionValid && brakingValid) {
    sightAdvisoryKmh = Number(
      (solveSafeSpeedMs(conservativeAvailM, req.reaction_time_s, aBraking, req.safety_factor) * 3.6).toFixed(1),
    );
  }

  const advCandidates: number[] = [];
  if (sightAdvisoryKmh !== null) advCandidates.push(sightAdvisoryKmh);
  if (curveAdvisoryKmh !== null) advCandidates.push(curveAdvisoryKmh);
  if (req.posted_speed_limit_kmh !== null && advCandidates.length > 0) advCandidates.push(req.posted_speed_limit_kmh);
  const advisoryKmh = advCandidates.length > 0 ? Number(Math.min(...advCandidates).toFixed(1)) : null;

  if (speedAvailable && req.speed_source === 'manual_test' && rawSpeed !== null) {
    reasons.push(`Using MANUAL TEST speed input (${rawSpeed.toFixed(1)} km/h), not live GPS.`);
  }

  if (!speedAvailable || conservativeAvailM === null || dTotal === null) {
    if (speedAvailable && rawSpeed !== null && vMs !== null && dTotal !== null) {
      reasons.push(
        `Estimated stopping distance at ${rawSpeed.toFixed(1)} km/h (${vMs.toFixed(1)} m/s): reaction ${dReaction!.toFixed(1)} m + braking ${dBraking!.toFixed(1)} m = ${dTotal.toFixed(1)} m (using assumed ${req.surface_condition} μ=${mu.toFixed(2)}, t_r=${req.reaction_time_s.toFixed(1)} s). Safety margin and risk tier withheld without reliable available sight distance.`,
      );
    }
    if (req.visibility_status === 'reduced' || req.visibility_status === 'severely_restricted') {
      reasons.push(`Visual clarity is ${req.visibility_status.replace('_', ' ')}.`);
    }
    reasons.push('Insufficient validated inputs to compute a complete stopping-distance risk classification.');
    return {
      risk_level: 'INSUFFICIENT_DATA',
      speed_available: speedAvailable,
      speed_source: req.speed_source,
      speed_data_status: speedDataStatus,
      vehicle_speed_ms: vMs !== null ? Number(vMs.toFixed(3)) : null,
      vehicle_speed_kmh: speedAvailable && rawSpeed !== null ? Number(rawSpeed.toFixed(1)) : null,
      reaction_distance_m: dReaction !== null ? Number(dReaction.toFixed(2)) : null,
      braking_distance_m: dBraking !== null ? Number(dBraking.toFixed(2)) : null,
      total_stopping_distance_m: dTotal !== null ? Number(dTotal.toFixed(2)) : null,
      stopping_distance_status: stoppingDistanceStatus,
      available_distance_m: availableDistanceM !== null ? Number(availableDistanceM.toFixed(1)) : null,
      conservative_available_distance_m: conservativeAvailM !== null ? Number(conservativeAvailM.toFixed(1)) : null,
      available_distance_status: availableDistanceStatus,
      stopping_margin_m: null,
      stopping_ratio: null,
      curve_advisory_speed_kmh: curveAdvisoryKmh,
      sight_advisory_speed_kmh: sightAdvisoryKmh,
      advisory_speed_kmh: null,
      limiting_constraint: conservativeAvailM !== null ? limitingConstraint : 'insufficient_data',
      reasons,
      missing_inputs: missing,
      assumptions,
    };
  }

  const speedKmh = rawSpeed!;
  const vMsFinal = vMs!;
  const dReactionFinal = dReaction!;
  const dBrakingFinal = dBraking!;
  const margin = conservativeAvailM - dTotal;
  const ratio = dTotal / conservativeAvailM;

  reasons.push(
    `At ${speedKmh.toFixed(1)} km/h (${vMsFinal.toFixed(1)} m/s): reaction ${dReactionFinal.toFixed(1)} m + braking ${dBrakingFinal.toFixed(1)} m = ${dTotal.toFixed(1)} m vs ${conservativeAvailM.toFixed(1)} m conservative ${limitingConstraint}.`,
  );

  const vruCloseCritical =
    req.nearest_obstacle_in_corridor &&
    req.nearest_obstacle_is_vru &&
    req.nearest_obstacle_distance_m !== null &&
    req.nearest_obstacle_distance_m <= Math.max(dTotal * 1.05, 8);
  const vruCloseHigh =
    req.nearest_obstacle_in_corridor &&
    req.nearest_obstacle_is_vru &&
    req.nearest_obstacle_distance_m !== null &&
    req.nearest_obstacle_distance_m <= dTotal * 1.5;

  let riskLevel: RiskLevel;
  if (ratio > 1.15 || vruCloseCritical) {
    riskLevel = 'CRITICAL';
    reasons.push('Required stopping distance significantly exceeds conservative available distance.');
  } else if (ratio > 0.9 || vruCloseHigh || (curveAdvisoryKmh !== null && speedKmh > curveAdvisoryKmh * 1.15)) {
    riskLevel = 'HIGH';
    reasons.push(
      vruCloseHigh
        ? `Vulnerable road user (${req.nearest_obstacle_label}) in corridor within 1.5× stopping distance.`
        : 'Stopping margin is dangerously narrow (ratio > 0.90).',
    );
  } else if (
    ratio > 0.65 ||
    req.visibility_status === 'reduced' ||
    req.visibility_status === 'severely_restricted' ||
    (curveAdvisoryKmh !== null && speedKmh > curveAdvisoryKmh)
  ) {
    riskLevel = 'MODERATE';
  } else {
    riskLevel = 'LOW';
    reasons.push('Stopping envelope fits comfortably within the conservative visible road corridor.');
  }

  return {
    risk_level: riskLevel,
    speed_available: true,
    speed_source: req.speed_source,
    speed_data_status: speedDataStatus,
    vehicle_speed_ms: Number(vMsFinal.toFixed(3)),
    vehicle_speed_kmh: Number(speedKmh.toFixed(1)),
    reaction_distance_m: Number(dReactionFinal.toFixed(2)),
    braking_distance_m: Number(dBrakingFinal.toFixed(2)),
    total_stopping_distance_m: Number(dTotal.toFixed(2)),
    stopping_distance_status: 'estimated',
    available_distance_m: availableDistanceM !== null ? Number(availableDistanceM.toFixed(1)) : null,
    conservative_available_distance_m: Number(conservativeAvailM.toFixed(1)),
    available_distance_status: 'estimated',
    stopping_margin_m: Number(margin.toFixed(2)),
    stopping_ratio: Number(ratio.toFixed(3)),
    curve_advisory_speed_kmh: curveAdvisoryKmh,
    sight_advisory_speed_kmh: sightAdvisoryKmh,
    advisory_speed_kmh: advisoryKmh,
    limiting_constraint: limitingConstraint,
    reasons,
    missing_inputs: [],
    assumptions,
  };
}

export function haversineM(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371000;
  const phi1 = (lat1 * Math.PI) / 180;
  const phi2 = (lat2 * Math.PI) / 180;
  const dphi = ((lat2 - lat1) * Math.PI) / 180;
  const dlam = ((lon2 - lon1) * Math.PI) / 180;
  const a = Math.sin(dphi / 2) ** 2 + Math.cos(phi1) * Math.cos(phi2) * Math.sin(dlam / 2) ** 2;
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0, 1 - a)));
}
