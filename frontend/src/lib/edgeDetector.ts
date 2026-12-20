/**
 * Genuine client-side ML road-object detection & geometric visibility analysis
 * for static / offline-backend Browser Edge Mode.
 *
 * Uses real @tensorflow/tfjs + @tensorflow-models/coco-ssd (lite_mobilenet_v2 weights).
 * Never generates synthetic or random detections.
 */

import type * as CocoSsd from '@tensorflow-models/coco-ssd';
import type {
  AnalysisResponse,
  CameraCalibration,
  Detection,
  RoadGeometry,
  SightDistanceEstimate,
  SourceMode,
  WarningItem,
} from '../types';
import { calculateRiskClient, type LocalRiskInput } from './physics';

const ROAD_CLASS_MAP: Record<string, Detection['category']> = {
  person: 'vru',
  bicycle: 'vru',
  car: 'vehicle',
  motorcycle: 'vehicle',
  bus: 'vehicle',
  train: 'vehicle',
  truck: 'vehicle',
  'traffic light': 'signal',
  'fire hydrant': 'other_road_relevant',
  'stop sign': 'sign',
  cat: 'animal',
  dog: 'animal',
  horse: 'animal',
  sheep: 'animal',
  cow: 'animal',
  elephant: 'animal',
  bear: 'animal',
};

let modelPromise: Promise<CocoSsd.ObjectDetection> | null = null;
let loadedModel: CocoSsd.ObjectDetection | null = null;
let lastWarningMap = new Map<string, number>();

export function isEdgeModelLoaded(): boolean {
  return loadedModel !== null;
}

export async function loadEdgeModel(): Promise<CocoSsd.ObjectDetection> {
  if (loadedModel) return loadedModel;
  if (!modelPromise) {
    modelPromise = (async () => {
      const tf = await import('@tensorflow/tfjs');
      await tf.ready();
      const cocoSsd = await import('@tensorflow-models/coco-ssd');
      const model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
      loadedModel = model;
      return model;
    })().catch((err) => {
      modelPromise = null;
      throw err;
    });
  }
  return modelPromise;
}

function pinholeGroundDistance(yNorm: number, cal: CameraCalibration): number | null {
  if (cal.status === 'uncalibrated') return null;
  const vfovRad = (cal.vertical_fov_deg * Math.PI) / 180;
  const fNorm = 0.5 / Math.tan(vfovRad / 2);
  const pitchRad =
    cal.horizon_ratio !== null
      ? -Math.atan((cal.horizon_ratio - 0.5) / fNorm)
      : (cal.pitch_deg * Math.PI) / 180;
  const alpha = Math.atan((yNorm - 0.5) / fNorm);
  const depression = pitchRad + alpha;
  if (depression <= (0.8 * Math.PI) / 180) return null;
  const d = cal.camera_height_m / Math.tan(depression);
  if (d < 1 || d > 250) return null;
  return d;
}

function pointInDefaultCorridor(cx: number, by: number): boolean {
  // Trapezoid: [0.14,0.99] -> [0.39,0.56] -> [0.61,0.56] -> [0.86,0.99]
  if (by < 0.56 || by > 1.0) return false;
  const t = (by - 0.56) / (0.99 - 0.56);
  const leftX = 0.39 - t * (0.39 - 0.14);
  const rightX = 0.61 + t * (0.86 - 0.61);
  return cx >= leftX && cx <= rightX;
}

function analyzeFrameGeometryEdge(canvas: HTMLCanvasElement, cal: CameraCalibration): {
  geometry: RoadGeometry;
  sight: SightDistanceEstimate;
} {
  const sampleW = 160;
  const sampleH = 90;
  const tmp = document.createElement('canvas');
  tmp.width = sampleW;
  tmp.height = sampleH;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not acquire 2D canvas context for geometry analysis.');
  }
  ctx.drawImage(canvas, 0, 0, sampleW, sampleH);
  const { data } = ctx.getImageData(0, 0, sampleW, sampleH);

  let sumLum = 0;
  let glareCount = 0;
  const totalPx = sampleW * sampleH;
  const lowerLums: number[] = [];
  const lowerStart = Math.floor(sampleH * 0.45);
  let leftEdgeX = 0;
  let leftEdgeN = 0;
  let rightEdgeX = 0;
  let rightEdgeN = 0;

  const gray = new Float32Array(totalPx);
  for (let i = 0; i < totalPx; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = lum;
    sumLum += lum;
    if (lum >= 245) glareCount++;
    if (i >= lowerStart * sampleW) lowerLums.push(lum);
  }

  // Sobel-like horizontal gradient magnitude for edge/contrast & lane proxy
  let gradSum = 0;
  let gradN = 0;
  for (let y = lowerStart; y < sampleH - 1; y++) {
    for (let x = 1; x < sampleW - 1; x++) {
      const gx = Math.abs(gray[y * sampleW + x + 1] - gray[y * sampleW + x - 1]);
      const gy = Math.abs(gray[(y + 1) * sampleW + x] - gray[(y - 1) * sampleW + x]);
      const mag = gx + gy;
      gradSum += mag;
      gradN++;
      if (mag > 55 && y > sampleH * 0.55) {
        if (x < sampleW * 0.48) {
          leftEdgeX += x;
          leftEdgeN++;
        } else if (x > sampleW * 0.52) {
          rightEdgeX += x;
          rightEdgeN++;
        }
      }
    }
  }

  const meanLum = sumLum / totalPx;
  const glareRatio = glareCount / totalPx;
  const lowerMean = lowerLums.reduce((a, b) => a + b, 0) / Math.max(1, lowerLums.length);
  const lowerVar = lowerLums.reduce((a, b) => a + (b - lowerMean) ** 2, 0) / Math.max(1, lowerLums.length);
  const roadStd = Math.sqrt(lowerVar);
  const meanGrad = gradSum / Math.max(1, gradN);

  const contrastNorm = Math.min(1, (roadStd / 58) * 0.6 + (meanGrad / 45) * 0.4);
  const lighting: RoadGeometry['lighting_condition'] =
    meanLum < 58 ? 'night_low_light' : glareRatio > 0.14 ? 'glare' : meanLum < 95 ? 'dim' : 'daylight';
  const lumFactor = meanLum < 45 ? 0.35 : meanLum < 80 ? 0.65 : meanLum > 225 ? 0.72 : 1.0;
  const glarePenalty = Math.max(0.45, 1 - glareRatio * 2.2);
  const visIndex = Math.max(0.05, Math.min(1, contrastNorm * lumFactor * glarePenalty));
  const visStatus: RoadGeometry['visibility_status'] =
    visIndex >= 0.58 ? 'clear' : visIndex >= 0.34 ? 'reduced' : 'severely_restricted';

  const laneVis: RoadGeometry['lane_marking_visibility'] =
    leftEdgeN > 90 && rightEdgeN > 90 ? 'partial' : leftEdgeN > 40 || rightEdgeN > 40 ? 'poor' : 'unavailable';

  const geometry: RoadGeometry = {
    corridor_polygon: [
      [0.14, 0.99],
      [0.39, 0.56],
      [0.61, 0.56],
      [0.86, 0.99],
    ],
    lane_lines: [],
    lane_marking_visibility: laneVis,
    left_lane_detected: false,
    right_lane_detected: false,
    vanishing_point: null,
    curvature_direction: 'unknown',
    curvature_index: null,
    estimated_curve_radius_m: null,
    lighting_condition: lighting,
    mean_luminance: Number(meanLum.toFixed(1)),
    contrast_score: Number(contrastNorm.toFixed(3)),
    glare_ratio: Number(glareRatio.toFixed(4)),
    visibility_index: Number(visIndex.toFixed(3)),
    visibility_status: visStatus,
    epistemic_tier: 'geometric',
    notes: [
      'Browser Edge Mode uses luminance/gradient clarity proxy. Connect the Python FastAPI + OpenCV backend for full HoughP lane-line and curvature analysis.',
    ],
  };

  let sight: SightDistanceEstimate;
  if (cal.status === 'uncalibrated') {
    sight = {
      estimated_distance_m: null,
      lower_bound_m: null,
      upper_bound_m: null,
      uncertainty_m: null,
      confidence: null,
      method: 'pinhole_flat_road_plane',
      calibration_status: 'uncalibrated',
      limiting_factor: 'Camera is marked uncalibrated',
      horizon_pixel_ratio: cal.horizon_ratio,
      epistemic_tier: 'estimated',
      unavailable_reason: 'Camera calibration disabled; distance intentionally hidden to avoid fabrication.',
    };
  } else {
    const effHorizon = cal.horizon_ratio ?? 0.5;
    const sampleRow = Math.min(0.9, Math.max(effHorizon + 0.04, 0.53));
    const baseDist = pinholeGroundDistance(sampleRow, cal);
    if (baseDist === null) {
      sight = {
        estimated_distance_m: null,
        lower_bound_m: null,
        upper_bound_m: null,
        uncertainty_m: null,
        confidence: null,
        method: 'pinhole_flat_road_plane',
        calibration_status: cal.status,
        limiting_factor: 'Horizon geometry outside valid ground-plane projection',
        horizon_pixel_ratio: effHorizon,
        epistemic_tier: 'estimated',
        unavailable_reason: 'Pinhole depression angle too shallow.',
      };
    } else {
      let est = baseDist;
      let conf = cal.status === 'calibrated' ? 0.65 : 0.4;
      let limiting = 'flat-road camera geometry (edge proxy)';
      if (visStatus === 'severely_restricted') {
        est *= 0.45;
        conf *= 0.55;
        limiting = `severely restricted visibility (${lighting.replace('_', ' ')})`;
      } else if (visStatus === 'reduced') {
        est *= 0.72;
        conf *= 0.75;
        limiting = `reduced visual clarity (${lighting.replace('_', ' ')})`;
      }
      const uncFrac = (cal.status === 'calibrated' ? 0.22 : 0.38) + (visStatus !== 'clear' ? 0.12 : 0);
      est = Number(Math.max(5, Math.min(180, est)).toFixed(1));
      const unc = Number(Math.max(4, est * uncFrac).toFixed(1));
      sight = {
        estimated_distance_m: est,
        lower_bound_m: Number(Math.max(3, est - unc).toFixed(1)),
        upper_bound_m: Number(Math.min(220, est + unc).toFixed(1)),
        uncertainty_m: unc,
        confidence: Number(Math.max(0.15, Math.min(0.9, conf)).toFixed(2)),
        method: `pinhole_flat_road_edge (h=${cal.camera_height_m.toFixed(2)}m, vFOV=${cal.vertical_fov_deg.toFixed(0)}°)`,
        calibration_status: cal.status,
        limiting_factor: limiting,
        horizon_pixel_ratio: effHorizon,
        epistemic_tier: 'estimated',
        unavailable_reason: null,
      };
    }
  }

  return { geometry, sight };
}

export async function analyzeFrameEdge(
  canvas: HTMLCanvasElement,
  params: {
    sourceMode: SourceMode;
    calibration: CameraCalibration;
    confThreshold: number;
    riskParams: Omit<
      LocalRiskInput,
      | 'available_sight_distance_m'
      | 'sight_distance_uncertainty_m'
      | 'nearest_obstacle_distance_m'
      | 'nearest_obstacle_label'
      | 'nearest_obstacle_in_corridor'
      | 'nearest_obstacle_is_vru'
      | 'estimated_curve_radius_m'
      | 'visibility_status'
    >;
  },
): Promise<AnalysisResponse> {
  const t0 = performance.now();
  const model = await loadEdgeModel();

  const tDet = performance.now();
  const preds = await model.detect(canvas, 20, params.confThreshold);
  const detMs = performance.now() - tDet;

  const tGeo = performance.now();
  const { geometry, sight } = analyzeFrameGeometryEdge(canvas, params.calibration);
  const w = canvas.width || 640;
  const h = canvas.height || 360;
  const uncFrac = params.calibration.status === 'calibrated' ? 0.22 : 0.38;

  const detections: Detection[] = preds
    .filter((p) => p.class in ROAD_CLASS_MAP && p.score >= params.confThreshold)
    .map((p, idx) => {
      const [x, y, bw, bh] = p.bbox;
      const x1 = Math.max(0, Math.min(1, x / w));
      const y1 = Math.max(0, Math.min(1, y / h));
      const x2 = Math.max(0, Math.min(1, (x + bw) / w));
      const y2 = Math.max(0, Math.min(1, (y + bh) / h));
      const cx = (x1 + x2) / 2;
      const cat = ROAD_CLASS_MAP[p.class];
      const inCorr = pointInDefaultCorridor(cx, y2);
      const rawDist = cat === 'vehicle' || cat === 'vru' || cat === 'animal' ? pinholeGroundDistance(y2, params.calibration) : null;
      return {
        id: `edge-${Date.now()}-${idx}`,
        class_id: idx,
        label: p.class,
        category: cat,
        confidence: Number(p.score.toFixed(4)),
        bbox: { x1: Number(x1.toFixed(4)), y1: Number(y1.toFixed(4)), x2: Number(x2.toFixed(4)), y2: Number(y2.toFixed(4)) },
        in_road_corridor: inCorr,
        estimated_distance_m: rawDist !== null ? Number(rawDist.toFixed(1)) : null,
        distance_uncertainty_m: rawDist !== null ? Number(Math.max(2, rawDist * uncFrac).toFixed(1)) : null,
        distance_method: rawDist !== null ? 'pinhole_ground_contact_edge' : 'unavailable',
        epistemic_tier: 'detected' as const,
      };
    })
    .sort((a, b) => b.confidence - a.confidence);
  const geoMs = performance.now() - tGeo;

  const tRisk = performance.now();
  const corrObs = detections.filter((d) => d.in_road_corridor && d.estimated_distance_m !== null);
  const nearest = corrObs.length > 0 ? corrObs.reduce((a, b) => ((a.estimated_distance_m ?? 9999) <= (b.estimated_distance_m ?? 9999) ? a : b)) : null;

  const risk = calculateRiskClient({
    ...params.riskParams,
    available_sight_distance_m: sight.estimated_distance_m,
    sight_distance_uncertainty_m: sight.uncertainty_m,
    nearest_obstacle_distance_m: nearest?.estimated_distance_m ?? null,
    nearest_obstacle_label: nearest?.label ?? null,
    nearest_obstacle_in_corridor: nearest !== null,
    nearest_obstacle_is_vru: nearest ? nearest.category === 'vru' || nearest.category === 'animal' : false,
    estimated_curve_radius_m: geometry.estimated_curve_radius_m,
    visibility_status: geometry.visibility_status,
  });

  // Cooldown-gated warnings
  const now = performance.now();
  const tsIso = new Date().toISOString();
  const warnings: WarningItem[] = [];
  const pushWarn = (
    key: string,
    severity: WarningItem['severity'],
    code: string,
    message: string,
    reason: string,
    speakable: boolean,
    dist: number | null = null,
  ) => {
    const prev = lastWarningMap.get(key) ?? -99999;
    if (now - prev >= 6000) {
      lastWarningMap.set(key, now);
      warnings.push({
        id: `${code}-${Math.floor(now)}`,
        severity,
        code,
        message,
        reason,
        timestamp_iso: tsIso,
        speakable,
        estimated_distance_m: dist,
      });
    }
  };

  if (risk.risk_level === 'CRITICAL') {
    pushWarn(
      'critical',
      'critical',
      'STOPPING_EXCEEDED',
      'CRITICAL: Estimated stopping distance exceeds available visible distance.',
      risk.reasons[0] ?? 'Stopping envelope exceeded.',
      true,
      risk.conservative_available_distance_m,
    );
  } else if (risk.risk_level === 'HIGH') {
    pushWarn(
      'high',
      'warning',
      'HIGH_SPEED_RISK',
      'WARNING: Current approach speed leaves an insufficient stopping margin.',
      risk.reasons[0] ?? 'Stopping margin narrow.',
      true,
      risk.conservative_available_distance_m,
    );
  }

  const corrVru = detections.find((d) => d.in_road_corridor && (d.category === 'vru' || d.category === 'animal'));
  if (corrVru) {
    const dTxt = corrVru.estimated_distance_m ? ` (~${corrVru.estimated_distance_m.toFixed(0)} m)` : '';
    pushWarn(
      `vru_${corrVru.label}`,
      risk.risk_level === 'CRITICAL' ? 'critical' : 'warning',
      'CORRIDOR_VRU',
      `WARNING: ${corrVru.label.charAt(0).toUpperCase() + corrVru.label.slice(1)} detected in the visible road corridor${dTxt}.`,
      `COCO-SSD edge confidence ${(corrVru.confidence * 100).toFixed(0)}% (Tier A directly detected).`,
      true,
      corrVru.estimated_distance_m,
    );
  }

  if (geometry.visibility_status !== 'clear' && geometry.visibility_status !== 'unknown') {
    pushWarn(
      `vis_${geometry.visibility_status}`,
      geometry.visibility_status === 'severely_restricted' ? 'warning' : 'caution',
      'RESTRICTED_VISIBILITY',
      `CAUTION: ${geometry.visibility_status.replace('_', ' ')} road visibility detected (${geometry.lighting_condition.replace('_', ' ')}).`,
      `Contrast ${geometry.contrast_score.toFixed(2)}, luminance ${geometry.mean_luminance.toFixed(0)}/255.`,
      geometry.visibility_status === 'severely_restricted',
      sight.estimated_distance_m,
    );
  }

  if (risk.risk_level === 'INSUFFICIENT_DATA') {
    pushWarn(
      'insuff',
      'info',
      'INSUFFICIENT_DATA',
      'INSUFFICIENT DATA: Reliable speed advisory cannot be calculated.',
      risk.missing_inputs.join('; '),
      false,
    );
  }
  const riskMs = performance.now() - tRisk;
  const totalMs = performance.now() - t0;

  return {
    frame_id: `edge-${Date.now().toString(36)}`,
    timestamp_iso: tsIso,
    source_mode: params.sourceMode,
    engine: 'tfjs-coco-ssd (browser-edge)',
    model_name: 'coco-ssd lite_mobilenet_v2 (real TF.js weights)',
    model_loaded: true,
    model_error: null,
    image_width: w,
    image_height: h,
    detections,
    road_geometry: geometry,
    sight_distance: sight,
    risk,
    warnings,
    epistemic_summary: {
      directly_detected:
        detections.length > 0
          ? [`${detections.length} object(s) directly detected by TF.js COCO-SSD weights`]
          : ['No road-relevant objects detected above confidence threshold'],
      geometrically_estimated: [
        `Edge gradient lane proxy: ${geometry.lane_marking_visibility} (full HoughP requires FastAPI backend)`,
        'Default forward road corridor trapezoid',
      ],
      estimated_depth_visibility: [
        `Visual clarity proxy: ${geometry.visibility_status} (${geometry.visibility_index.toFixed(2)})`,
        `Lighting: ${geometry.lighting_condition}`,
        sight.estimated_distance_m !== null
          ? `Sight distance: ~${sight.estimated_distance_m.toFixed(0)} m ± ${sight.uncertainty_m?.toFixed(0)} m (${sight.calibration_status})`
          : `Sight distance unavailable (${sight.unavailable_reason ?? 'uncalibrated'})`,
      ],
      undeterminable: [
        'Road surface friction (μ), oil, gravel depth, and tyre/brake condition',
        'Hazards occluded behind curves, crests, vegetation, or lead vehicles',
        'Road curvature & lane boundaries (connect FastAPI + OpenCV backend for HoughP)',
        'Potholes and road-surface defects (requires specialized trained model)',
      ],
    },
    latency: {
      decode_ms: 0,
      detection_ms: Number(detMs.toFixed(2)),
      geometry_ms: Number(geoMs.toFixed(2)),
      risk_ms: Number(riskMs.toFixed(2)),
      total_ms: Number(totalMs.toFixed(2)),
    },
    disclaimer:
      'Research prototype only — not a certified ADAS/AEB system. Cannot detect hazards hidden around blind curves or guarantee accident prevention.',
  };
}
