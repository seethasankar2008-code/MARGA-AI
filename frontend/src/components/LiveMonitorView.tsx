import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  FileVideo,
  Flag,
  MapPin,
  RefreshCw,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
  Cpu,
  AlertTriangle,
} from 'lucide-react';
import type {
  AnalysisResponse,
  BackendHealth,
  CameraCalibration,
  GpsState,
  InferenceMode,
  RiskConfig,
  SourceMode,
  WarningItem,
} from '../types';
import { analyzeFrameEdge, loadEdgeModel } from '../lib/edgeDetector';
import { analyzeImageFile, calculateRiskApi, getBackendWsUrl } from '../lib/api';
import { calculateRiskClient } from '../lib/physics';
import { playAlertBeep, speakWarning, stopSpeech } from '../lib/audio';
import { RiskBadge } from './RiskBadge';

interface LiveMonitorViewProps {
  sourceMode: SourceMode;
  onChangeSourceMode: (mode: SourceMode) => void;
  inferenceMode: InferenceMode;
  onChangeInferenceMode: (mode: InferenceMode) => void;
  backendHealth: BackendHealth | null;
  calibration: CameraCalibration;
  riskConfig: RiskConfig;
  onChangeConfThreshold: (value: number) => void;
  onChangeManualTestSpeed: (value: number | null) => void;
  gps: GpsState;
  onStartGps: () => void;
  onStopGps: () => void;
  muted: boolean;
  onToggleMute: () => void;
  latestAnalysis: AnalysisResponse | null;
  onAnalysisUpdate: (res: AnalysisResponse) => void;
  warningHistory: WarningItem[];
  onPushWarnings: (items: WarningItem[]) => void;
  onOpenLogHazard: () => void;
  registerCaptureFn: (fn: () => string | null) => void;
  nearbyHazardsCount: number;
}

const CATEGORY_COLORS: Record<string, string> = {
  vru: '#ef4444',
  animal: '#f97316',
  vehicle: '#2563eb',
  sign: '#6d5bd0',
  signal: '#0891b2',
  other_road_relevant: '#475569',
};

export function LiveMonitorView({
  sourceMode,
  onChangeSourceMode,
  inferenceMode,
  onChangeInferenceMode,
  backendHealth,
  calibration,
  riskConfig,
  onChangeConfThreshold,
  onChangeManualTestSpeed,
  gps,
  onStartGps,
  onStopGps,
  muted,
  onToggleMute,
  latestAnalysis,
  onAnalysisUpdate,
  warningHistory,
  onPushWarnings,
  onOpenLogHazard,
  registerCaptureFn,
  nearbyHazardsCount,
}: LiveMonitorViewProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement>(document.createElement('canvas'));
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const loopTimerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const inFlightSinceRef = useRef<number>(0);
  const reconnectTimerRef = useRef<number | null>(null);
  const recordedObjectUrlRef = useRef<string | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [recordedFileName, setRecordedFileName] = useState<string | null>(null);
  const [testImageUrl, setTestImageUrl] = useState<string | null>(null);
  const [testImageLoading, setTestImageLoading] = useState(false);
  const [videoPlaying, setVideoPlaying] = useState(false);
  const [edgeStatus, setEdgeStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [edgeError, setEdgeError] = useState<string | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [wsError, setWsError] = useState<string | null>(null);
  const [wsReconnectTick, setWsReconnectTick] = useState(0);
  const [nightguardDismissedUntil, setNightguardDismissedUntil] = useState(0);

  // Refs for latest state inside inference loop
  const stateRef = useRef({
    sourceMode,
    inferenceMode,
    calibration,
    riskConfig,
    gps,
    muted,
  });
  stateRef.current = { sourceMode, inferenceMode, calibration, riskConfig, gps, muted };

  const captureSnapshotDataUrl = useCallback((): string | null => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth === 0) return null;
    const c = document.createElement('canvas');
    const maxW = 480;
    const scale = Math.min(1, maxW / video.videoWidth);
    c.width = Math.round(video.videoWidth * scale);
    c.height = Math.round(video.videoHeight * scale);
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.65);
  }, []);

  useEffect(() => {
    registerCaptureFn(captureSnapshotDataUrl);
  }, [registerCaptureFn, captureSnapshotDataUrl]);

  const drawOverlay = useCallback((analysis: AnalysisResponse | null) => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const rect = video.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, Math.round(rect.width * dpr));
    const ch = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);
    if (!analysis) return;

    // Account for `object-fit: contain` letterboxing so bounding boxes stay pixel-accurate
    // on mobile portrait, desktop landscape, and wide dashcam aspect ratios (e.g. KITTI).
    const srcW = video.videoWidth || analysis.image_width || 16;
    const srcH = video.videoHeight || analysis.image_height || 9;
    const srcRatio = srcW / srcH;
    const boxRatio = cw / ch;
    let drawW = cw;
    let drawH = ch;
    let offsetX = 0;
    let offsetY = 0;
    if (srcRatio > boxRatio) {
      drawH = cw / srcRatio;
      offsetY = (ch - drawH) / 2;
    } else {
      drawW = ch * srcRatio;
      offsetX = (cw - drawW) / 2;
    }
    const mapX = (nx: number) => offsetX + nx * drawW;
    const mapY = (ny: number) => offsetY + ny * drawH;

    // 1. Corridor polygon (Tier B geometric — hidden on non-road/invalid scenes)
    const sceneInvalid = analysis.road_geometry.road_scene_status === 'non_road_or_invalid';
    const poly = sceneInvalid ? [] : analysis.road_geometry.corridor_polygon;
    if (poly.length >= 3) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(mapX(poly[0][0]), mapY(poly[0][1]));
      for (let i = 1; i < poly.length; i++) {
        ctx.lineTo(mapX(poly[i][0]), mapY(poly[i][1]));
      }
      ctx.closePath();
      ctx.fillStyle =
        analysis.risk.risk_level === 'CRITICAL'
          ? 'rgba(220, 38, 38, 0.18)'
          : analysis.risk.risk_level === 'HIGH'
            ? 'rgba(234, 88, 12, 0.16)'
            : 'rgba(109, 91, 208, 0.14)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.72)';
      ctx.lineWidth = 2 * dpr;
      ctx.setLineDash([6 * dpr, 4 * dpr]);
      ctx.stroke();
      ctx.restore();
    }

    // 2. Detected lane line segments (OpenCV HoughP)
    if (analysis.road_geometry.lane_lines.length > 0) {
      ctx.save();
      ctx.lineWidth = 2 * dpr;
      for (const ln of analysis.road_geometry.lane_lines) {
        ctx.strokeStyle = ln.side === 'left' ? 'rgba(56, 189, 248, 0.85)' : 'rgba(96, 165, 250, 0.85)';
        ctx.beginPath();
        ctx.moveTo(mapX(ln.x1), mapY(ln.y1));
        ctx.lineTo(mapX(ln.x2), mapY(ln.y2));
        ctx.stroke();
      }
      ctx.restore();
    }

    // 3. Horizon / vanishing point marker
    if (analysis.road_geometry.vanishing_point) {
      const [vx, vy] = analysis.road_geometry.vanishing_point;
      ctx.save();
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)';
      ctx.fillStyle = 'rgba(250, 204, 21, 0.9)';
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      ctx.arc(mapX(vx), mapY(vy), 5 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(offsetX, mapY(vy));
      ctx.lineTo(offsetX + drawW, mapY(vy));
      ctx.setLineDash([4 * dpr, 6 * dpr]);
      ctx.stroke();
      ctx.restore();
    }

    // 4. Detection bounding boxes (Tier A directly detected)
    ctx.save();
    ctx.font = `600 ${Math.round(12 * dpr)}px Inter, sans-serif`;
    for (const det of analysis.detections) {
      const x = mapX(det.bbox.x1);
      const y = mapY(det.bbox.y1);
      const bw = (det.bbox.x2 - det.bbox.x1) * drawW;
      const bh = (det.bbox.y2 - det.bbox.y1) * drawH;
      const col = CATEGORY_COLORS[det.category] ?? '#2563eb';

      ctx.strokeStyle = col;
      ctx.lineWidth = (det.in_road_corridor ? 3 : 2) * dpr;
      ctx.strokeRect(x, y, bw, bh);

      const distLabel = det.estimated_distance_m != null ? ` ~${det.estimated_distance_m.toFixed(0)}m` : '';
      const trackTag = det.track_id != null ? `#${det.track_id} ` : '';
      const ttcTag = det.ttc_s != null ? ` TTC ${det.ttc_s.toFixed(1)}s` : '';
      const text = `${trackTag}${det.label} ${(det.confidence * 100).toFixed(0)}%${distLabel}${ttcTag}`;
      const metrics = ctx.measureText(text);
      const padX = 6 * dpr;
      const labelH = 19 * dpr;
      const labelY = Math.max(offsetY, y - labelH);

      ctx.fillStyle = col;
      ctx.fillRect(x, labelY, metrics.width + padX * 2, labelH);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, x + padX, labelY + 13.5 * dpr);
    }
    ctx.restore();

    // 5. NIGHTGUARD oncoming glare candidate regions (only active in night/low-light context)
    if (analysis.nightguard?.active && analysis.nightguard.regions.length > 0) {
      ctx.save();
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.lineWidth = 2 * dpr;
      ctx.font = `600 ${Math.round(10 * dpr)}px Inter, sans-serif`;
      for (const reg of analysis.nightguard.regions) {
        const gx = mapX(reg.bbox.x1);
        const gy = mapY(reg.bbox.y1);
        const gw = Math.max(8 * dpr, (reg.bbox.x2 - reg.bbox.x1) * drawW);
        const gh = Math.max(8 * dpr, (reg.bbox.y2 - reg.bbox.y1) * drawH);
        const col = reg.glare_score >= 65 ? '#f97316' : '#facc15';
        ctx.strokeStyle = col;
        ctx.strokeRect(gx, gy, gw, gh);
        ctx.fillStyle = col;
        ctx.fillText(`GLARE ${reg.glare_score.toFixed(0)}`, gx, Math.max(offsetY + 11 * dpr, gy - 4 * dpr));
      }
      ctx.restore();
    }
  }, []);

  useEffect(() => {
    drawOverlay(latestAnalysis);
  }, [latestAnalysis, drawOverlay]);

  // Keep static uploaded test image / paused frame risk synced with backend /api/risk/calculate
  // whenever the user changes manual test speed or GPS speed updates.
  const activeRiskSpeed = gps.speed_kmh ?? riskConfig.manual_test_speed_kmh;
  const activeRiskSource: 'gps' | 'gps_derived' | 'manual_test' | 'unavailable' =
    gps.speed_kmh !== null
      ? gps.speed_source
      : riskConfig.manual_test_speed_kmh !== null
        ? 'manual_test'
        : 'unavailable';

  useEffect(() => {
    // Recalculate risk reactively whenever speed or risk assumptions change on any
    // static/paused frame (uploaded test image, paused video, or stopped live frame).
    if (!latestAnalysis) return;
    const isStreaming = sourceMode === 'live' ? cameraActive : videoPlaying;
    if (isStreaming && !testImageUrl) return;

    const r = latestAnalysis.risk;
    const a = r.assumptions;
    const speedSame =
      (r.vehicle_speed_kmh ?? null) === (activeRiskSpeed ?? null) &&
      r.speed_source === activeRiskSource;
    const assumptionsSame =
      a.surface_condition === riskConfig.surface_condition &&
      a.reaction_time_s === riskConfig.reaction_time_s &&
      a.brake_efficiency === riskConfig.brake_efficiency &&
      a.safety_factor === riskConfig.safety_factor &&
      a.lateral_accel_limit_mps2 === riskConfig.lateral_accel_limit_mps2;
    if (speedSame && assumptionsSame) return;

    const corrObs = latestAnalysis.detections.filter((d) => d.in_road_corridor && d.estimated_distance_m !== null);
    const nearest =
      corrObs.length > 0
        ? corrObs.reduce((acc, cur) =>
            (acc.estimated_distance_m ?? 9999) <= (cur.estimated_distance_m ?? 9999) ? acc : cur,
          )
        : null;
    const payload = {
      vehicle_speed_kmh: activeRiskSpeed,
      speed_source: activeRiskSource,
      available_sight_distance_m: latestAnalysis.sight_distance.estimated_distance_m,
      sight_distance_uncertainty_m: latestAnalysis.sight_distance.uncertainty_m,
      nearest_obstacle_distance_m: nearest?.estimated_distance_m ?? null,
      nearest_obstacle_label: nearest?.label ?? null,
      nearest_obstacle_in_corridor: nearest !== null,
      nearest_obstacle_is_vru: nearest ? nearest.category === 'vru' || nearest.category === 'animal' : false,
      estimated_curve_radius_m: latestAnalysis.road_geometry.estimated_curve_radius_m,
      posted_speed_limit_kmh: riskConfig.posted_speed_limit_kmh,
      reaction_time_s: riskConfig.reaction_time_s,
      surface_condition: riskConfig.surface_condition,
      brake_efficiency: riskConfig.brake_efficiency,
      lateral_accel_limit_mps2: riskConfig.lateral_accel_limit_mps2,
      safety_factor: riskConfig.safety_factor,
      visibility_status: latestAnalysis.road_geometry.visibility_status,
    };

    if (inferenceMode === 'browser_edge' || !backendHealth) {
      const updatedRisk = calculateRiskClient(payload);
      onAnalysisUpdate({ ...latestAnalysis, risk: updatedRisk });
      return;
    }

    let cancelled = false;
    void calculateRiskApi(payload)
      .then((updatedRisk) => {
        if (!cancelled) {
          onAnalysisUpdate({ ...latestAnalysis, risk: updatedRisk });
        }
      })
      .catch(() => {
        // leave existing honest risk state intact if request fails
      });
    return () => {
      cancelled = true;
    };
  }, [
    activeRiskSpeed,
    activeRiskSource,
    sourceMode,
    cameraActive,
    videoPlaying,
    testImageUrl,
    inferenceMode,
    backendHealth,
    latestAnalysis,
    riskConfig,
    onAnalysisUpdate,
  ]);

  const handleAnalysisResult = useCallback(
    (res: AnalysisResponse) => {
      onAnalysisUpdate(res);
      if (res.warnings.length > 0) {
        onPushWarnings(res.warnings);
        const top = res.warnings.find((w) => w.severity === 'critical' || w.severity === 'warning');
        if (top) {
          if (!stateRef.current.muted && (top.severity === 'critical' || top.severity === 'warning')) {
            playAlertBeep(top.severity, stateRef.current.muted);
          }
          if (top.speakable) {
            speakWarning(top.code, top.message, stateRef.current.muted);
          }
        }
      }
    },
    [onAnalysisUpdate, onPushWarnings],
  );

  // Stop camera stream cleanly
  const stopCamera = useCallback(() => {
    if (loopTimerRef.current !== null) {
      window.clearInterval(loopTimerRef.current);
      loopTimerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    const video = videoRef.current;
    if (video && stateRef.current.sourceMode === 'live') {
      video.srcObject = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
      setWsConnected(false);
    }
    inFlightRef.current = false;
    setCameraActive(false);
    stopSpeech();
  }, []);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      setDevices(list.filter((d) => d.kind === 'videoinput'));
    } catch {
      // ignore
    }
  }, []);

  const startCamera = useCallback(
    async (overrideDeviceId?: string, overrideFacing?: 'environment' | 'user') => {
      setCameraError(null);
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraError(
          'Camera API unavailable in this browser context. Live camera requires HTTPS or localhost.',
        );
        return;
      }

      stopCamera();
      const targetDevice = overrideDeviceId ?? selectedDeviceId;
      const targetFacing = overrideFacing ?? facingMode;

      const constraints: MediaStreamConstraints = {
        audio: false,
        video: targetDevice
          ? { deviceId: { exact: targetDevice }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: { ideal: targetFacing }, width: { ideal: 1280 }, height: { ideal: 720 } },
      };

      try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        streamRef.current = stream;
        const video = videoRef.current;
        if (video) {
          video.srcObject = stream;
          await video.play();
        }
        setCameraActive(true);
        await refreshDevices();
      } catch (err) {
        const domErr = err as DOMException;
        if (domErr?.name === 'NotAllowedError' || domErr?.name === 'PermissionDeniedError') {
          setCameraError(
            'Camera permission was denied. Allow camera access in your browser site settings, or switch explicitly to Recorded Video Test Mode.',
          );
        } else if (domErr?.name === 'NotFoundError' || domErr?.name === 'DevicesNotFoundError') {
          setCameraError(
            'No camera device was found on this system. You may upload a road video in Recorded Video Test Mode.',
          );
        } else if (domErr?.name === 'NotReadableError') {
          setCameraError('Camera is currently in use by another application.');
        } else {
          setCameraError(`Unable to start camera: ${domErr?.message || 'Unknown error'}`);
        }
        setCameraActive(false);
      }
    },
    [facingMode, refreshDevices, selectedDeviceId, stopCamera],
  );

  // WebSocket setup for backend_yolo mode with explicit error reporting & reconnect
  useEffect(() => {
    const active = sourceMode === 'live' ? cameraActive : videoPlaying;
    if (!active || inferenceMode !== 'backend_yolo') {
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      setWsConnected(false);
      setWsError(null);
      inFlightRef.current = false;
      return;
    }

    let disposed = false;
    const wsUrl = getBackendWsUrl();
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      if (disposed) return;
      setWsConnected(true);
      setWsError(null);
      inFlightRef.current = false;
    };
    ws.onclose = (evt) => {
      if (disposed) return;
      setWsConnected(false);
      inFlightRef.current = false;
      if (evt.code !== 1000) {
        setWsError(
          `Detection WebSocket disconnected (code ${evt.code}). Retrying connection to ${wsUrl}… Ensure the FastAPI backend is running and reachable (cloud free-tier instances may take 30–60 s to wake).`,
        );
        reconnectTimerRef.current = window.setTimeout(() => {
          if (!disposed) setWsReconnectTick((t) => t + 1);
        }, 2500);
      }
    };
    ws.onerror = () => {
      if (disposed) return;
      setWsConnected(false);
      inFlightRef.current = false;
      setWsError(
        `Cannot connect to real-time YOLO backend at ${wsUrl}. Verify FastAPI is running or switch to In-Browser TF.js COCO-SSD.`,
      );
    };
    ws.onmessage = (evt) => {
      inFlightRef.current = false;
      try {
        const parsed = JSON.parse(evt.data);
        if (parsed?.error) {
          setWsError(`Backend inference error: ${String(parsed.error)}`);
          return;
        }
        if (parsed) {
          setWsError(null);
          handleAnalysisResult(parsed as AnalysisResponse);
        }
      } catch {
        setWsError('Received malformed analysis payload from backend WebSocket.');
      }
    };

    return () => {
      disposed = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      ws.close(1000, 'client cleanup');
      wsRef.current = null;
      setWsConnected(false);
      inFlightRef.current = false;
    };
  }, [cameraActive, videoPlaying, inferenceMode, sourceMode, wsReconnectTick, handleAnalysisResult]);

  // Preload edge model if browser_edge is active
  useEffect(() => {
    if (inferenceMode !== 'browser_edge') return;
    let cancelled = false;
    if (edgeStatus === 'idle') {
      setEdgeStatus('loading');
      setEdgeError(null);
      loadEdgeModel()
        .then(() => {
          if (!cancelled) setEdgeStatus('ready');
        })
        .catch((err) => {
          if (!cancelled) {
            setEdgeStatus('error');
            setEdgeError(err instanceof Error ? err.message : 'Failed to load TF.js COCO-SSD model weights.');
          }
        });
    }
    return () => {
      cancelled = true;
    };
  }, [inferenceMode, edgeStatus]);

  // Real-time inference loop
  useEffect(() => {
    const active = sourceMode === 'live' ? cameraActive : videoPlaying;
    if (!active) return;

    const intervalMs = inferenceMode === 'backend_yolo' ? 220 : 320;
    const id = window.setInterval(async () => {
      const video = videoRef.current;
      if (!video || video.readyState < 2 || video.videoWidth === 0) return;
      if (inFlightRef.current) {
        // Safety release so a stalled frame can never freeze detection permanently
        if (performance.now() - inFlightSinceRef.current > 8000) {
          inFlightRef.current = false;
        } else {
          return;
        }
      }

      const cap = captureCanvasRef.current;
      const targetW = 640;
      const scale = Math.min(1, targetW / video.videoWidth);
      cap.width = Math.max(160, Math.round(video.videoWidth * scale));
      cap.height = Math.max(90, Math.round(video.videoHeight * scale));
      const ctx = cap.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, cap.width, cap.height);

      const st = stateRef.current;
      const activeSpeedKmh = st.gps.speed_kmh ?? st.riskConfig.manual_test_speed_kmh;
      const activeSpeedSource =
        st.gps.speed_kmh !== null
          ? st.gps.speed_source
          : st.riskConfig.manual_test_speed_kmh !== null
            ? 'manual_test'
            : 'unavailable';

      if (st.inferenceMode === 'backend_yolo') {
        const ws = wsRef.current;
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        inFlightRef.current = true;
        inFlightSinceRef.current = performance.now();
        const imgB64 = cap.toDataURL('image/jpeg', 0.72);
        try {
          ws.send(
            JSON.stringify({
              image_base64: imgB64,
              source_mode: st.sourceMode,
              calibration: st.calibration,
              vehicle_speed_kmh: activeSpeedKmh,
              speed_source: activeSpeedSource,
              posted_speed_limit_kmh: st.riskConfig.posted_speed_limit_kmh,
              reaction_time_s: st.riskConfig.reaction_time_s,
              surface_condition: st.riskConfig.surface_condition,
              brake_efficiency: st.riskConfig.brake_efficiency,
              lateral_accel_limit_mps2: st.riskConfig.lateral_accel_limit_mps2,
              safety_factor: st.riskConfig.safety_factor,
              conf_threshold: st.riskConfig.conf_threshold,
              gps_lat: st.gps.location_valid ? st.gps.latitude : null,
              gps_lon: st.gps.location_valid ? st.gps.longitude : null,
            }),
          );
        } catch (err) {
          inFlightRef.current = false;
          setWsError(err instanceof Error ? `Failed to stream camera frame: ${err.message}` : 'Failed to send frame.');
        }
      } else {
        inFlightRef.current = true;
        inFlightSinceRef.current = performance.now();
        try {
          const res = await analyzeFrameEdge(cap, {
            sourceMode: st.sourceMode,
            calibration: st.calibration,
            confThreshold: st.riskConfig.conf_threshold,
            riskParams: {
              vehicle_speed_kmh: activeSpeedKmh,
              speed_source: activeSpeedSource,
              posted_speed_limit_kmh: st.riskConfig.posted_speed_limit_kmh,
              reaction_time_s: st.riskConfig.reaction_time_s,
              surface_condition: st.riskConfig.surface_condition,
              brake_efficiency: st.riskConfig.brake_efficiency,
              lateral_accel_limit_mps2: st.riskConfig.lateral_accel_limit_mps2,
              safety_factor: st.riskConfig.safety_factor,
            },
          });
          handleAnalysisResult(res);
        } catch (err) {
          setEdgeStatus('error');
          setEdgeError(err instanceof Error ? err.message : 'Browser edge inference error.');
        } finally {
          inFlightRef.current = false;
        }
      }
    }, intervalMs);

    loopTimerRef.current = id;
    return () => {
      window.clearInterval(id);
      loopTimerRef.current = null;
    };
  }, [cameraActive, videoPlaying, inferenceMode, sourceMode, handleAnalysisResult]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopCamera();
      if (recordedObjectUrlRef.current) {
        URL.revokeObjectURL(recordedObjectUrlRef.current);
      }
    };
  }, [stopCamera]);

  const handleUploadRecordedVideo = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopCamera();
    if (recordedObjectUrlRef.current) {
      URL.revokeObjectURL(recordedObjectUrlRef.current);
    }
    const url = URL.createObjectURL(file);
    recordedObjectUrlRef.current = url;
    setRecordedFileName(file.name);
    onChangeSourceMode('recorded_video');

    if (file.type.startsWith('image/')) {
      setVideoPlaying(false);
      const video = videoRef.current;
      if (video) {
        video.pause();
        video.srcObject = null;
        video.removeAttribute('src');
        video.load();
      }
      setTestImageUrl(url);
      setTestImageLoading(true);
      setWsError(null);
      const st = stateRef.current;
      const activeSpeedKmh = st.gps.speed_kmh ?? st.riskConfig.manual_test_speed_kmh;
      const activeSpeedSource =
        st.gps.speed_kmh !== null
          ? st.gps.speed_source
          : st.riskConfig.manual_test_speed_kmh !== null
            ? 'manual_test'
            : 'unavailable';
      void analyzeImageFile(file, {
        source_mode: 'recorded_video',
        calibration: st.calibration,
        vehicle_speed_kmh: activeSpeedKmh,
        speed_source: activeSpeedSource,
        posted_speed_limit_kmh: st.riskConfig.posted_speed_limit_kmh,
        reaction_time_s: st.riskConfig.reaction_time_s,
        surface_condition: st.riskConfig.surface_condition,
        brake_efficiency: st.riskConfig.brake_efficiency,
        lateral_accel_limit_mps2: st.riskConfig.lateral_accel_limit_mps2,
        safety_factor: st.riskConfig.safety_factor,
        conf_threshold: st.riskConfig.conf_threshold,
        gps_lat: st.gps.location_valid ? st.gps.latitude : null,
        gps_lon: st.gps.location_valid ? st.gps.longitude : null,
      })
        .then((res) => {
          handleAnalysisResult(res);
        })
        .catch((err) => {
          setWsError(
            err instanceof Error
              ? `Image analysis failed: ${err.message}`
              : 'Failed to analyze uploaded road image.',
          );
        })
        .finally(() => {
          setTestImageLoading(false);
        });
      return;
    }

    setTestImageUrl(null);
    const video = videoRef.current;
    if (video) {
      video.srcObject = null;
      video.src = url;
      video.loop = true;
      void video.play().catch(() => {});
    }
  };

  const switchMode = (next: SourceMode) => {
    if (next === sourceMode) return;
    stopCamera();
    setVideoPlaying(false);
    setTestImageUrl(null);
    setTestImageLoading(false);
    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
      video.removeAttribute('src');
      video.load();
    }
    setRecordedFileName(null);
    onChangeSourceMode(next);
  };

  const activeSpeedKmh = gps.speed_kmh ?? riskConfig.manual_test_speed_kmh;
  const speedTag =
    gps.speed_kmh !== null
      ? gps.speed_source === 'gps'
        ? `Live GPS (${gps.speed_confidence})`
        : `Derived GPS (${gps.speed_confidence})`
      : riskConfig.manual_test_speed_kmh !== null
        ? 'MANUAL TEST INPUT'
        : 'Vehicle speed unavailable';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.05rem' }}>
      <div className="section-header">
        <div>
          <h2>Live Road-Scene Monitoring</h2>
          <p>
            Real camera frames processed by genuine ML object detection, geometric visibility analysis, and SI physics stopping-risk evaluation.
          </p>
        </div>
        <div className="mode-switch" role="group" aria-label="Input source mode">
          <button type="button" aria-pressed={sourceMode === 'live'} onClick={() => switchMode('live')}>
            LIVE MODE
          </button>
          <button
            type="button"
            aria-pressed={sourceMode === 'recorded_video'}
            onClick={() => switchMode('recorded_video')}
          >
            RECORDED VIDEO TEST
          </button>
        </div>
      </div>

      {/* Advance nearby hazard banner */}
      {nearbyHazardsCount > 0 && (
        <div className="banner banner-warning" role="alert">
          <AlertTriangle size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            <strong>Advance Hazard Warning:</strong> {nearbyHazardsCount} previously recorded road hazard(s) within 300 m of your live GPS position. Open Hazard Map for details.
          </span>
        </div>
      )}

      {/* NIGHTGUARD oncoming glare driver alert (shown only during active moderate/severe night glare) */}
      {latestAnalysis?.nightguard?.active &&
        (latestAnalysis.nightguard.severity === 'moderate' || latestAnalysis.nightguard.severity === 'severe') &&
        Date.now() >= nightguardDismissedUntil && (
          <div
            className={`banner ${latestAnalysis.nightguard.severity === 'severe' ? 'banner-warning' : 'banner-caution'}`}
            role="alert"
            style={{ justifyContent: 'space-between', alignItems: 'center' }}
          >
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.6rem' }}>
              <AlertTriangle size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>
                  NIGHTGUARD — {latestAnalysis.nightguard.severity.toUpperCase()} Headlight Glare ({latestAnalysis.nightguard.glare_score.toFixed(0)}/100)
                </strong>
                {latestAnalysis.nightguard.headlight_pairs_detected > 0
                  ? ` · ${latestAnalysis.nightguard.headlight_pairs_detected} paired headlight(s)`
                  : ''}
                <div style={{ fontSize: '0.8rem', marginTop: '0.15rem' }}>
                  {latestAnalysis.nightguard.driver_recommendation}
                </div>
                <div style={{ fontSize: '0.72rem', opacity: 0.85, marginTop: '0.1rem' }}>
                  Informs ego driver only — cannot control oncoming vehicles&apos; headlights.
                </div>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                stopSpeech();
                setNightguardDismissedUntil(Date.now() + 20000);
              }}
            >
              Acknowledge
            </button>
          </div>
        )}

      <div className="monitor-grid">
        {/* Left: Live Camera / Video Stage */}
        <section className="card" style={{ padding: '0.85rem' }}>
          <div className="viewport-stage">
            <span className="viewport-mode-tag">
              <span className={sourceMode === 'live' ? 'dot-live' : 'dot-recorded'} aria-hidden="true" />
              {sourceMode === 'live' ? 'LIVE CAMERA' : `TEST VIDEO${recordedFileName ? `: ${recordedFileName}` : ''}`}
            </span>

            {sourceMode === 'recorded_video' && testImageUrl && (
              <img
                src={testImageUrl}
                alt={recordedFileName ? `Uploaded test frame: ${recordedFileName}` : 'Uploaded test frame'}
                className="viewport-media"
                onLoad={() => drawOverlay(latestAnalysis)}
              />
            )}
            <video
              ref={videoRef}
              className="viewport-media"
              style={{ display: sourceMode === 'recorded_video' && testImageUrl ? 'none' : undefined }}
              playsInline
              muted
              controls={sourceMode === 'recorded_video' && !!recordedFileName && !testImageUrl}
              onPlay={() => {
                if (sourceMode === 'recorded_video') setVideoPlaying(true);
              }}
              onPause={() => {
                if (sourceMode === 'recorded_video') setVideoPlaying(false);
              }}
            />
            <canvas ref={overlayRef} className="viewport-overlay" aria-hidden="true" />

            {sourceMode === 'live' && !cameraActive && (
              <div className="viewport-empty">
                <Camera size={38} aria-hidden="true" style={{ margin: '0 auto', color: '#a5b4fc' }} />
                <h3>Camera preview inactive</h3>
                <p>
                  Click <strong>Start Camera</strong> to request real browser camera permission via{' '}
                  <code className="mono">getUserMedia()</code>. MARGA AI never substitutes sample footage as live video.
                </p>
                {cameraError && (
                  <div className="banner banner-critical" role="alert" style={{ textAlign: 'start', maxWidth: '48ch', margin: '0.35rem auto 0' }}>
                    {cameraError}
                  </div>
                )}
              </div>
            )}

            {sourceMode === 'recorded_video' && !recordedFileName && (
              <div className="viewport-empty">
                <FileVideo size={38} aria-hidden="true" style={{ margin: '0 auto', color: '#c4b5fd' }} />
                <h3>Recorded Video Test Mode</h3>
                <p>
                  Upload your own road video (MP4/WebM) to run the exact same AI inference pipeline. Testing footage is strictly separated from Live Mode.
                </p>
              </div>
            )}
          </div>

          {/* Controls Toolbar */}
          <div className="controls-bar">
            {sourceMode === 'live' ? (
              <>
                {!cameraActive ? (
                  <button type="button" className="btn btn-primary" onClick={() => void startCamera()}>
                    <Camera size={16} aria-hidden="true" /> Start Camera
                  </button>
                ) : (
                  <button type="button" className="btn btn-danger" onClick={stopCamera}>
                    <CameraOff size={16} aria-hidden="true" /> Stop Camera
                  </button>
                )}

                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    const next = facingMode === 'environment' ? 'user' : 'environment';
                    setFacingMode(next);
                    setSelectedDeviceId('');
                    if (cameraActive) void startCamera('', next);
                  }}
                  title="Switch between front and rear cameras"
                >
                  <RefreshCw size={15} aria-hidden="true" />
                  {facingMode === 'environment' ? 'Rear' : 'Front'}
                </button>

                {devices.length > 1 && (
                  <select
                    className="select"
                    aria-label="Select camera device"
                    style={{ inlineSize: 'auto', maxInlineSize: '210px' }}
                    value={selectedDeviceId}
                    onChange={(e) => {
                      const val = e.target.value;
                      setSelectedDeviceId(val);
                      if (cameraActive) void startCamera(val);
                    }}
                  >
                    <option value="">Auto ({facingMode})</option>
                    {devices.map((d, idx) => (
                      <option key={d.deviceId || idx} value={d.deviceId}>
                        {d.label || `Camera ${idx + 1}`}
                      </option>
                    ))}
                  </select>
                )}
              </>
            ) : (
              <label className="btn btn-lavender" style={{ cursor: 'pointer' }}>
                <FileVideo size={16} aria-hidden="true" />
                <span>
                  {testImageLoading
                    ? 'Analyzing…'
                    : recordedFileName
                      ? 'Replace Video / Image'
                      : 'Upload Video or Image'}
                </span>
                <input
                  type="file"
                  accept="video/*,image/*"
                  onChange={handleUploadRecordedVideo}
                  className="visually-hidden"
                />
              </label>
            )}

            <button
              type="button"
              className="btn"
              onClick={gps.status === 'active' || gps.status === 'searching' ? onStopGps : onStartGps}
              aria-pressed={gps.status === 'active' || gps.status === 'searching'}
            >
              <MapPin size={15} aria-hidden="true" />
              {gps.status === 'active' || gps.status === 'searching' ? 'Stop GPS' : 'Start GPS'}
            </button>

            <button
              type="button"
              className="btn"
              onClick={onToggleMute}
              aria-pressed={muted}
              aria-label={muted ? 'Unmute audio alerts' : 'Mute audio alerts'}
            >
              {muted ? <VolumeX size={15} aria-hidden="true" /> : <Volume2 size={15} aria-hidden="true" />}
              {muted ? 'Muted' : 'Audio On'}
            </button>

            <button
              type="button"
              className="btn"
              style={{ marginInlineStart: 'auto' }}
              onClick={onOpenLogHazard}
            >
              <Flag size={15} aria-hidden="true" /> Log Hazard
            </button>
          </div>

          {/* Engine Selector & Confidence */}
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              gap: '0.6rem 1rem',
              marginTop: '0.75rem',
              paddingTop: '0.75rem',
              borderTop: '1px solid var(--border-subtle)',
              fontSize: '0.8rem',
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem', color: 'var(--ink-secondary)', fontWeight: 600 }}>
              <Cpu size={14} aria-hidden="true" /> Inference Engine:
            </span>
            <select
              className="select"
              aria-label="Inference engine selection"
              style={{ inlineSize: 'auto', minBlockSize: 32, fontSize: '0.8rem' }}
              value={inferenceMode}
              onChange={(e) => onChangeInferenceMode(e.target.value as InferenceMode)}
            >
              <option value="backend_yolo">FastAPI + YOLOX-S ONNX + OpenCV (Apache-2.0, full geometry)</option>
              <option value="browser_edge">In-Browser TF.js COCO-SSD (real weights, static fallback)</option>
            </select>

            {inferenceMode === 'backend_yolo' ? (
              <span className={`badge ${wsConnected || backendHealth ? 'badge-blue' : ''}`}>
                {wsConnected ? <Wifi size={12} aria-hidden="true" /> : <WifiOff size={12} aria-hidden="true" />}
                {wsConnected
                  ? `WS live (${backendHealth?.engine ?? 'yolo'})`
                  : backendHealth
                    ? `Backend ready (${backendHealth.model_name}${backendHealth.model_license ? ` · ${backendHealth.model_license}` : ''})`
                    : 'Backend offline — switch to Browser Edge'}
              </span>
            ) : (
              <span className="badge badge-lavender">
                {edgeStatus === 'loading'
                  ? 'Loading TF.js model weights…'
                  : edgeStatus === 'ready'
                    ? 'TF.js COCO-SSD ready'
                    : edgeStatus === 'error'
                      ? 'Edge model load failed'
                      : 'Loads on demand'}
              </span>
            )}

            {latestAnalysis && (
              <span className="mono" style={{ marginInlineStart: 'auto', color: 'var(--ink-muted)' }}>
                {latestAnalysis.latency.total_ms.toFixed(0)} ms · {latestAnalysis.detections.length} det
              </span>
            )}
          </div>

          {latestAnalysis && (
            <div
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                gap: '0.4rem',
                marginTop: '0.6rem',
                fontSize: '0.76rem',
              }}
              aria-label="Live detected class counts"
            >
              <span className="badge badge-lavender">
                <span>Vehicles Total</span>
                <strong className="mono">
                  {latestAnalysis.detections.filter((d) => d.category === 'vehicle').length}
                </strong>
              </span>
              {(['car', 'motorcycle', 'bus', 'truck', 'person', 'bicycle'] as const).map((cls) => {
                const count = latestAnalysis.detections.filter((d) => d.label === cls).length;
                return (
                  <span
                    key={cls}
                    className={`badge ${count > 0 ? 'badge-blue' : ''}`}
                    style={{ opacity: count > 0 ? 1 : 0.6 }}
                  >
                    <span style={{ textTransform: 'capitalize' }}>{cls}</span>
                    <strong className="mono">{count}</strong>
                  </span>
                );
              })}

              <label
                style={{
                  marginInlineStart: 'auto',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '0.4rem',
                  color: 'var(--ink-secondary)',
                  fontWeight: 500,
                }}
              >
                <span>Min conf:</span>
                <input
                  type="range"
                  min={0.15}
                  max={0.85}
                  step={0.05}
                  value={riskConfig.conf_threshold}
                  onChange={(e) => onChangeConfThreshold(Number(e.target.value))}
                  aria-label="Minimum detection confidence threshold"
                  style={{ inlineSize: 90 }}
                />
                <span className="mono">{(riskConfig.conf_threshold * 100).toFixed(0)}%</span>
              </label>
            </div>
          )}

          {latestAnalysis && latestAnalysis.road_geometry.road_scene_status && latestAnalysis.road_geometry.road_scene_status !== 'valid_road' && (
            <div
              className={`banner ${latestAnalysis.road_geometry.road_scene_status === 'non_road_or_invalid' ? 'banner-caution' : 'banner-info'}`}
              role="status"
              style={{ marginTop: '0.65rem' }}
            >
              <AlertTriangle size={16} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
              <span>
                <strong>
                  {latestAnalysis.road_geometry.road_scene_status === 'non_road_or_invalid'
                    ? 'Scene not validated as road — curve radius & sight distance withheld.'
                    : 'Uncertain road scene — insufficient lane/road evidence, geometric estimates withheld.'}
                </strong>{' '}
                {latestAnalysis.road_geometry.road_scene_reasons?.[0] ?? ''}
              </span>
            </div>
          )}
          {wsError && inferenceMode === 'backend_yolo' && (
            <div className="banner banner-critical" role="alert" style={{ marginTop: '0.65rem' }}>
              {wsError}
            </div>
          )}
          {edgeError && inferenceMode === 'browser_edge' && (
            <div className="banner banner-critical" role="alert" style={{ marginTop: '0.65rem' }}>
              {edgeError}
            </div>
          )}
          {latestAnalysis?.model_error && (
            <div className="banner banner-critical" role="alert" style={{ marginTop: '0.65rem' }}>
              {latestAnalysis.model_error}
            </div>
          )}
        </section>

        {/* Right: Risk Summary, Telemetry & Warnings */}
        <aside style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
          <section className="card">
            <div className="card-header-row">
              <h3 className="card-title" style={{ margin: 0 }}>Current Risk Assessment</h3>
              <RiskBadge level={latestAnalysis?.risk.risk_level ?? 'INSUFFICIENT_DATA'} />
            </div>

            <div className="stats-grid" style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '0.65rem' }}>
              <div style={{ padding: '0.55rem 0.65rem', background: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)' }}>
                <div className="metric-label">Vehicle Speed</div>
                <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                  {activeSpeedKmh !== null ? `${activeSpeedKmh.toFixed(1)} km/h` : 'N/A'}
                </div>
                <div className="metric-sub">{speedTag}</div>
              </div>
              <div style={{ padding: '0.55rem 0.65rem', background: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)' }}>
                <div className="metric-label">Sight Distance</div>
                <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                  {latestAnalysis?.sight_distance.estimated_distance_m != null
                    ? `~${latestAnalysis.sight_distance.estimated_distance_m.toFixed(0)} m`
                    : 'Unavailable'}
                </div>
                <div className="metric-sub">
                  {latestAnalysis?.sight_distance.estimated_distance_m != null
                    ? `${latestAnalysis.sight_distance.measurement_status === 'validated' ? 'Validated' : 'Est. (uncertain)'} · ±${latestAnalysis.sight_distance.uncertainty_m?.toFixed(0) ?? '?'} m`
                    : latestAnalysis?.road_geometry.road_scene_status === 'non_road_or_invalid'
                      ? 'Non-road scene'
                      : latestAnalysis?.road_geometry.road_scene_status === 'uncertain_road'
                        ? 'Uncertain road'
                        : 'Calibrate or start feed'}
                </div>
              </div>
              <div style={{ padding: '0.55rem 0.65rem', background: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)' }}>
                <div className="metric-label">Stopping Req.</div>
                <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700 }}>
                  {latestAnalysis?.risk.total_stopping_distance_m != null
                    ? `${latestAnalysis.risk.total_stopping_distance_m.toFixed(1)} m`
                    : 'Unavailable'}
                </div>
                <div className="metric-sub mono">
                  {latestAnalysis?.risk.reaction_distance_m != null && latestAnalysis?.risk.braking_distance_m != null
                    ? `Est. · React ${latestAnalysis.risk.reaction_distance_m.toFixed(1)} + Brake ${latestAnalysis.risk.braking_distance_m.toFixed(1)} m`
                    : 'Needs valid speed'}
                </div>
              </div>
              <div style={{ padding: '0.55rem 0.65rem', background: 'var(--bg-lavender)', borderRadius: 'var(--radius-sm)' }}>
                <div className="metric-label">Advisory Speed</div>
                <div className="mono" style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--accent-lavender-ink)' }}>
                  {latestAnalysis?.risk.advisory_speed_kmh != null
                    ? `${latestAnalysis.risk.advisory_speed_kmh.toFixed(0)} km/h`
                    : 'None'}
                </div>
                <div className="metric-sub">
                  {latestAnalysis?.risk.advisory_speed_kmh != null && latestAnalysis.risk.stopping_margin_m != null
                    ? `Margin: ${latestAnalysis.risk.stopping_margin_m > 0 ? '+' : ''}${latestAnalysis.risk.stopping_margin_m.toFixed(1)} m`
                    : 'Insufficient data'}
                </div>
              </div>
            </div>

            {gps.speed_kmh === null && (
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                  marginTop: '0.7rem',
                  paddingTop: '0.6rem',
                  borderTop: '1px solid var(--border-subtle)',
                  fontSize: '0.78rem',
                }}
              >
                <label htmlFor="live-manual-speed" style={{ fontWeight: 600, color: 'var(--ink-secondary)', whiteSpace: 'nowrap' }}>
                  Test speed (km/h):
                </label>
                <input
                  id="live-manual-speed"
                  type="number"
                  className="input mono"
                  min={0}
                  max={200}
                  placeholder="GPS N/A"
                  style={{ minBlockSize: 30, maxInlineSize: 96, padding: '0.2rem 0.45rem', fontSize: '0.8rem' }}
                  value={riskConfig.manual_test_speed_kmh ?? ''}
                  onChange={(e) => {
                    if (e.target.value === '') {
                      onChangeManualTestSpeed(null);
                      return;
                    }
                    const parsed = Number(e.target.value);
                    onChangeManualTestSpeed(
                      Number.isFinite(parsed) ? Math.max(0, Math.min(200, parsed)) : null,
                    );
                  }}
                />
                <span className="field-hint" style={{ margin: 0 }}>
                  Bench test only (not GPS)
                </span>
              </div>
            )}

            {latestAnalysis?.risk.missing_inputs && latestAnalysis.risk.missing_inputs.length > 0 && (
              <div style={{ marginTop: '0.65rem', fontSize: '0.78rem', color: 'var(--ink-secondary)' }}>
                <strong>Missing inputs:</strong>
                <ul className="tier-list" style={{ marginTop: '0.2rem', fontSize: '0.76rem' }}>
                  {latestAnalysis.risk.missing_inputs.map((m, i) => (
                    <li key={i}>{m}</li>
                  ))}
                </ul>
              </div>
            )}

            {latestAnalysis?.risk.reasons && latestAnalysis.risk.reasons.length > 0 && (
              <p style={{ margin: '0.6rem 0 0', fontSize: '0.79rem', color: 'var(--ink-secondary)' }}>
                {latestAnalysis.risk.reasons[0]}
              </p>
            )}

            {(latestAnalysis?.curve_intelligence || latestAnalysis?.traffic_intelligence || latestAnalysis?.driver_response_summary) && (
              <div
                style={{
                  marginTop: '0.65rem',
                  paddingTop: '0.6rem',
                  borderTop: '1px solid var(--border-subtle)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.35rem',
                  fontSize: '0.77rem',
                }}
              >
                {latestAnalysis.driver_response_summary && (
                  <div style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>
                    Driver action: {latestAnalysis.driver_response_summary}
                  </div>
                )}
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
                  {latestAnalysis.curve_intelligence && (
                    <span className={`badge ${latestAnalysis.curve_intelligence.blind_curve_suspected || latestAnalysis.curve_intelligence.severity === 'sharp' || latestAnalysis.curve_intelligence.severity === 'hairpin' ? 'badge-risk-HIGH' : 'badge-lavender'}`}>
                      Curve: {latestAnalysis.curve_intelligence.severity}
                      {latestAnalysis.curve_intelligence.source !== 'unavailable'
                        ? ` (${latestAnalysis.curve_intelligence.source.replace('_', ' ')})`
                        : ''}
                    </span>
                  )}
                  {latestAnalysis.curve_intelligence?.blind_curve_suspected && (
                    <span className="badge badge-risk-HIGH">Blind Curve Risk</span>
                  )}
                  {latestAnalysis.traffic_intelligence?.wrong_way_detected && (
                    <span className="badge badge-risk-CRITICAL">Wrong-Way Vehicle</span>
                  )}
                  {latestAnalysis.traffic_intelligence?.dangerous_overtaking_detected && (
                    <span className="badge badge-risk-HIGH">Overtaking Conflict</span>
                  )}
                  {latestAnalysis.traffic_intelligence && !latestAnalysis.traffic_intelligence.analysis_reliable && (
                    <span className="badge">Lane/Oncoming: uncertain</span>
                  )}
                  {latestAnalysis.traffic_intelligence && latestAnalysis.traffic_intelligence.analysis_reliable && (
                    <span className={`badge ${latestAnalysis.traffic_intelligence.oncoming_risk_elevated ? 'badge-risk-HIGH' : 'badge-blue'}`}>
                      Opposite: {latestAnalysis.traffic_intelligence.opposite_lane_vehicles}
                      {(() => {
                        const oppMoving = latestAnalysis.traffic_intelligence.vehicles?.find(
                          (v) => v.lane_zone === 'opposite_lane' && v.closing_speed_mps != null && v.closing_speed_mps > 0,
                        );
                        return oppMoving?.closing_speed_mps != null
                          ? ` · closing ~${(oppMoving.closing_speed_mps * 3.6).toFixed(0)} km/h (est.)`
                          : '';
                      })()}
                      {latestAnalysis.traffic_intelligence.min_ttc_s != null
                        ? ` · TTC ~${latestAnalysis.traffic_intelligence.min_ttc_s.toFixed(1)}s`
                        : ''}
                    </span>
                  )}
                  {latestAnalysis.nightguard?.night_context && (
                    <span className={`badge ${latestAnalysis.nightguard.severity === 'severe' ? 'badge-risk-CRITICAL' : latestAnalysis.nightguard.severity === 'moderate' ? 'badge-risk-HIGH' : 'badge-lavender'}`}>
                      NIGHTGUARD: {latestAnalysis.nightguard.severity} ({latestAnalysis.nightguard.glare_score.toFixed(0)}/100)
                    </span>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* GPS Telemetry Card */}
          <section className="card">
            <div className="card-header-row" style={{ marginBottom: '0.45rem' }}>
              <h3 className="card-title" style={{ margin: 0 }}>
                <MapPin size={14} aria-hidden="true" /> GPS Telemetry
              </h3>
              <span
                className={`badge ${
                  gps.display_status === 'GPS ACTIVE'
                    ? 'badge-risk-LOW'
                    : gps.display_status === 'GPS SEARCHING'
                      ? 'badge-lavender'
                      : gps.display_status === 'GPS PERMISSION DENIED'
                        ? 'badge-risk-CRITICAL'
                        : 'badge-risk-INSUFFICIENT_DATA'
                }`}
              >
                {gps.display_status}
              </span>
            </div>

            {gps.latitude !== null && gps.longitude !== null ? (
              <div style={{ fontSize: '0.8rem', display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
                <div className="mono">
                  Lat/Lon: {gps.latitude.toFixed(6)}, {gps.longitude.toFixed(6)}
                </div>
                <div className="mono" style={{ color: 'var(--ink-muted)' }}>
                  Accuracy: ±{gps.accuracy_m ?? '?'} m (limit ±{gps.max_accuracy_m} m)
                  {gps.timestamp ? ` · ${new Date(gps.timestamp).toLocaleTimeString()}` : ''}
                </div>
                <div style={{ color: 'var(--ink-muted)', fontSize: '0.74rem' }}>
                  Speed: {gps.speed_kmh !== null ? `${gps.speed_kmh.toFixed(1)} km/h (${gps.speed_source})` : 'unavailable (independent of location)'}
                </div>
                {gps.validation_reason && (
                  <div style={{ color: 'var(--risk-mod-ink)', fontSize: '0.74rem' }}>
                    {gps.validation_reason}
                  </div>
                )}
                {gps.backend_validation && (
                  <div className="mono" style={{ fontSize: '0.72rem', color: gps.backend_validation.valid ? 'var(--risk-low-ink)' : 'var(--risk-high-ink)' }}>
                    Backend: {gps.backend_validation.valid ? 'validated' : `rejected (${gps.backend_validation.status})`}
                  </div>
                )}
                <div style={{ fontSize: '0.72rem', color: 'var(--ink-muted)' }}>
                  Source: Browser Geolocation API (laptops typically use Wi-Fi/network positioning, not satellite GPS).
                </div>
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
                <p className="metric-sub" style={{ margin: 0 }}>
                  {gps.error_message ??
                    (gps.display_status === 'GPS SEARCHING'
                      ? 'Waiting for browser geolocation fix… Permission alone does not guarantee coordinates.'
                      : 'Location inactive. Click Start GPS to request browser geolocation permission.')}
                </p>
                <span style={{ fontSize: '0.72rem', color: 'var(--ink-muted)' }}>
                  Never uses hardcoded or IP-fallback coordinates.
                </span>
              </div>
            )}
          </section>

          {/* Warning Feed */}
          <section className="card">
            <h3 className="card-title">Predictive Warning Log</h3>
            <div className="scroll-list" style={{ maxBlockSize: '235px' }} aria-live="polite">
              {warningHistory.length === 0 ? (
                <p className="metric-sub" style={{ margin: 0 }}>
                  No warnings triggered yet. Alerts are strictly driven by live model detections and stopping-risk calculations.
                </p>
              ) : (
                warningHistory.slice(0, 12).map((w) => (
                  <div key={w.id} className={`banner banner-${w.severity}`} style={{ padding: '0.5rem 0.65rem', fontSize: '0.79rem' }}>
                    <div>
                      <div style={{ fontWeight: 600 }}>{w.message}</div>
                      <div style={{ opacity: 0.85, fontSize: '0.73rem', marginTop: 2 }}>{w.reason}</div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
