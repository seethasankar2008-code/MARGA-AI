import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Building2,
  Camera,
  Eye,
  Gauge,
  Map,
  Moon,
  Shield,
  Sun,
} from 'lucide-react';
import type {
  AnalysisResponse,
  BackendHealth,
  CameraCalibration,
  InferenceMode,
  RiskConfig,
  SourceMode,
  WarningItem,
} from './types';
import { checkBackendHealth, fetchNearbyHazards } from './lib/api';
import { useGeolocation } from './hooks/useGeolocation';
import { LiveMonitorView } from './components/LiveMonitorView';
import { RoadIntelligenceView } from './components/RoadIntelligenceView';
import { SpeedRiskView } from './components/SpeedRiskView';
import { HazardMapView } from './components/HazardMapView';
import { AuthorityDashboardView } from './components/AuthorityDashboardView';
import { PerformanceView } from './components/PerformanceView';
import { LogHazardDialog } from './components/LogHazardDialog';
import { RiskBadge } from './components/RiskBadge';

type TabId = 'live' | 'intelligence' | 'risk' | 'map' | 'authority' | 'performance';

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: typeof Camera }> = [
  { id: 'live', label: 'Live Monitoring', icon: Camera },
  { id: 'intelligence', label: 'Road Intelligence', icon: Eye },
  { id: 'risk', label: 'Speed-Risk Analysis', icon: Gauge },
  { id: 'map', label: 'Hazard Map', icon: Map },
  { id: 'authority', label: 'Road Authority', icon: Building2 },
  { id: 'performance', label: 'Performance & Testing', icon: Activity },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('live');
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [sourceMode, setSourceMode] = useState<SourceMode>('live');
  const [inferenceMode, setInferenceMode] = useState<InferenceMode>('backend_yolo');
  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);
  const [latestAnalysis, setLatestAnalysis] = useState<AnalysisResponse | null>(null);
  const [warningHistory, setWarningHistory] = useState<WarningItem[]>([]);
  const [muted, setMuted] = useState(false);
  const [logDialogOpen, setLogDialogOpen] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const [nearbyCount, setNearbyCount] = useState(0);

  const [calibration, setCalibration] = useState<CameraCalibration>({
    camera_height_m: 1.25,
    vertical_fov_deg: 48,
    pitch_deg: 0,
    horizon_ratio: null,
    status: 'assumed_defaults',
  });

  const [riskConfig, setRiskConfig] = useState<RiskConfig>({
    reaction_time_s: 1.5,
    surface_condition: 'unknown',
    brake_efficiency: 0.85,
    lateral_accel_limit_mps2: 2.0,
    safety_factor: 1.25,
    posted_speed_limit_kmh: null,
    manual_test_speed_kmh: null,
    conf_threshold: 0.3,
  });

  const { gps, startGps, stopGps } = useGeolocation();
  const captureFnRef = useRef<() => string | null>(() => null);

  // Sync theme attribute on document root
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', theme === 'dark' ? '#0c101b' : '#f4f5f9');
    }
  }, [theme]);

  // Probe FastAPI backend health; default gracefully to Browser Edge Mode when offline
  useEffect(() => {
    let mounted = true;
    const probe = async () => {
      try {
        const health = await checkBackendHealth(2200);
        if (!mounted) return;
        setBackendHealth(health);
      } catch (err) {
        if (!mounted) return;
        console.warn('SIGHTLINE backend health check failed (/api/health):', err);
        setBackendHealth(null);
      }
    };
    void probe();
    const id = window.setInterval(() => void probe(), 15000);
    return () => {
      mounted = false;
      window.clearInterval(id);
    };
  }, []);

  // Poll nearby recorded hazards when validated GPS fix is active and backend is online
  useEffect(() => {
    if (!backendHealth || !gps.location_valid || gps.latitude === null || gps.longitude === null) {
      setNearbyCount(0);
      return;
    }
    let cancelled = false;
    fetchNearbyHazards(gps.latitude, gps.longitude, 300)
      .then((list) => {
        if (!cancelled) setNearbyCount(list.length);
      })
      .catch(() => {
        if (!cancelled) setNearbyCount(0);
      });
    return () => {
      cancelled = true;
    };
  }, [backendHealth, gps.latitude, gps.longitude]);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    window.setTimeout(() => {
      setToastMsg((prev) => (prev === msg ? null : prev));
    }, 4500);
  }, []);

  const handlePushWarnings = useCallback((items: WarningItem[]) => {
    setWarningHistory((prev) => [...items, ...prev].slice(0, 60));
  }, []);

  const registerCaptureFn = useCallback((fn: () => string | null) => {
    captureFnRef.current = fn;
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <a href="#main-content" className="skip-link">
          Skip to main content
        </a>
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <Shield size={20} strokeWidth={2.2} />
            </div>
            <div>
              <h1 className="brand-title">SIGHTLINE</h1>
              <p className="brand-subtitle">Predictive Road Safety &amp; Dynamic Speed-Risk Intelligence</p>
            </div>
          </div>

          <div className="topbar-status-group">
            <span className={`badge ${sourceMode === 'live' ? 'badge-blue' : 'badge-lavender'}`}>
              {sourceMode === 'live' ? 'LIVE MODE' : 'TEST VIDEO MODE'}
            </span>
            <RiskBadge level={latestAnalysis?.risk.risk_level ?? 'INSUFFICIENT_DATA'} size="sm" />
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
            >
              {theme === 'light' ? <Moon size={14} aria-hidden="true" /> : <Sun size={14} aria-hidden="true" />}
              <span>{theme === 'light' ? 'Dark' : 'Light'}</span>
            </button>
          </div>
        </div>

        <nav className="primary-nav" aria-label="Primary sections">
          <ul className="primary-nav-list">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isCurrent = activeTab === item.id;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    className="nav-btn"
                    aria-current={isCurrent ? 'page' : undefined}
                    onClick={() => setActiveTab(item.id)}
                  >
                    <Icon size={15} aria-hidden="true" />
                    <span>{item.label}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>
      </header>

      <main id="main-content" className="main-content" tabIndex={-1}>
        {toastMsg && (
          <div className="banner banner-info" role="status" aria-live="polite">
            {toastMsg}
          </div>
        )}

        {activeTab === 'live' && (
          <LiveMonitorView
            sourceMode={sourceMode}
            onChangeSourceMode={setSourceMode}
            inferenceMode={inferenceMode}
            onChangeInferenceMode={setInferenceMode}
            backendHealth={backendHealth}
            calibration={calibration}
            riskConfig={riskConfig}
            onChangeConfThreshold={(conf) =>
              setRiskConfig((prev) => ({ ...prev, conf_threshold: conf }))
            }
            onChangeManualTestSpeed={(spd) =>
              setRiskConfig((prev) => ({ ...prev, manual_test_speed_kmh: spd }))
            }
            gps={gps}
            onStartGps={startGps}
            onStopGps={stopGps}
            muted={muted}
            onToggleMute={() => setMuted((m) => !m)}
            latestAnalysis={latestAnalysis}
            onAnalysisUpdate={setLatestAnalysis}
            warningHistory={warningHistory}
            onPushWarnings={handlePushWarnings}
            onOpenLogHazard={() => setLogDialogOpen(true)}
            registerCaptureFn={registerCaptureFn}
            nearbyHazardsCount={nearbyCount}
          />
        )}

        {activeTab === 'intelligence' && (
          <RoadIntelligenceView
            analysis={latestAnalysis}
            calibration={calibration}
            onChangeCalibration={setCalibration}
          />
        )}

        {activeTab === 'risk' && (
          <SpeedRiskView
            analysis={latestAnalysis}
            gps={gps}
            config={riskConfig}
            onChangeConfig={setRiskConfig}
          />
        )}

        {activeTab === 'map' && (
          <HazardMapView
            gps={gps}
            backendOnline={backendHealth !== null}
            onNotify={showToast}
          />
        )}

        {activeTab === 'authority' && (
          <AuthorityDashboardView backendOnline={backendHealth !== null} />
        )}

        {activeTab === 'performance' && (
          <PerformanceView
            backendOnline={backendHealth !== null}
            latestAnalysis={latestAnalysis}
          />
        )}
      </main>

      <footer className="app-footer">
        <div className="app-footer-inner">
          <span>
            <strong>SIGHTLINE</strong> · Road Safety Innovation Challenge 2027 (Theme 1: Safer Speeds on Rural Roads and Highways)
          </span>
          <span>
            Research prototype only — not road-certified. Cannot see beyond visible horizon or guarantee accident prevention.
          </span>
        </div>
      </footer>

      <LogHazardDialog
        open={logDialogOpen}
        onClose={() => setLogDialogOpen(false)}
        gps={gps}
        sourceMode={sourceMode}
        latestAnalysis={latestAnalysis}
        captureSnapshot={() => captureFnRef.current()}
        onSaved={showToast}
      />
    </div>
  );
}
