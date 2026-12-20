import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Building2,
  Camera,
  CarFront,
  Eye,
  Gauge,
  Map,
  Moon,
  Route,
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
import { HighwayIntelligenceView } from './components/HighwayIntelligenceView';
import { LogHazardDialog } from './components/LogHazardDialog';
import { MargaLogo } from './components/MargaLogo';
import { PolicyAlignmentSection } from './components/PolicyAlignmentSection';
import { RiskBadge } from './components/RiskBadge';

type PortalId = 'driver' | 'authority';
type DriverTabId = 'live' | 'intelligence' | 'risk' | 'map';
type AuthorityTabId = 'overview' | 'highway' | 'performance';
type ActiveRoute = { portal: 'driver'; tab: DriverTabId } | { portal: 'authority'; tab: AuthorityTabId };

const DRIVER_NAV_ITEMS: Array<{ id: DriverTabId; label: string; icon: typeof Camera }> = [
  { id: 'live', label: 'Live Monitoring', icon: Camera },
  { id: 'intelligence', label: 'Road Intelligence', icon: Eye },
  { id: 'risk', label: 'Speed-Risk Analysis', icon: Gauge },
  { id: 'map', label: 'Hazard Map', icon: Map },
];

const AUTHORITY_NAV_ITEMS: Array<{ id: AuthorityTabId; label: string; icon: typeof Building2 }> = [
  { id: 'overview', label: 'Risk Overview & Map', icon: Building2 },
  { id: 'highway', label: 'Highway Intelligence', icon: Route },
  { id: 'performance', label: 'Performance & Testing', icon: Activity },
];

function parseHashRoute(rawHash: string): ActiveRoute {
  const clean = rawHash.replace(/^#\/?/, '').trim().toLowerCase();
  if (clean === 'authority' || clean === 'authority/overview') {
    return { portal: 'authority', tab: 'overview' };
  }
  if (clean === 'authority/highway' || clean === 'highway') {
    return { portal: 'authority', tab: 'highway' };
  }
  if (clean === 'authority/performance' || clean === 'performance') {
    return { portal: 'authority', tab: 'performance' };
  }
  if (clean === 'driver/intelligence' || clean === 'intelligence') {
    return { portal: 'driver', tab: 'intelligence' };
  }
  if (clean === 'driver/risk' || clean === 'risk') {
    return { portal: 'driver', tab: 'risk' };
  }
  if (clean === 'driver/map' || clean === 'map') {
    return { portal: 'driver', tab: 'map' };
  }
  return { portal: 'driver', tab: 'live' };
}

function formatRouteHash(route: ActiveRoute): string {
  return `#${route.portal}/${route.tab}`;
}

export default function App() {
  const [route, setRoute] = useState<ActiveRoute>(() =>
    typeof window !== 'undefined' ? parseHashRoute(window.location.hash) : { portal: 'driver', tab: 'live' },
  );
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

  // Sync URL hash for direct links (#driver/live, #authority/overview, etc.) & back/forward
  useEffect(() => {
    const onHashChange = () => {
      setRoute(parseHashRoute(window.location.hash));
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const navigate = useCallback((next: ActiveRoute) => {
    setRoute(next);
    const targetHash = formatRouteHash(next);
    if (typeof window !== 'undefined' && window.location.hash !== targetHash) {
      window.history.replaceState(null, '', targetHash);
    }
  }, []);

  const switchPortal = useCallback(
    (portal: PortalId) => {
      if (portal === 'driver') {
        navigate({ portal: 'driver', tab: route.portal === 'driver' ? route.tab : 'live' });
      } else {
        navigate({ portal: 'authority', tab: route.portal === 'authority' ? route.tab : 'overview' });
      }
    },
    [navigate, route],
  );

  // Sync theme attribute on document root
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', theme === 'dark' ? '#0b1120' : '#f3f6fa');
    }
  }, [theme]);

  // Probe FastAPI backend health; default gracefully to Browser Edge Mode when offline
  useEffect(() => {
    let mounted = true;
    const probe = async () => {
      try {
        const health = await checkBackendHealth(12000);
        if (!mounted) return;
        setBackendHealth(health);
      } catch (err) {
        if (!mounted) return;
        console.warn('MARGA AI backend health check failed (/api/health):', err);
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
  }, [backendHealth, gps.location_valid, gps.latitude, gps.longitude]);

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
            <MargaLogo size={38} />
            <div>
              <h1 className="brand-title">MARGA AI</h1>
              <p className="brand-subtitle">
                AI-Powered Highway Safety Intelligence · Predict Risks. Protect Lives. Make Roads Safer.
              </p>
            </div>
          </div>

          {/* Primary Portal Switcher: Two clearly separated portals */}
          <div className="portal-switcher" role="group" aria-label="MARGA AI portal selector">
            <button
              type="button"
              className="portal-btn"
              aria-pressed={route.portal === 'driver'}
              onClick={() => switchPortal('driver')}
            >
              <CarFront size={15} aria-hidden="true" />
              <span>Driver Dashboard</span>
            </button>
            <button
              type="button"
              className="portal-btn portal-btn-authority"
              aria-pressed={route.portal === 'authority'}
              onClick={() => switchPortal('authority')}
            >
              <Building2 size={15} aria-hidden="true" />
              <span>Authority Dashboard</span>
            </button>
          </div>

          <div className="topbar-status-group">
            {route.portal === 'driver' ? (
              <>
                <span className={`badge ${sourceMode === 'live' ? 'badge-blue' : 'badge-lavender'}`}>
                  {sourceMode === 'live' ? 'LIVE MODE' : 'TEST VIDEO MODE'}
                </span>
                <RiskBadge level={latestAnalysis?.risk.risk_level ?? 'INSUFFICIENT_DATA'} size="sm" />
              </>
            ) : (
              <span className="badge badge-lavender">AUTHORITY PORTAL</span>
            )}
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

        {/* Dedicated Sub-Navigation for the Active Portal */}
        <nav
          className="primary-nav"
          aria-label={route.portal === 'driver' ? 'Driver Dashboard sections' : 'Authority Dashboard sections'}
        >
          <ul className="primary-nav-list">
            {route.portal === 'driver'
              ? DRIVER_NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  const isCurrent = route.tab === item.id;
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        className="nav-btn"
                        aria-current={isCurrent ? 'page' : undefined}
                        onClick={() => navigate({ portal: 'driver', tab: item.id })}
                      >
                        <Icon size={15} aria-hidden="true" />
                        <span>{item.label}</span>
                      </button>
                    </li>
                  );
                })
              : AUTHORITY_NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  const isCurrent = route.tab === item.id;
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        className="nav-btn"
                        aria-current={isCurrent ? 'page' : undefined}
                        onClick={() => navigate({ portal: 'authority', tab: item.id })}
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

        {/* PORTAL 1: DRIVER DASHBOARD (vehicle-level safety workspace only) */}
        {route.portal === 'driver' && route.tab === 'live' && (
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

        {route.portal === 'driver' && route.tab === 'intelligence' && (
          <RoadIntelligenceView
            analysis={latestAnalysis}
            calibration={calibration}
            onChangeCalibration={setCalibration}
          />
        )}

        {route.portal === 'driver' && route.tab === 'risk' && (
          <SpeedRiskView
            analysis={latestAnalysis}
            gps={gps}
            config={riskConfig}
            onChangeConfig={setRiskConfig}
          />
        )}

        {route.portal === 'driver' && route.tab === 'map' && (
          <HazardMapView
            gps={gps}
            backendOnline={backendHealth !== null}
            onNotify={showToast}
          />
        )}

        {/* PORTAL 2: AUTHORITY DASHBOARD (anonymized highway analytics & management) */}
        {route.portal === 'authority' && route.tab === 'overview' && (
          <>
            <AuthorityDashboardView backendOnline={backendHealth !== null} gps={gps} />
            <PolicyAlignmentSection />
          </>
        )}

        {route.portal === 'authority' && route.tab === 'highway' && (
          <HighwayIntelligenceView
            backendOnline={backendHealth !== null}
            gps={gps}
            onStartGps={startGps}
          />
        )}

        {route.portal === 'authority' && route.tab === 'performance' && (
          <PerformanceView
            backendOnline={backendHealth !== null}
            latestAnalysis={latestAnalysis}
          />
        )}
      </main>

      <footer className="app-footer">
        <div className="app-footer-inner">
          <span>
            <strong>MARGA AI</strong> · AI-Powered Highway Safety Intelligence · Predict Risks. Protect Lives. Make Roads Safer.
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
