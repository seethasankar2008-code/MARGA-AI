import { Gauge, Info, TriangleAlert } from 'lucide-react';
import type { AnalysisResponse, GpsState, RiskConfig, SurfaceCondition } from '../types';
import { calculateRiskClient } from '../lib/physics';
import { RiskBadge } from './RiskBadge';

interface SpeedRiskViewProps {
  analysis: AnalysisResponse | null;
  gps: GpsState;
  config: RiskConfig;
  onChangeConfig: (next: RiskConfig) => void;
}

export function SpeedRiskView({ analysis, gps, config, onChangeConfig }: SpeedRiskViewProps) {
  // Use real GPS speed first; manual speed is strictly labelled as a testing input
  const usingManualTest = gps.speed_kmh === null && config.manual_test_speed_kmh !== null;
  const activeSpeedKmh = gps.speed_kmh ?? config.manual_test_speed_kmh;
  const activeSpeedSource =
    gps.speed_kmh !== null ? gps.speed_source : config.manual_test_speed_kmh !== null ? 'manual_test' : 'unavailable';

  const corrObs = analysis?.detections.filter((d) => d.in_road_corridor && d.estimated_distance_m !== null) ?? [];
  const nearest =
    corrObs.length > 0
      ? corrObs.reduce((a, b) => ((a.estimated_distance_m ?? 9999) <= (b.estimated_distance_m ?? 9999) ? a : b))
      : null;

  const liveRisk = calculateRiskClient({
    vehicle_speed_kmh: activeSpeedKmh,
    speed_source: activeSpeedSource,
    available_sight_distance_m: analysis?.sight_distance.estimated_distance_m ?? null,
    sight_distance_uncertainty_m: analysis?.sight_distance.uncertainty_m ?? null,
    nearest_obstacle_distance_m: nearest?.estimated_distance_m ?? null,
    nearest_obstacle_label: nearest?.label ?? null,
    nearest_obstacle_in_corridor: nearest !== null,
    nearest_obstacle_is_vru: nearest ? nearest.category === 'vru' || nearest.category === 'animal' : false,
    estimated_curve_radius_m: analysis?.road_geometry.estimated_curve_radius_m ?? null,
    posted_speed_limit_kmh: config.posted_speed_limit_kmh,
    reaction_time_s: config.reaction_time_s,
    surface_condition: config.surface_condition,
    brake_efficiency: config.brake_efficiency,
    lateral_accel_limit_mps2: config.lateral_accel_limit_mps2,
    safety_factor: config.safety_factor,
    visibility_status: analysis?.road_geometry.visibility_status ?? 'unknown',
  });

  const maxBar = Math.max(
    60,
    (liveRisk.total_stopping_distance_m ?? 0) * 1.15,
    (liveRisk.conservative_available_distance_m ?? 0) * 1.15,
  );
  const reactPct = liveRisk.reaction_distance_m != null ? (liveRisk.reaction_distance_m / maxBar) * 100 : 0;
  const brakePct = liveRisk.braking_distance_m != null ? (liveRisk.braking_distance_m / maxBar) * 100 : 0;
  const availPct =
    liveRisk.conservative_available_distance_m != null
      ? Math.min(99, (liveRisk.conservative_available_distance_m / maxBar) * 100)
      : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
      <div className="section-header">
        <div>
          <h2>Dynamic Speed-Risk &amp; Stopping-Distance Engine</h2>
          <p>
            Physics-based SI-unit stopping envelope compared against conservative visible sight distance and curve lateral acceleration.
          </p>
        </div>
        <RiskBadge level={liveRisk.risk_level} size="lg" />
      </div>

      {/* Transparency Warning when using manual test speed */}
      {usingManualTest && (
        <div className="banner banner-caution" role="status">
          <TriangleAlert size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            <strong>Manual testing speed active ({config.manual_test_speed_kmh} km/h).</strong> This is NOT live GPS telemetry. Clear the manual input to revert strictly to device GPS.
          </span>
        </div>
      )}

      {/* Key Metrics */}
      <div className="stats-grid">
        <div className="card">
          <div className="metric-label">Vehicle Speed</div>
          <div className="metric-value mono">
            {activeSpeedKmh !== null ? `${activeSpeedKmh.toFixed(1)} km/h` : 'Unavailable'}
          </div>
          <div className="metric-sub">
            Source: {activeSpeedSource === 'gps' ? 'Live GPS' : activeSpeedSource === 'gps_derived' ? 'Derived GPS' : activeSpeedSource === 'manual_test' ? 'MANUAL TEST INPUT' : 'None'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Total Stopping Distance</div>
          <div className="metric-value mono">
            {liveRisk.total_stopping_distance_m != null ? `${liveRisk.total_stopping_distance_m.toFixed(1)} m` : 'Unavailable'}
          </div>
          <div className="metric-sub mono">
            {liveRisk.reaction_distance_m != null && liveRisk.braking_distance_m != null
              ? `Est. · React ${liveRisk.reaction_distance_m.toFixed(1)} + Brake ${liveRisk.braking_distance_m.toFixed(1)} m`
              : 'Needs valid speed'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Conservative Available Dist.</div>
          <div className="metric-value mono">
            {liveRisk.conservative_available_distance_m != null
              ? `${liveRisk.conservative_available_distance_m.toFixed(1)} m`
              : 'Unavailable'}
          </div>
          <div className="metric-sub">{liveRisk.limiting_constraint}</div>
        </div>
        <div className="card card-lavender">
          <div className="metric-label">Dynamic Advisory Speed</div>
          <div className="metric-value mono" style={{ color: 'var(--accent-lavender-ink)' }}>
            {liveRisk.advisory_speed_kmh != null ? `${liveRisk.advisory_speed_kmh.toFixed(0)} km/h` : 'Not computed'}
          </div>
          <div className="metric-sub">
            {liveRisk.advisory_speed_kmh != null
              ? config.posted_speed_limit_kmh != null
                ? `Posted limit: ${config.posted_speed_limit_kmh} km/h`
                : 'Conservative envelope cap'
              : 'Refused — missing core inputs'}
          </div>
        </div>
      </div>

      {/* Stopping Envelope Visualization */}
      <section className="card" aria-labelledby="env-heading">
        <div className="card-header-row">
          <h3 id="env-heading" className="card-title" style={{ margin: 0 }}>
            <Gauge size={15} aria-hidden="true" /> Stopping Envelope vs Available Distance
          </h3>
          <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>
            Scale: 0 – {maxBar.toFixed(0)} m
          </span>
        </div>

        <div className="envelope-bar-track" role="img" aria-label="Stopping distance envelope bar">
          <div className="envelope-seg-reaction" style={{ inlineSize: `${Math.min(100, reactPct)}%` }} />
          <div className="envelope-seg-braking" style={{ inlineSize: `${Math.min(100 - reactPct, brakePct)}%` }} />
          {availPct !== null && (
            <div
              className="envelope-marker"
              style={{ insetInlineStart: `${availPct}%` }}
              title={`Available conservative distance: ${liveRisk.conservative_available_distance_m?.toFixed(1)} m`}
            />
          )}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.85rem 1.25rem', marginTop: '0.65rem', fontSize: '0.8rem', color: 'var(--ink-secondary)' }}>
          <span>
            <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 2, background: 'var(--accent-lavender)', marginRight: 6 }} />
            Reaction: <strong className="mono">{liveRisk.reaction_distance_m != null ? `${liveRisk.reaction_distance_m.toFixed(1)} m` : '—'}</strong>
          </span>
          <span>
            <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 2, background: 'var(--accent-blue)', marginRight: 6 }} />
            Braking: <strong className="mono">{liveRisk.braking_distance_m != null ? `${liveRisk.braking_distance_m.toFixed(1)} m` : '—'}</strong>
          </span>
          <span>
            <span style={{ display: 'inline-block', width: 3, height: 12, background: 'var(--ink-primary)', marginRight: 6, verticalAlign: '-2px' }} />
            Conservative available: <strong className="mono">{liveRisk.conservative_available_distance_m != null ? `${liveRisk.conservative_available_distance_m.toFixed(1)} m` : '—'}</strong>
          </span>
          <span>
            Margin: <strong className="mono">{liveRisk.stopping_margin_m != null ? `${liveRisk.stopping_margin_m > 0 ? '+' : ''}${liveRisk.stopping_margin_m.toFixed(1)} m` : '—'}</strong>
          </span>
        </div>

        <div style={{ marginTop: '0.9rem', padding: '0.75rem 0.9rem', borderRadius: 'var(--radius-sm)', background: 'var(--bg-subtle)', fontSize: '0.82rem' }}>
          <div className="mono" style={{ fontWeight: 600, marginBottom: '0.35rem' }}>
            d_total = v · t_r + v² / (2 · μ · g · η_brake) &nbsp;|&nbsp; v_curve = √(a_lat · R)
          </div>
          <div style={{ color: 'var(--ink-secondary)' }}>
            {liveRisk.assumptions.friction_range_note} · a_eff ={' '}
            <span className="mono">{liveRisk.assumptions.effective_deceleration_mps2} m/s²</span> · safety factor ={' '}
            <span className="mono">{liveRisk.assumptions.safety_factor}×</span>
          </div>
        </div>
      </section>

      {/* Assumptions & Manual Test Input */}
      <div className="two-col-grid">
        <section className="card">
          <h3 className="card-title">Transparent Calculation Inputs</h3>
          <div className="two-col-grid" style={{ gap: '0.75rem' }}>
            <div className="field">
              <label htmlFor="cfg-surface">Assumed road surface</label>
              <select
                id="cfg-surface"
                className="select"
                value={config.surface_condition}
                onChange={(e) => onChangeConfig({ ...config, surface_condition: e.target.value as SurfaceCondition })}
              >
                <option value="unknown">Unknown / conservative (μ=0.45)</option>
                <option value="dry">Dry asphalt/concrete (μ=0.70)</option>
                <option value="wet">Wet pavement (μ=0.40)</option>
                <option value="gravel">Rural gravel / loose (μ=0.35)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="cfg-tr">Reaction time t_r (s)</label>
              <input
                id="cfg-tr"
                type="number"
                className="input mono"
                min={0.5}
                max={4.0}
                step={0.1}
                value={config.reaction_time_s}
                onChange={(e) => onChangeConfig({ ...config, reaction_time_s: Math.max(0.5, Math.min(4.0, Number(e.target.value) || 1.5)) })}
              />
              <span className="field-hint">IRC:73 / AASHTO design standard: 2.5 s; alert driver: 1.5 s.</span>
            </div>
            <div className="field">
              <label htmlFor="cfg-posted">Posted speed limit (km/h, optional)</label>
              <input
                id="cfg-posted"
                type="number"
                className="input mono"
                min={10}
                max={160}
                placeholder="Unknown"
                value={config.posted_speed_limit_kmh ?? ''}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    posted_speed_limit_kmh: e.target.value === '' ? null : Number(e.target.value),
                  })
                }
              />
            </div>
            <div className="field">
              <label htmlFor="cfg-manual">Manual TEST speed (km/h — bench test only)</label>
              <input
                id="cfg-manual"
                type="number"
                className="input mono"
                min={0}
                max={200}
                placeholder="GPS only (unset)"
                value={config.manual_test_speed_kmh ?? ''}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    manual_test_speed_kmh: e.target.value === '' ? null : Math.max(0, Number(e.target.value)),
                  })
                }
              />
              <span className="field-hint">Used only when device GPS speed is unavailable. Always labelled as TEST.</span>
            </div>
            <div className="field">
              <label htmlFor="cfg-brake">Brake efficiency η</label>
              <input
                id="cfg-brake"
                type="number"
                className="input mono"
                min={0.3}
                max={1.0}
                step={0.05}
                value={config.brake_efficiency}
                onChange={(e) => onChangeConfig({ ...config, brake_efficiency: Math.max(0.3, Math.min(1.0, Number(e.target.value) || 0.85)) })}
              />
            </div>
            <div className="field">
              <label htmlFor="cfg-sf">Safety margin factor</label>
              <input
                id="cfg-sf"
                type="number"
                className="input mono"
                min={1.0}
                max={2.0}
                step={0.05}
                value={config.safety_factor}
                onChange={(e) => onChangeConfig({ ...config, safety_factor: Math.max(1.0, Math.min(2.0, Number(e.target.value) || 1.25)) })}
              />
            </div>
          </div>
        </section>

        <section className="card">
          <h3 className="card-title">
            <Info size={15} aria-hidden="true" /> Explanation &amp; Reasoning Trace
          </h3>
          <ul className="tier-list">
            {liveRisk.reasons.map((r, i) => (
              <li key={i}>{r}</li>
            ))}
          </ul>
          {liveRisk.missing_inputs.length > 0 && (
            <div style={{ marginTop: '0.85rem' }}>
              <strong style={{ fontSize: '0.8rem', color: 'var(--ink-secondary)' }}>Missing validated inputs:</strong>
              <ul className="tier-list" style={{ marginTop: '0.3rem' }}>
                {liveRisk.missing_inputs.map((m, i) => (
                  <li key={i}>{m}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
