import { Eye, Layers, Compass, AlertTriangle, HelpCircle, Sliders } from 'lucide-react';
import type { AnalysisResponse, CalibrationStatus, CameraCalibration } from '../types';

interface RoadIntelligenceViewProps {
  analysis: AnalysisResponse | null;
  calibration: CameraCalibration;
  onChangeCalibration: (next: CameraCalibration) => void;
}

export function RoadIntelligenceView({
  analysis,
  calibration,
  onChangeCalibration,
}: RoadIntelligenceViewProps) {
  const geo = analysis?.road_geometry;
  const sight = analysis?.sight_distance;
  const epi = analysis?.epistemic_summary;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
      <div className="section-header">
        <div>
          <h2>Road Intelligence &amp; Sight-Distance Calibration</h2>
          <p>
            Separates directly detected ML outputs, geometric lane estimates, heuristic visibility/depth estimates, and conditions the camera cannot determine.
          </p>
        </div>
        {geo?.road_scene_status && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', alignItems: 'center' }}>
            <span
              className={`badge ${
                geo.road_scene_status === 'valid_road'
                  ? 'badge-risk-LOW'
                  : geo.road_scene_status === 'non_road_or_invalid'
                    ? 'badge-risk-MODERATE'
                    : 'badge-lavender'
              }`}
            >
              Scene: {geo.road_scene_status.replace(/_/g, ' ')}
            </span>
            {sight && (
              <span className={`badge ${sight.calibration_status === 'calibrated' ? 'badge-blue' : 'badge-lavender'}`}>
                Calibration: {sight.calibration_status.replace('_', ' ')}
              </span>
            )}
          </div>
        )}
      </div>

      {geo?.road_scene_status && geo.road_scene_status !== 'valid_road' && (
        <div
          className={`banner ${geo.road_scene_status === 'non_road_or_invalid' ? 'banner-caution' : 'banner-info'}`}
          role="status"
        >
          <AlertTriangle size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            <strong>
              {geo.road_scene_status === 'non_road_or_invalid'
                ? 'Non-road or obstructed scene detected.'
                : 'Uncertain road scene (unmarked or insufficient cues).'}
            </strong>{' '}
            {geo.road_scene_reasons?.join(' ') || 'Curve radius and sight distance are withheld until valid road geometry is confirmed.'}
          </span>
        </div>
      )}

      {/* Camera Calibration Panel */}
      <section className="card card-lavender" aria-labelledby="cal-heading">
        <div className="card-header-row">
          <h3 id="cal-heading" className="card-title" style={{ margin: 0 }}>
            <Sliders size={15} aria-hidden="true" /> Pinhole Camera Calibration Parameters
          </h3>
          <span className="field-hint">
            Used for flat-road monocular distance estimates. Set status to Uncalibrated to suppress distance output.
          </span>
        </div>
        <div className="three-col-grid">
          <div className="field">
            <label htmlFor="cal-status">Calibration status</label>
            <select
              id="cal-status"
              className="select"
              value={calibration.status}
              onChange={(e) =>
                onChangeCalibration({ ...calibration, status: e.target.value as CalibrationStatus })
              }
            >
              <option value="assumed_defaults">Assumed defaults (wider ± uncertainty)</option>
              <option value="calibrated">Field-calibrated mounting reference</option>
              <option value="uncalibrated">Uncalibrated (show "Distance unavailable")</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="cal-height">Camera height above road (m)</label>
            <input
              id="cal-height"
              type="number"
              className="input mono"
              min={0.4}
              max={3.8}
              step={0.05}
              value={calibration.camera_height_m}
              onChange={(e) =>
                onChangeCalibration({ ...calibration, camera_height_m: Math.max(0.4, Math.min(3.8, Number(e.target.value) || 1.25)) })
              }
            />
          </div>
          <div className="field">
            <label htmlFor="cal-vfov">Vertical FOV (degrees)</label>
            <input
              id="cal-vfov"
              type="number"
              className="input mono"
              min={20}
              max={110}
              step={1}
              value={calibration.vertical_fov_deg}
              onChange={(e) =>
                onChangeCalibration({ ...calibration, vertical_fov_deg: Math.max(20, Math.min(110, Number(e.target.value) || 48)) })
              }
            />
          </div>
          <div className="field">
            <label htmlFor="cal-pitch">Camera pitch downward (+deg)</label>
            <input
              id="cal-pitch"
              type="number"
              className="input mono"
              min={-20}
              max={20}
              step={0.5}
              value={calibration.pitch_deg}
              onChange={(e) =>
                onChangeCalibration({ ...calibration, pitch_deg: Math.max(-20, Math.min(20, Number(e.target.value) || 0)) })
              }
            />
          </div>
          <div className="field">
            <label htmlFor="cal-horizon">Horizon row override [0.2–0.8] (optional)</label>
            <input
              id="cal-horizon"
              type="number"
              className="input mono"
              min={0.2}
              max={0.8}
              step={0.01}
              placeholder="auto from lane vanishing point"
              value={calibration.horizon_ratio ?? ''}
              onChange={(e) =>
                onChangeCalibration({
                  ...calibration,
                  horizon_ratio: e.target.value === '' ? null : Math.max(0.2, Math.min(0.8, Number(e.target.value))),
                })
              }
            />
          </div>
        </div>
      </section>

      {/* Live Geometry & Visibility Readout */}
      <div className="stats-grid">
        <div className="card">
          <div className="metric-label">Available Sight Distance</div>
          <div className="metric-value mono">
            {sight?.estimated_distance_m != null
              ? `~${sight.estimated_distance_m.toFixed(0)} m`
              : 'Unavailable'}
          </div>
          <div className="metric-sub">
            {sight?.estimated_distance_m != null
              ? `${sight.measurement_status === 'validated' ? 'Validated' : 'Estimated (uncertain)'} · ±${sight.uncertainty_m?.toFixed(0)} m (${sight.lower_bound_m?.toFixed(0)}–${sight.upper_bound_m?.toFixed(0)} m)`
              : sight?.unavailable_reason ?? 'Start camera or upload test video'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Road Curvature</div>
          <div className="metric-value" style={{ textTransform: 'capitalize' }}>
            {geo ? geo.curvature_direction : 'Unavailable'}
          </div>
          <div className="metric-sub mono">
            {geo?.estimated_curve_radius_m != null
              ? `${geo.curve_radius_reliable ? 'Validated proxy' : 'Est. (uncertain)'} ~${geo.estimated_curve_radius_m.toFixed(0)} m`
              : 'Radius unavailable (unvalidated)'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Lane Markings</div>
          <div className="metric-value" style={{ textTransform: 'capitalize' }}>
            {geo ? geo.lane_marking_visibility : 'Unavailable'}
          </div>
          <div className="metric-sub">
            {geo ? `Left: ${geo.left_lane_detected ? 'Yes' : 'No'} · Right: ${geo.right_lane_detected ? 'Yes' : 'No'}` : 'Awaiting frame'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Visual Clarity Proxy</div>
          <div className="metric-value mono">
            {geo ? geo.visibility_index.toFixed(2) : '—'}
          </div>
          <div className="metric-sub" style={{ textTransform: 'capitalize' }}>
            {geo
              ? `${geo.visibility_status.replace(/_/g, ' ')} · ${geo.lighting_condition.replace(/_/g, ' ')}${geo.visibility_reliable === false ? ' (unreliable)' : ''}`
              : 'Awaiting frame'}
          </div>
          {geo && (geo.road_mean_luminance != null || geo.local_glare_ratio != null) && (
            <div className="metric-sub mono" style={{ marginTop: 4 }}>
              Road lum: {geo.road_mean_luminance?.toFixed(0) ?? '—'}/255 · Local glare:{' '}
              {geo.local_glare_ratio != null ? `${(geo.local_glare_ratio * 100).toFixed(1)}%` : '—'}
              {geo.dark_pixel_ratio != null ? ` · Dark: ${(geo.dark_pixel_ratio * 100).toFixed(0)}%` : ''}
            </div>
          )}
          {geo?.visibility_limitation_reasons && geo.visibility_limitation_reasons.length > 0 && (
            <div className="metric-sub" style={{ marginTop: 4, color: 'var(--risk-mod-ink)' }}>
              {geo.visibility_limitation_reasons[0]}
            </div>
          )}
        </div>
      </div>

      {/* Four-Tier Epistemic Separation */}
      <div className="two-col-grid">
        <section className="card">
          <h3 className="card-title">
            <Layers size={15} aria-hidden="true" /> Tier A — Directly Detected (ML Model)
          </h3>
          <ul className="tier-list">
            {(epi?.directly_detected ?? ['No active frame analyzed yet. Start Live Mode or Recorded Video Test Mode.']).map(
              (item, idx) => (
                <li key={idx}>{item}</li>
              ),
            )}
          </ul>
        </section>

        <section className="card">
          <h3 className="card-title">
            <Compass size={15} aria-hidden="true" /> Tier B — Geometrically Estimated (CV)
          </h3>
          <ul className="tier-list">
            {(epi?.geometrically_estimated ?? ['Lane-line HoughP & corridor geometry appear during active analysis.']).map(
              (item, idx) => (
                <li key={idx}>{item}</li>
              ),
            )}
          </ul>
          {geo?.notes && geo.notes.length > 0 && (
            <div style={{ marginTop: '0.6rem', fontSize: '0.79rem', color: 'var(--ink-muted)' }}>
              {geo.notes.map((n, i) => (
                <p key={i} style={{ margin: '0.2rem 0' }}>• {n}</p>
              ))}
            </div>
          )}
        </section>

        <section className="card">
          <h3 className="card-title">
            <Eye size={15} aria-hidden="true" /> Tier C — Estimated Depth &amp; Visibility
          </h3>
          <ul className="tier-list">
            {(epi?.estimated_depth_visibility ?? ['Pinhole distance and luminance/contrast proxy appear during active analysis.']).map(
              (item, idx) => (
                <li key={idx}>{item}</li>
              ),
            )}
          </ul>
          {sight && (
            <p className="field-hint" style={{ marginTop: '0.6rem' }}>
              Method: <code className="mono">{sight.method}</code> · Limiting factor: {sight.limiting_factor}
            </p>
          )}
        </section>

        <section className="card" style={{ borderColor: 'var(--risk-mod-border)' }}>
          <h3 className="card-title" style={{ color: 'var(--risk-mod-ink)' }}>
            <HelpCircle size={15} aria-hidden="true" /> Tier D — Cannot Be Determined by Camera
          </h3>
          <ul className="tier-list">
            {(
              epi?.undeterminable ?? [
                'Road surface friction (μ), oil, gravel depth, and tyre/brake condition',
                'Hazards occluded around blind curves, crests, vegetation, or lead vehicles',
                'Potholes, cracks, and surface defects (requires specialized trained model)',
              ]
            ).map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </section>
      </div>

      {/* Detected Objects Table */}
      <section className="card">
        <div className="card-header-row">
          <h3 className="card-title" style={{ margin: 0 }}>
            <AlertTriangle size={15} aria-hidden="true" /> Current Frame Detections
          </h3>
          <span className="badge">{analysis ? `${analysis.detections.length} object(s)` : 'No frame'}</span>
        </div>
        {analysis && analysis.detections.length > 0 ? (
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Detected objects table">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Class</th>
                  <th scope="col">Category</th>
                  <th scope="col">Confidence</th>
                  <th scope="col">In Corridor</th>
                  <th scope="col">Est. Distance</th>
                  <th scope="col">Method</th>
                </tr>
              </thead>
              <tbody>
                {analysis.detections.map((d) => (
                  <tr key={d.id}>
                    <th scope="row" style={{ textTransform: 'capitalize' }}>{d.label}</th>
                    <td>{d.category}</td>
                    <td className="mono">{(d.confidence * 100).toFixed(1)}%</td>
                    <td>{d.in_road_corridor ? 'Yes' : 'No'}</td>
                    <td className="mono">
                      {d.estimated_distance_m != null
                        ? `~${d.estimated_distance_m.toFixed(1)} m ±${d.distance_uncertainty_m?.toFixed(1)}`
                        : 'Unavailable'}
                    </td>
                    <td style={{ fontSize: '0.76rem', color: 'var(--ink-muted)' }}>
                      {d.distance_method ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="metric-sub" style={{ margin: 0 }}>
            {analysis
              ? 'No road-relevant objects detected above the configured confidence threshold in the latest frame.'
              : 'Start Live Mode or upload a recorded video to populate real model detections.'}
          </p>
        )}
      </section>
    </div>
  );
}
