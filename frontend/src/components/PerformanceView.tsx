import { useCallback, useEffect, useState } from 'react';
import { Activity, Database, FlaskConical, RefreshCw } from 'lucide-react';
import type { AnalysisResponse, MetricsResponse } from '../types';
import { fetchRuntimeMetrics } from '../lib/api';

interface PerformanceViewProps {
  backendOnline: boolean;
  latestAnalysis: AnalysisResponse | null;
}

export function PerformanceView({ backendOnline, latestAnalysis }: PerformanceViewProps) {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    if (!backendOnline) {
      setError('Backend API is offline. Runtime latency telemetry below reflects the active browser-edge frame only.');
      setMetrics(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setMetrics(await fetchRuntimeMetrics());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch metrics.');
    } finally {
      setLoading(false);
    }
  }, [backendOnline]);

  useEffect(() => {
    void load();
  }, [load]);

  const summary = metrics?.latency_summary;
  const evalRep = metrics?.evaluation_report;
  const iddRep = metrics?.idd_lite_report;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
      <div className="section-header">
        <div>
          <h2>Performance, Validation &amp; Provenance</h2>
          <p>
            Every latency and accuracy value comes strictly from measured runtime frames or an executed labelled-dataset evaluation script.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => void load()} disabled={loading}>
          <RefreshCw size={15} aria-hidden="true" /> Refresh
        </button>
      </div>

      {error && (
        <div className="banner banner-info" role="status">
          {error}
        </div>
      )}

      {/* Measured Runtime Telemetry */}
      <div className="stats-grid">
        <div className="card">
          <div className="metric-label">Processed Frames (Backend)</div>
          <div className="metric-value mono">{metrics ? metrics.frames_processed_total : '—'}</div>
          <div className="metric-sub">Since backend start</div>
        </div>
        <div className="card">
          <div className="metric-label">Avg Total Latency</div>
          <div className="metric-value mono">
            {summary
              ? `${summary.avg_total_ms.toFixed(1)} ms`
              : latestAnalysis
                ? `${latestAnalysis.latency.total_ms.toFixed(1)} ms`
                : 'No data'}
          </div>
          <div className="metric-sub">
            {summary ? `p95: ${summary.p95_total_ms.toFixed(1)} ms` : latestAnalysis ? `Latest frame (${latestAnalysis.engine})` : 'Run inference to measure'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Model Detection Time</div>
          <div className="metric-value mono">
            {summary
              ? `${summary.avg_detection_ms.toFixed(1)} ms`
              : latestAnalysis
                ? `${latestAnalysis.latency.detection_ms.toFixed(1)} ms`
                : 'No data'}
          </div>
          <div className="metric-sub">Actual forward-pass duration</div>
        </div>
        <div className="card">
          <div className="metric-label">Effective Throughput</div>
          <div className="metric-value mono">
            {summary ? `${summary.avg_fps.toFixed(1)} FPS` : '—'}
          </div>
          <div className="metric-sub">Measured server pipeline FPS</div>
        </div>
      </div>

      {/* IDD-20k Lite Real Indian-Road Validation Benchmark */}
      {iddRep && (
        <section className="card card-lavender">
          <div className="card-header-row">
            <h3 className="card-title" style={{ margin: 0 }}>
              <FlaskConical size={15} aria-hidden="true" /> {iddRep.dataset} — Baseline ({iddRep.split}, {iddRep.images_evaluated} images)
            </h3>
            <span className="badge badge-blue">
              {iddRep.engine} · {iddRep.model_license}
            </span>
          </div>
          <div className="stats-grid" style={{ marginBottom: '0.85rem' }}>
            <div>
              <div className="metric-label">Vehicles Frame F1</div>
              <div className="metric-value mono">{(iddRep.frame_level_presence.vehicles_gt_id_3.f1 * 100).toFixed(1)}%</div>
              <div className="metric-sub mono">
                P={(iddRep.frame_level_presence.vehicles_gt_id_3.precision * 100).toFixed(1)}% · R=
                {(iddRep.frame_level_presence.vehicles_gt_id_3.recall * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="metric-label">Living Things Frame F1</div>
              <div className="metric-value mono">{(iddRep.frame_level_presence.living_things_gt_id_2.f1 * 100).toFixed(1)}%</div>
              <div className="metric-sub mono">
                P={(iddRep.frame_level_presence.living_things_gt_id_2.precision * 100).toFixed(1)}% · R=
                {(iddRep.frame_level_presence.living_things_gt_id_2.recall * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="metric-label">Box-Mask Overlap (≥15%)</div>
              <div className="metric-value mono">
                {iddRep.box_mask_sanity_check.hit_rate != null
                  ? `${(iddRep.box_mask_sanity_check.hit_rate * 100).toFixed(1)}%`
                  : 'N/A'}
              </div>
              <div className="metric-sub mono">
                {iddRep.box_mask_sanity_check.boxes_with_gt_overlap_ge_15pct} / {iddRep.box_mask_sanity_check.boxes_checked} boxes
              </div>
            </div>
            <div>
              <div className="metric-label">Avg CPU Latency</div>
              <div className="metric-value mono">
                {iddRep.latency_ms.avg_detection_ms != null ? `${iddRep.latency_ms.avg_detection_ms.toFixed(0)} ms` : 'N/A'}
              </div>
              <div className="metric-sub mono">
                p95: {iddRep.latency_ms.p95_detection_ms?.toFixed(0) ?? '—'} ms · geo: {iddRep.latency_ms.avg_geometry_ms?.toFixed(1) ?? '—'} ms
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.7rem' }}>
            {Object.entries(iddRep.detections_by_class).map(([cls, count]) => (
              <span key={cls} className="badge">
                <span style={{ textTransform: 'capitalize' }}>{cls}</span>
                <strong className="mono">{count}</strong>
              </span>
            ))}
          </div>

          <ul className="tier-list" style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
            {iddRep.limitations.map((lim, i) => (
              <li key={i}>{lim}</li>
            ))}
          </ul>
        </section>
      )}

      {/* Dataset Evaluation Report */}
      <section className="card">
        <h3 className="card-title">
          <FlaskConical size={15} aria-hidden="true" /> Labelled Dataset Evaluation Report
        </h3>
        {evalRep ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <div className="stats-grid">
              <div>
                <div className="metric-label">Precision</div>
                <div className="metric-value mono">{(evalRep.metrics.precision * 100).toFixed(1)}%</div>
              </div>
              <div>
                <div className="metric-label">Recall</div>
                <div className="metric-value mono">{(evalRep.metrics.recall * 100).toFixed(1)}%</div>
              </div>
              <div>
                <div className="metric-label">F1 Score</div>
                <div className="metric-value mono">{(evalRep.metrics.f1 * 100).toFixed(1)}%</div>
              </div>
              <div>
                <div className="metric-label">Distance MAE</div>
                <div className="metric-value mono">
                  {evalRep.metrics.distance_mae_m != null ? `${evalRep.metrics.distance_mae_m.toFixed(2)} m` : 'N/A'}
                </div>
              </div>
            </div>
            <p className="metric-sub" style={{ margin: 0 }}>
              Model: <code className="mono">{evalRep.model_name}</code> · Split: {evalRep.split} · Condition: {evalRep.condition} · Images: {evalRep.images_evaluated} · TP={evalRep.counts.tp}, FP={evalRep.counts.fp}, FN={evalRep.counts.fn}. {evalRep.disclaimer}
            </p>
          </div>
        ) : (
          <div style={{ fontSize: '0.85rem', color: 'var(--ink-secondary)' }}>
            <p style={{ marginTop: 0 }}>
              No evaluation report has been generated yet. SIGHTLINE never displays invented accuracy percentages. To benchmark on your own labelled footage (e.g., BDD100K, KITTI, TuSimple, IDD), run:
            </p>
            <pre
              className="mono"
              style={{
                padding: '0.75rem',
                borderRadius: 'var(--radius-sm)',
                background: 'var(--bg-subtle)',
                overflowX: 'auto',
                fontSize: '0.78rem',
              }}
            >
{`python backend/eval/evaluate.py \\
  --images ./data/val_images \\
  --labels ./data/val_labels.json \\
  --condition daylight \\
  --output backend/eval/latest_eval_report.json`}
            </pre>
          </div>
        )}
      </section>

      {/* Credits & Dataset Attribution */}
      <div className="two-col-grid">
        <section className="card">
          <h3 className="card-title">
            <Activity size={15} aria-hidden="true" /> Recent Measured Frame Samples
          </h3>
          {metrics && metrics.recent_samples.length > 0 ? (
            <div className="table-wrapper" tabIndex={0} role="region" aria-label="Measured latency samples">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Mode</th>
                    <th scope="col">Det. ms</th>
                    <th scope="col">Geo. ms</th>
                    <th scope="col">Total ms</th>
                    <th scope="col">Objects</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.recent_samples.slice(-10).reverse().map((s, idx) => (
                    <tr key={idx}>
                      <td>{s.source_mode}</td>
                      <td className="mono">{s.detection_ms.toFixed(1)}</td>
                      <td className="mono">{s.geometry_ms.toFixed(1)}</td>
                      <td className="mono">{s.total_ms.toFixed(1)}</td>
                      <td className="mono">{s.detection_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="metric-sub" style={{ margin: 0 }}>
              No backend frames measured yet.
            </p>
          )}
        </section>

        <section className="card">
          <h3 className="card-title">
            <Database size={15} aria-hidden="true" /> Model, Library &amp; Dataset Credits
          </h3>
          <ul className="tier-list">
            <li><strong>Ultralytics YOLO (YOLOv8n):</strong> Pretrained COCO 80-class detector (AGPL-3.0).</li>
            <li><strong>TensorFlow.js COCO-SSD:</strong> Client-side <code>lite_mobilenet_v2</code> fallback (Apache-2.0).</li>
            <li><strong>OpenCV &amp; FastAPI:</strong> Canny/HoughP geometry, pinhole calibration, WebSocket API.</li>
            <li><strong>Leaflet &amp; OpenStreetMap:</strong> Real GPS map tiles (&copy; OpenStreetMap contributors).</li>
            <li><strong>Reference Datasets (for external evaluation):</strong> BDD100K, KITTI, TuSimple, IDD (IIIT Hyderabad).</li>
          </ul>
        </section>
      </div>
    </div>
  );
}
