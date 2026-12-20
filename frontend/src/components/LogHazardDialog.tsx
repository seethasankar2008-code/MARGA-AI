import { useEffect, useRef, useState } from 'react';
import { MapPin, ShieldCheck, X } from 'lucide-react';
import type { AnalysisResponse, GpsState, HazardCategory, SourceMode } from '../types';
import { createHazard } from '../lib/api';

interface LogHazardDialogProps {
  open: boolean;
  onClose: () => void;
  gps: GpsState;
  sourceMode: SourceMode;
  latestAnalysis: AnalysisResponse | null;
  captureSnapshot: () => string | null;
  onSaved: (message: string) => void;
}

const CATEGORIES: Array<{ value: HazardCategory; label: string }> = [
  { value: 'restricted_visibility', label: 'Restricted Visibility / Blind Spot' },
  { value: 'sharp_curve', label: 'Sharp Curve / Sight-Line Bend' },
  { value: 'missing_lane_markings', label: 'Poor / Missing Lane Markings' },
  { value: 'pedestrian_crossing', label: 'Pedestrian Corridor Hazard' },
  { value: 'cyclist_hazard', label: 'Cyclist Corridor Hazard' },
  { value: 'animal_on_road', label: 'Animal on Road' },
  { value: 'stopped_vehicle', label: 'Stopped Vehicle Obstruction' },
  { value: 'obstacle', label: 'Other Roadway Obstacle' },
];

export function LogHazardDialog({
  open,
  onClose,
  gps,
  sourceMode,
  latestAnalysis,
  captureSnapshot,
  onSaved,
}: LogHazardDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [category, setCategory] = useState<HazardCategory>('restricted_visibility');
  const [description, setDescription] = useState('');
  const [includeSnapshot, setIncludeSnapshot] = useState(false);
  const [privacyConfirmed, setPrivacyConfirmed] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setError(null);
      setSubmitting(false);
      // Always reset snapshot opt-in and privacy confirmation per report
      setIncludeSnapshot(false);
      setPrivacyConfirmed(false);
      // Pre-select category based on actual latest observation
      if (latestAnalysis) {
        const vru = latestAnalysis.detections.find((d) => d.in_road_corridor && d.category === 'vru');
        const animal = latestAnalysis.detections.find((d) => d.in_road_corridor && d.category === 'animal');
        if (vru) {
          setCategory(vru.label === 'bicycle' ? 'cyclist_hazard' : 'pedestrian_crossing');
          setDescription(`${vru.label} observed in visible road corridor (${(vru.confidence * 100).toFixed(0)}% conf).`);
        } else if (animal) {
          setCategory('animal_on_road');
          setDescription(`${animal.label} observed in visible road corridor.`);
        } else if (latestAnalysis.road_geometry.visibility_status !== 'clear') {
          setCategory('restricted_visibility');
          setDescription(
            `Visibility proxy ${latestAnalysis.road_geometry.visibility_status.replace('_', ' ')} (${latestAnalysis.road_geometry.lighting_condition.replace('_', ' ')}).`,
          );
        } else if (latestAnalysis.road_geometry.curvature_direction === 'left' || latestAnalysis.road_geometry.curvature_direction === 'right') {
          setCategory('sharp_curve');
          setDescription(`Road curves ${latestAnalysis.road_geometry.curvature_direction}; blind region beyond visible arc.`);
        } else {
          setDescription('');
        }
      }
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open, latestAnalysis]);

  const hasValidGps = gps.latitude !== null && gps.longitude !== null && gps.location_valid;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!hasValidGps) {
      setError(
        gps.validation_reason ||
          gps.error_message ||
          'Validated GPS coordinates are required to log a road hazard. Start GPS and wait for GPS ACTIVE.',
      );
      return;
    }
    if (description.trim().length < 3) {
      setError('Provide a concise description of the observed hazard.');
      return;
    }
    if (includeSnapshot && !privacyConfirmed) {
      setError('Confirm the privacy notice before attaching a supporting image.');
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      const snapshot = includeSnapshot && privacyConfirmed ? captureSnapshot() : null;
      if (includeSnapshot && privacyConfirmed && snapshot === null) {
        setError(
          'No active camera or video frame is available to capture. Start the camera or uncheck the snapshot option.',
        );
        setSubmitting(false);
        return;
      }
      const topDet = latestAnalysis?.detections[0] ?? null;
      const evidence = latestAnalysis
        ? `Engine: ${latestAnalysis.engine}; Vis: ${latestAnalysis.road_geometry.visibility_status} (${latestAnalysis.road_geometry.visibility_index.toFixed(2)}); Sight: ${latestAnalysis.sight_distance.estimated_distance_m ?? 'unavailable'} m; Risk: ${latestAnalysis.risk.risk_level}.`
        : 'Manual observation logged without active frame analysis.';

      const result = await createHazard({
        latitude: gps.latitude!,
        longitude: gps.longitude!,
        gps_accuracy_m: gps.accuracy_m,
        gps_timestamp_ms: gps.timestamp,
        category,
        description: description.trim(),
        confidence: topDet ? topDet.confidence : latestAnalysis?.sight_distance.confidence ?? 0.5,
        source_mode: sourceMode,
        evidence_summary: evidence,
        snapshot_data_url: snapshot,
        privacy_notice_confirmed: includeSnapshot && privacyConfirmed,
        model_label: topDet?.label ?? null,
        estimated_distance_m: topDet?.estimated_distance_m ?? latestAnalysis?.sight_distance.estimated_distance_m ?? null,
      });

      onSaved(
        result.deduplicated
          ? `Merged with existing hazard #${result.hazard.id} (now ${result.hazard.report_count} reports).`
          : `Recorded new hazard #${result.hazard.id} (status: unverified).`,
      );
      onClose();
    } catch (err) {
      setError(
        err instanceof Error
          ? `Could not save to backend database: ${err.message}. Ensure the FastAPI backend is running.`
          : 'Failed to save hazard.',
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog"
      aria-labelledby="log-hazard-title"
      onClose={() => onClose()}
    >
      <div className="dialog-header">
        <h1 id="log-hazard-title">Record Observed Road Hazard</h1>
        <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close dialog">
          <X size={16} aria-hidden="true" />
        </button>
      </div>
      <form onSubmit={handleSubmit}>
        <div className="dialog-body">
          {!hasValidGps ? (
            <div className="banner banner-warning" role="alert">
              <MapPin size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
              <span>
                <strong>{gps.display_status}.</strong>{' '}
                {gps.validation_reason ||
                  gps.error_message ||
                  'SIGHTLINE never fabricates hazard coordinates. Start GPS tracking and wait for a validated fix to save a hazard record.'}
              </span>
            </div>
          ) : (
            <div className="banner banner-info">
              <MapPin size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
              <span className="mono">
                {gps.latitude!.toFixed(6)}, {gps.longitude!.toFixed(6)} (±{gps.accuracy_m ?? '?'} m)
              </span>
            </div>
          )}

          <div className="field">
            <label htmlFor="hazard-category">Hazard category</label>
            <select
              id="hazard-category"
              className="select"
              value={category}
              onChange={(e) => setCategory(e.target.value as HazardCategory)}
            >
              {CATEGORIES.map((c) => (
                <option key={c.value} value={c.value}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="hazard-desc">Observation description</label>
            <textarea
              id="hazard-desc"
              className="textarea"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Describe the observed visibility limitation or hazard..."
              required
            />
          </div>

          <div className="card" style={{ padding: '0.75rem', background: 'var(--bg-subtle)' }}>
            <label style={{ display: 'flex', alignItems: 'flex-start', gap: '0.5rem', cursor: 'pointer', fontSize: '0.83rem' }}>
              <input
                type="checkbox"
                checked={includeSnapshot}
                onChange={(e) => setIncludeSnapshot(e.target.checked)}
              />
              <span>Attach compressed frame snapshot as supporting evidence (optional)</span>
            </label>
            {includeSnapshot && (
              <label style={{ display: 'flex', alignItems: 'flex-start', gap: '0.5rem', cursor: 'pointer', fontSize: '0.8rem', marginTop: '0.55rem', color: 'var(--ink-secondary)' }}>
                <input
                  type="checkbox"
                  checked={privacyConfirmed}
                  onChange={(e) => setPrivacyConfirmed(e.target.checked)}
                />
                <span>
                  <ShieldCheck size={14} aria-hidden="true" style={{ verticalAlign: '-2px', marginRight: 4 }} />
                  I understand frames may capture people or licence plates and should be reviewed/redacted before public sharing.
                </span>
              </label>
            )}
          </div>

          <p className="field-hint" style={{ margin: 0 }}>
            Source mode tagged as <strong>{sourceMode === 'live' ? 'LIVE' : 'RECORDED VIDEO TEST'}</strong>. Reports within 40 m and 5 minutes of the same category are automatically deduplicated.
          </p>

          {error && (
            <div className="banner banner-critical" role="alert">
              {error}
            </div>
          )}
        </div>

        <div className="dialog-footer">
          <button type="button" className="btn" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="btn btn-primary" disabled={!hasValidGps || submitting}>
            {submitting ? 'Saving…' : 'Save Hazard Record'}
          </button>
        </div>
      </form>
    </dialog>
  );
}
