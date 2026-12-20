import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  AlertTriangle,
  BarChart3,
  Bell,
  Building2,
  ClipboardCheck,
  Download,
  Gauge,
  Moon,
  Plus,
  RefreshCw,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import type {
  ActionStatus,
  AuthorityActionRecord,
  AuthorityOverviewResponse,
  GpsState,
  HazardRecord,
  InfrastructureRecommendation,
  NightGuardEventRecord,
  NightGuardVerification,
  PreventiveActionType,
  PriorityTier,
  SpeedRiskEventRecord,
} from '../types';
import type { HighwaySegment, PrioritySegmentItem, SegmentRiskAssessment } from '../types/highway';
import {
  confirmNightGuardEvent,
  createAuthorityAction,
  deleteAuthorityAction,
  deleteNightGuardEvent,
  fetchAuthorityOverview,
  fetchAuthorityReport,
  fetchInfrastructureRecommendations,
  listActiveDriverAlerts,
  listAuthorityActions,
  listHazards,
  listNightGuardEvents,
  listSpeedRiskEvents,
  updateAuthorityAction,
} from '../lib/api';
import { getPrioritySegments, listHighwaySegments, listSegmentRisks } from '../lib/highwayApi';

interface AuthorityDashboardViewProps {
  backendOnline: boolean;
  gps: GpsState;
}

const STATUS_LABELS: Record<ActionStatus, string> = {
  pending_inspection: 'Pending Inspection',
  under_review: 'Under Review',
  action_assigned: 'Action Assigned',
  resolved: 'Resolved',
};

const ACTION_TYPE_OPTIONS: Array<{ value: PreventiveActionType; label: string }> = [
  { value: 'curve_warning_signs', label: 'Install curve warning signs' },
  { value: 'road_markings', label: 'Improve road markings' },
  { value: 'road_lighting', label: 'Improve lighting' },
  { value: 'pothole_repair_review', label: 'Repair potholes (field-reported)' },
  { value: 'barrier_inspection', label: 'Inspect road barriers' },
  { value: 'vegetation_clearance', label: 'Vegetation clearance' },
  { value: 'junction_visibility', label: 'Junction visibility audit' },
  { value: 'general_inspection', label: 'General engineering inspection' },
];

const PRIORITY_BADGE: Record<PriorityTier, string> = {
  critical: 'badge-risk-CRITICAL',
  high: 'badge-risk-HIGH',
  medium: 'badge-risk-MODERATE',
  low: 'badge-risk-LOW',
};

const SEG_COLORS: Record<string, string> = {
  LOW: '#059669',
  MODERATE: '#d97706',
  HIGH: '#ea580c',
  CRITICAL: '#dc2626',
  INSUFFICIENT_DATA: '#64748b',
};

export function AuthorityDashboardView({ backendOnline, gps }: AuthorityDashboardViewProps) {
  const mapElRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const segLayerRef = useRef<L.LayerGroup | null>(null);
  const hazLayerRef = useRef<L.LayerGroup | null>(null);
  const glareLayerRef = useRef<L.LayerGroup | null>(null);
  const speedLayerRef = useRef<L.LayerGroup | null>(null);

  const [overview, setOverview] = useState<AuthorityOverviewResponse | null>(null);
  const [segments, setSegments] = useState<HighwaySegment[]>([]);
  const [risks, setRisks] = useState<SegmentRiskAssessment[]>([]);
  const [hazards, setHazards] = useState<HazardRecord[]>([]);
  const [recs, setRecs] = useState<InfrastructureRecommendation[]>([]);
  const [prioritySegments, setPrioritySegments] = useState<PrioritySegmentItem[]>([]);
  const [actions, setActions] = useState<AuthorityActionRecord[]>([]);
  const [activeAlerts, setActiveAlerts] = useState<AuthorityActionRecord[]>([]);
  const [ngEvents, setNgEvents] = useState<NightGuardEventRecord[]>([]);
  const [speedEvents, setSpeedEvents] = useState<SpeedRiskEventRecord[]>([]);

  const [statusFilter, setStatusFilter] = useState<ActionStatus | ''>('');
  const [showSegmentsLayer, setShowSegmentsLayer] = useState(true);
  const [showHazardsLayer, setShowHazardsLayer] = useState(true);
  const [showGlareLayer, setShowGlareLayer] = useState(true);
  const [showSpeedLayer, setShowSpeedLayer] = useState(true);

  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  // Manual action creation form (zero fake pre-filled records)
  const [showCreate, setShowCreate] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const [newType, setNewType] = useState<PreventiveActionType>('curve_warning_signs');
  const [newPriority, setNewPriority] = useState<PriorityTier>('medium');
  const [newPriorityReason, setNewPriorityReason] = useState('');
  const [newEvidence, setNewEvidence] = useState('');
  const [newSegmentId, setNewSegmentId] = useState('');
  const [creating, setCreating] = useState(false);

  const riskById = useMemo(() => {
    const map: Record<string, SegmentRiskAssessment> = {};
    for (const r of risks) map[r.segment_id] = r;
    return map;
  }, [risks]);

  const load = useCallback(async () => {
    if (!backendOnline) {
      setOverview(null);
      setSegments([]);
      setRisks([]);
      setHazards([]);
      setRecs([]);
      setPrioritySegments([]);
      setActions([]);
      setActiveAlerts([]);
      setNgEvents([]);
      setSpeedEvents([]);
      setError('Backend API is offline or waking up. Check VITE_API_BASE_URL or ensure the FastAPI backend is running to access the Authority Dashboard.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [ov, segs, riskList, hazList, recList, prioList, actionList, alertList, ngEv, spEv] =
        await Promise.all([
          fetchAuthorityOverview().catch(() => null),
          listHighwaySegments().catch(() => [] as HighwaySegment[]),
          listSegmentRisks().catch(() => [] as SegmentRiskAssessment[]),
          listHazards().catch(() => [] as HazardRecord[]),
          fetchInfrastructureRecommendations().catch(() => [] as InfrastructureRecommendation[]),
          getPrioritySegments(10).catch(() => [] as PrioritySegmentItem[]),
          listAuthorityActions(statusFilter || undefined),
          listActiveDriverAlerts(),
          listNightGuardEvents({ include_snapshot: true, limit: 25 }).catch(() => [] as NightGuardEventRecord[]),
          listSpeedRiskEvents(30).catch(() => [] as SpeedRiskEventRecord[]),
        ]);
      setOverview(ov);
      setSegments(segs);
      setRisks(riskList);
      setHazards(hazList);
      setRecs(recList);
      setPrioritySegments(prioList);
      setActions(actionList);
      setActiveAlerts(alertList);
      setNgEvents(ngEv);
      setSpeedEvents(spEv);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Authority Dashboard data.');
    } finally {
      setLoading(false);
    }
  }, [backendOnline, statusFilter]);

  useEffect(() => {
    void load();
  }, [load]);

  // Initialize Leaflet Highway Risk Map once
  useEffect(() => {
    if (!mapElRef.current || mapRef.current) return;
    const map = L.map(mapElRef.current, {
      center: [20.5937, 78.9629], // Neutral India view until real geographic data exists
      zoom: 5,
    });
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    }).addTo(map);
    segLayerRef.current = L.layerGroup().addTo(map);
    hazLayerRef.current = L.layerGroup().addTo(map);
    glareLayerRef.current = L.layerGroup().addTo(map);
    speedLayerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      segLayerRef.current = null;
      hazLayerRef.current = null;
      glareLayerRef.current = null;
      speedLayerRef.current = null;
    };
  }, []);

  // Populate map layers strictly from real backend data
  useEffect(() => {
    const map = mapRef.current;
    const segLayer = segLayerRef.current;
    const hazLayer = hazLayerRef.current;
    const glareLayer = glareLayerRef.current;
    const speedLayer = speedLayerRef.current;
    if (!map || !segLayer || !hazLayer || !glareLayer || !speedLayer) return;

    segLayer.clearLayers();
    hazLayer.clearLayers();
    glareLayer.clearLayers();
    speedLayer.clearLayers();

    const bounds = L.latLngBounds([]);

    if (showSegmentsLayer) {
      for (const seg of segments) {
        if (seg.coordinates.length < 2) continue;
        const pts: L.LatLngExpression[] = seg.coordinates.map((c) => [c.lat, c.lon]);
        const r = riskById[seg.segment_id];
        const cat = r?.risk_category ?? 'INSUFFICIENT_DATA';
        const color = SEG_COLORS[cat] ?? '#64748b';
        L.polyline(pts, { color, weight: 5, opacity: 0.85 })
          .bindPopup(
            `<strong>${seg.road_ref || seg.road_name || seg.segment_id}</strong><br/>Category: ${cat}${r?.risk_score != null ? ` (${r.risk_score.toFixed(1)}/100)` : ''}<br/>Length: ${seg.length_m.toFixed(0)} m`,
          )
          .addTo(segLayer);
        for (const p of pts) bounds.extend(p);
      }
    }

    if (showHazardsLayer) {
      for (const h of hazards) {
        if (h.verification_status === 'dismissed') continue;
        L.circleMarker([h.latitude, h.longitude], {
          radius: 7,
          color: '#ffffff',
          weight: 2,
          fillColor: h.verification_status === 'verified' ? '#059669' : '#d97706',
          fillOpacity: 0.92,
        })
          .bindPopup(`<strong>Hazard #${h.id}: ${h.category.replace(/_/g, ' ')}</strong><br/>${h.description}`)
          .addTo(hazLayer);
        bounds.extend([h.latitude, h.longitude]);
      }
    }

    if (showGlareLayer && overview?.glare_summary) {
      for (const g of overview.glare_summary.hotspots) {
        L.circleMarker([g.latitude, g.longitude], {
          radius: Math.min(18, 7 + g.event_count * 2),
          color: '#0e7490',
          weight: 2,
          fillColor: '#06b6d4',
          fillOpacity: 0.45,
        })
          .bindPopup(
            `<strong>Glare Hotspot (${g.event_count} events)</strong><br/>Severe: ${g.severe_count} · Max score: ${g.max_glare_score}/100<br/>Confirmed hazards: ${g.confirmed_count}`,
          )
          .addTo(glareLayer);
        bounds.extend([g.latitude, g.longitude]);
      }
    }

    if (showSpeedLayer && overview) {
      for (const s of overview.speed_hotspots) {
        L.circleMarker([s.latitude, s.longitude], {
          radius: Math.min(18, 7 + s.event_count * 2),
          color: '#991b1b',
          weight: 2,
          fillColor: '#ef4444',
          fillOpacity: 0.45,
        })
          .bindPopup(
            `<strong>Speed-Risk Hotspot (${s.event_count} events)</strong><br/>Critical: ${s.critical_count}${s.avg_speed_kmh != null ? ` · Avg speed: ${s.avg_speed_kmh} km/h` : ''}<br/>Anonymized ~110 m grid cell`,
          )
          .addTo(speedLayer);
        bounds.extend([s.latitude, s.longitude]);
      }
    }

    if (bounds.isValid()) {
      map.fitBounds(bounds, { padding: [26, 26], maxZoom: 15 });
    } else if (gps.location_valid && gps.latitude !== null && gps.longitude !== null) {
      map.setView([gps.latitude, gps.longitude], 12);
    }
  }, [
    segments,
    riskById,
    hazards,
    overview,
    showSegmentsLayer,
    showHazardsLayer,
    showGlareLayer,
    showSpeedLayer,
    gps.location_valid,
    gps.latitude,
    gps.longitude,
  ]);

  const handleExportJson = async () => {
    setExporting(true);
    setError(null);
    try {
      const report = await fetchAuthorityReport();
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `marga-ai-authority-report-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setStatusNotice('Exported live JSON safety summary report.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to export JSON report.');
    } finally {
      setExporting(false);
    }
  };

  const handleExportCsv = () => {
    const header = ['id', 'title', 'action_type', 'status', 'priority', 'segment_id', 'priority_reason', 'evidence_summary', 'driver_alert_published', 'updated_at'];
    const esc = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`;
    const rows = actions.map((a) =>
      [a.id, a.title, a.action_type, a.status, a.priority, a.segment_id ?? '', a.priority_reason, a.evidence_summary, a.driver_alert_published, a.updated_at]
        .map(esc)
        .join(','),
    );
    const csv = [header.join(','), ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `marga-ai-actions-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    setStatusNotice(`Exported ${actions.length} action record(s) to CSV.`);
  };

  const handleCreateAction = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newPriorityReason.trim() || !newEvidence.trim()) {
      setError('Enter a title, priority reason, and evidence summary before creating an action.');
      return;
    }
    setCreating(true);
    setError(null);
    try {
      await createAuthorityAction({
        title: newTitle.trim(),
        action_type: newType,
        priority: newPriority,
        priority_reason: newPriorityReason.trim(),
        evidence_summary: newEvidence.trim(),
        segment_id: newSegmentId.trim() || null,
      });
      setNewTitle('');
      setNewPriorityReason('');
      setNewEvidence('');
      setNewSegmentId('');
      setShowCreate(false);
      setStatusNotice('Action record saved to pending inspection.');
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create authority action.');
    } finally {
      setCreating(false);
    }
  };

  const handleCreateFromRec = async (rec: InfrastructureRecommendation) => {
    setError(null);
    const mappedType: PreventiveActionType = rec.action_type.toLowerCase().includes('curve')
      ? 'curve_warning_signs'
      : rec.action_type.toLowerCase().includes('marking')
        ? 'road_markings'
        : rec.action_type.toLowerCase().includes('visibility')
          ? 'vegetation_clearance'
          : 'general_inspection';
    try {
      await createAuthorityAction({
        title: rec.title,
        action_type: mappedType,
        priority: rec.priority === 'high' ? 'high' : rec.priority === 'medium' ? 'medium' : 'low',
        priority_reason: `Derived from ${rec.total_observations} observation(s) (${rec.verified_observations} verified).`,
        evidence_summary: rec.rationale,
        linked_hazard_ids: rec.linked_hazard_ids,
        latitude: rec.latitude,
        longitude: rec.longitude,
      });
      setStatusNotice(`Marked "${rec.title}" for inspection.`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create ticket from recommendation.');
    }
  };

  const handleCreateFromSegment = async (seg: PrioritySegmentItem) => {
    setError(null);
    const prio: PriorityTier =
      seg.risk_category === 'CRITICAL'
        ? 'critical'
        : seg.risk_category === 'HIGH'
          ? 'high'
          : seg.risk_category === 'MODERATE'
            ? 'medium'
            : 'low';
    try {
      await createAuthorityAction({
        title: seg.top_recommended_action || `Safety review: ${seg.segment_label}`,
        action_type: seg.top_recommended_action?.toLowerCase().includes('chevron')
          ? 'curve_warning_signs'
          : seg.top_recommended_action?.toLowerCase().includes('light')
            ? 'road_lighting'
            : 'general_inspection',
        priority: prio,
        priority_reason: seg.ranking_reasons.join('; ') || `Segment screening category ${seg.risk_category}.`,
        evidence_summary: `OSM segment ${seg.segment_id} (${seg.road_classification}, ${seg.length_m.toFixed(0)} m, completeness ${(seg.evidence_completeness * 100).toFixed(0)}%).`,
        segment_id: seg.segment_id,
        latitude: seg.midpoint.lat,
        longitude: seg.midpoint.lon,
      });
      setStatusNotice(`Marked segment ${seg.segment_id} for inspection.`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create ticket from highway segment.');
    }
  };

  const handleUpdate = async (id: number, patch: Parameters<typeof updateAuthorityAction>[1]) => {
    setError(null);
    try {
      await updateAuthorityAction(id, patch);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update action.');
    }
  };

  const handleDelete = async (id: number) => {
    setError(null);
    try {
      await deleteAuthorityAction(id);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete action.');
    }
  };

  const handleConfirmNightGuard = async (id: number, status: NightGuardVerification) => {
    setError(null);
    try {
      await confirmNightGuardEvent(id, status);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update NIGHTGUARD event.');
    }
  };

  const handleDeleteNightGuard = async (id: number) => {
    setError(null);
    try {
      await deleteNightGuardEvent(id);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete NIGHTGUARD event.');
    }
  };

  const kpis = overview?.kpis;
  const ngSummary = overview?.glare_summary ?? null;
  const hasAnyTrend = Boolean(
    overview?.hourly_trend.some((b) => b.hazards + b.glare + b.speed_risk > 0),
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
      <div className="section-header">
        <div>
          <h2>Authority Dashboard — Highway Safety Management</h2>
          <p>
            Anonymized, aggregated risk intelligence across monitored road segments, speed-risk events, NIGHTGUARD glare events, and hazard reports. Independent MARGA AI portal — no official MoRTH/NHAI access or endorsement implied.
          </p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void handleExportJson()}
            disabled={exporting || !backendOnline}
          >
            <Download size={14} aria-hidden="true" />
            <span>{exporting ? 'Exporting…' : 'Export JSON'}</span>
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={handleExportCsv}
            disabled={actions.length === 0}
          >
            <Download size={14} aria-hidden="true" />
            <span>Export CSV</span>
          </button>
          <button
            type="button"
            className="btn btn-lavender btn-sm"
            onClick={() => setShowCreate((v) => !v)}
            disabled={!backendOnline}
          >
            <Plus size={14} aria-hidden="true" />
            <span>{showCreate ? 'Close Form' : 'Mark Inspection'}</span>
          </button>
          <button type="button" className="btn btn-sm" onClick={() => void load()} disabled={loading}>
            <RefreshCw size={14} aria-hidden="true" /> Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="banner banner-caution" role="alert">
          <AlertTriangle size={16} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{error}</span>
        </div>
      )}

      {statusNotice && (
        <div className="banner banner-info" role="status">
          <span>{statusNotice}</span>
        </div>
      )}

      {/* 1. Authority Overview KPIs */}
      <div className="stats-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))' }}>
        <div className="card">
          <div className="metric-label">Monitored Segments</div>
          <div className="metric-value tabular">{kpis ? kpis.total_monitored_segments : '—'}</div>
          <div className="metric-sub">Real loaded OSM segments</div>
        </div>
        <div className="card">
          <div className="metric-label">High-Risk Segments</div>
          <div className="metric-value tabular">{kpis ? kpis.high_risk_segments : '—'}</div>
          <div className="metric-sub">HIGH / CRITICAL screening tier</div>
        </div>
        <div className="card">
          <div className="metric-label">Glare-Risk Events</div>
          <div className="metric-value tabular">{kpis ? kpis.glare_risk_events : '—'}</div>
          <div className="metric-sub">NIGHTGUARD moderate/severe</div>
        </div>
        <div className="card">
          <div className="metric-label">Speed-Risk Events</div>
          <div className="metric-value tabular">{kpis ? kpis.speed_risk_events : '—'}</div>
          <div className="metric-sub">
            {overview ? `${overview.speed_risk_patterns.critical_count} critical · ${overview.speed_risk_patterns.high_count} high` : 'Anonymized HIGH/CRITICAL'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Hazard Reports</div>
          <div className="metric-value tabular">{kpis ? kpis.hazard_reports : '—'}</div>
          <div className="metric-sub">Road Hazard Memory (DB)</div>
        </div>
        <div className="card card-lavender">
          <div className="metric-label">Pending Actions</div>
          <div className="metric-value tabular">{kpis ? kpis.pending_actions : '—'}</div>
          <div className="metric-sub">{kpis ? `${kpis.published_alerts} published alert(s)` : 'Action Centre'}</div>
        </div>
      </div>

      {/* 2. Interactive Highway Risk Map */}
      <section className="card" aria-label="Interactive authority highway risk map">
        <div className="card-header-row">
          <h3 className="card-title" style={{ margin: 0 }}>
            Interactive Highway Risk Map
          </h3>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.65rem', fontSize: '0.76rem' }}>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem', cursor: 'pointer' }}>
              <input type="checkbox" checked={showSegmentsLayer} onChange={(e) => setShowSegmentsLayer(e.target.checked)} />
              Road Segments ({segments.length})
            </label>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem', cursor: 'pointer' }}>
              <input type="checkbox" checked={showHazardsLayer} onChange={(e) => setShowHazardsLayer(e.target.checked)} />
              Hazards ({hazards.filter((h) => h.verification_status !== 'dismissed').length})
            </label>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem', cursor: 'pointer' }}>
              <input type="checkbox" checked={showGlareLayer} onChange={(e) => setShowGlareLayer(e.target.checked)} />
              Glare Hotspots ({ngSummary?.hotspots.length ?? 0})
            </label>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.3rem', cursor: 'pointer' }}>
              <input type="checkbox" checked={showSpeedLayer} onChange={(e) => setShowSpeedLayer(e.target.checked)} />
              Speed Hotspots ({overview?.speed_hotspots.length ?? 0})
            </label>
          </div>
        </div>
        <div
          ref={mapElRef}
          style={{
            height: '360px',
            width: '100%',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--border-subtle)',
            overflow: 'hidden',
          }}
        />
        <div className="field-hint" style={{ marginTop: '0.45rem', display: 'flex', flexWrap: 'wrap', gap: '0.85rem' }}>
          <span>Lines: green=LOW, amber=MODERATE, orange=HIGH, red=CRITICAL, slate=INSUFFICIENT</span>
          <span>Cyan circles: NIGHTGUARD glare hotspots</span>
          <span>Red circles: anonymized speed-risk hotspots (~110 m grid)</span>
        </div>
      </section>

      {/* 3. Risk Analytics: Unified 24h Trend + Segment Risk Scores */}
      <div className="two-col-grid">
        <section className="card" aria-label="Unified 24-hour road safety event trend">
          <h3 className="card-title">
            <BarChart3 size={15} aria-hidden="true" /> Road Safety Event Trends (24h UTC)
          </h3>
          {!overview || !hasAnyTrend ? (
            <p className="field-hint" style={{ margin: 0 }}>
              No recorded hazards, NIGHTGUARD glare events, or speed-risk events yet. Trends populate strictly from real persisted events — zero fabricated charts.
            </p>
          ) : (
            <>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(24, minmax(0, 1fr))',
                  gap: '3px',
                  alignItems: 'end',
                  height: '92px',
                }}
              >
                {(() => {
                  const maxTotal = Math.max(
                    1,
                    ...overview.hourly_trend.map((b) => b.hazards + b.glare + b.speed_risk),
                  );
                  return overview.hourly_trend.map((b) => {
                    const total = b.hazards + b.glare + b.speed_risk;
                    return (
                      <div
                        key={b.hour}
                        title={`${String(b.hour).padStart(2, '0')}:00 — Speed: ${b.speed_risk}, Glare: ${b.glare}, Hazards: ${b.hazards}`}
                        style={{ display: 'flex', flexDirection: 'column', justifyContent: 'end', height: '100%' }}
                      >
                        <div
                          style={{
                            width: '100%',
                            height: `${total > 0 ? Math.max(12, (total / maxTotal) * 100) : 4}%`,
                            borderRadius: '2px',
                            overflow: 'hidden',
                            display: 'flex',
                            flexDirection: 'column-reverse',
                            background: total === 0 ? 'var(--border-subtle)' : undefined,
                          }}
                        >
                          {b.speed_risk > 0 && (
                            <div style={{ flex: b.speed_risk, background: '#ef4444' }} />
                          )}
                          {b.glare > 0 && (
                            <div style={{ flex: b.glare, background: '#0891b2' }} />
                          )}
                          {b.hazards > 0 && (
                            <div style={{ flex: b.hazards, background: '#d97706' }} />
                          )}
                        </div>
                      </div>
                    );
                  });
                })()}
              </div>
              <div className="field-hint mono" style={{ display: 'flex', justifyContent: 'space-between', marginTop: '0.25rem' }}>
                <span>00h</span>
                <span>06h</span>
                <span>12h</span>
                <span>18h</span>
                <span>23h</span>
              </div>
              <div className="field-hint" style={{ marginTop: '0.35rem', display: 'flex', gap: '0.85rem' }}>
                <span><strong style={{ color: '#ef4444' }}>■</strong> Speed-Risk</span>
                <span><strong style={{ color: '#0891b2' }}>■</strong> Glare</span>
                <span><strong style={{ color: '#d97706' }}>■</strong> Hazards</span>
              </div>
            </>
          )}
        </section>

        <section className="card" aria-label="Speed-risk patterns">
          <h3 className="card-title">
            <Gauge size={15} aria-hidden="true" /> Anonymized Speed-Risk Events ({speedEvents.length})
          </h3>
          {speedEvents.length === 0 ? (
            <p className="field-hint" style={{ margin: 0 }}>
              No HIGH or CRITICAL speed-risk events recorded yet. Events are automatically logged anonymously from driver-side risk calculations without storing driver identity or video.
            </p>
          ) : (
            <div className="scroll-list" style={{ maxBlockSize: '200px' }}>
              {speedEvents.slice(0, 10).map((ev) => (
                <div
                  key={ev.id}
                  style={{
                    padding: '0.45rem 0.6rem',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.78rem',
                    display: 'flex',
                    justifyContent: 'space-between',
                    gap: '0.5rem',
                    flexWrap: 'wrap',
                  }}
                >
                  <div>
                    <span className={`badge badge-risk-${ev.risk_level}`}>{ev.risk_level}</span>{' '}
                    <span className="mono">
                      {ev.vehicle_speed_kmh != null ? `${ev.vehicle_speed_kmh} km/h` : 'Speed N/A'}
                      {ev.stopping_margin_m != null ? ` · margin ${ev.stopping_margin_m} m` : ''}
                    </span>
                    <div className="field-hint">
                      {ev.limiting_constraint} · {ev.speed_source} · {new Date(ev.timestamp_iso).toLocaleString()}
                    </div>
                  </div>
                  {ev.segment_id && <span className="badge mono">{ev.segment_id}</span>}
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Create Action Record Form */}
      {showCreate && (
        <form className="card card-lavender" onSubmit={(e) => void handleCreateAction(e)}>
          <h3 className="card-title">Mark Location for Inspection / Preventive Action</h3>
          <div className="two-col-grid" style={{ gap: '0.75rem' }}>
            <div className="field">
              <label htmlFor="auth-title">Action Title</label>
              <input
                id="auth-title"
                className="input"
                placeholder="e.g. Inspect chevron signage near bend"
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                required
              />
            </div>
            <div className="field">
              <label htmlFor="auth-type">Preventive Action Type</label>
              <select
                id="auth-type"
                className="select"
                value={newType}
                onChange={(e) => setNewType(e.target.value as PreventiveActionType)}
              >
                {ACTION_TYPE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="auth-prio">Initial Priority</label>
              <select
                id="auth-prio"
                className="select"
                value={newPriority}
                onChange={(e) => setNewPriority(e.target.value as PriorityTier)}
              >
                <option value="critical">Critical</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="auth-seg">Segment ID (optional)</label>
              <input
                id="auth-seg"
                className="input mono"
                placeholder="e.g. osm-12345-seg-000"
                value={newSegmentId}
                onChange={(e) => setNewSegmentId(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="auth-reason">Why Prioritized</label>
              <input
                id="auth-reason"
                className="input"
                placeholder="Specific risk factor / officer rationale"
                value={newPriorityReason}
                onChange={(e) => setNewPriorityReason(e.target.value)}
                required
              />
            </div>
            <div className="field">
              <label htmlFor="auth-ev">Observed Evidence Summary</label>
              <input
                id="auth-ev"
                className="input"
                placeholder="Linked hazard ID, glare event, or field note"
                value={newEvidence}
                onChange={(e) => setNewEvidence(e.target.value)}
                required
              />
            </div>
          </div>
          <div style={{ marginTop: '0.7rem', display: 'flex', gap: '0.5rem' }}>
            <button type="submit" className="btn btn-primary" disabled={creating}>
              {creating ? 'Saving…' : 'Save Action Record'}
            </button>
            <button type="button" className="btn" onClick={() => setShowCreate(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {/* 4. Authority Action Centre */}
      <section className="card" aria-label="Authority Action Centre">
        <div className="card-header-row">
          <h3 className="card-title" style={{ margin: 0 }}>
            <ClipboardCheck size={15} aria-hidden="true" />
            Authority Action Centre — Investigation &amp; Priority Tracking
          </h3>
          <select
            className="select"
            aria-label="Filter actions by status"
            style={{ inlineSize: 'auto', minBlockSize: 32, fontSize: '0.8rem' }}
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as ActionStatus | '')}
          >
            <option value="">All statuses</option>
            <option value="pending_inspection">Pending Inspection</option>
            <option value="under_review">Under Review</option>
            <option value="action_assigned">Action Assigned</option>
            <option value="resolved">Resolved</option>
          </select>
        </div>

        {actions.length === 0 ? (
          <p className="field-hint" style={{ margin: 0 }}>
            No authority action records yet. Click <strong>Mark Inspection</strong> above or convert a hazard cluster / highway priority segment below.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
            {actions.map((act) => (
              <article
                key={act.id}
                style={{
                  padding: '0.75rem 0.85rem',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-sm)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.45rem',
                }}
              >
                <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '0.45rem', alignItems: 'center' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', alignItems: 'center' }}>
                    <strong style={{ fontSize: '0.9rem' }}>#{act.id} · {act.title}</strong>
                    <span className={`badge ${PRIORITY_BADGE[act.priority]}`}>{act.priority.toUpperCase()}</span>
                    <span className="badge badge-lavender">{STATUS_LABELS[act.status]}</span>
                    {act.driver_alert_published && act.status !== 'resolved' && (
                      <span className="badge badge-blue">
                        <Bell size={11} aria-hidden="true" /> Driver Alert Live
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => void handleDelete(act.id)}
                    aria-label={`Delete action ${act.id}`}
                  >
                    <Trash2 size={13} aria-hidden="true" />
                  </button>
                </div>

                <div style={{ fontSize: '0.8rem', color: 'var(--ink-secondary)' }}>
                  <strong>Priority reason:</strong> {act.priority_reason}
                </div>
                <div className="field-hint">
                  <strong>Evidence:</strong> {act.evidence_summary}
                  {act.segment_id ? ` · Segment: ${act.segment_id}` : ''}
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', alignItems: 'center', marginTop: '0.2rem' }}>
                  <label style={{ fontSize: '0.76rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                    Status:
                    <select
                      className="select"
                      style={{ inlineSize: 'auto', minBlockSize: 30, fontSize: '0.78rem' }}
                      value={act.status}
                      onChange={(e) => void handleUpdate(act.id, { status: e.target.value as ActionStatus })}
                    >
                      <option value="pending_inspection">Pending Inspection</option>
                      <option value="under_review">Under Review</option>
                      <option value="action_assigned">Action Assigned</option>
                      <option value="resolved">Resolved</option>
                    </select>
                  </label>
                  <label style={{ fontSize: '0.76rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                    Priority:
                    <select
                      className="select"
                      style={{ inlineSize: 'auto', minBlockSize: 30, fontSize: '0.78rem' }}
                      value={act.priority}
                      onChange={(e) => void handleUpdate(act.id, { priority: e.target.value as PriorityTier })}
                    >
                      <option value="critical">Critical</option>
                      <option value="high">High</option>
                      <option value="medium">Medium</option>
                      <option value="low">Low</option>
                    </select>
                  </label>
                  <button
                    type="button"
                    className={`btn btn-sm ${act.driver_alert_published ? '' : 'btn-lavender'}`}
                    onClick={() =>
                      void handleUpdate(act.id, {
                        driver_alert_published: !act.driver_alert_published,
                        driver_alert_message:
                          act.driver_alert_message || `Verified authority alert: ${act.title}`,
                      })
                    }
                  >
                    <Bell size={13} aria-hidden="true" />
                    <span>{act.driver_alert_published ? 'Unpublish Alert' : 'Publish Driver Alert'}</span>
                  </button>
                  <span className="field-hint mono" style={{ marginInlineStart: 'auto' }}>
                    Updated {new Date(act.updated_at).toLocaleString()}
                  </span>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      {/* Road-Segment Risk Table & Hazard Memory Evidence */}
      <div className="two-col-grid">
        <section className="card">
          <h3 className="card-title">
            <Building2 size={15} aria-hidden="true" /> Hazard-Memory Clusters ({recs.length})
          </h3>
          {recs.length === 0 ? (
            <p className="field-hint" style={{ margin: 0 }}>No hazard clusters recorded yet.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
              {recs.map((rec) => (
                <article
                  key={rec.id}
                  style={{
                    padding: '0.6rem 0.7rem',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.8rem',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: '0.4rem' }}>
                    <strong>{rec.title}</strong>
                    <span className="badge badge-lavender">{rec.priority.toUpperCase()}</span>
                  </div>
                  <div className="field-hint" style={{ margin: '0.2rem 0' }}>{rec.rationale}</div>
                  <button type="button" className="btn btn-sm" onClick={() => void handleCreateFromRec(rec)}>
                    Mark for Inspection
                  </button>
                </article>
              ))}
            </div>
          )}
        </section>

        <section className="card">
          <h3 className="card-title">
            <ShieldAlert size={15} aria-hidden="true" /> Segment Risk Scores ({prioritySegments.length})
          </h3>
          {prioritySegments.length === 0 ? (
            <p className="field-hint" style={{ margin: 0 }}>
              Load a highway corridor in <strong>Highway Intelligence</strong> to review segment-wise risk scores and mark segments for inspection.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
              {prioritySegments.slice(0, 6).map((seg) => (
                <article
                  key={seg.segment_id}
                  style={{
                    padding: '0.6rem 0.7rem',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.8rem',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: '0.4rem' }}>
                    <strong>#{seg.rank} · {seg.segment_label}</strong>
                    <span className={`badge badge-risk-${seg.risk_category}`}>{seg.risk_category}</span>
                  </div>
                  <div className="field-hint mono" style={{ margin: '0.2rem 0' }}>
                    Risk: {seg.risk_score != null ? `${seg.risk_score.toFixed(1)}/100` : 'Insufficient'} · Priority:{' '}
                    {seg.priority_score != null ? seg.priority_score.toFixed(1) : 'Withheld'}
                  </div>
                  <button type="button" className="btn btn-sm" onClick={() => void handleCreateFromSegment(seg)}>
                    Mark for Inspection
                  </button>
                </article>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* NIGHTGUARD Glare Events & Evidence */}
      <section className="card card-lavender" aria-label="NIGHTGUARD glare event intelligence">
        <div className="card-header-row">
          <h3 className="card-title" style={{ margin: 0 }}>
            <Moon size={15} aria-hidden="true" /> NIGHTGUARD — Glare Events &amp; Evidence ({ngEvents.length})
          </h3>
          <span className="badge">
            {ngSummary ? `${ngSummary.by_verification.confirmed_hazard ?? 0} confirmed` : '0 confirmed'}
          </span>
        </div>
        {ngEvents.length === 0 ? (
          <p className="field-hint" style={{ margin: 0 }}>
            No moderate or severe night-time glare events persisted yet.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
            {ngEvents.map((ev) => (
              <article
                key={ev.id}
                className="card"
                style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'center' }}
              >
                {ev.snapshot_data_url && (
                  <img
                    src={ev.snapshot_data_url}
                    alt={`NIGHTGUARD event ${ev.id} evidence`}
                    style={{ width: 108, height: 64, objectFit: 'cover', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-subtle)' }}
                  />
                )}
                <div style={{ flex: '1 1 220px', fontSize: '0.8rem' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', alignItems: 'center' }}>
                    <strong>Event #{ev.id}</strong>
                    <span className={`badge ${ev.severity === 'severe' ? 'badge-risk-CRITICAL' : 'badge-risk-HIGH'}`}>
                      {ev.severity.toUpperCase()} ({ev.glare_score.toFixed(0)}/100)
                    </span>
                    <span className={`badge ${ev.verification_status === 'confirmed_hazard' ? 'badge-risk-LOW' : 'badge'}`}>
                      {ev.verification_status.replace('_', ' ')}
                    </span>
                  </div>
                  <div className="field-hint mono" style={{ marginTop: '0.2rem' }}>
                    {new Date(ev.timestamp_iso).toLocaleString()} · Pairs: {ev.headlight_pairs_detected}
                    {ev.latitude != null && ev.longitude != null ? ` · GPS ${ev.latitude.toFixed(4)}, ${ev.longitude.toFixed(4)}` : ''}
                  </div>
                </div>
                <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                  {ev.verification_status !== 'confirmed_hazard' && (
                    <button
                      type="button"
                      className="btn btn-sm btn-lavender"
                      onClick={() => void handleConfirmNightGuard(ev.id, 'confirmed_hazard')}
                    >
                      Confirm
                    </button>
                  )}
                  <button type="button" className="btn btn-sm" onClick={() => void handleDeleteNightGuard(ev.id)}>
                    <Trash2 size={13} aria-hidden="true" />
                  </button>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      {/* Published Driver Safety Alerts */}
      <section className="card">
        <h3 className="card-title">
          <Bell size={15} aria-hidden="true" /> Published Driver Safety Alerts ({activeAlerts.length})
        </h3>
        {activeAlerts.length === 0 ? (
          <p className="field-hint" style={{ margin: 0 }}>
            No approved driver alerts published. Served strictly via <span className="mono">GET /api/authority/alerts/active</span>.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
            {activeAlerts.map((a) => (
              <div key={a.id} className="banner banner-info">
                <Bell size={15} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>{a.driver_alert_message || a.title}</strong>
                  <div className="field-hint">
                    Action #{a.id} · Priority: {a.priority.toUpperCase()} · Status: {STATUS_LABELS[a.status]}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Privacy & Non-Affiliation Footer Notice */}
      <p className="policy-disclaimer" style={{ marginTop: 0 }}>
        {overview?.privacy_notice ??
          'All authority records are anonymized and spatially aggregated (~110 m grid). No driver identity, device identifier, or raw video recording is exposed.'}{' '}
        {overview?.affiliation_notice ??
          'Independent MARGA AI analytical portal — not connected to or endorsed by MoRTH, NHAI, MeitY, or TNHD.'}
      </p>
    </div>
  );
}
