import { useCallback, useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { CheckCircle2, MapPin, RefreshCw, Trash2, XCircle } from 'lucide-react';
import type { GpsState, HazardCategory, HazardRecord, VerificationStatus } from '../types';
import { deleteHazard, listHazards, verifyHazard } from '../lib/api';

interface HazardMapViewProps {
  gps: GpsState;
  backendOnline: boolean;
  onNotify: (msg: string) => void;
}

const STATUS_COLORS: Record<VerificationStatus, string> = {
  verified: '#047857',
  unverified: '#d97706',
  dismissed: '#64748b',
};

export function HazardMapView({ gps, backendOnline, onNotify }: HazardMapViewProps) {
  const mapElRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const markersLayerRef = useRef<L.LayerGroup | null>(null);
  const userMarkerRef = useRef<L.CircleMarker | null>(null);

  const [hazards, setHazards] = useState<HazardRecord[]>([]);
  const [categoryFilter, setCategoryFilter] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchList = useCallback(async () => {
    if (!backendOnline) {
      setError('Backend API is offline. Start FastAPI to access persistent Road Hazard Memory.');
      setHazards([]);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await listHazards({
        category: categoryFilter || undefined,
        status: statusFilter || undefined,
      });
      setHazards(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load hazard records.');
    } finally {
      setLoading(false);
    }
  }, [backendOnline, categoryFilter, statusFilter]);

  useEffect(() => {
    void fetchList();
  }, [fetchList]);

  // Initialize Leaflet map once
  useEffect(() => {
    if (!mapElRef.current || mapRef.current) return;
    const map = L.map(mapElRef.current, {
      center: [20.5937, 78.9629], // Neutral India view until real GPS fix arrives
      zoom: 5,
    });
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    }).addTo(map);
    const layer = L.layerGroup().addTo(map);
    mapRef.current = map;
    markersLayerRef.current = layer;

    return () => {
      map.remove();
      mapRef.current = null;
      markersLayerRef.current = null;
    };
  }, []);

  // Update live GPS user marker
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (gps.latitude !== null && gps.longitude !== null) {
      const latlng: L.LatLngExpression = [gps.latitude, gps.longitude];
      if (!userMarkerRef.current) {
        userMarkerRef.current = L.circleMarker(latlng, {
          radius: 8,
          color: '#ffffff',
          weight: 2.5,
          fillColor: '#2563eb',
          fillOpacity: 1,
        })
          .bindPopup('<strong>Your Live GPS Position</strong>')
          .addTo(map);
        map.setView(latlng, 15);
      } else {
        userMarkerRef.current.setLatLng(latlng);
      }
    }
  }, [gps.latitude, gps.longitude]);

  // Update hazard markers strictly from real DB records
  useEffect(() => {
    const layer = markersLayerRef.current;
    if (!layer) return;
    layer.clearLayers();
    for (const h of hazards) {
      const col = STATUS_COLORS[h.verification_status] ?? '#475569';
      L.circleMarker([h.latitude, h.longitude], {
        radius: 9,
        color: '#ffffff',
        weight: 2,
        fillColor: col,
        fillOpacity: 0.9,
      })
        .bindPopup(
          `<strong>${h.category.replace(/_/g, ' ')}</strong><br/>${h.description}<br/>Status: ${h.verification_status} · Reports: ${h.report_count}`,
        )
        .addTo(layer);
    }
  }, [hazards]);

  const handleVerify = async (id: number, status: VerificationStatus) => {
    try {
      await verifyHazard(id, status);
      onNotify(`Hazard #${id} marked as ${status}.`);
      await fetchList();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update hazard.');
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await deleteHazard(id);
      onNotify(`Deleted hazard #${id}.`);
      await fetchList();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete hazard.');
    }
  };

  const categories: HazardCategory[] = [
    'restricted_visibility',
    'sharp_curve',
    'missing_lane_markings',
    'pedestrian_crossing',
    'cyclist_hazard',
    'animal_on_road',
    'stopped_vehicle',
    'obstacle',
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
      <div className="section-header">
        <div>
          <h2>Road Hazard Memory Map</h2>
          <p>
            Persistent database of real user-logged GPS hazards. Zero fabricated map pins — starts empty until observations are recorded.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => void fetchList()} disabled={loading}>
          <RefreshCw size={15} aria-hidden="true" /> Refresh
        </button>
      </div>

      {error && (
        <div className="banner banner-caution" role="alert">
          {error}
        </div>
      )}

      <section className="card">
        <div className="card-header-row">
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem', alignItems: 'center' }}>
            <select
              className="select"
              aria-label="Filter hazards by category"
              style={{ inlineSize: 'auto' }}
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
            >
              <option value="">All categories</option>
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c.replace(/_/g, ' ')}
                </option>
              ))}
            </select>
            <select
              className="select"
              aria-label="Filter hazards by verification status"
              style={{ inlineSize: 'auto' }}
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
            >
              <option value="">All statuses</option>
              <option value="unverified">Unverified</option>
              <option value="verified">Verified</option>
              <option value="dismissed">Dismissed</option>
            </select>
          </div>

          <span className="badge badge-blue">
            <MapPin size={12} aria-hidden="true" />
            {hazards.length} recorded hazard(s)
          </span>
        </div>

        <div ref={mapElRef} className="hazard-map-container" aria-label="Interactive road hazard map" />
      </section>

      <section className="card">
        <h3 className="card-title">Recorded Hazard Log</h3>
        {hazards.length === 0 ? (
          <p className="metric-sub" style={{ margin: 0 }}>
            No hazards recorded matching the current filter. Use <strong>Log Hazard</strong> in Live Monitoring while GPS is active to store a real verified observation.
          </p>
        ) : (
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Recorded hazards table">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">ID</th>
                  <th scope="col">Category</th>
                  <th scope="col">Description &amp; Evidence</th>
                  <th scope="col">Coordinates</th>
                  <th scope="col">Reports</th>
                  <th scope="col">Status</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {hazards.map((h) => (
                  <tr key={h.id}>
                    <th scope="row" className="mono">#{h.id}</th>
                    <td style={{ textTransform: 'capitalize' }}>{h.category.replace(/_/g, ' ')}</td>
                    <td>
                      <div style={{ fontWeight: 500 }}>{h.description}</div>
                      <div style={{ fontSize: '0.75rem', color: 'var(--ink-muted)' }}>{h.evidence_summary}</div>
                    </td>
                    <td className="mono" style={{ fontSize: '0.78rem' }}>
                      {h.latitude.toFixed(5)}, {h.longitude.toFixed(5)}
                    </td>
                    <td className="mono">{h.report_count}</td>
                    <td>
                      <span
                        className={`badge ${
                          h.verification_status === 'verified'
                            ? 'badge-risk-LOW'
                            : h.verification_status === 'unverified'
                              ? 'badge-risk-MODERATE'
                              : ''
                        }`}
                      >
                        {h.verification_status}
                      </span>
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="btn btn-sm"
                          title="Verify hazard"
                          onClick={() => void handleVerify(h.id, 'verified')}
                        >
                          <CheckCircle2 size={13} aria-hidden="true" /> Verify
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm"
                          title="Dismiss hazard"
                          onClick={() => void handleVerify(h.id, 'dismissed')}
                        >
                          <XCircle size={13} aria-hidden="true" />
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          title="Delete hazard"
                          onClick={() => void handleDelete(h.id)}
                        >
                          <Trash2 size={13} aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
