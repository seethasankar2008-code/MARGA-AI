import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  AlertTriangle,
  Crosshair,
  Database,
  Gauge,
  Info,
  Layers,
  MapPin,
  RefreshCw,
  Search,
  ShieldAlert,
  Wrench,
  X,
} from 'lucide-react';
import type { GpsState, HazardRecord } from '../types';
import type {
  GeocodeCandidate,
  HighwayAnalysisSummary,
  HighwaySegment,
  InterventionItem,
  PrioritySegmentItem,
  SegmentRiskAssessment,
  SegmentRiskCategory,
  SegmentRiskExplanation,
  SegmentSafeSpeedResponse,
  SystemHealthResponse,
} from '../types/highway';
import {
  analyzeHighwayCorridor,
  geocodeLocation,
  getMonitoringHazards,
  getPrioritySegments,
  getSegmentInterventions,
  getSegmentRiskExplanation,
  getSegmentSafeSpeed,
  getSystemHealth,
  listHighwaySegments,
  listSegmentRisks,
} from '../lib/highwayApi';

interface HighwayIntelligenceViewProps {
  backendOnline: boolean;
  gps: GpsState;
  onStartGps: () => void;
}

const MAX_BBOX_SPAN_DEG = 0.25;
const GPS_BOX_HALF_SPAN_DEG = 0.015; // ~3.3 km x 3.3 km corridor box around live fix

interface SelectedCorridor {
  label: string;
  source: 'search' | 'gps' | 'map_view' | 'manual';
  south: number;
  west: number;
  north: number;
  east: number;
  note?: string | null;
}

function validateBboxBounds(
  south: number,
  west: number,
  north: number,
  east: number,
): string | null {
  if ([south, west, north, east].some((n) => !Number.isFinite(n))) {
    return 'All four bounding-box coordinates must be valid numbers.';
  }
  if (south < -90 || north > 90 || west < -180 || east > 180) {
    return 'Coordinates are out of valid geographic range (lat [-90, 90], lon [-180, 180]).';
  }
  if (south >= north) {
    return 'Invalid bounding box: South latitude must be less than North latitude.';
  }
  if (west >= east) {
    return 'Invalid bounding box: West longitude must be less than East longitude.';
  }
  const latSpan = north - south;
  const lonSpan = east - west;
  if (latSpan > MAX_BBOX_SPAN_DEG || lonSpan > MAX_BBOX_SPAN_DEG) {
    return `Selected area is too large (${latSpan.toFixed(3)}° × ${lonSpan.toFixed(3)}°). Maximum allowed span is ${MAX_BBOX_SPAN_DEG.toFixed(2)}° per side — zoom in or pick a smaller corridor.`;
  }
  return null;
}

const RISK_COLORS: Record<SegmentRiskCategory, string> = {
  LOW: '#059669',
  MODERATE: '#d97706',
  HIGH: '#ea580c',
  CRITICAL: '#dc2626',
  INSUFFICIENT_DATA: '#64748b',
};

const SOURCE_BADGE_MAP: Record<string, { label: string; className: string }> = {
  live_osm: { label: 'LIVE OSM', className: 'badge-blue' },
  cached_osm: { label: 'CACHED OSM', className: 'badge-lavender' },
  unavailable: { label: 'OSM UNAVAILABLE', className: 'badge' },
};

const CONN_BADGE_MAP: Record<string, { label: string; className: string }> = {
  connected: { label: 'Connected', className: 'badge-risk-LOW' },
  local_file: { label: 'Local File', className: 'badge-blue' },
  on_demand: { label: 'On Demand', className: 'badge-lavender' },
  not_connected: { label: 'Not Connected', className: 'badge-risk-INSUFFICIENT_DATA' },
};

function formatSegmentTitle(seg: HighwaySegment): string {
  const base = seg.road_ref || seg.road_name || seg.road_classification.replace(/_/g, ' ');
  return `${base} (${seg.segment_id})`;
}

export function HighwayIntelligenceView({
  backendOnline,
  gps,
  onStartGps,
}: HighwayIntelligenceViewProps) {
  const mapElRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const segmentsLayerRef = useRef<L.LayerGroup | null>(null);
  const hazardsLayerRef = useRef<L.LayerGroup | null>(null);
  const userMarkerRef = useRef<L.CircleMarker | null>(null);
  const previewRectRef = useRef<L.Rectangle | null>(null);

  // Location search & selected corridor state (zero hardcoded default place)
  const [searchQuery, setSearchQuery] = useState('');
  const [searching, setSearching] = useState(false);
  const [searchResults, setSearchResults] = useState<GeocodeCandidate[]>([]);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [selectedCorridor, setSelectedCorridor] = useState<SelectedCorridor | null>(null);
  const [awaitingGpsSelection, setAwaitingGpsSelection] = useState(false);
  const [selectionMessage, setSelectionMessage] = useState<string | null>(null);

  // Advanced manual coordinate inputs (empty by default — zero fake coordinates)
  const [southInput, setSouthInput] = useState('');
  const [westInput, setWestInput] = useState('');
  const [northInput, setNorthInput] = useState('');
  const [eastInput, setEastInput] = useState('');
  const [segmentLengthM, setSegmentLengthM] = useState(500);
  const [forceRefresh, setForceRefresh] = useState(false);

  // Backend state
  const [systemHealth, setSystemHealth] = useState<SystemHealthResponse | null>(null);
  const [lastSummary, setLastSummary] = useState<HighwayAnalysisSummary | null>(null);
  const [segments, setSegments] = useState<HighwaySegment[]>([]);
  const [risks, setRisks] = useState<SegmentRiskAssessment[]>([]);
  const [priorityList, setPriorityList] = useState<PrioritySegmentItem[]>([]);
  const [hazards, setHazards] = useState<HazardRecord[]>([]);

  // Selected segment intelligence drawer state
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<SegmentRiskExplanation | null>(null);
  const [safeSpeed, setSafeSpeed] = useState<SegmentSafeSpeedResponse | null>(null);
  const [interventions, setInterventions] = useState<InterventionItem[]>([]);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  // Manual safe-speed override controls (clearly labelled non-sensor inputs)
  const [sightOverrideInput, setSightOverrideInput] = useState('');
  const [weatherOverride, setWeatherOverride] = useState('');

  // Loading & error states
  const [loading, setLoading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const riskById = useMemo(() => {
    const map: Record<string, SegmentRiskAssessment> = {};
    for (const r of risks) map[r.segment_id] = r;
    return map;
  }, [risks]);

  const selectedSegment = useMemo(
    () => segments.find((s) => s.segment_id === selectedSegmentId) ?? null,
    [segments, selectedSegmentId],
  );

  const selectedRisk = selectedSegmentId ? riskById[selectedSegmentId] ?? null : null;

  const loadSnapshot = useCallback(async () => {
    if (!backendOnline) {
      setSystemHealth(null);
      setSegments([]);
      setRisks([]);
      setPriorityList([]);
      setHazards([]);
      setError('Backend API is offline or waking up. Check VITE_API_BASE_URL or ensure the FastAPI backend is running to load Highway Intelligence.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [health, segs, riskList, prio, haz] = await Promise.all([
        getSystemHealth(),
        listHighwaySegments(),
        listSegmentRisks(),
        getPrioritySegments(10),
        getMonitoringHazards({ limit: 500 }),
      ]);
      setSystemHealth(health);
      setSegments(segs);
      setRisks(riskList);
      setPriorityList(prio);
      setHazards(haz);
      setSelectedSegmentId((prev) => (prev && !segs.some((s) => s.segment_id === prev) ? null : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch Highway Intelligence state.');
    } finally {
      setLoading(false);
    }
  }, [backendOnline]);

  useEffect(() => {
    void loadSnapshot();
  }, [loadSnapshot]);

  // Fetch selected segment intelligence details from real endpoints
  const loadSegmentDetails = useCallback(
    async (segId: string, sightM?: number | null, weather?: string | null) => {
      if (!backendOnline) return;
      setDetailLoading(true);
      setDetailError(null);
      try {
        const [expl, spd, ints] = await Promise.all([
          getSegmentRiskExplanation(segId),
          getSegmentSafeSpeed(segId, {
            availableSightDistanceM: sightM ?? null,
            weatherCondition: weather || null,
          }),
          getSegmentInterventions(segId),
        ]);
        setExplanation(expl);
        setSafeSpeed(spd);
        setInterventions(ints);
      } catch (err) {
        setDetailError(err instanceof Error ? err.message : 'Failed to load segment details.');
        setExplanation(null);
        setSafeSpeed(null);
        setInterventions([]);
      } finally {
        setDetailLoading(false);
      }
    },
    [backendOnline],
  );

  useEffect(() => {
    if (!selectedSegmentId) {
      setExplanation(null);
      setSafeSpeed(null);
      setInterventions([]);
      setDetailError(null);
      return;
    }
    setSightOverrideInput('');
    setWeatherOverride('');
    void loadSegmentDetails(selectedSegmentId);
  }, [selectedSegmentId, loadSegmentDetails]);

  // Initialize Leaflet map once
  useEffect(() => {
    if (!mapElRef.current || mapRef.current) return;
    const map = L.map(mapElRef.current, {
      center: [20.5937, 78.9629], // Neutral India view until real segments or GPS exist
      zoom: 5,
    });
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    }).addTo(map);
    segmentsLayerRef.current = L.layerGroup().addTo(map);
    hazardsLayerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      segmentsLayerRef.current = null;
      hazardsLayerRef.current = null;
      userMarkerRef.current = null;
      previewRectRef.current = null;
    };
  }, []);

  // Draw dashed preview rectangle showing the exact selected corridor before analysis
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (previewRectRef.current) {
      previewRectRef.current.remove();
      previewRectRef.current = null;
    }
    if (!selectedCorridor) return;
    const bounds: L.LatLngBoundsExpression = [
      [selectedCorridor.south, selectedCorridor.west],
      [selectedCorridor.north, selectedCorridor.east],
    ];
    previewRectRef.current = L.rectangle(bounds, {
      color: '#2563eb',
      weight: 2,
      dashArray: '6 5',
      fillColor: '#6d5bd0',
      fillOpacity: 0.08,
    })
      .bindTooltip(`Selected area: ${selectedCorridor.label}`, { sticky: false })
      .addTo(map);
  }, [selectedCorridor]);

  // Draw live validated GPS marker when available
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (gps.location_valid && gps.latitude !== null && gps.longitude !== null) {
      const latlng: L.LatLngExpression = [gps.latitude, gps.longitude];
      if (!userMarkerRef.current) {
        userMarkerRef.current = L.circleMarker(latlng, {
          radius: 7,
          color: '#ffffff',
          weight: 2.5,
          fillColor: '#2563eb',
          fillOpacity: 1,
        })
          .bindPopup('<strong>Your Validated Live GPS Position</strong>')
          .addTo(map);
      } else {
        userMarkerRef.current.setLatLng(latlng);
      }
    } else if (userMarkerRef.current) {
      userMarkerRef.current.remove();
      userMarkerRef.current = null;
    }
  }, [gps.location_valid, gps.latitude, gps.longitude]);

  // Draw risk-coloured real highway segments
  useEffect(() => {
    const map = mapRef.current;
    const layer = segmentsLayerRef.current;
    if (!map || !layer) return;
    layer.clearLayers();

    if (segments.length === 0) return;

    const bounds = L.latLngBounds([]);
    for (const seg of segments) {
      if (seg.coordinates.length < 2) continue;
      const latlngs: L.LatLngExpression[] = seg.coordinates.map((c) => [c.lat, c.lon]);
      const risk = riskById[seg.segment_id];
      const category: SegmentRiskCategory = risk?.risk_category ?? 'INSUFFICIENT_DATA';
      const color = RISK_COLORS[category];
      const isSelected = seg.segment_id === selectedSegmentId;

      const line = L.polyline(latlngs, {
        color,
        weight: isSelected ? 8 : 5,
        opacity: isSelected ? 1 : 0.85,
      });

      const scoreText = risk?.risk_score != null ? `${risk.risk_score.toFixed(1)}/100` : 'Insufficient Data';
      line.bindTooltip(
        `<strong>${formatSegmentTitle(seg)}</strong><br/>${seg.road_classification} · ${seg.length_m.toFixed(0)} m<br/>Risk: ${category} (${scoreText})`,
        { sticky: true },
      );
      line.on('click', () => {
        setSelectedSegmentId(seg.segment_id);
      });
      line.addTo(layer);

      for (const ll of latlngs) bounds.extend(ll);
    }

    if (bounds.isValid() && !selectedSegmentId) {
      map.fitBounds(bounds, { padding: [28, 28], maxZoom: 16 });
    }
  }, [segments, riskById, selectedSegmentId]);

  // Draw real logged hazards from /api/monitoring/hazards
  useEffect(() => {
    const layer = hazardsLayerRef.current;
    if (!layer) return;
    layer.clearLayers();
    for (const h of hazards) {
      if (h.verification_status === 'dismissed') continue;
      const fill = h.verification_status === 'verified' ? '#047857' : '#d97706';
      L.circleMarker([h.latitude, h.longitude], {
        radius: 6,
        color: '#ffffff',
        weight: 1.5,
        fillColor: fill,
        fillOpacity: 0.95,
      })
        .bindPopup(
          `<strong>Hazard #${h.id}: ${h.category.replace(/_/g, ' ')}</strong><br/>${h.description}<br/>Status: ${h.verification_status}`,
        )
        .addTo(layer);
    }
  }, [hazards]);

  // Focus map on selected segment
  const handleSelectSegment = (segId: string) => {
    setSelectedSegmentId(segId);
    const map = mapRef.current;
    const seg = segments.find((s) => s.segment_id === segId);
    if (map && seg) {
      map.setView([seg.midpoint.lat, seg.midpoint.lon], Math.max(map.getZoom(), 15));
    }
  };

  const applyCorridor = useCallback(
    (corridor: SelectedCorridor, fitMap = true) => {
      setSelectedCorridor(corridor);
      setSouthInput(corridor.south.toFixed(5));
      setWestInput(corridor.west.toFixed(5));
      setNorthInput(corridor.north.toFixed(5));
      setEastInput(corridor.east.toFixed(5));
      setError(null);
      setSearchError(null);
      if (fitMap && mapRef.current) {
        mapRef.current.fitBounds(
          [
            [corridor.south, corridor.west],
            [corridor.north, corridor.east],
          ],
          { padding: [28, 28], maxZoom: 15 },
        );
      }
    },
    [],
  );

  // Fulfill pending "Use Live GPS Area" request once a validated fix arrives (or report exact error)
  useEffect(() => {
    if (!awaitingGpsSelection) return;
    if (gps.location_valid && gps.latitude !== null && gps.longitude !== null) {
      const south = Math.max(-90, Number((gps.latitude - GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const west = Math.max(-180, Number((gps.longitude - GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const north = Math.min(90, Number((gps.latitude + GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const east = Math.min(180, Number((gps.longitude + GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const accTxt = gps.accuracy_m !== null ? `±${gps.accuracy_m.toFixed(0)} m` : 'accuracy unverified';
      applyCorridor({
        label: `Live GPS Area (${gps.latitude.toFixed(4)}, ${gps.longitude.toFixed(4)})`,
        source: 'gps',
        south,
        west,
        north,
        east,
        note: `Generated from validated live geolocation fix (${accTxt}).`,
      });
      setSelectionMessage(`Live GPS area ready (${accTxt}). Click Analyze Corridor to query roads.`);
      setAwaitingGpsSelection(false);
    } else if (gps.status === 'denied' || gps.status === 'unavailable' || gps.status === 'error') {
      setError(gps.error_message || 'Unable to obtain live GPS location.');
      setSelectionMessage(null);
      setAwaitingGpsSelection(false);
    } else if (gps.latitude !== null && !gps.location_valid && gps.validation_reason) {
      setError(`Live GPS fix rejected: ${gps.validation_reason}`);
      setSelectionMessage(null);
      setAwaitingGpsSelection(false);
    }
  }, [awaitingGpsSelection, gps, applyCorridor]);

  const handleSearchLocation = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = searchQuery.trim();
    setSearchError(null);
    setSelectionMessage(null);
    setError(null);
    if (!backendOnline) {
      setSearchError('Backend API is offline or waking up. Check VITE_API_BASE_URL or ensure the FastAPI backend is running to search locations.');
      return;
    }
    if (q.length < 2) {
      setSearchError('Enter at least 2 characters (district, town, highway, or place name).');
      return;
    }
    setSearching(true);
    try {
      const res = await geocodeLocation(q, 5);
      if (res.status === 'unavailable') {
        setSearchResults([]);
        setSearchError(res.error_message || 'Geocoding service is currently unavailable.');
        return;
      }
      if (res.status === 'no_results' || res.results.length === 0) {
        setSearchResults([]);
        setSearchError(res.error_message || `No locations matched "${q}".`);
        return;
      }
      setSearchResults(res.results);
      if (res.results.length === 1) {
        handleSelectGeocodeCandidate(res.results[0]);
      }
    } catch (err) {
      setSearchResults([]);
      setSearchError(err instanceof Error ? err.message : 'Location search failed due to a network error.');
    } finally {
      setSearching(false);
    }
  };

  const handleSelectGeocodeCandidate = (cand: GeocodeCandidate) => {
    const err = validateBboxBounds(cand.south, cand.west, cand.north, cand.east);
    if (err) {
      setSearchError(err);
      return;
    }
    applyCorridor({
      label: cand.display_name,
      source: 'search',
      south: cand.south,
      west: cand.west,
      north: cand.north,
      east: cand.east,
      note: cand.bbox_adjusted ? cand.adjustment_note : null,
    });
    setSelectionMessage(
      cand.bbox_adjusted && cand.adjustment_note
        ? `Location resolved (${cand.adjustment_note}). Review the preview box on the map, then click Analyze Corridor.`
        : 'Location resolved. Review the preview box on the map, then click Analyze Corridor.',
    );
  };

  const handleUseCurrentMapView = () => {
    const map = mapRef.current;
    if (!map) return;
    setAwaitingGpsSelection(false);
    setSelectionMessage(null);
    const b = map.getBounds();
    const south = Number(b.getSouth().toFixed(5));
    const west = Number(b.getWest().toFixed(5));
    const north = Number(b.getNorth().toFixed(5));
    const east = Number(b.getEast().toFixed(5));
    const bboxErr = validateBboxBounds(south, west, north, east);
    if (bboxErr) {
      setError(`Current map view cannot be used yet: ${bboxErr}`);
      return;
    }
    const center = b.getCenter();
    applyCorridor(
      {
        label: `Current Map View (center ${center.lat.toFixed(4)}, ${center.lng.toFixed(4)})`,
        source: 'map_view',
        south,
        west,
        north,
        east,
        note: 'Derived directly from visible Leaflet map bounds.',
      },
      false,
    );
    setSelectionMessage('Current map bounds selected. Click Analyze Corridor to query roads.');
  };

  const handleUseGpsBox = () => {
    setError(null);
    setSearchError(null);
    setSelectionMessage(null);
    if (gps.location_valid && gps.latitude !== null && gps.longitude !== null) {
      const south = Math.max(-90, Number((gps.latitude - GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const west = Math.max(-180, Number((gps.longitude - GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const north = Math.min(90, Number((gps.latitude + GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const east = Math.min(180, Number((gps.longitude + GPS_BOX_HALF_SPAN_DEG).toFixed(5)));
      const accTxt = gps.accuracy_m !== null ? `±${gps.accuracy_m.toFixed(0)} m` : 'accuracy unverified';
      applyCorridor({
        label: `Live GPS Area (${gps.latitude.toFixed(4)}, ${gps.longitude.toFixed(4)})`,
        source: 'gps',
        south,
        west,
        north,
        east,
        note: `Generated from validated live geolocation fix (${accTxt}).`,
      });
      setSelectionMessage(`Live GPS area ready (${accTxt}). Click Analyze Corridor to query roads.`);
      return;
    }
    // Automatically request real browser geolocation permission and wait for a validated fix
    setAwaitingGpsSelection(true);
    setSelectionMessage('Requesting live GPS location permission and validating accuracy…');
    onStartGps();
  };

  const handleApplyManualCoords = () => {
    setAwaitingGpsSelection(false);
    setSelectionMessage(null);
    const south = Number.parseFloat(southInput);
    const west = Number.parseFloat(westInput);
    const north = Number.parseFloat(northInput);
    const east = Number.parseFloat(eastInput);
    const bboxErr = validateBboxBounds(south, west, north, east);
    if (bboxErr) {
      setError(bboxErr);
      return;
    }
    applyCorridor({
      label: `Manual Bounds (${south.toFixed(4)}, ${west.toFixed(4)} → ${north.toFixed(4)}, ${east.toFixed(4)})`,
      source: 'manual',
      south: Number(south.toFixed(5)),
      west: Number(west.toFixed(5)),
      north: Number(north.toFixed(5)),
      east: Number(east.toFixed(5)),
    });
    setSelectionMessage('Manual bounding box validated and previewed on the map.');
  };

  const handleAnalyze = async () => {
    if (!backendOnline) {
      setError('Backend API is offline. Cannot request OpenStreetMap corridor analysis.');
      return;
    }
    let south: number;
    let west: number;
    let north: number;
    let east: number;

    if (selectedCorridor) {
      ({ south, west, north, east } = selectedCorridor);
    } else if (southInput.trim() && westInput.trim() && northInput.trim() && eastInput.trim()) {
      south = Number.parseFloat(southInput);
      west = Number.parseFloat(westInput);
      north = Number.parseFloat(northInput);
      east = Number.parseFloat(eastInput);
    } else {
      setError(
        'Select a corridor first by searching a location, clicking "Use Live GPS Area", zooming the map and clicking "Use Current Map View", or entering coordinates under Advanced.',
      );
      return;
    }

    const bboxErr = validateBboxBounds(south, west, north, east);
    if (bboxErr) {
      setError(bboxErr);
      return;
    }

    setAnalyzing(true);
    setError(null);
    setSelectedSegmentId(null);
    try {
      const summary = await analyzeHighwayCorridor({
        south,
        west,
        north,
        east,
        segment_length_m: segmentLengthM,
        force_refresh: forceRefresh,
      });
      setLastSummary(summary);
      await loadSnapshot();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Corridor analysis request failed.');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleApplySpeedOverrides = () => {
    if (!selectedSegmentId) return;
    const parsedSight = sightOverrideInput.trim() ? Number.parseFloat(sightOverrideInput) : null;
    const validSight = parsedSight !== null && Number.isFinite(parsedSight) && parsedSight > 0 ? parsedSight : null;
    void loadSegmentDetails(selectedSegmentId, validSight, weatherOverride || null);
  };

  const sourceStatus = lastSummary?.source_status ?? systemHealth?.last_osm_source_status ?? 'unavailable';
  const sourceBadge = SOURCE_BADGE_MAP[sourceStatus] ?? SOURCE_BADGE_MAP.unavailable;
  const provenanceEntries = lastSummary?.provenance ?? systemHealth?.provenance ?? [];

  const categoryCounts = useMemo(() => {
    const counts: Record<SegmentRiskCategory, number> = {
      CRITICAL: 0,
      HIGH: 0,
      MODERATE: 0,
      LOW: 0,
      INSUFFICIENT_DATA: 0,
    };
    for (const r of risks) counts[r.risk_category] += 1;
    return counts;
  }, [risks]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
      <div className="section-header">
        <div>
          <h2>District-Level Highway Intelligence</h2>
          <p>
            Segment-level OpenStreetMap geometry, explainable rule-based risk screening, dynamic safe-speed advisory, and authority prioritization. Zero fabricated highways or crash counts.
          </p>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', alignItems: 'center' }}>
          <span className={`badge ${sourceBadge.className}`}>{sourceBadge.label}</span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void loadSnapshot()}
            disabled={loading || !backendOnline}
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{loading ? 'Refreshing…' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      {/* Honest system / error banners */}
      {!backendOnline && (
        <div className="banner banner-critical" role="alert">
          <AlertTriangle size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Backend API Offline:</strong> Ensure the FastAPI backend is running and reachable (if deployed, it may take 30–60 s to wake from sleep) to connect MARGA AI Highway Intelligence endpoints.
          </div>
        </div>
      )}

      {error && (
        <div className="banner banner-warning" role="alert">
          <AlertTriangle size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <div>{error}</div>
        </div>
      )}

      {lastSummary?.source_status === 'unavailable' && (
        <div className="banner banner-caution" role="status">
          <Info size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>OpenStreetMap Overpass Unavailable:</strong> {lastSummary.error_message || 'No road data returned.'}{' '}
            No fabricated highways, risk scores, or priority rankings have been inserted.
          </div>
        </div>
      )}

      {lastSummary?.source_status === 'cached_osm' && (
        <div className="banner banner-info" role="status">
          <Info size={18} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Serving Cached OpenStreetMap Data:</strong> Retrieved at{' '}
            <span className="mono">{lastSummary.retrieved_at}</span>
            {lastSummary.error_message ? ` — ${lastSummary.error_message}` : ''}.
          </div>
        </div>
      )}

      {/* KPI summary row */}
      <div className="stats-grid">
        <div className="card">
          <div className="metric-label">Loaded Segments</div>
          <div className="metric-value tabular">{segments.length}</div>
          <div className="metric-sub">
            {systemHealth?.corridor_loaded ? `Last source: ${sourceBadge.label}` : 'No corridor loaded yet'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">High / Critical</div>
          <div className="metric-value tabular">
            {segments.length > 0 ? categoryCounts.HIGH + categoryCounts.CRITICAL : '—'}
          </div>
          <div className="metric-sub">
            {segments.length > 0
              ? `${categoryCounts.CRITICAL} critical · ${categoryCounts.HIGH} high`
              : 'Awaiting real OSM analysis'}
          </div>
        </div>
        <div className="card">
          <div className="metric-label">Insufficient Data</div>
          <div className="metric-value tabular">
            {segments.length > 0 ? categoryCounts.INSUFFICIENT_DATA : '—'}
          </div>
          <div className="metric-sub">Withheld rather than fabricated</div>
        </div>
        <div className="card">
          <div className="metric-label">Logged Hazards (DB)</div>
          <div className="metric-value tabular">{systemHealth ? systemHealth.hazards_count : '—'}</div>
          <div className="metric-sub">
            Shared SQLite Hazard Memory{systemHealth ? ` · ${systemHealth.unmatched_hazards_count} outside corridor` : ''}
          </div>
        </div>
      </div>

      {/* Corridor Selection & Analysis Card */}
      <section className="card card-lavender" aria-label="Select and analyze highway corridor">
        <div className="card-header-row">
          <h3 className="card-title" style={{ margin: 0 }}>
            <Layers size={15} aria-hidden="true" />
            Select District Highway Corridor
          </h3>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleUseGpsBox}
              disabled={awaitingGpsSelection}
              title="Request live browser geolocation, validate accuracy, and generate a bounded corridor"
            >
              <Crosshair size={13} aria-hidden="true" />
              <span>{awaitingGpsSelection ? 'Acquiring GPS…' : 'Use Live GPS Area'}</span>
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleUseCurrentMapView}
              title="Derive corridor bounds from the currently visible Leaflet map area"
            >
              <MapPin size={13} aria-hidden="true" />
              <span>Use Current Map View</span>
            </button>
          </div>
        </div>

        {/* Primary UX: Search by district, town, highway, or place name */}
        <form
          onSubmit={(e) => void handleSearchLocation(e)}
          style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem', alignItems: 'end' }}
        >
          <div className="field" style={{ flex: '1 1 280px' }}>
            <label htmlFor="hw-search">Search District, Town, Highway, or Place</label>
            <input
              id="hw-search"
              className="input"
              type="search"
              placeholder="e.g. NH-44 Nagpur, Warangal, Ooty ghat road, Tumakuru…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </div>
          <button type="submit" className="btn btn-lavender" disabled={searching || !backendOnline}>
            <Search size={14} aria-hidden="true" />
            <span>{searching ? 'Searching…' : 'Find Location'}</span>
          </button>
        </form>

        {searchError && (
          <div className="banner banner-warning" role="alert" style={{ marginTop: '0.7rem' }}>
            <AlertTriangle size={16} aria-hidden="true" style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{searchError}</span>
          </div>
        )}

        {/* Matching geocoded results */}
        {searchResults.length > 0 && (
          <div style={{ marginTop: '0.7rem' }}>
            <div className="field-hint" style={{ marginBottom: '0.35rem' }}>
              Select a resolved location (OpenStreetMap Nominatim):
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
              {searchResults.map((cand) => {
                const isActive =
                  selectedCorridor?.source === 'search' && selectedCorridor.label === cand.display_name;
                return (
                  <button
                    key={cand.place_id}
                    type="button"
                    onClick={() => handleSelectGeocodeCandidate(cand)}
                    style={{
                      textAlign: 'left',
                      padding: '0.55rem 0.75rem',
                      borderRadius: 'var(--radius-sm)',
                      border: `1px solid ${isActive ? 'var(--accent-blue)' : 'var(--border-subtle)'}`,
                      background: isActive ? 'var(--bg-blue-tint)' : 'var(--bg-surface)',
                      cursor: 'pointer',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: '0.5rem', flexWrap: 'wrap' }}>
                      <strong style={{ fontSize: '0.84rem' }}>{cand.display_name}</strong>
                      {cand.place_type && <span className="badge">{cand.place_type.replace(/_/g, ' ')}</span>}
                    </div>
                    <div className="field-hint mono" style={{ marginTop: '0.15rem' }}>
                      Bounds: {cand.south.toFixed(4)}, {cand.west.toFixed(4)} → {cand.north.toFixed(4)}, {cand.east.toFixed(4)}
                      {cand.bbox_adjusted ? ' (adjusted within 0.25° limit)' : ''}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Resolved selected area summary & Analyze trigger */}
        <div
          style={{
            marginTop: '0.85rem',
            padding: '0.75rem 0.85rem',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--border-subtle)',
            background: 'var(--bg-surface)',
            display: 'flex',
            flexWrap: 'wrap',
            gap: '0.85rem',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <div style={{ flex: '1 1 280px', minWidth: 0 }}>
            <div className="metric-label">Selected Analysis Area</div>
            {selectedCorridor ? (
              <>
                <div style={{ fontWeight: 600, fontSize: '0.88rem', marginTop: '0.15rem' }}>
                  {selectedCorridor.label}
                </div>
                <div className="field-hint mono" style={{ marginTop: '0.15rem' }}>
                  S {selectedCorridor.south.toFixed(5)}, W {selectedCorridor.west.toFixed(5)} · N{' '}
                  {selectedCorridor.north.toFixed(5)}, E {selectedCorridor.east.toFixed(5)} (
                  {(selectedCorridor.north - selectedCorridor.south).toFixed(3)}° ×{' '}
                  {(selectedCorridor.east - selectedCorridor.west).toFixed(3)}°)
                </div>
                {selectedCorridor.note && (
                  <div className="field-hint" style={{ marginTop: '0.2rem' }}>{selectedCorridor.note}</div>
                )}
              </>
            ) : (
              <div className="field-hint" style={{ marginTop: '0.15rem' }}>
                No location selected yet. Search for a place/highway above, use live GPS, or zoom the map and click <em>Use Current Map View</em>.
              </div>
            )}
            {selectionMessage && (
              <div className="field-hint" style={{ marginTop: '0.25rem', color: 'var(--accent-blue-ink)' }}>
                {selectionMessage}
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.65rem', alignItems: 'end' }}>
            <div className="field" style={{ minWidth: '130px' }}>
              <label htmlFor="hw-len">Segment Length</label>
              <select
                id="hw-len"
                className="select"
                value={segmentLengthM}
                onChange={(e) => setSegmentLengthM(Number(e.target.value))}
              >
                <option value={200}>200 m</option>
                <option value={300}>300 m</option>
                <option value={500}>500 m</option>
                <option value={750}>750 m</option>
                <option value={1000}>1000 m</option>
              </select>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
              <label style={{ fontSize: '0.78rem', display: 'flex', alignItems: 'center', gap: '0.4rem', cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={forceRefresh}
                  onChange={(e) => setForceRefresh(e.target.checked)}
                />
                Force live refresh
              </label>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleAnalyze()}
                disabled={analyzing || !backendOnline || !selectedCorridor}
              >
                {analyzing ? 'Querying Overpass…' : 'Analyze Corridor'}
              </button>
            </div>
          </div>
        </div>

        {/* Expandable Advanced Manual Coordinates Section */}
        <details style={{ marginTop: '0.7rem' }}>
          <summary style={{ cursor: 'pointer', fontSize: '0.8rem', fontWeight: 600, color: 'var(--ink-secondary)' }}>
            Advanced: Enter Coordinates Manually
          </summary>
          <div
            style={{
              marginTop: '0.6rem',
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
              gap: '0.65rem',
              alignItems: 'end',
            }}
          >
            <div className="field">
              <label htmlFor="hw-south">South Lat</label>
              <input
                id="hw-south"
                className="input mono"
                type="number"
                step="any"
                placeholder="Latitude"
                value={southInput}
                onChange={(e) => setSouthInput(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="hw-west">West Lon</label>
              <input
                id="hw-west"
                className="input mono"
                type="number"
                step="any"
                placeholder="Longitude"
                value={westInput}
                onChange={(e) => setWestInput(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="hw-north">North Lat</label>
              <input
                id="hw-north"
                className="input mono"
                type="number"
                step="any"
                placeholder="Latitude"
                value={northInput}
                onChange={(e) => setNorthInput(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="hw-east">East Lon</label>
              <input
                id="hw-east"
                className="input mono"
                type="number"
                step="any"
                placeholder="Longitude"
                value={eastInput}
                onChange={(e) => setEastInput(e.target.value)}
              />
            </div>
            <button type="button" className="btn btn-sm" onClick={handleApplyManualCoords}>
              Apply Coordinates
            </button>
          </div>
        </details>

        <p className="field-hint" style={{ margin: '0.55rem 0 0' }}>
          Max bounding-box span is 0.25° per side to protect Overpass API limits. Location search uses OpenStreetMap Nominatim. If Overpass or geocoding is unavailable, MARGA AI reports it honestly with zero fabricated data.
        </p>
      </section>

      {/* Main Split: Interactive Map + Top 10 Priority Segments */}
      <div className="monitor-grid">
        <section className="card" aria-label="Interactive highway risk map">
          <div className="card-header-row">
            <h3 className="card-title" style={{ margin: 0 }}>
              Interactive Highway Risk Map
            </h3>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', fontSize: '0.72rem' }}>
              {(['LOW', 'MODERATE', 'HIGH', 'CRITICAL', 'INSUFFICIENT_DATA'] as SegmentRiskCategory[]).map((cat) => (
                <span key={cat} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.28rem' }}>
                  <span
                    aria-hidden="true"
                    style={{
                      width: 10,
                      height: 4,
                      borderRadius: 2,
                      background: RISK_COLORS[cat],
                      display: 'inline-block',
                    }}
                  />
                  {cat.replace('_', ' ')}
                </span>
              ))}
            </div>
          </div>

          <div
            ref={mapElRef}
            style={{
              height: '420px',
              width: '100%',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border-subtle)',
              overflow: 'hidden',
            }}
          />

          {segments.length === 0 && (
            <p className="field-hint" style={{ margin: '0.6rem 0 0' }}>
              No highway segments currently loaded. Enter a real bounding box above (or click <em>Use Live GPS Area</em> / <em>Use Current Map View</em>) and run <strong>Analyze Corridor</strong>.
            </p>
          )}
        </section>

        <section className="card" aria-label="Top 10 priority highway segments">
          <div className="card-header-row">
            <h3 className="card-title" style={{ margin: 0 }}>
              <ShieldAlert size={15} aria-hidden="true" />
              Top 10 Priority Segments
            </h3>
            <span className="badge">{priorityList.length} ranked</span>
          </div>

          {priorityList.length === 0 ? (
            <div
              style={{
                padding: '1.5rem 1rem',
                textAlign: 'center',
                border: '1px dashed var(--border-strong)',
                borderRadius: 'var(--radius-sm)',
                color: 'var(--ink-muted)',
                fontSize: '0.85rem',
              }}
            >
              <strong>No priority segments yet.</strong>
              <p style={{ margin: '0.4rem 0 0' }}>
                Priority rankings are computed only from real analyzed OpenStreetMap segments and linked SQLite hazard observations.
              </p>
            </div>
          ) : (
            <div className="scroll-list" style={{ maxBlockSize: '420px' }}>
              {priorityList.map((item) => {
                const isSelected = item.segment_id === selectedSegmentId;
                return (
                  <button
                    key={item.segment_id}
                    type="button"
                    onClick={() => handleSelectSegment(item.segment_id)}
                    style={{
                      textAlign: 'left',
                      padding: '0.7rem 0.8rem',
                      borderRadius: 'var(--radius-sm)',
                      border: `1px solid ${isSelected ? 'var(--accent-blue)' : 'var(--border-subtle)'}`,
                      background: isSelected ? 'var(--bg-blue-tint)' : 'var(--bg-surface)',
                      cursor: 'pointer',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '0.3rem',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.4rem' }}>
                      <strong style={{ fontSize: '0.84rem' }}>
                        #{item.rank} · {item.segment_label}
                      </strong>
                      <span className={`badge badge-risk-${item.risk_category}`}>
                        {item.risk_category.replace('_', ' ')}
                      </span>
                    </div>
                    <div style={{ fontSize: '0.76rem', color: 'var(--ink-muted)', display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
                      <span className="mono">
                        Priority: {item.priority_score != null ? item.priority_score.toFixed(1) : 'Withheld'}
                      </span>
                      <span className="mono">
                        Risk: {item.risk_score != null ? item.risk_score.toFixed(1) : 'N/A'}
                      </span>
                      <span>Completeness: {(item.evidence_completeness * 100).toFixed(0)}%</span>
                      <span>{item.length_m.toFixed(0)} m</span>
                    </div>
                    {item.top_recommended_action && (
                      <div style={{ fontSize: '0.75rem', color: 'var(--ink-secondary)' }}>
                        Action: {item.top_recommended_action}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Segment Intelligence Drawer / Panel */}
      {selectedSegment && (
        <section className="card" aria-label="Selected segment intelligence">
          <div className="card-header-row">
            <div>
              <h3 className="card-title" style={{ margin: 0 }}>
                Segment Intelligence — {formatSegmentTitle(selectedSegment)}
              </h3>
              <p className="field-hint" style={{ margin: '0.2rem 0 0' }}>
                {selectedSegment.road_classification} · {selectedSegment.length_m.toFixed(1)} m · Source: {selectedSegment.data_source}
              </p>
            </div>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
              {selectedRisk && (
                <span className={`badge badge-risk-${selectedRisk.risk_category}`}>
                  {selectedRisk.risk_category.replace('_', ' ')}
                  {selectedRisk.risk_score != null ? ` (${selectedRisk.risk_score.toFixed(1)}/100)` : ''}
                </span>
              )}
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setSelectedSegmentId(null)}
                aria-label="Close segment intelligence panel"
              >
                <X size={14} aria-hidden="true" />
                <span>Close</span>
              </button>
            </div>
          </div>

          {detailError && (
            <div className="banner banner-warning" role="alert" style={{ marginBottom: '0.85rem' }}>
              <AlertTriangle size={16} aria-hidden="true" />
              <span>{detailError}</span>
            </div>
          )}

          {detailLoading ? (
            <p className="field-hint">Loading explanation, safe-speed advisory, and interventions…</p>
          ) : (
            <div className="two-col-grid">
              {/* Explainable AI & Geometry */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                <div className="card card-lavender">
                  <h4 className="card-title">Explainable AI Risk Narrative</h4>
                  {explanation ? (
                    <>
                      <p style={{ margin: '0 0 0.5rem', fontWeight: 600, fontSize: '0.9rem' }}>
                        {explanation.headline}
                      </p>
                      <p style={{ margin: '0 0 0.65rem', fontSize: '0.84rem', color: 'var(--ink-secondary)' }}>
                        {explanation.narrative}
                      </p>
                      {explanation.contributing_factors.length > 0 && (
                        <ul style={{ margin: '0 0 0.6rem', paddingLeft: '1.1rem', fontSize: '0.82rem' }}>
                          {explanation.contributing_factors.map((f, i) => (
                            <li key={i}>{f}</li>
                          ))}
                        </ul>
                      )}
                      {explanation.uncertainty_notes.map((note, i) => (
                        <p key={i} className="field-hint" style={{ margin: '0.2rem 0 0' }}>
                          Note: {note}
                        </p>
                      ))}
                    </>
                  ) : (
                    <p className="field-hint">Explanation unavailable.</p>
                  )}
                </div>

                {/* Geometry & OSM Attributes */}
                <div className="card">
                  <h4 className="card-title">Observed Geometry &amp; OSM Tags</h4>
                  <div className="stats-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))' }}>
                    <div>
                      <div className="metric-label">Curvature</div>
                      <div style={{ fontWeight: 600 }}>{selectedSegment.curvature_class}</div>
                      <div className="metric-sub mono">Max {selectedSegment.max_bearing_change_deg.toFixed(1)}°</div>
                    </div>
                    <div>
                      <div className="metric-label">Curve Radius</div>
                      <div style={{ fontWeight: 600 }} className="mono">
                        {selectedSegment.estimated_curve_radius_m != null
                          ? `~${selectedSegment.estimated_curve_radius_m.toFixed(0)} m`
                          : 'Unavailable'}
                      </div>
                    </div>
                    <div>
                      <div className="metric-label">Posted Limit</div>
                      <div style={{ fontWeight: 600 }} className="mono">
                        {selectedSegment.posted_speed_limit_kmh != null
                          ? `${selectedSegment.posted_speed_limit_kmh} km/h`
                          : 'Unmapped'}
                      </div>
                    </div>
                    <div>
                      <div className="metric-label">Surface / Lit</div>
                      <div style={{ fontWeight: 600 }}>
                        {selectedSegment.surface ?? 'Unmapped'} /{' '}
                        {selectedSegment.lit === null ? 'Unmapped' : selectedSegment.lit ? 'Lit' : 'Unlit'}
                      </div>
                    </div>
                    <div>
                      <div className="metric-label">Nearest Junction</div>
                      <div style={{ fontWeight: 600 }} className="mono">
                        {selectedSegment.nearest_junction_m != null
                          ? `${selectedSegment.nearest_junction_m.toFixed(0)} m`
                          : 'Unmapped'}
                      </div>
                    </div>
                    <div>
                      <div className="metric-label">Settlement</div>
                      <div style={{ fontWeight: 600 }}>
                        {selectedSegment.nearest_settlement_name
                          ? `${selectedSegment.nearest_settlement_name} (${selectedSegment.nearest_settlement_m?.toFixed(0)} m)`
                          : 'None ≤2 km'}
                      </div>
                    </div>
                  </div>
                  {selectedSegment.missing_attributes.length > 0 && (
                    <p className="field-hint" style={{ margin: '0.65rem 0 0' }}>
                      Unmapped attributes: <span className="mono">{selectedSegment.missing_attributes.join(', ')}</span>
                    </p>
                  )}
                </div>
              </div>

              {/* Safe-Speed Advisory & Interventions */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                <div className="card">
                  <h4 className="card-title">
                    <Gauge size={14} aria-hidden="true" />
                    Dynamic Safe-Speed Advisory
                  </h4>
                  {safeSpeed ? (
                    <>
                      <div className="stats-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))' }}>
                        <div>
                          <div className="metric-label">Advisory Speed</div>
                          <div className="metric-value tabular">
                            {safeSpeed.available && safeSpeed.advisory_speed_kmh != null
                              ? `${safeSpeed.advisory_speed_kmh} km/h`
                              : 'Unavailable'}
                          </div>
                        </div>
                        <div>
                          <div className="metric-label">Official Limit</div>
                          <div className="metric-value tabular">
                            {safeSpeed.official_speed_limit_kmh != null
                              ? `${safeSpeed.official_speed_limit_kmh} km/h`
                              : 'Unmapped'}
                          </div>
                        </div>
                        <div>
                          <div className="metric-label">Stopping @ Advisory</div>
                          <div className="metric-value tabular">
                            {safeSpeed.stopping_distance_at_advisory_m != null
                              ? `${safeSpeed.stopping_distance_at_advisory_m} m`
                              : '—'}
                          </div>
                        </div>
                      </div>
                      <p className="field-hint" style={{ margin: '0.45rem 0 0' }}>
                        Limiting factor: <strong>{safeSpeed.limiting_factor}</strong> · Surface: {safeSpeed.surface_condition} · t_r={safeSpeed.reaction_time_s}s
                      </p>
                      <ul style={{ margin: '0.45rem 0', paddingLeft: '1.1rem', fontSize: '0.8rem' }}>
                        {safeSpeed.reasons.map((r, i) => (
                          <li key={i}>{r}</li>
                        ))}
                      </ul>
                      <p className="field-hint" style={{ margin: 0 }}>{safeSpeed.advisory_vs_legal_note}</p>

                      {/* Optional manual override inputs clearly marked non-sensor */}
                      <div
                        style={{
                          marginTop: '0.75rem',
                          paddingTop: '0.65rem',
                          borderTop: '1px solid var(--border-subtle)',
                          display: 'flex',
                          flexWrap: 'wrap',
                          gap: '0.5rem',
                          alignItems: 'end',
                        }}
                      >
                        <div className="field" style={{ flex: '1 1 130px' }}>
                          <label htmlFor="ss-sight">Test sight dist (m)</label>
                          <input
                            id="ss-sight"
                            className="input mono"
                            type="number"
                            min={1}
                            max={2000}
                            placeholder="Optional"
                            value={sightOverrideInput}
                            onChange={(e) => setSightOverrideInput(e.target.value)}
                          />
                        </div>
                        <div className="field" style={{ flex: '1 1 120px' }}>
                          <label htmlFor="ss-weather">Test weather</label>
                          <select
                            id="ss-weather"
                            className="select"
                            value={weatherOverride}
                            onChange={(e) => setWeatherOverride(e.target.value)}
                          >
                            <option value="">Not supplied</option>
                            <option value="dry">dry</option>
                            <option value="rain">rain</option>
                            <option value="heavy_rain">heavy_rain</option>
                            <option value="fog">fog</option>
                          </select>
                        </div>
                        <button type="button" className="btn btn-sm btn-lavender" onClick={handleApplySpeedOverrides}>
                          Recalculate
                        </button>
                      </div>
                    </>
                  ) : (
                    <p className="field-hint">Safe-speed advisory unavailable.</p>
                  )}
                </div>

                {/* Road Authority Interventions */}
                <div className="card">
                  <h4 className="card-title">
                    <Wrench size={14} aria-hidden="true" />
                    Intervention Recommendations ({interventions.length})
                  </h4>
                  {interventions.length === 0 ? (
                    <p className="field-hint">No specific interventions triggered for the current observed evidence.</p>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
                      {interventions.map((item) => (
                        <div
                          key={item.intervention_id}
                          style={{
                            padding: '0.6rem 0.75rem',
                            border: '1px solid var(--border-subtle)',
                            borderRadius: 'var(--radius-sm)',
                            fontSize: '0.8rem',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', gap: '0.4rem' }}>
                            <strong>{item.suggested_intervention}</strong>
                            <span className="badge">{item.confidence} conf.</span>
                          </div>
                          <div style={{ color: 'var(--ink-secondary)', marginTop: '0.2rem' }}>{item.reason}</div>
                          <div className="field-hint" style={{ marginTop: '0.2rem' }}>
                            {item.road_class_applicability} · Benefit: {item.expected_benefit_qualitative}
                          </div>
                          <div className="field-hint" style={{ marginTop: '0.15rem' }}>
                            Cost: {item.estimated_cost_inr ?? 'Omitted (no verified SoR model connected)'}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* 8-Dimension Risk Breakdown Table */}
          {selectedRisk && (
            <div style={{ marginTop: '1rem' }}>
              <h4 className="card-title">8-Dimension Risk Breakdown ({selectedRisk.model_type})</h4>
              <div className="table-wrapper">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Dimension</th>
                      <th>Weight</th>
                      <th>Score</th>
                      <th>Weighted Contrib.</th>
                      <th>Tier</th>
                      <th>Summary</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedRisk.factors.map((f) => (
                      <tr key={f.dimension}>
                        <td style={{ fontWeight: 600 }}>{f.dimension.replace(/_/g, ' ')}</td>
                        <td className="mono">{(f.weight * 100).toFixed(0)}%</td>
                        <td className="mono">{f.score != null ? f.score.toFixed(1) : 'Missing'}</td>
                        <td className="mono">
                          {f.weighted_contribution != null ? f.weighted_contribution.toFixed(2) : '—'}
                        </td>
                        <td>
                          <span className="badge">{f.evidence_tier.replace(/_/g, ' ')}</span>
                        </td>
                        <td>{f.summary}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="field-hint" style={{ margin: '0.45rem 0 0' }}>{selectedRisk.disclaimer}</p>
            </div>
          )}
        </section>
      )}

      {/* Data Provenance & System Status */}
      <section className="card" aria-label="Data provenance and system status">
        <div className="card-header-row">
          <h3 className="card-title" style={{ margin: 0 }}>
            <Database size={15} aria-hidden="true" />
            Data Provenance &amp; Integration Status
          </h3>
          {systemHealth && (
            <span className="badge mono" style={{ fontSize: '0.72rem' }}>
              {systemHealth.service}
            </span>
          )}
        </div>

        {provenanceEntries.length === 0 ? (
          <p className="field-hint">
            Provenance registry unavailable while backend is offline.
          </p>
        ) : (
          <div className="table-wrapper">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Source</th>
                  <th>Status</th>
                  <th>Mode</th>
                  <th>Coverage</th>
                  <th>Known Limitations</th>
                </tr>
              </thead>
              <tbody>
                {provenanceEntries.map((p) => {
                  const cb = CONN_BADGE_MAP[p.connection_status] ?? CONN_BADGE_MAP.not_connected;
                  return (
                    <tr key={p.source_id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{p.source_name}</div>
                        <div className="field-hint">{p.data_type}</div>
                      </td>
                      <td>
                        <span className={`badge ${cb.className}`}>{cb.label}</span>
                      </td>
                      <td className="mono">{p.mode}</td>
                      <td>{p.geographic_coverage}</td>
                      <td style={{ maxWidth: '340px' }}>{p.limitations.join(' ')}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
