import type {
  ActionStatus,
  AuthorityActionRecord,
  AuthorityOverviewResponse,
  BackendHealth,
  HazardRecord,
  InfrastructureRecommendation,
  MetricsResponse,
  NightGuardEventRecord,
  NightGuardSummary,
  NightGuardVerification,
  PreventiveActionType,
  PriorityTier,
  RiskAssessment,
  SpeedRiskEventRecord,
} from '../types';

export interface ApiHazardCreate {
  latitude: number;
  longitude: number;
  gps_accuracy_m: number | null;
  gps_timestamp_ms?: number | null;
  category: HazardRecord['category'];
  description: string;
  confidence: number;
  source_mode: 'live' | 'recorded_video';
  evidence_summary: string;
  snapshot_data_url?: string | null;
  privacy_notice_confirmed?: boolean;
  model_label?: string | null;
  estimated_distance_m?: number | null;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

export function getBackendWsUrl(): string {
  if (API_BASE) {
    return API_BASE.replace(/^http/i, 'ws') + '/ws/analyze';
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/analyze`;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export async function checkBackendHealth(timeoutMs = 12000): Promise<BackendHealth> {
  const controller = new AbortController();
  const id = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE}/api/health`, { signal: controller.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as BackendHealth;
  } finally {
    window.clearTimeout(id);
  }
}

export async function warmupBackendModel(): Promise<{
  model_name: string;
  model_loaded: boolean;
  device: string;
  error: string | null;
}> {
  return fetchJson('/api/model/warmup', { method: 'POST' });
}

export async function analyzeImageFile(
  file: File,
  metadata: Record<string, unknown>,
): Promise<import('../types').AnalysisResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('metadata', JSON.stringify(metadata));
  const res = await fetch(`${API_BASE}/api/analyze`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<import('../types').AnalysisResponse>;
}

export async function calculateRiskApi(body: Record<string, unknown>): Promise<RiskAssessment> {
  return fetchJson<RiskAssessment>('/api/risk/calculate', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function listHazards(params?: {
  category?: string;
  status?: string;
  include_snapshot?: boolean;
}): Promise<HazardRecord[]> {
  const q = new URLSearchParams();
  if (params?.category) q.set('category', params.category);
  if (params?.status) q.set('status', params.status);
  if (params?.include_snapshot) q.set('include_snapshot', 'true');
  const qs = q.toString();
  return fetchJson<HazardRecord[]>(`/api/hazards${qs ? `?${qs}` : ''}`);
}

export async function validateLocationApi(payload: {
  latitude: number;
  longitude: number;
  accuracy_m: number;
  timestamp_ms: number;
  max_accuracy_m?: number;
  max_age_ms?: number;
}): Promise<{
  valid: boolean;
  status: string;
  reasons: string[];
  latitude: number;
  longitude: number;
  accuracy_m: number;
  age_ms: number;
  max_accuracy_m: number;
  max_age_ms: number;
  source_note: string;
}> {
  return fetchJson('/api/location/validate', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function createHazard(
  payload: ApiHazardCreate,
): Promise<{ hazard: HazardRecord; deduplicated: boolean }> {
  return fetchJson('/api/hazards', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function verifyHazard(
  id: number,
  status: HazardRecord['verification_status'],
  reviewerNote?: string,
): Promise<HazardRecord> {
  return fetchJson<HazardRecord>(`/api/hazards/${id}/verify`, {
    method: 'PATCH',
    body: JSON.stringify({ status, reviewer_note: reviewerNote }),
  });
}

export async function deleteHazard(id: number): Promise<void> {
  await fetchJson(`/api/hazards/${id}`, { method: 'DELETE' });
}

export async function fetchNearbyHazards(
  lat: number,
  lon: number,
  radiusM = 300,
): Promise<HazardRecord[]> {
  return fetchJson<HazardRecord[]>(
    `/api/hazards/nearby?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}&radius_m=${radiusM}`,
  );
}

export async function fetchInfrastructureRecommendations(): Promise<InfrastructureRecommendation[]> {
  return fetchJson<InfrastructureRecommendation[]>('/api/infrastructure/recommendations');
}

export async function fetchRuntimeMetrics(): Promise<MetricsResponse> {
  return fetchJson<MetricsResponse>('/api/metrics');
}

export async function listAuthorityActions(status?: ActionStatus): Promise<AuthorityActionRecord[]> {
  const qs = status ? `?status=${encodeURIComponent(status)}` : '';
  return fetchJson<AuthorityActionRecord[]>(`/api/authority/actions${qs}`);
}

export async function createAuthorityAction(payload: {
  title: string;
  action_type: PreventiveActionType;
  priority: PriorityTier;
  priority_reason: string;
  evidence_summary: string;
  segment_id?: string | null;
  linked_hazard_ids?: number[];
  latitude?: number | null;
  longitude?: number | null;
}): Promise<AuthorityActionRecord> {
  return fetchJson<AuthorityActionRecord>('/api/authority/actions', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function updateAuthorityAction(
  id: number,
  payload: {
    status?: ActionStatus;
    priority?: PriorityTier;
    priority_reason?: string;
    officer_name?: string;
    officer_note?: string;
    driver_alert_published?: boolean;
    driver_alert_message?: string;
  },
): Promise<AuthorityActionRecord> {
  return fetchJson<AuthorityActionRecord>(`/api/authority/actions/${id}`, {
    method: 'PATCH',
    body: JSON.stringify(payload),
  });
}

export async function deleteAuthorityAction(id: number): Promise<void> {
  await fetchJson(`/api/authority/actions/${id}`, { method: 'DELETE' });
}

export async function listActiveDriverAlerts(): Promise<AuthorityActionRecord[]> {
  return fetchJson<AuthorityActionRecord[]>('/api/authority/alerts/active');
}

export async function listNightGuardEvents(params?: {
  severity?: string;
  include_snapshot?: boolean;
  limit?: number;
}): Promise<NightGuardEventRecord[]> {
  const q = new URLSearchParams();
  if (params?.severity) q.set('severity', params.severity);
  if (params?.include_snapshot !== undefined) q.set('include_snapshot', String(params.include_snapshot));
  if (params?.limit) q.set('limit', String(params.limit));
  const qs = q.toString();
  return fetchJson<NightGuardEventRecord[]>(`/api/nightguard/events${qs ? `?${qs}` : ''}`);
}

export async function fetchNightGuardSummary(): Promise<NightGuardSummary> {
  return fetchJson<NightGuardSummary>('/api/nightguard/summary');
}

export async function confirmNightGuardEvent(
  eventId: number,
  verification_status: NightGuardVerification,
  reviewer_note?: string,
): Promise<NightGuardEventRecord> {
  return fetchJson<NightGuardEventRecord>(`/api/nightguard/events/${eventId}/confirm`, {
    method: 'PATCH',
    body: JSON.stringify({ verification_status, reviewer_note }),
  });
}

export async function deleteNightGuardEvent(eventId: number): Promise<void> {
  await fetchJson(`/api/nightguard/events/${eventId}`, { method: 'DELETE' });
}

export async function fetchAuthorityOverview(): Promise<AuthorityOverviewResponse> {
  return fetchJson<AuthorityOverviewResponse>('/api/authority/overview');
}

export async function fetchAuthorityReport(): Promise<Record<string, unknown>> {
  return fetchJson<Record<string, unknown>>('/api/authority/report');
}

export async function listSpeedRiskEvents(limit = 50): Promise<SpeedRiskEventRecord[]> {
  return fetchJson<SpeedRiskEventRecord[]>(`/api/authority/speed-events?limit=${limit}`);
}
