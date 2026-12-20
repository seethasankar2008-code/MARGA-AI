import type {
  BackendHealth,
  HazardRecord,
  InfrastructureRecommendation,
  MetricsResponse,
  RiskAssessment,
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

export async function checkBackendHealth(timeoutMs = 2200): Promise<BackendHealth> {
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
