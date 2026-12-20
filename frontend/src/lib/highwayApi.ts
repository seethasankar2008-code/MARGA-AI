/** Typed API client for all MARGA AI Highway Intelligence endpoints. */

import type { HazardRecord } from '../types';
import type {
  GeocodeResponse,
  HighwayAnalysisRequest,
  HighwayAnalysisSummary,
  HighwaySegment,
  InterventionItem,
  PrioritySegmentItem,
  SegmentRiskAssessment,
  SegmentRiskExplanation,
  SegmentSafeSpeedResponse,
  SystemHealthResponse,
} from '../types/highway';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const raw = await res.text();
      if (raw) {
        try {
          const parsed = JSON.parse(raw) as { detail?: string };
          detail = parsed.detail ?? raw;
        } catch {
          detail = raw;
        }
      }
    } catch {
      // keep statusText
    }
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export function geocodeLocation(query: string, limit = 5): Promise<GeocodeResponse> {
  const q = new URLSearchParams({ q: query, limit: String(limit) });
  return fetchJson<GeocodeResponse>(`/api/roads/geocode?${q.toString()}`);
}

export function analyzeHighwayCorridor(
  payload: HighwayAnalysisRequest,
): Promise<HighwayAnalysisSummary> {
  return fetchJson<HighwayAnalysisSummary>('/api/roads/segments/analyze', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function listHighwaySegments(): Promise<HighwaySegment[]> {
  return fetchJson<HighwaySegment[]>('/api/roads/segments');
}

export function getHighwaySegment(segmentId: string): Promise<HighwaySegment> {
  return fetchJson<HighwaySegment>(`/api/roads/segments/${encodeURIComponent(segmentId)}`);
}

export function listSegmentRisks(): Promise<SegmentRiskAssessment[]> {
  return fetchJson<SegmentRiskAssessment[]>('/api/risk/segments');
}

export function getSegmentRiskExplanation(segmentId: string): Promise<SegmentRiskExplanation> {
  return fetchJson<SegmentRiskExplanation>(
    `/api/risk/segments/${encodeURIComponent(segmentId)}/explanation`,
  );
}

export function getSegmentSafeSpeed(
  segmentId: string,
  params?: { availableSightDistanceM?: number | null; weatherCondition?: string | null },
): Promise<SegmentSafeSpeedResponse> {
  const q = new URLSearchParams();
  if (params?.availableSightDistanceM && params.availableSightDistanceM > 0) {
    q.set('available_sight_distance_m', String(params.availableSightDistanceM));
  }
  if (params?.weatherCondition) {
    q.set('weather_condition', params.weatherCondition);
  }
  const qs = q.toString();
  return fetchJson<SegmentSafeSpeedResponse>(
    `/api/speed/segments/${encodeURIComponent(segmentId)}${qs ? `?${qs}` : ''}`,
  );
}

export function getPrioritySegments(topN = 10): Promise<PrioritySegmentItem[]> {
  return fetchJson<PrioritySegmentItem[]>(`/api/interventions/priority?top_n=${topN}`);
}

export function getSegmentInterventions(segmentId: string): Promise<InterventionItem[]> {
  return fetchJson<InterventionItem[]>(
    `/api/interventions/segments/${encodeURIComponent(segmentId)}`,
  );
}

export function getMonitoringHazards(params?: {
  category?: string;
  status?: string;
  limit?: number;
}): Promise<HazardRecord[]> {
  const q = new URLSearchParams();
  if (params?.category) q.set('category', params.category);
  if (params?.status) q.set('status', params.status);
  if (params?.limit) q.set('limit', String(params.limit));
  const qs = q.toString();
  return fetchJson<HazardRecord[]>(`/api/monitoring/hazards${qs ? `?${qs}` : ''}`);
}

export function getSystemHealth(): Promise<SystemHealthResponse> {
  return fetchJson<SystemHealthResponse>('/api/system/health');
}
