import { useCallback, useEffect, useRef, useState } from 'react';
import type { GpsState } from '../types';
import { validateLocationApi } from '../lib/api';
import { haversineM } from '../lib/physics';

interface PrevFix {
  lat: number;
  lon: number;
  time: number;
  acc: number;
}

export interface GeolocationOptions {
  /** Reject coordinates with reported accuracy worse than this threshold (metres). */
  maxAccuracyM?: number;
  /** Reject coordinate fixes older than this age (milliseconds). */
  maxAgeMs?: number;
}

const DEFAULT_MAX_ACCURACY_M = 250;
const DEFAULT_MAX_AGE_MS = 60_000;

function makeIdleGps(maxAccuracyM: number, maxAgeMs: number): GpsState {
  return {
    status: 'idle',
    display_status: 'GPS UNAVAILABLE',
    latitude: null,
    longitude: null,
    accuracy_m: null,
    location_valid: false,
    validation_reason: null,
    speed_kmh: null,
    speed_source: 'unavailable',
    speed_confidence: 'unavailable',
    heading_deg: null,
    timestamp: null,
    error_message: null,
    max_accuracy_m: maxAccuracyM,
    max_age_ms: maxAgeMs,
    backend_validation: null,
  };
}

export function useGeolocation(options: GeolocationOptions = {}) {
  const maxAccuracyM = options.maxAccuracyM ?? DEFAULT_MAX_ACCURACY_M;
  const maxAgeMs = options.maxAgeMs ?? DEFAULT_MAX_AGE_MS;

  const [gps, setGps] = useState<GpsState>(() => makeIdleGps(maxAccuracyM, maxAgeMs));
  const watchIdRef = useRef<number | null>(null);
  const prevFixRef = useRef<PrevFix | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (watchIdRef.current !== null && typeof navigator !== 'undefined' && 'geolocation' in navigator) {
        navigator.geolocation.clearWatch(watchIdRef.current);
        watchIdRef.current = null;
      }
    };
  }, []);

  const stopGps = useCallback(() => {
    if (watchIdRef.current !== null && typeof navigator !== 'undefined' && 'geolocation' in navigator) {
      navigator.geolocation.clearWatch(watchIdRef.current);
      watchIdRef.current = null;
    }
    prevFixRef.current = null;
    // Clear previous coordinates completely so stale positions are never reused after Stop GPS
    setGps(makeIdleGps(maxAccuracyM, maxAgeMs));
  }, [maxAccuracyM, maxAgeMs]);

  const startGps = useCallback(() => {
    if (typeof navigator === 'undefined' || !('geolocation' in navigator)) {
      setGps({
        ...makeIdleGps(maxAccuracyM, maxAgeMs),
        status: 'unavailable',
        display_status: 'GPS UNAVAILABLE',
        error_message: 'Browser Geolocation API is unavailable in this environment.',
      });
      return;
    }

    if (watchIdRef.current !== null) {
      navigator.geolocation.clearWatch(watchIdRef.current);
      watchIdRef.current = null;
    }
    prevFixRef.current = null;

    // Permission granted != coordinates available: show GPS SEARCHING until a valid fix arrives
    setGps({
      ...makeIdleGps(maxAccuracyM, maxAgeMs),
      status: 'searching',
      display_status: 'GPS SEARCHING',
      error_message: null,
    });

    watchIdRef.current = navigator.geolocation.watchPosition(
      (pos) => {
        const { latitude, longitude, accuracy, speed, heading } = pos.coords;
        const ts = pos.timestamp;
        const ageMs = Date.now() - ts;

        // Validate freshness and accuracy against configurable thresholds.
        // Never use default/hardcoded/IP-fallback coordinates.
        let locationValid = true;
        let validationReason: string | null = null;
        if (!Number.isFinite(latitude) || !Number.isFinite(longitude) || !Number.isFinite(accuracy)) {
          locationValid = false;
          validationReason = 'Browser returned invalid non-numeric geolocation values.';
        } else if (ageMs > maxAgeMs) {
          locationValid = false;
          validationReason = `Location fix is stale (age ${(ageMs / 1000).toFixed(1)} s > limit ${(maxAgeMs / 1000).toFixed(0)} s).`;
        } else if (accuracy > maxAccuracyM) {
          locationValid = false;
          validationReason = `Location accuracy ±${accuracy.toFixed(1)} m exceeds limit ±${maxAccuracyM.toFixed(0)} m.`;
        }

        // Location and vehicle speed are strictly separate measurements.
        let resolvedSpeedKmh: number | null = null;
        let speedSource: GpsState['speed_source'] = 'unavailable';
        let speedConfidence: GpsState['speed_confidence'] = 'unavailable';

        if (locationValid) {
          if (typeof speed === 'number' && Number.isFinite(speed) && speed >= 0) {
            resolvedSpeedKmh = Number((speed * 3.6).toFixed(1));
            speedSource = 'gps';
            speedConfidence = accuracy <= 15 ? 'high' : accuracy <= 40 ? 'moderate' : 'low';
          } else if (prevFixRef.current) {
            const dtSec = (ts - prevFixRef.current.time) / 1000;
            const distM = haversineM(prevFixRef.current.lat, prevFixRef.current.lon, latitude, longitude);
            const combinedAcc = Math.max(accuracy, prevFixRef.current.acc);
            // Only derive speed when elapsed time & movement exceed position jitter
            if (dtSec >= 1.0 && dtSec <= 30.0 && combinedAcc <= 35 && distM >= Math.max(3.0, combinedAcc * 0.45)) {
              const derivedMs = distM / dtSec;
              if (derivedMs <= 70) {
                resolvedSpeedKmh = Number((derivedMs * 3.6).toFixed(1));
                speedSource = 'gps_derived';
                speedConfidence = combinedAcc <= 15 ? 'moderate' : 'low';
              }
            }
          }
          prevFixRef.current = { lat: latitude, lon: longitude, time: ts, acc: accuracy };
        }

        const nextState: GpsState = {
          status: locationValid ? 'active' : 'searching',
          display_status: locationValid ? 'GPS ACTIVE' : 'GPS SEARCHING',
          latitude: Number.isFinite(latitude) ? latitude : null,
          longitude: Number.isFinite(longitude) ? longitude : null,
          accuracy_m: Number.isFinite(accuracy) ? Number(accuracy.toFixed(1)) : null,
          location_valid: locationValid,
          validation_reason: validationReason,
          speed_kmh: resolvedSpeedKmh,
          speed_source: speedSource,
          speed_confidence: speedConfidence,
          heading_deg: typeof heading === 'number' && Number.isFinite(heading) ? heading : null,
          timestamp: ts,
          error_message: null,
          max_accuracy_m: maxAccuracyM,
          max_age_ms: maxAgeMs,
          backend_validation: null,
        };
        setGps(nextState);

        // Send actual reading to FastAPI backend for independent server-side validation
        if (Number.isFinite(latitude) && Number.isFinite(longitude) && Number.isFinite(accuracy)) {
          void validateLocationApi({
            latitude,
            longitude,
            accuracy_m: accuracy,
            timestamp_ms: Math.round(ts),
            max_accuracy_m: maxAccuracyM,
            max_age_ms: maxAgeMs,
          })
            .then((res) => {
              if (!mountedRef.current) return;
              setGps((curr) => {
                if (curr.timestamp !== ts) return curr;
                return {
                  ...curr,
                  location_valid: curr.location_valid && res.valid,
                  speed_kmh: res.valid ? curr.speed_kmh : null,
                  speed_source: res.valid ? curr.speed_source : 'unavailable',
                  speed_confidence: res.valid ? curr.speed_confidence : 'unavailable',
                  validation_reason: res.valid ? curr.validation_reason : res.reasons.join(' '),
                  backend_validation: {
                    valid: res.valid,
                    status: res.status,
                    reasons: res.reasons,
                    age_ms: res.age_ms,
                    source_note: res.source_note,
                  },
                };
              });
            })
            .catch(() => {
              // Keep local validation result honest; do not fabricate backend confirmation
            });
        }
      },
      (err) => {
        prevFixRef.current = null;
        if (err.code === err.PERMISSION_DENIED) {
          setGps({
            ...makeIdleGps(maxAccuracyM, maxAgeMs),
            status: 'denied',
            display_status: 'GPS PERMISSION DENIED',
            error_message:
              'Location permission denied in browser settings. Real coordinates and GPS speed are unavailable.',
          });
        } else if (err.code === err.POSITION_UNAVAILABLE) {
          setGps({
            ...makeIdleGps(maxAccuracyM, maxAgeMs),
            status: 'unavailable',
            display_status: 'GPS UNAVAILABLE',
            error_message:
              'Location position is currently unavailable (check Windows Location services or Wi-Fi).',
          });
        } else {
          setGps({
            ...makeIdleGps(maxAccuracyM, maxAgeMs),
            status: 'error',
            display_status: 'GPS UNAVAILABLE',
            error_message: err.message
              ? `Location timeout or error: ${err.message}`
              : 'Location request timed out before a valid fix was obtained.',
          });
        }
      },
      {
        enableHighAccuracy: true,
        maximumAge: 0,
        timeout: 15000,
      },
    );
  }, [maxAccuracyM, maxAgeMs]);

  return { gps, startGps, stopGps };
}
