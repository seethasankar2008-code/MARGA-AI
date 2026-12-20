"""OpenStreetMap Overpass API client with SHA-256 disk cache and honest offline fallback.

Never fabricates road geometry or tags when Overpass is unreachable or rate-limited.
Cached responses are explicitly labelled as `cached_osm` with their original retrieval timestamp.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

logger = logging.getLogger(__name__)

DEFAULT_OVERPASS_URL = "https://overpass-api.de/api/interpreter"
DEFAULT_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
DEFAULT_HIGHWAY_REGEX = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
    "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
)
DEFAULT_TIMEOUT_S = 25.0
MAX_BBOX_SPAN_DEG = 0.25  # Safety guardrail against huge accidental Overpass queries (~25 km)
CLAMPED_TARGET_SPAN_DEG = 0.16  # Centered corridor span when a geocoded area exceeds 0.25°
MIN_GEOCODE_SPAN_DEG = 0.02  # Minimum useful corridor box (~2.2 km) for point results


@dataclass
class OSMFetchResult:
    source_status: Literal["live_osm", "cached_osm", "unavailable"]
    cache_hit: bool
    retrieved_at: str
    data: Optional[dict[str, Any]]
    error_message: Optional[str] = None
    cache_key: str = ""


def build_overpass_query(
    south: float,
    west: float,
    north: float,
    east: float,
    highway_regex: str = DEFAULT_HIGHWAY_REGEX,
    timeout_s: int = 20,
) -> str:
    """Build a bounded Overpass QL query returning highway ways with geometry and settlement nodes."""
    bbox = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    return (
        f"[out:json][timeout:{timeout_s}];\n"
        f"(\n"
        f'  way["highway"~"^({highway_regex})$"]({bbox});\n'
        f'  node["place"~"^(city|town|village|hamlet)$"]({bbox});\n'
        f");\n"
        f"out body geom qt;"
    )


def _compute_cache_key(
    south: float, west: float, north: float, east: float, highway_regex: str
) -> str:
    canonical = f"{south:.5f}|{west:.5f}|{north:.5f}|{east:.5f}|{highway_regex}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def validate_bbox(south: float, west: float, north: float, east: float) -> Optional[str]:
    if south >= north:
        return "Invalid bounding box: south must be strictly less than north."
    if west >= east:
        return "Invalid bounding box: west must be strictly less than east."
    if (north - south) > MAX_BBOX_SPAN_DEG or (east - west) > MAX_BBOX_SPAN_DEG:
        return (
            f"Bounding box too large (max {MAX_BBOX_SPAN_DEG}° span per side). "
            "Select a smaller district highway corridor."
        )
    return None


class OSMService:
    """Fetches, validates, and caches real OpenStreetMap road networks via Overpass API."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        overpass_url: Optional[str] = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        user_agent: str = "MARGA-AI-RoadSafety/2.0 (research-prototype)",
    ) -> None:
        default_cache = Path(__file__).resolve().parent.parent / "data" / "osm_cache"
        self.cache_dir = Path(cache_dir or os.getenv("SIGHTLINE_OSM_CACHE_DIR", str(default_cache)))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.overpass_url = overpass_url or os.getenv("SIGHTLINE_OVERPASS_URL", DEFAULT_OVERPASS_URL)
        self.nominatim_url = os.getenv("SIGHTLINE_NOMINATIM_URL", DEFAULT_NOMINATIM_URL)
        self.timeout_s = timeout_s
        self.user_agent = user_agent

    def _cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def _read_cache(self, cache_key: str) -> Optional[tuple[dict[str, Any], str]]:
        path = self._cache_path(cache_key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "data" in payload and "retrieved_at" in payload:
                return payload["data"], str(payload["retrieved_at"])
        except Exception as exc:
            logger.warning("Failed to read OSM cache %s: %s", path.name, exc)
        return None

    def _write_cache(self, cache_key: str, data: dict[str, Any], retrieved_at: str) -> None:
        path = self._cache_path(cache_key)
        envelope = {"retrieved_at": retrieved_at, "data": data}
        try:
            path.write_text(json.dumps(envelope), encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to write OSM cache %s: %s", path.name, exc)

    def _execute_http_query(self, query: str) -> dict[str, Any]:
        encoded = urllib.parse.urlencode({"data": query}).encode("utf-8")
        req = urllib.request.Request(
            self.overpass_url,
            data=encoded,
            headers={
                "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or "elements" not in parsed:
            raise ValueError("Unexpected Overpass JSON payload (missing 'elements' array).")
        return parsed

    def fetch_corridor(
        self,
        south: float,
        west: float,
        north: float,
        east: float,
        *,
        highway_regex: str = DEFAULT_HIGHWAY_REGEX,
        force_refresh: bool = False,
    ) -> OSMFetchResult:
        """Fetch OSM highway ways and settlement nodes for a bbox with disk cache fallback."""
        now_iso = datetime.now(timezone.utc).isoformat()
        bbox_err = validate_bbox(south, west, north, east)
        if bbox_err is not None:
            return OSMFetchResult(
                source_status="unavailable",
                cache_hit=False,
                retrieved_at=now_iso,
                data=None,
                error_message=bbox_err,
            )

        cache_key = _compute_cache_key(south, west, north, east, highway_regex)

        if not force_refresh:
            cached = self._read_cache(cache_key)
            if cached is not None:
                data, retrieved_at = cached
                return OSMFetchResult(
                    source_status="cached_osm",
                    cache_hit=True,
                    retrieved_at=retrieved_at,
                    data=data,
                    cache_key=cache_key,
                )

        query = build_overpass_query(south, west, north, east, highway_regex=highway_regex)
        try:
            data = self._execute_http_query(query)
            self._write_cache(cache_key, data, now_iso)
            return OSMFetchResult(
                source_status="live_osm",
                cache_hit=False,
                retrieved_at=now_iso,
                data=data,
                cache_key=cache_key,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError) as exc:
            err_msg = f"Overpass API request failed: {exc}"
            logger.warning("%s", err_msg)
            # Graceful fallback to previously cached copy if force_refresh failed
            cached = self._read_cache(cache_key)
            if cached is not None:
                data, retrieved_at = cached
                return OSMFetchResult(
                    source_status="cached_osm",
                    cache_hit=True,
                    retrieved_at=retrieved_at,
                    data=data,
                    error_message=f"{err_msg} (serving cached response from {retrieved_at})",
                    cache_key=cache_key,
                )
            return OSMFetchResult(
                source_status="unavailable",
                cache_hit=False,
                retrieved_at=now_iso,
                data=None,
                error_message=err_msg,
                cache_key=cache_key,
            )

    def _execute_nominatim_query(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        params = urllib.parse.urlencode(
            {"q": query, "format": "jsonv2", "limit": str(limit), "addressdetails": "0"}
        )
        req = urllib.request.Request(
            f"{self.nominatim_url}?{params}",
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=min(self.timeout_s, 12.0)) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("Unexpected Nominatim JSON payload (expected list).")
        return parsed

    def geocode_location(self, query: str, *, limit: int = 5) -> dict[str, Any]:
        """Resolve a district, town, highway, or place name to bounded corridor candidates."""
        clean_q = query.strip()
        if len(clean_q) < 2:
            return {
                "query": clean_q,
                "status": "no_results",
                "results": [],
                "error_message": "Enter at least 2 characters to search for a place or highway.",
            }
        try:
            raw_items = self._execute_nominatim_query(clean_q, limit=max(1, min(10, limit)))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, OSError) as exc:
            err_msg = f"Geocoding service unavailable: {exc}"
            logger.warning("%s", err_msg)
            return {
                "query": clean_q,
                "status": "unavailable",
                "results": [],
                "error_message": err_msg,
            }

        results: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            try:
                lat = float(item["lat"])
                lon = float(item["lon"])
                bb = item["boundingbox"]  # Nominatim order: [south, north, west, east]
                raw_s, raw_n, raw_w, raw_e = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            except (KeyError, IndexError, TypeError, ValueError):
                continue

            raw_span_lat = max(0.0, raw_n - raw_s)
            raw_span_lon = max(0.0, raw_e - raw_w)
            s, w, n, e = raw_s, raw_w, raw_n, raw_e
            adjusted = False
            notes: list[str] = []

            if raw_span_lat > MAX_BBOX_SPAN_DEG:
                half = CLAMPED_TARGET_SPAN_DEG / 2.0
                s, n = max(-90.0, lat - half), min(90.0, lat + half)
                adjusted = True
                notes.append(
                    f"latitude span {raw_span_lat:.2f}° exceeds {MAX_BBOX_SPAN_DEG:.2f}° limit (centered to {CLAMPED_TARGET_SPAN_DEG:.2f}°)"
                )
            elif raw_span_lat < MIN_GEOCODE_SPAN_DEG:
                half = MIN_GEOCODE_SPAN_DEG / 2.0
                s, n = max(-90.0, lat - half), min(90.0, lat + half)
                adjusted = True
                notes.append(f"padded point result to {MIN_GEOCODE_SPAN_DEG:.2f}° corridor span")

            if raw_span_lon > MAX_BBOX_SPAN_DEG:
                half = CLAMPED_TARGET_SPAN_DEG / 2.0
                w, e = max(-180.0, lon - half), min(180.0, lon + half)
                adjusted = True
                notes.append(
                    f"longitude span {raw_span_lon:.2f}° exceeds {MAX_BBOX_SPAN_DEG:.2f}° limit (centered to {CLAMPED_TARGET_SPAN_DEG:.2f}°)"
                )
            elif raw_span_lon < MIN_GEOCODE_SPAN_DEG:
                half = MIN_GEOCODE_SPAN_DEG / 2.0
                w, e = max(-180.0, lon - half), min(180.0, lon + half)
                adjusted = True
                notes.append(f"padded point result to {MIN_GEOCODE_SPAN_DEG:.2f}° corridor span")

            # Guarantee valid ordering and strictly within 0.25°
            if s >= n or w >= e:
                continue

            results.append(
                {
                    "place_id": str(item.get("place_id", f"{lat:.5f},{lon:.5f}")),
                    "display_name": str(item.get("display_name") or clean_q),
                    "category": str(item["category"]) if item.get("category") else None,
                    "place_type": str(item["type"]) if item.get("type") else None,
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "south": round(s, 5),
                    "west": round(w, 5),
                    "north": round(n, 5),
                    "east": round(e, 5),
                    "raw_span_lat_deg": round(raw_span_lat, 4),
                    "raw_span_lon_deg": round(raw_span_lon, 4),
                    "bbox_adjusted": adjusted,
                    "adjustment_note": "; ".join(notes) if notes else None,
                }
            )

        if not results:
            return {
                "query": clean_q,
                "status": "no_results",
                "results": [],
                "error_message": f"No locations found for '{clean_q}'. Try a more specific town, district, or highway name.",
            }
        return {
            "query": clean_q,
            "status": "ok",
            "results": results,
            "error_message": None,
        }
