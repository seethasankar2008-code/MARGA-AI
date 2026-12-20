"""Geospatial road segmentation engine for SIGHTLINE 2.0.

Slices real OpenStreetMap way polylines into configurable 200 m – 1000 m segments,
computes bearing changes / circumcircle curve-radius estimates, detects topological
junction nodes & nearby settlements, and records unmapped OSM tags explicitly.

Never invents missing maxspeed, width, lanes, surface, or lighting attributes.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Literal, Optional

from .database import haversine_m
from .hazard_association import point_to_polyline_distance_m
from .highway_schemas import HighwaySegment, LatLon

STRAIGHT_BEARING_THRESHOLD_DEG = 5.0
JUNCTION_SEARCH_RADIUS_M = 150.0
SETTLEMENT_SEARCH_RADIUS_M = 2000.0
MIN_SEGMENT_KEEP_M = 25.0  # Drop tiny trailing slivers (< 25 m) unless it is the whole way

_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)")


def initial_bearing_deg(p1: LatLon, p2: LatLon) -> float:
    """Forward azimuth from p1 to p2 in degrees [0, 360)."""
    phi1 = math.radians(p1.lat)
    phi2 = math.radians(p2.lat)
    dlam = math.radians(p2.lon - p1.lon)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def angle_diff_deg(b1: float, b2: float) -> float:
    """Smallest absolute angular difference between two bearings in [0, 180]."""
    diff = abs(b2 - b1) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


def interpolate_point(p1: LatLon, p2: LatLon, frac: float) -> LatLon:
    frac_c = max(0.0, min(1.0, frac))
    return LatLon(
        lat=round(p1.lat + (p2.lat - p1.lat) * frac_c, 7),
        lon=round(p1.lon + (p2.lon - p1.lon) * frac_c, 7),
    )


def polyline_length_m(coords: list[LatLon]) -> float:
    if len(coords) < 2:
        return 0.0
    return sum(haversine_m(coords[i].lat, coords[i].lon, coords[i + 1].lat, coords[i + 1].lon) for i in range(len(coords) - 1))


def polyline_midpoint(coords: list[LatLon]) -> LatLon:
    if not coords:
        return LatLon(lat=0.0, lon=0.0)
    if len(coords) == 1:
        return coords[0]
    total = polyline_length_m(coords)
    if total <= 0.0:
        return coords[len(coords) // 2]
    half = total / 2.0
    acc = 0.0
    for i in range(len(coords) - 1):
        seg_len = haversine_m(coords[i].lat, coords[i].lon, coords[i + 1].lat, coords[i + 1].lon)
        if acc + seg_len >= half and seg_len > 0.0:
            return interpolate_point(coords[i], coords[i + 1], (half - acc) / seg_len)
        acc += seg_len
    return coords[-1]


def slice_polyline(coords: list[LatLon], target_length_m: float) -> list[list[LatLon]]:
    """Slice a polyline into contiguous chunks of approximately `target_length_m`."""
    if len(coords) < 2 or target_length_m <= 0.0:
        return []
    total_len = polyline_length_m(coords)
    if total_len <= 0.0:
        return []
    if total_len <= target_length_m * 1.15:
        return [coords]

    chunks: list[list[LatLon]] = []
    current: list[LatLon] = [coords[0]]
    acc = 0.0
    i = 0
    while i < len(coords) - 1:
        p1 = current[-1]
        p2 = coords[i + 1]
        seg_len = haversine_m(p1.lat, p1.lon, p2.lat, p2.lon)
        if seg_len <= 1e-6:
            i += 1
            continue
        remaining = target_length_m - acc
        if seg_len < remaining:
            current.append(p2)
            acc += seg_len
            i += 1
        elif seg_len == remaining:
            current.append(p2)
            chunks.append(current)
            current = [p2]
            acc = 0.0
            i += 1
        else:
            frac = remaining / seg_len
            split_pt = interpolate_point(p1, p2, frac)
            current.append(split_pt)
            chunks.append(current)
            # Continue from split_pt toward p2
            current = [split_pt]
            coords = list(coords)
            coords[i] = split_pt
            acc = 0.0

    if len(current) >= 2:
        rem_len = polyline_length_m(current)
        if rem_len >= MIN_SEGMENT_KEEP_M or not chunks:
            chunks.append(current)
        else:
            # Merge tiny trailing sliver into previous chunk
            chunks[-1].extend(current[1:])
    return chunks


def _local_xy_m(origin: LatLon, point: LatLon) -> tuple[float, float]:
    """Local equirectangular tangent-plane projection in metres (accurate for < 10 km)."""
    cos_lat = math.cos(math.radians(origin.lat))
    earth_r = 6_371_000.0
    x = math.radians(point.lon - origin.lon) * earth_r * cos_lat
    y = math.radians(point.lat - origin.lat) * earth_r
    return x, y


def _circumradius_m(p1: LatLon, p2: LatLon, p3: LatLon) -> Optional[float]:
    """Circumcircle radius through 3 points in metres. Returns None if nearly collinear."""
    ax, ay = _local_xy_m(p2, p1)
    bx, by = 0.0, 0.0
    cx, cy = _local_xy_m(p2, p3)
    ab = math.hypot(ax - bx, ay - by)
    bc = math.hypot(bx - cx, by - cy)
    ca = math.hypot(cx - ax, cy - ay)
    if min(ab, bc, ca) < 5.0:
        return None
    twice_area = abs((ax - bx) * (cy - by) - (ay - by) * (cx - bx))
    if twice_area < 1e-3:
        return None
    radius = (ab * bc * ca) / (2.0 * twice_area)
    if radius > 5000.0:
        return None
    return radius


def compute_curvature_metrics(
    coords: list[LatLon],
) -> tuple[float, float, Optional[float], Literal["straight", "gentle", "moderate", "sharp", "unknown"]]:
    """Compute bearing changes and minimum valid circumcircle curve radius."""
    if len(coords) < 2:
        return 0.0, 0.0, None, "unknown"
    if len(coords) == 2:
        return 0.0, 0.0, None, "straight"

    bearings: list[float] = []
    for i in range(len(coords) - 1):
        d = haversine_m(coords[i].lat, coords[i].lon, coords[i + 1].lat, coords[i + 1].lon)
        if d >= 2.0:
            bearings.append(initial_bearing_deg(coords[i], coords[i + 1]))

    if len(bearings) < 2:
        return 0.0, 0.0, None, "straight"

    diffs = [angle_diff_deg(bearings[i], bearings[i + 1]) for i in range(len(bearings) - 1)]
    max_change = max(diffs)
    total_change = sum(diffs)

    # Compute circumcircle radius across consecutive triplets when curvature is meaningful
    radii: list[float] = []
    for i in range(len(coords) - 2):
        r = _circumradius_m(coords[i], coords[i + 1], coords[i + 2])
        if r is not None:
            radii.append(r)

    min_radius: Optional[float] = round(min(radii), 1) if radii and max_change >= STRAIGHT_BEARING_THRESHOLD_DEG else None

    if min_radius is not None:
        if min_radius < 80.0 or max_change >= 45.0:
            cls: Literal["straight", "gentle", "moderate", "sharp", "unknown"] = "sharp"
        elif min_radius < 200.0 or max_change >= 22.0:
            cls = "moderate"
        elif min_radius < 500.0 or max_change >= 10.0:
            cls = "gentle"
        else:
            cls = "straight"
    else:
        if max_change >= 45.0:
            cls = "sharp"
        elif max_change >= 22.0:
            cls = "moderate"
        elif max_change >= 10.0:
            cls = "gentle"
        else:
            cls = "straight"

    return round(max_change, 2), round(total_change, 2), min_radius, cls


def parse_maxspeed_kmh(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    text = raw.strip().lower()
    if text in ("none", "signals", "variable", "walk"):
        return None
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    val = float(m.group(1))
    if "mph" in text:
        val *= 1.60934
    if 5.0 <= val <= 160.0:
        return round(val, 1)
    return None


def parse_width_m(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    text = raw.strip().lower()
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    val = float(m.group(1))
    if "ft" in text or "'" in text:
        val *= 0.3048
    if 1.5 <= val <= 60.0:
        return round(val, 2)
    return None


def parse_lanes(raw: Optional[str]) -> Optional[int]:
    if not raw:
        return None
    m = _NUMBER_RE.search(raw.strip())
    if not m:
        return None
    val = int(float(m.group(1)))
    return val if 1 <= val <= 16 else None


def parse_lit(raw: Optional[str]) -> Optional[bool]:
    if not raw:
        return None
    text = raw.strip().lower()
    if text in ("yes", "true", "24/7", "automatic", "sunset-sunrise"):
        return True
    if text in ("no", "false", "disused"):
        return False
    return None


def segment_osm_data(
    osm_data: dict[str, Any],
    *,
    segment_length_m: float = 500.0,
    data_source: str = "OpenStreetMap Overpass API",
) -> list[HighwaySegment]:
    """Convert raw Overpass JSON elements into enriched `HighwaySegment` objects."""
    elements = osm_data.get("elements", [])
    if not isinstance(elements, list):
        return []

    ways: list[dict[str, Any]] = []
    settlements: list[tuple[LatLon, str]] = []
    node_way_membership: dict[int, set[int]] = defaultdict(set)
    node_coords: dict[int, LatLon] = {}

    for el in elements:
        if not isinstance(el, dict):
            continue
        el_type = el.get("type")
        tags = el.get("tags") or {}
        if el_type == "node" and "place" in tags:
            lat = el.get("lat")
            lon = el.get("lon")
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                name = str(tags.get("name") or tags.get("place") or "Unnamed settlement")
                settlements.append((LatLon(lat=float(lat), lon=float(lon)), name))
        elif el_type == "way" and "highway" in tags and isinstance(el.get("geometry"), list):
            way_id = int(el["id"])
            ways.append(el)
            nodes = el.get("nodes") or []
            geom = el["geometry"]
            for idx, pt in enumerate(geom):
                if isinstance(pt, dict) and isinstance(pt.get("lat"), (int, float)) and isinstance(pt.get("lon"), (int, float)):
                    coord = LatLon(lat=float(pt["lat"]), lon=float(pt["lon"]))
                    if idx < len(nodes):
                        nid = int(nodes[idx])
                        node_way_membership[nid].add(way_id)
                        node_coords[nid] = coord

    # A junction node is any node shared by >= 2 distinct highway ways
    junction_coords: list[LatLon] = [
        node_coords[nid]
        for nid, way_ids in node_way_membership.items()
        if len(way_ids) >= 2 and nid in node_coords
    ]

    segments: list[HighwaySegment] = []
    for way in ways:
        way_id = int(way["id"])
        tags = way.get("tags") or {}
        road_class = str(tags.get("highway") or "unclassified")
        road_name = str(tags["name"]) if tags.get("name") else None
        road_ref = str(tags["ref"]) if tags.get("ref") else None

        coords = [
            LatLon(lat=float(pt["lat"]), lon=float(pt["lon"]))
            for pt in way["geometry"]
            if isinstance(pt, dict) and isinstance(pt.get("lat"), (int, float)) and isinstance(pt.get("lon"), (int, float))
        ]
        chunks = slice_polyline(coords, segment_length_m)
        if not chunks:
            continue

        posted_speed = parse_maxspeed_kmh(tags.get("maxspeed"))
        width_m = parse_width_m(tags.get("width"))
        lanes = parse_lanes(tags.get("lanes"))
        surface = str(tags["surface"]).strip().lower() if tags.get("surface") else None
        lit = parse_lit(tags.get("lit"))

        missing_base: list[str] = []
        if posted_speed is None:
            missing_base.append("posted_speed_limit_kmh")
        if width_m is None:
            missing_base.append("road_width_m")
        if lanes is None:
            missing_base.append("lanes")
        if surface is None:
            missing_base.append("surface")
        if lit is None:
            missing_base.append("lit")

        for idx, chunk in enumerate(chunks):
            seg_len = polyline_length_m(chunk)
            if seg_len <= 1.0:
                continue
            mid = polyline_midpoint(chunk)
            max_chg, total_chg, curve_r, curve_cls = compute_curvature_metrics(chunk)

            # Junction proximity from shared OSM highway nodes (measured to segment polyline)
            nearest_j_m: Optional[float] = None
            nearby_j_count: Optional[int] = None
            if junction_coords:
                j_dists = [point_to_polyline_distance_m(jc, chunk) for jc in junction_coords]
                nearest_j_m = round(min(j_dists), 1)
                nearby_j_count = sum(1 for d in j_dists if d <= JUNCTION_SEARCH_RADIUS_M)
            else:
                nearby_j_count = 0

            # Settlement proximity from OSM place nodes
            nearest_s_m: Optional[float] = None
            nearest_s_name: Optional[str] = None
            if settlements:
                best_d = float("inf")
                best_name = None
                for sc, sname in settlements:
                    d = haversine_m(mid.lat, mid.lon, sc.lat, sc.lon)
                    if d < best_d:
                        best_d = d
                        best_name = sname
                if best_d <= SETTLEMENT_SEARCH_RADIUS_M and best_name is not None:
                    nearest_s_m = round(best_d, 1)
                    nearest_s_name = best_name

            missing_attrs = list(missing_base)
            if nearest_j_m is None and not junction_coords:
                missing_attrs.append("junction_proximity_unmapped_in_bbox")
            if curve_r is None and max_chg >= STRAIGHT_BEARING_THRESHOLD_DEG:
                missing_attrs.append("estimated_curve_radius_m")

            segments.append(
                HighwaySegment(
                    segment_id=f"osm-{way_id}-seg-{idx:03d}",
                    osm_way_id=way_id,
                    road_name=road_name,
                    road_ref=road_ref,
                    road_classification=road_class,
                    start=chunk[0],
                    end=chunk[-1],
                    midpoint=mid,
                    coordinates=chunk,
                    length_m=round(seg_len, 1),
                    max_bearing_change_deg=max_chg,
                    total_bearing_change_deg=total_chg,
                    estimated_curve_radius_m=curve_r,
                    curvature_class=curve_cls,
                    posted_speed_limit_kmh=posted_speed,
                    road_width_m=width_m,
                    lanes=lanes,
                    surface=surface,
                    lit=lit,
                    junction_count_nearby=nearby_j_count,
                    nearest_junction_m=nearest_j_m,
                    nearest_settlement_m=nearest_s_m,
                    nearest_settlement_name=nearest_s_name,
                    missing_attributes=missing_attrs,
                    data_source=data_source,
                )
            )
    return segments
