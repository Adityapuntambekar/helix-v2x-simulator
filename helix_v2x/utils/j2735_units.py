"""
j2735_units.py
================
Scaling / encoding helpers that mirror the SAE J2735 Data Elements (DEs)
used by BSMcoreData and RequestorPositionVector.

Every helper here has a fixed-point integer representation because that is
what actually goes on the wire in J2735 (ASN.1 UPER-encoded messages use
scaled integers, not floats). Keeping the scaling logic centralized means
the C++/ESP32 port later just needs to reproduce these exact formulas with
int32_t / int16_t types instead of Python ints.

Reference: SAE J2735 Data Element definitions (Latitude, Longitude,
Elevation, Speed, Heading, TransmissionAndSpeed).
"""

from __future__ import annotations
import math

# ---------------------------------------------------------------------------
# Latitude / Longitude
# DE_Latitude / DE_Longitude: signed integer, 1/10th micro-degree resolution.
# Range: Latitude [-900000000 .. 900000001], Longitude [-1799999999 .. 1800000001]
# unavailable value: 900000001 (lat) / 1800000001 (lon)
# ---------------------------------------------------------------------------
LATITUDE_UNAVAILABLE = 900000001
LONGITUDE_UNAVAILABLE = 1800000001


def encode_latitude(lat_deg: float) -> int:
    """Encode decimal degrees latitude into J2735 1/10 micro-degree integer."""
    if lat_deg is None:
        return LATITUDE_UNAVAILABLE
    if not (-90.0 <= lat_deg <= 90.0):
        raise ValueError(f"Latitude out of range: {lat_deg}")
    return int(round(lat_deg * 1e7))


def decode_latitude(raw: int) -> float | None:
    if raw == LATITUDE_UNAVAILABLE:
        return None
    return raw / 1e7


def encode_longitude(lon_deg: float) -> int:
    """Encode decimal degrees longitude into J2735 1/10 micro-degree integer."""
    if lon_deg is None:
        return LONGITUDE_UNAVAILABLE
    if not (-180.0 <= lon_deg <= 180.0):
        raise ValueError(f"Longitude out of range: {lon_deg}")
    return int(round(lon_deg * 1e7))


def decode_longitude(raw: int) -> float | None:
    if raw == LONGITUDE_UNAVAILABLE:
        return None
    return raw / 1e7


# ---------------------------------------------------------------------------
# Elevation
# DE_Elevation: signed integer, 0.1 meter resolution, offset -4096m..+61439m
# unavailable value: 0xF000 (-4096 encoded, treated as sentinel here for sim)
# ---------------------------------------------------------------------------
ELEVATION_UNAVAILABLE = -4096  # decimeters offset sentinel used by J2735


def encode_elevation(elev_m: float) -> int:
    if elev_m is None:
        return ELEVATION_UNAVAILABLE
    return int(round(elev_m * 10))


def decode_elevation(raw: int) -> float | None:
    if raw == ELEVATION_UNAVAILABLE:
        return None
    return raw / 10.0


# ---------------------------------------------------------------------------
# Speed
# DE_Speed / TransmissionAndSpeed.speed: unsigned integer, 0.02 m/s resolution
# Range 0..8191, unavailable = 8191
# ---------------------------------------------------------------------------
SPEED_UNAVAILABLE = 8191
SPEED_MAX_MPS = 163.82  # 8190 * 0.02


def encode_speed_mps(speed_mps: float) -> int:
    if speed_mps is None:
        return SPEED_UNAVAILABLE
    if speed_mps < 0 or speed_mps > SPEED_MAX_MPS:
        raise ValueError(f"Speed out of range: {speed_mps} m/s")
    return int(round(speed_mps / 0.02))


def decode_speed_mps(raw: int) -> float | None:
    if raw == SPEED_UNAVAILABLE:
        return None
    return raw * 0.02


# ---------------------------------------------------------------------------
# Heading
# DE_Heading: unsigned integer, 0.0125 degree resolution, 0..28800
# unavailable = 28800
# ---------------------------------------------------------------------------
HEADING_UNAVAILABLE = 28800


def encode_heading_deg(heading_deg: float) -> int:
    if heading_deg is None:
        return HEADING_UNAVAILABLE
    heading_deg = heading_deg % 360.0
    return int(round(heading_deg / 0.0125))


def decode_heading_deg(raw: int) -> float | None:
    if raw == HEADING_UNAVAILABLE:
        return None
    return (raw * 0.0125) % 360.0


# ---------------------------------------------------------------------------
# Geodesic helpers (used by geofencing, not part of J2735 itself)
# ---------------------------------------------------------------------------
EARTH_RADIUS_M = 6371000.0


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two lat/lon points (WGS-84 sphere approx)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return EARTH_RADIUS_M * c


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing (degrees, 0-360, 0=North) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    x = math.sin(dlambda) * math.cos(phi2)
    y = (math.cos(phi1) * math.sin(phi2)
         - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda))
    theta = math.atan2(x, y)
    return (math.degrees(theta) + 360.0) % 360.0
