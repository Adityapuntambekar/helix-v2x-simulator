"""
helix_v2x.estimation.road_route

Road-following ground-truth paths for the simulator.

The original demo built the ambulance's "route" in a flat x/y plane (drive
due north, turn 45 deg) and only converted it to lat/lon at the end. Drawn on
an OpenStreetMap basemap that line ignored the street grid entirely and cut
straight across the Mula-Mutha river. This module instead drives the
simulated vehicle along a real road polyline (from OSRM / OpenStreetMap), so
the ground truth, GPS fixes and fused track all stay on actual streets.

The default route is a ~2.3 km run up FC Road (Gopal Krushna Gokhale Path)
from Deccan Gymkhana to the Ganeshkhind Road junction at Shivajinagar,
fetched once from the public OSRM demo server and embedded here so tests
and the dashboard work offline. Use `fetch_osrm_polyline()` to pull any
other route.
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_M = 6371000.0

# OSRM driving route, Deccan Gymkhana (18.5167, 73.8414) -> Shivajinagar
# (18.5310, 73.8475), encoded polyline (precision 5). Source: OSRM /
# OpenStreetMap contributors (ODbL).
DEFAULT_ROUTE_POLYLINE = (
    r"cp_pBqbuaMpAUfBg@FgAI[_AJ[Fg@HeBXcANUDM@MBM@_@Dy@H}@HqALiAJm@FqBRmBLK@i@DYB[Bu@DWB_BH]@C?}@@I?Y@E?"
    r"UAg@CsEq@wAUYEKAWE]Ee@K[G]GMCk@KMCq@OUEMESGC?e@Qs@]GEKEWKMGSKQIcDuAOG[MMMIGKEUISIm@YOGcBw@uB}@wEuB"
    r"WMKEGEQAc@e@BM\mBJk@ZoBPeABMJs@BMPgANYc@K"
)

# Real junctions on that route (OSRM maneuver points), used as the demo's
# signalized intersections.
DEFAULT_ROUTE_JUNCTIONS = [
    # (name, lat, lon)
    ("FC Road (Gokhale Path) junction", 18.528188, 73.842872),
    ("FC Road x Ganeshkhind Road", 18.531366, 73.844604),
]


def decode_polyline(encoded: str, precision: int = 5) -> list[tuple[float, float]]:
    """Decode a Google/OSRM encoded polyline into [(lat, lon), ...]."""
    factor = 10 ** precision
    i = lat = lon = 0
    out: list[tuple[float, float]] = []
    while i < len(encoded):
        for which in (0, 1):
            result = shift = 0
            while True:
                b = ord(encoded[i]) - 63
                i += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if which == 0:
                lat += delta
            else:
                lon += delta
        out.append((lat / factor, lon / factor))
    return out


def fetch_osrm_polyline(start: tuple[float, float], end: tuple[float, float],
                        server: str = "https://router.project-osrm.org") -> list[tuple[float, float]]:
    """Fetch a road-following driving route between two (lat, lon) points
    from an OSRM server. Needs network access; the public demo server is
    rate-limited, so cache the result instead of calling this every run."""
    url = (f"{server}/route/v1/driving/{start[1]},{start[0]};{end[1]},{end[0]}"
           "?overview=full&geometries=polyline")
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.load(resp)
    if data.get("code") != "Ok" or not data.get("routes"):
        raise RuntimeError(f"OSRM returned no route: {data.get('code')}")
    return decode_polyline(data["routes"][0]["geometry"])


@dataclass
class RoadPath:
    """A road polyline resampled at `step_m` spacing in a local east/north
    tangent plane centred on (origin_lat, origin_lon), with a smoothed
    heading and curvature at every sample."""
    origin_lat: float
    origin_lon: float
    s: np.ndarray            # distance along path (m)
    x: np.ndarray            # east (m)
    y: np.ndarray            # north (m)
    heading_rad: np.ndarray  # unwrapped, 0 = north, clockwise positive
    curvature: np.ndarray    # 1/m

    @property
    def length_m(self) -> float:
        return float(self.s[-1])

    @classmethod
    def from_latlon(cls, points: list[tuple[float, float]], origin_lat: float | None = None,
                    origin_lon: float | None = None, step_m: float = 1.0,
                    heading_smoothing_m: float = 6.0) -> "RoadPath":
        if len(points) < 2:
            raise ValueError("a path needs at least two points")
        origin_lat = points[0][0] if origin_lat is None else origin_lat
        origin_lon = points[0][1] if origin_lon is None else origin_lon
        coslat = math.cos(math.radians(origin_lat))
        pts = np.array(points, dtype=float)
        px = np.radians(pts[:, 1] - origin_lon) * EARTH_RADIUS_M * coslat
        py = np.radians(pts[:, 0] - origin_lat) * EARTH_RADIUS_M

        # drop duplicate vertices, then resample evenly by arc length
        seg = np.hypot(np.diff(px), np.diff(py))
        keep = np.concatenate([[True], seg > 1e-6])
        px, py = px[keep], py[keep]
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))])
        s = np.arange(0.0, cum[-1], step_m)
        s = np.append(s, cum[-1]) if s[-1] < cum[-1] else s
        x = np.interp(s, cum, px)
        y = np.interp(s, cum, py)

        # heading of each resampled segment, unwrapped, then Gaussian-smoothed
        # so corners become finite-radius turns (finite yaw rate for the IMU)
        hdg = np.unwrap(np.arctan2(np.diff(x), np.diff(y)))
        hdg = np.append(hdg, hdg[-1])
        sigma = max(heading_smoothing_m / step_m, 1e-6)
        half = int(3 * sigma)
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
        kernel /= kernel.sum()
        padded = np.pad(hdg, half, mode="edge")
        hdg_s = np.convolve(padded, kernel, mode="valid")
        curvature = np.gradient(hdg_s, s)
        return cls(origin_lat, origin_lon, s, x, y, hdg_s, curvature)

    @classmethod
    def default(cls) -> "RoadPath":
        return cls.from_latlon(decode_polyline(DEFAULT_ROUTE_POLYLINE))

    def to_latlon(self, x, y):
        coslat = math.cos(math.radians(self.origin_lat))
        lat = self.origin_lat + np.degrees(np.asarray(y) / EARTH_RADIUS_M)
        lon = self.origin_lon + np.degrees(np.asarray(x) / (EARTH_RADIUS_M * coslat))
        return lat, lon

    def sample(self, s_query):
        """Position (x, y), unwrapped heading (rad) at distance(s) along path."""
        s_query = np.clip(s_query, 0.0, self.length_m)
        return (np.interp(s_query, self.s, self.x),
                np.interp(s_query, self.s, self.y),
                np.interp(s_query, self.s, self.heading_rad))

    def speed_limit_profile(self, cruise_speed_mps: float, max_lateral_accel: float = 2.5,
                            max_decel: float = 2.5) -> np.ndarray:
        """Max speed at each sample: cruise speed, capped by curvature
        (v^2 * k <= a_lat), braking in time for each curve and for a stop at
        the end of the route."""
        k = np.maximum(np.abs(self.curvature), 1e-9)
        v = np.minimum(cruise_speed_mps, np.sqrt(max_lateral_accel / k))
        v[-1] = 0.0
        ds = np.diff(self.s)
        for i in range(len(v) - 2, -1, -1):   # backward pass: brake in time
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * max_decel * ds[i]))
        return v

    def nearest_point(self, lat: float, lon: float) -> tuple[float, float, float]:
        """Snap a lat/lon onto the path: returns (lat, lon, distance_along_m)."""
        coslat = math.cos(math.radians(self.origin_lat))
        qx = math.radians(lon - self.origin_lon) * EARTH_RADIUS_M * coslat
        qy = math.radians(lat - self.origin_lat) * EARTH_RADIUS_M
        i = int(np.argmin(np.hypot(self.x - qx, self.y - qy)))
        plat, plon = self.to_latlon(self.x[i], self.y[i])
        return float(plat), float(plon), float(self.s[i])
