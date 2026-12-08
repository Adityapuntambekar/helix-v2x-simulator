"""Tests for road-following route generation (the 'ambulance drives through
the river' fix)."""
import math

import numpy as np
import pytest

from helix_v2x.estimation.road_route import (
    RoadPath, decode_polyline, DEFAULT_ROUTE_POLYLINE, DEFAULT_ROUTE_JUNCTIONS,
)
from helix_v2x.estimation.simulate_route import generate_route
from helix_v2x.utils.j2735_units import haversine_distance_m


def test_decode_polyline_reference_example():
    # Google's documented example polyline
    pts = decode_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@")
    assert pts == [(38.5, -120.2), (40.7, -120.95), (43.252, -126.453)]


def test_default_route_matches_osrm_endpoints_and_length():
    path = RoadPath.default()
    pts = decode_polyline(DEFAULT_ROUTE_POLYLINE)
    assert pts[0] == pytest.approx((18.51666, 73.84121), abs=1e-5)
    assert pts[-1] == pytest.approx((18.531, 73.84749), abs=1e-5)
    assert 2200 < path.length_m < 2450   # OSRM reports ~2326 m


def _distance_to_polyline_m(lat, lon, poly):
    """Min distance from a point to a lat/lon polyline (local flat approx)."""
    lat0 = poly[0][0]
    k = 111320.0
    c = math.cos(math.radians(lat0))
    P = np.array([[(p[1]) * k * c, p[0] * k] for p in poly])
    q = np.array([lon * k * c, lat * k])
    best = np.inf
    for a, b in zip(P[:-1], P[1:]):
        ab = b - a
        t = np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        best = min(best, np.linalg.norm(q - (a + t * ab)))
    return best


def test_ground_truth_stays_on_the_road():
    df = generate_route()
    poly = decode_polyline(DEFAULT_ROUTE_POLYLINE)
    sample = df.iloc[::200]
    dev = [_distance_to_polyline_m(r.true_lat, r.true_lon, poly) for r in sample.itertuples()]
    # Heading smoothing rounds corners slightly, but the truth never leaves the road
    assert max(dev) < 3.0


def test_full_route_is_driven_and_vehicle_stops_at_end():
    path = RoadPath.default()
    df = generate_route(path=path)
    end_lat, end_lon = path.to_latlon(path.x[-1], path.y[-1])
    last = df.iloc[-1]
    assert haversine_distance_m(last.true_lat, last.true_lon, float(end_lat), float(end_lon)) < 2.0
    assert last.true_speed_mps < 0.1


def test_vehicle_slows_for_sharp_turns():
    path = RoadPath.default()
    v = path.speed_limit_profile(cruise_speed_mps=15.0)
    sharp = np.abs(path.curvature) > 0.04        # radius < 25 m
    assert sharp.any()
    assert v[sharp].max() < 10.0


def test_junctions_lie_on_the_route():
    path = RoadPath.default()
    for _, lat, lon in DEFAULT_ROUTE_JUNCTIONS:
        slat, slon, _ = path.nearest_point(lat, lon)
        assert haversine_distance_m(lat, lon, slat, slon) < 5.0
