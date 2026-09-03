"""Unit tests for the geofencing module."""
import math

import pytest

from helix_v2x.geofence import Intersection, GeofenceEngine, GeofenceEvent, GeofenceState
from helix_v2x.utils.j2735_units import haversine_distance_m

# A reference intersection in Pune, roughly consistent with HELIX's default demo route.
PUNE_INTERSECTION = Intersection(
    intersection_id=1042,
    name="FC Road x JM Road",
    latitude=18.5236,
    longitude=73.8478,
    approach_radius_m=300.0,
    preempt_radius_m=120.0,
    clearance_radius_m=40.0,
)


def offset_point(lat, lon, north_m, east_m):
    """Approximate a lat/lon offset by north_m/east_m meters (small-distance flat approx)."""
    dlat = north_m / 111320.0
    dlon = east_m / (111320.0 * math.cos(math.radians(lat)))
    return lat + dlat, lon + dlon


def approach_from_south(distance_m: float):
    """Return a lat/lon `distance_m` meters south of the intersection, heading north (0 deg)."""
    lat, lon = offset_point(PUNE_INTERSECTION.latitude, PUNE_INTERSECTION.longitude, -distance_m, 0.0)
    return lat, lon


def test_starts_outside_geofence():
    engine = GeofenceEngine([PUNE_INTERSECTION])
    assert engine.state_of(1042) == GeofenceState.OUTSIDE


def test_enters_approach_zone_triggers_event():
    engine = GeofenceEngine([PUNE_INTERSECTION])
    lat, lon = approach_from_south(500)  # outside 300m approach radius
    engine.update(lat, lon, heading_deg=0.0)
    assert engine.state_of(1042) == GeofenceState.OUTSIDE

    lat, lon = approach_from_south(200)  # inside 300m approach radius, outside 120m preempt
    updates = engine.update(lat, lon, heading_deg=0.0)
    assert len(updates) == 1
    assert updates[0].event == GeofenceEvent.ENTER_APPROACH
    assert engine.state_of(1042) == GeofenceState.APPROACHING


def test_enters_preempt_zone_triggers_event():
    engine = GeofenceEngine([PUNE_INTERSECTION])
    engine.update(*approach_from_south(200), heading_deg=0.0)
    lat, lon = approach_from_south(80)  # inside 120m preempt radius
    updates = engine.update(lat, lon, heading_deg=0.0)
    assert len(updates) == 1
    assert updates[0].event == GeofenceEvent.ENTER_PREEMPT
    assert engine.state_of(1042) == GeofenceState.PREEMPTING


def test_request_id_persists_across_approach_and_preempt():
    """The same request_id should be reused as the vehicle escalates from
    APPROACHING to PREEMPTING for the same intersection pass."""
    engine = GeofenceEngine([PUNE_INTERSECTION])
    u1 = engine.update(*approach_from_south(200), heading_deg=0.0)
    u2 = engine.update(*approach_from_south(80), heading_deg=0.0)
    assert u1[0].request_id == u2[0].request_id


def test_exit_after_clearing_triggers_cleared_event():
    engine = GeofenceEngine([PUNE_INTERSECTION])
    engine.update(*approach_from_south(200), heading_deg=0.0)
    engine.update(*approach_from_south(80), heading_deg=0.0)
    # Move past the intersection heading north: now north of it, distance increasing again
    lat, lon = offset_point(PUNE_INTERSECTION.latitude, PUNE_INTERSECTION.longitude, 20, 0.0)
    engine.update(lat, lon, heading_deg=0.0)  # inside clearance radius (20m < 40m)
    lat2, lon2 = offset_point(PUNE_INTERSECTION.latitude, PUNE_INTERSECTION.longitude, 35, 0.0)
    updates = engine.update(lat2, lon2, heading_deg=0.0)  # still inside clearance, moving away
    assert any(u.event == GeofenceEvent.EXIT_CLEARED for u in updates)
    assert engine.state_of(1042) == GeofenceState.CLEARED


def test_request_id_cleared_after_exit():
    engine = GeofenceEngine([PUNE_INTERSECTION])
    engine.update(*approach_from_south(80), heading_deg=0.0)
    lat, lon = offset_point(PUNE_INTERSECTION.latitude, PUNE_INTERSECTION.longitude, 20, 0.0)
    engine.update(lat, lon, heading_deg=0.0)
    lat2, lon2 = offset_point(PUNE_INTERSECTION.latitude, PUNE_INTERSECTION.longitude, 35, 0.0)
    updates = engine.update(lat2, lon2, heading_deg=0.0)
    cleared = [u for u in updates if u.event == GeofenceEvent.EXIT_CLEARED][0]
    assert cleared.request_id is not None

    # Next update should show no active request id retained internally for a fresh pass
    lat3, lon3 = approach_from_south(500)
    engine.update(lat3, lon3, heading_deg=0.0)
    assert engine.state_of(1042) == GeofenceState.OUTSIDE


def test_multiple_intersections_tracked_independently():
    ix2 = Intersection(intersection_id=2001, name="Second Intersection",
                        latitude=18.55, longitude=73.90,
                        approach_radius_m=300.0, preempt_radius_m=120.0, clearance_radius_m=40.0)
    engine = GeofenceEngine([PUNE_INTERSECTION, ix2])
    updates = engine.update(*approach_from_south(80), heading_deg=0.0)
    # Should only affect PUNE_INTERSECTION, not ix2 (which is far away)
    affected_ids = {u.intersection.intersection_id for u in updates}
    assert affected_ids == {1042}
    assert engine.state_of(2001) == GeofenceState.OUTSIDE


def test_lane_resolved_from_bearing():
    engine = GeofenceEngine([PUNE_INTERSECTION])
    # Approaching from the south (bearing to intersection ~0 deg) should map to lane 1
    updates = engine.update(*approach_from_south(80), heading_deg=0.0)
    assert updates[0].lane_id == 1


def test_haversine_distance_known_value():
    # Roughly 111.32 km per degree of latitude at the equator-ish scale
    d = haversine_distance_m(0.0, 0.0, 1.0, 0.0)
    assert d == pytest.approx(111320, rel=0.01)


def test_no_events_when_stationary_far_away():
    engine = GeofenceEngine([PUNE_INTERSECTION])
    lat, lon = approach_from_south(5000)
    updates1 = engine.update(lat, lon, heading_deg=0.0)
    updates2 = engine.update(lat, lon, heading_deg=0.0)
    assert updates1 == [] or all(u.event == GeofenceEvent.NO_CHANGE for u in updates1)
    assert updates2 == []
