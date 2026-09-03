"""
geofence.py
=============
Geofencing module for HELIX. Tracks known signalized intersections and,
given the ambulance's live position (fed from the fused Kalman state in
the full HELIX pipeline), decides:

  1. When to start transmitting SRM preemption requests (approach radius)
  2. When to cancel a request (vehicle left the intersection's influence
     area without ever confirming, or has passed through and cleared it)
  3. Which lane/approach the request should reference (bearing-based)

This module is deliberately radio/message agnostic -- it just emits
GeofenceEvent objects. The demo wires those events to SRM construction and
mock RSU transmission, but a real ESP32 port would call the same
`GeofenceEngine.update()` method every GPS/Kalman fix.

Two concentric radii are modeled per intersection, mirroring how real EVP
systems configure priority vs. preemption zones (e.g. Opticom GPS-based
systems typically use a larger "priority/early-warning" radius and a
tighter "preemption-confirmed" radius closer to the stop bar):

  - approach_radius_m: SRM PRIORITY/early request starts here
  - preempt_radius_m : SRM PREEMPTION (hard) request escalates here
  - clearance_radius_m: past the intersection -> send PRIORITY_CANCELLATION
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from ..utils.j2735_units import haversine_distance_m, bearing_deg


@dataclass
class Intersection:
    """A known signalized intersection with geofence radii and lane geometry."""
    intersection_id: int
    name: str
    latitude: float
    longitude: float
    approach_radius_m: float = 300.0     # start PRIORITY request
    preempt_radius_m: float = 120.0      # escalate to PREEMPTION
    clearance_radius_m: float = 40.0     # inside this + moving away -> cleared
    # Maps an approach bearing range (deg) to an IntersectionAccessPoint lane id.
    # e.g. {(315, 45): 1, (45, 135): 2, (135, 225): 3, (225, 315): 4}  (N/E/S/W)
    lane_bearing_map: dict = field(default_factory=lambda: {
        (315.0, 360.0): 1, (0.0, 45.0): 1,   # approaching from south, heading north -> lane 1
        (45.0, 135.0): 2,                     # approaching from west, heading east -> lane 2
        (135.0, 225.0): 3,                    # approaching from north, heading south -> lane 3
        (225.0, 315.0): 4,                     # approaching from east, heading west -> lane 4
    })

    def lane_for_bearing(self, bearing_to_intersection: float) -> int:
        """Resolve which inbound lane id corresponds to the vehicle's current
        bearing TOWARD the intersection (i.e. its direction of travel)."""
        b = bearing_to_intersection % 360.0
        for (lo, hi), lane_id in self.lane_bearing_map.items():
            if lo <= b < hi:
                return lane_id
        return 1  # default/unknown approach


class GeofenceState(Enum):
    OUTSIDE = auto()          # beyond approach_radius_m
    APPROACHING = auto()      # inside approach_radius_m, outside preempt_radius_m
    PREEMPTING = auto()       # inside preempt_radius_m
    CLEARED = auto()          # was preempting/approaching, now inside clearance_radius_m
                               # moving away, or has exited approach_radius_m after entry


class GeofenceEvent(Enum):
    NONE = auto()
    ENTER_APPROACH = auto()      # -> emit PRIORITY_REQUEST
    ENTER_PREEMPT = auto()       # -> emit PREEMPTION_REQUEST
    EXIT_CLEARED = auto()        # -> emit PREEMPTION_CANCELLATION / PRIORITY_CANCELLATION
    NO_CHANGE = auto()


@dataclass
class _TrackedIntersection:
    intersection: Intersection
    state: GeofenceState = GeofenceState.OUTSIDE
    last_distance_m: Optional[float] = None
    active_request_id: Optional[int] = None


class GeofenceEngine:
    """
    Stateful geofence tracker over a set of known intersections.

    Usage:
        engine = GeofenceEngine([intersection_a, intersection_b])
        for fix in gps_fixes:
            events = engine.update(fix.lat, fix.lon, fix.heading_deg)
            for ev in events:
                if ev.event == GeofenceEvent.ENTER_PREEMPT:
                    send_srm(...)
    """

    def __init__(self, intersections: list[Intersection]):
        self._tracked: dict[int, _TrackedIntersection] = {
            i.intersection_id: _TrackedIntersection(intersection=i) for i in intersections
        }
        self._next_request_id = 1

    def _alloc_request_id(self) -> int:
        rid = self._next_request_id
        self._next_request_id = (self._next_request_id + 1) % 256
        return rid

    def update(self, lat: float, lon: float, heading_deg: float) -> list["GeofenceUpdate"]:
        """Feed one position fix; returns a list of GeofenceUpdate (one per
        intersection whose state changed this tick)."""
        updates: list[GeofenceUpdate] = []
        for tracked in self._tracked.values():
            ix = tracked.intersection
            dist = haversine_distance_m(lat, lon, ix.latitude, ix.longitude)
            bearing_to_ix = bearing_deg(lat, lon, ix.latitude, ix.longitude)
            prev_state = tracked.state

            if dist <= ix.clearance_radius_m and tracked.last_distance_m is not None \
                    and dist > tracked.last_distance_m:
                # Inside the clearance ring AND moving away -> cleared the intersection
                new_state = GeofenceState.CLEARED
            elif dist <= ix.preempt_radius_m:
                new_state = GeofenceState.PREEMPTING
            elif dist <= ix.approach_radius_m:
                new_state = GeofenceState.APPROACHING
            else:
                new_state = GeofenceState.OUTSIDE

            event = GeofenceEvent.NO_CHANGE
            request_id = tracked.active_request_id

            if prev_state != GeofenceState.PREEMPTING and new_state == GeofenceState.PREEMPTING:
                event = GeofenceEvent.ENTER_PREEMPT
                if tracked.active_request_id is None:
                    tracked.active_request_id = self._alloc_request_id()
                request_id = tracked.active_request_id
            elif prev_state == GeofenceState.OUTSIDE and new_state == GeofenceState.APPROACHING:
                event = GeofenceEvent.ENTER_APPROACH
                if tracked.active_request_id is None:
                    tracked.active_request_id = self._alloc_request_id()
                request_id = tracked.active_request_id
            elif new_state == GeofenceState.CLEARED and prev_state in (
                    GeofenceState.PREEMPTING, GeofenceState.APPROACHING):
                event = GeofenceEvent.EXIT_CLEARED
                request_id = tracked.active_request_id
                tracked.active_request_id = None
            elif prev_state != GeofenceState.OUTSIDE and new_state == GeofenceState.OUTSIDE:
                # Left the geofence entirely without ever "clearing" (e.g. turned away)
                event = GeofenceEvent.EXIT_CLEARED
                request_id = tracked.active_request_id
                tracked.active_request_id = None

            tracked.state = new_state
            tracked.last_distance_m = dist

            if event != GeofenceEvent.NO_CHANGE:
                lane_id = ix.lane_for_bearing(bearing_to_ix)
                updates.append(GeofenceUpdate(
                    intersection=ix,
                    event=event,
                    state=new_state,
                    distance_m=dist,
                    bearing_deg=bearing_to_ix,
                    lane_id=lane_id,
                    request_id=request_id,
                ))
        return updates

    def state_of(self, intersection_id: int) -> GeofenceState:
        return self._tracked[intersection_id].state


@dataclass
class GeofenceUpdate:
    """Result of a geofence state transition for one intersection on one tick."""
    intersection: Intersection
    event: GeofenceEvent
    state: GeofenceState
    distance_m: float
    bearing_deg: float
    lane_id: int
    request_id: Optional[int]
