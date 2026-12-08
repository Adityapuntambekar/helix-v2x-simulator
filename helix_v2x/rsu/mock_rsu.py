"""
mock_rsu.py
=============
Mock Roadside Unit (RSU) / traffic signal controller interface.

Purpose: verify, in software, that SRM preemption requests transmitted by
the ambulance node correctly encode emergency vehicle location, speed, and
heading -- exactly what a real RSU / NTCIP-1218-compliant Priority Request
Server (PRS) would validate before granting preemption to a signal
controller (e.g. an NTCIP 1202 Actuated Signal Controller / ASC).

Real-world mapping (informative, not literal protocol translation):
  - NTCIP 1218 defines the "Signal Control and Prioritization" (SCP) object
    model: a Priority Request Server (PRS) receives requests (analogous to
    our SRM), validates requestor identity/geometry, and forwards a Priority
    Request Server object to the ASC, which finally executes preemption
    against NTCIP 1202 phase control objects.
  - C-V2X / DSRC deployments instead have the RSU relay/parse J2735 SRM
    messages directly and drive the same ASC preemption inputs.

This mock RSU sits at the "receives SRM, validates, grants/denies" layer,
which is the layer both standards families converge on, and is therefore
the right level of fidelity for a software simulator without needing an
actual NTCIP TCP/IP stack.

Validation performed on every received SRM (mirrors what a real PRS checks
before trusting a preemption request):
  1. Message well-formed / decodable (structural validity)
  2. Requestor role indicates an authorized emergency vehicle
  3. Requestor position is within plausible range of the RSU's own known
     intersection location (anti-spoofing distance sanity check)
  4. Requestor speed is within a physically plausible range
  5. Requestor heading is consistent with one of the intersection's known
     approaches (rejects a request "arriving" from a bearing that doesn't
     correspond to any real inbound lane)
  6. SpecialVehicleExtensions (if BSM correlation is provided) shows the
     vehicle is actively responding (siren+lights) per NTCIP 1218 policy
     that non-emergency-mode vehicles should not receive preemption
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from ..messages.srm import SignalRequestMessage, PriorityRequestType
from ..messages.bsm import BasicSafetyMessage
from ..utils.j2735_units import haversine_distance_m

MAX_PLAUSIBLE_SPEED_MPS = 55.0        # ~198 km/h ceiling, generous for an EV code-3 run
MAX_REQUESTOR_DISTANCE_M = 1000.0     # requests from farther than this are rejected as implausible
BEARING_TOLERANCE_DEG = 60.0          # allowed deviation from the nearest known lane bearing centerline


class PreemptionStatus(Enum):
    GRANTED = auto()
    DENIED_INVALID_ROLE = auto()
    DENIED_OUT_OF_RANGE = auto()
    DENIED_IMPLAUSIBLE_SPEED = auto()
    DENIED_BEARING_MISMATCH = auto()
    DENIED_NOT_ACTIVELY_RESPONDING = auto()
    DENIED_MALFORMED = auto()
    CANCELLED = auto()
    DENIED_NOT_OWNER = auto()          # cancellation from a vehicle that doesn't hold the grant
    DENIED_UNKNOWN_INTERSECTION = auto()


@dataclass
class PreemptionRecord:
    """Audit-log entry the mock RSU keeps for every SRM it processes --
    this is what the unit tests inspect to confirm location/speed/heading
    were decoded correctly end to end."""
    request_id: int
    vehicle_id: int
    intersection_id: int
    status: PreemptionStatus
    decoded_latitude: float
    decoded_longitude: float
    decoded_speed_mps: float
    decoded_heading_deg: float
    lane_id: int
    reason: str = ""


@dataclass
class SignalStatusMessage:
    """Minimal SAE J2735-style Signal Status Message (SSM) the RSU would
    reply with, confirming grant/denial back to the requester."""
    intersection_id: int
    request_id: int
    status: PreemptionStatus
    granted_lane_id: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "intersectionId": self.intersection_id,
            "requestId": self.request_id,
            "status": self.status.name,
            "grantedLaneId": self.granted_lane_id,
        }


@dataclass
class _RSUIntersectionConfig:
    intersection_id: int
    latitude: float
    longitude: float
    # bearing centerlines (deg) for each known inbound lane, e.g. {1: 0.0, 2: 90.0, 3: 180.0, 4: 270.0}
    lane_bearings: dict = field(default_factory=dict)


class MockRSU:
    """
    Mock RSU / NTCIP-style Priority Request Server.

    Receives raw bytes (as if off the ESP-NOW / radio link), decodes them
    as SRM, validates, and produces a PreemptionRecord + SignalStatusMessage.
    Keeps an in-memory log for test inspection.
    """

    def __init__(self, intersections: list[_RSUIntersectionConfig] | None = None):
        self._intersections: dict[int, _RSUIntersectionConfig] = {
            cfg.intersection_id: cfg for cfg in (intersections or [])
        }
        self.log: list[PreemptionRecord] = []
        self.active_grants: dict[tuple[int, int], PreemptionRecord] = {}  # (intersection_id, request_id) -> record

    def register_intersection(self, intersection_id: int, latitude: float, longitude: float,
                               lane_bearings: dict) -> None:
        self._intersections[intersection_id] = _RSUIntersectionConfig(
            intersection_id=intersection_id, latitude=latitude, longitude=longitude,
            lane_bearings=lane_bearings,
        )

    def _bearing_matches_lane(self, cfg: _RSUIntersectionConfig, lane_id: int, heading_deg: float) -> bool:
        """A vehicle heading TOWARD the intersection on lane N should have a
        heading roughly opposite the lane's outward bearing centerline (i.e.
        it travels inbound). We allow +/- BEARING_TOLERANCE_DEG slack."""
        if lane_id not in cfg.lane_bearings:
            return True  # unknown lane geometry -> don't fail the request on this alone
        expected_inbound_heading = (cfg.lane_bearings[lane_id] + 180.0) % 360.0
        diff = abs((heading_deg - expected_inbound_heading + 180.0) % 360.0 - 180.0)
        return diff <= BEARING_TOLERANCE_DEG

    def receive_srm(self, raw_bytes: bytes,
                     bsm_for_correlation: Optional[BasicSafetyMessage] = None) -> tuple[PreemptionRecord, SignalStatusMessage]:
        """
        Process one raw SRM frame as if received over the radio link.

        `bsm_for_correlation`, if provided, is the BSM most recently received
        from the same vehicle -- used to check SpecialVehicleExtensions
        (siren/lightbar) per NTCIP 1218 policy that preemption should only be
        granted to vehicles actively signaling an emergency response.
        """
        try:
            srm = SignalRequestMessage.decode(raw_bytes)
        except (ValueError, struct_error_types()) as exc:
            record = PreemptionRecord(
                request_id=-1, vehicle_id=-1, intersection_id=-1,
                status=PreemptionStatus.DENIED_MALFORMED,
                decoded_latitude=0.0, decoded_longitude=0.0,
                decoded_speed_mps=0.0, decoded_heading_deg=0.0,
                lane_id=-1, reason=f"decode error: {exc}",
            )
            self.log.append(record)
            return record, SignalStatusMessage(-1, -1, PreemptionStatus.DENIED_MALFORMED)

        pos = srm.requestor.position
        lat, lon = pos.latitude, pos.longitude
        speed, heading = pos.speed_mps, pos.heading_deg
        intersection_id = srm.request.intersection_id
        request_id = srm.request.request_id
        lane_id = srm.request.in_bound_lane_id

        status = PreemptionStatus.GRANTED
        reason = "ok"

        # 1. Cancellation short-circuits validation -- always honored if a grant exists
        if srm.request.request_type in (PriorityRequestType.PRIORITY_CANCELLATION,
                                         PriorityRequestType.PREEMPTION_CANCELLATION):
            # Only the vehicle that holds a grant may cancel it; otherwise any
            # radio in range could knock an ambulance's preemption off by
            # replaying its request id with a cancellation type.
            key = (intersection_id, request_id)
            grant = self.active_grants.get(key)
            if grant is not None and grant.vehicle_id != srm.requestor.vehicle_id:
                cancel_status = PreemptionStatus.DENIED_NOT_OWNER
                cancel_reason = (f"vehicle {srm.requestor.vehicle_id:#x} tried to cancel a grant "
                                 f"held by {grant.vehicle_id:#x}")
            else:
                self.active_grants.pop(key, None)
                cancel_status = PreemptionStatus.CANCELLED
                cancel_reason = "cancellation processed"
            record = PreemptionRecord(
                request_id=request_id, vehicle_id=srm.requestor.vehicle_id,
                intersection_id=intersection_id, status=cancel_status,
                decoded_latitude=lat, decoded_longitude=lon,
                decoded_speed_mps=speed, decoded_heading_deg=heading,
                lane_id=lane_id, reason=cancel_reason,
            )
            self.log.append(record)
            return record, SignalStatusMessage(intersection_id, request_id, cancel_status)

        # 2. Requestor role check
        role = srm.requestor.requestor_type.role
        from ..messages.srm import BasicVehicleRole
        if role not in (BasicVehicleRole.EMERGENCY, BasicVehicleRole.FIRE, BasicVehicleRole.ROAD_RESCUE):
            status, reason = PreemptionStatus.DENIED_INVALID_ROLE, f"role {role.name} not authorized for preemption"

        # 3. Distance sanity check against RSU's known intersection location
        cfg = self._intersections.get(intersection_id)
        if status == PreemptionStatus.GRANTED and cfg is None:
            # Previously an unregistered intersection id skipped the distance
            # and bearing checks entirely and was GRANTED.
            status = PreemptionStatus.DENIED_UNKNOWN_INTERSECTION
            reason = f"intersection {intersection_id} is not served by this RSU"
        if status == PreemptionStatus.GRANTED and cfg is not None:
            dist = haversine_distance_m(lat, lon, cfg.latitude, cfg.longitude)
            if dist > MAX_REQUESTOR_DISTANCE_M:
                status = PreemptionStatus.DENIED_OUT_OF_RANGE
                reason = f"requestor {dist:.0f}m from intersection, exceeds {MAX_REQUESTOR_DISTANCE_M:.0f}m limit"

        # 4. Speed plausibility
        if status == PreemptionStatus.GRANTED and (speed < 0 or speed > MAX_PLAUSIBLE_SPEED_MPS):
            status = PreemptionStatus.DENIED_IMPLAUSIBLE_SPEED
            reason = f"speed {speed:.1f} m/s implausible"

        # 5. Bearing / lane geometry consistency
        if status == PreemptionStatus.GRANTED and cfg is not None:
            if not self._bearing_matches_lane(cfg, lane_id, heading):
                status = PreemptionStatus.DENIED_BEARING_MISMATCH
                reason = f"heading {heading:.1f} deg inconsistent with lane {lane_id} geometry"

        # 6. SpecialVehicleExtensions cross-check (siren + lightbar active), if BSM supplied
        if status == PreemptionStatus.GRANTED and bsm_for_correlation is not None:
            ext = bsm_for_correlation.special_vehicle_ext
            if bsm_for_correlation.temp_id != srm.requestor.vehicle_id:
                status = PreemptionStatus.DENIED_NOT_ACTIVELY_RESPONDING
                reason = "correlated BSM temp_id does not match SRM vehicle_id"
            elif ext is None or not ext.is_actively_responding():
                status = PreemptionStatus.DENIED_NOT_ACTIVELY_RESPONDING
                reason = "BSM SpecialVehicleExtensions do not show active siren+lightbar response"

        record = PreemptionRecord(
            request_id=request_id,
            vehicle_id=srm.requestor.vehicle_id,
            intersection_id=intersection_id,
            status=status,
            decoded_latitude=lat,
            decoded_longitude=lon,
            decoded_speed_mps=speed,
            decoded_heading_deg=heading,
            lane_id=lane_id,
            reason=reason,
        )
        self.log.append(record)

        if status == PreemptionStatus.GRANTED:
            self.active_grants[(intersection_id, request_id)] = record

        ssm = SignalStatusMessage(
            intersection_id=intersection_id,
            request_id=request_id,
            status=status,
            granted_lane_id=lane_id if status == PreemptionStatus.GRANTED else None,
        )
        return record, ssm

    def is_granted(self, intersection_id: int, request_id: int) -> bool:
        return (intersection_id, request_id) in self.active_grants


def struct_error_types():
    """Small helper so `receive_srm`'s except clause also catches
    struct.error for malformed/truncated frames without importing struct
    at module top purely for exception typing."""
    import struct
    return struct.error
