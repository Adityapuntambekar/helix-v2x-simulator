"""
Unit tests for the mock RSU interface.

These tests specifically verify the requirement: preemption requests must
correctly encode emergency vehicle location, speed, and heading data, and
that the mock RSU (acting as an NTCIP-style Priority Request Server)
decodes and validates them correctly before granting preemption.
"""
import pytest

from helix_v2x.rsu.mock_rsu import MockRSU, PreemptionStatus
from helix_v2x.messages.srm import (
    SignalRequestMessage, SignalRequest, RequestorDescription, RequestorType,
    RequestorPositionVector, PriorityRequestType, BasicVehicleRole,
)
from helix_v2x.messages.bsm import BasicSafetyMessage
from helix_v2x.messages.special_vehicle_extensions import (
    SpecialVehicleExtensions, SirenUse, LightbarInUse, ResponseType,
)

INTERSECTION_ID = 1042
INTERSECTION_LAT = 18.5236
INTERSECTION_LON = 73.8478


def make_rsu() -> MockRSU:
    rsu = MockRSU()
    rsu.register_intersection(
        INTERSECTION_ID, INTERSECTION_LAT, INTERSECTION_LON,
        lane_bearings={1: 180.0, 2: 270.0, 3: 0.0, 4: 90.0},
        # lane 1's outward bearing is 180 (south) -> inbound heading should be ~0 (vehicle heads north)
    )
    return rsu


def make_valid_srm(lat=18.5216, lon=73.8478, heading=0.0, speed=18.0, request_id=7) -> SignalRequestMessage:
    """A vehicle ~220m south of the intersection, heading north (bearing 0), lane 1."""
    return SignalRequestMessage(
        sequence_number=1,
        second=1000,
        expected_duration_s=25,
        request=SignalRequest(
            intersection_id=INTERSECTION_ID,
            request_id=request_id,
            request_type=PriorityRequestType.PREEMPTION_REQUEST,
            in_bound_lane_id=1,
        ),
        requestor=RequestorDescription(
            vehicle_id=0xABCDEF01,
            requestor_type=RequestorType(role=BasicVehicleRole.EMERGENCY, request_importance_level=7),
            position=RequestorPositionVector(latitude=lat, longitude=lon, heading_deg=heading, speed_mps=speed),
        ),
    )


def make_responding_bsm() -> BasicSafetyMessage:
    return BasicSafetyMessage(
        temp_id=0xABCDEF01,
        latitude=18.5216, longitude=73.8478,
        speed_mps=18.0, heading_deg=0.0,
        special_vehicle_ext=SpecialVehicleExtensions(
            siren_use=SirenUse.IN_USE, lightbar_use=LightbarInUse.IN_USE,
            response_type=ResponseType.EMERGENCY,
        ),
    )


def test_valid_preemption_request_is_granted():
    rsu = make_rsu()
    srm = make_valid_srm()
    record, ssm = rsu.receive_srm(srm.encode(), bsm_for_correlation=make_responding_bsm())
    assert record.status == PreemptionStatus.GRANTED
    assert ssm.status == PreemptionStatus.GRANTED
    assert rsu.is_granted(INTERSECTION_ID, record.request_id)


def test_location_correctly_decoded_by_rsu():
    """Core check: RSU must decode the exact EV location from the SRM."""
    rsu = make_rsu()
    srm = make_valid_srm(lat=18.5216, lon=73.8478)
    record, _ = rsu.receive_srm(srm.encode())
    assert record.decoded_latitude == pytest.approx(18.5216, abs=1e-6)
    assert record.decoded_longitude == pytest.approx(73.8478, abs=1e-6)


def test_speed_correctly_decoded_by_rsu():
    """Core check: RSU must decode the exact EV speed from the SRM."""
    rsu = make_rsu()
    for speed in (0.0, 12.5, 27.8, 40.0):
        srm = make_valid_srm(speed=speed)
        record, _ = rsu.receive_srm(srm.encode())
        assert record.decoded_speed_mps == pytest.approx(speed, abs=0.02)


def test_heading_correctly_decoded_by_rsu():
    """Core check: RSU must decode the exact EV heading from the SRM."""
    rsu = make_rsu()
    for heading in (0.0, 10.0, 350.0):
        srm = make_valid_srm(heading=heading)
        record, _ = rsu.receive_srm(srm.encode())
        assert record.decoded_heading_deg == pytest.approx(heading, abs=0.02)


def test_non_emergency_role_is_denied():
    rsu = make_rsu()
    srm = make_valid_srm()
    srm.requestor.requestor_type.role = BasicVehicleRole.BASIC_VEHICLE
    record, ssm = rsu.receive_srm(srm.encode())
    assert record.status == PreemptionStatus.DENIED_INVALID_ROLE
    assert not rsu.is_granted(INTERSECTION_ID, record.request_id)


def test_out_of_range_location_is_denied():
    rsu = make_rsu()
    # Vehicle claims to be at a location > 1000m from the registered intersection
    srm = make_valid_srm(lat=18.6500, lon=73.9800)
    record, ssm = rsu.receive_srm(srm.encode())
    assert record.status == PreemptionStatus.DENIED_OUT_OF_RANGE


def test_implausible_speed_is_denied():
    rsu = make_rsu()
    srm = make_valid_srm(speed=60.0)  # over MAX_PLAUSIBLE_SPEED_MPS (55.0)
    record, ssm = rsu.receive_srm(srm.encode())
    assert record.status == PreemptionStatus.DENIED_IMPLAUSIBLE_SPEED


def test_bearing_mismatch_is_denied():
    rsu = make_rsu()
    # Lane 1 expects inbound heading ~0 (north); claim heading 180 (south) instead -> mismatch
    srm = make_valid_srm(heading=180.0)
    record, ssm = rsu.receive_srm(srm.encode())
    assert record.status == PreemptionStatus.DENIED_BEARING_MISMATCH


def test_not_actively_responding_is_denied_when_bsm_correlated():
    rsu = make_rsu()
    srm = make_valid_srm()
    inactive_bsm = BasicSafetyMessage(
        temp_id=0xABCDEF01, latitude=18.5216, longitude=73.8478,
        speed_mps=18.0, heading_deg=0.0,
        special_vehicle_ext=SpecialVehicleExtensions(
            siren_use=SirenUse.NOT_IN_USE, lightbar_use=LightbarInUse.NOT_IN_USE,
        ),
    )
    record, ssm = rsu.receive_srm(srm.encode(), bsm_for_correlation=inactive_bsm)
    assert record.status == PreemptionStatus.DENIED_NOT_ACTIVELY_RESPONDING


def test_malformed_packet_is_denied_gracefully():
    rsu = make_rsu()
    record, ssm = rsu.receive_srm(b"\x00\x01\x02")  # garbage, too short
    assert record.status == PreemptionStatus.DENIED_MALFORMED
    assert ssm.status == PreemptionStatus.DENIED_MALFORMED


def test_cancellation_clears_active_grant():
    rsu = make_rsu()
    srm = make_valid_srm(request_id=9)
    record, _ = rsu.receive_srm(srm.encode(), bsm_for_correlation=make_responding_bsm())
    assert rsu.is_granted(INTERSECTION_ID, 9)

    cancel_srm = make_valid_srm(request_id=9)
    cancel_srm.request.request_type = PriorityRequestType.PREEMPTION_CANCELLATION
    record2, ssm2 = rsu.receive_srm(cancel_srm.encode())
    assert record2.status == PreemptionStatus.CANCELLED
    assert not rsu.is_granted(INTERSECTION_ID, 9)


def test_log_accumulates_all_processed_requests():
    rsu = make_rsu()
    rsu.receive_srm(make_valid_srm(request_id=1).encode())
    rsu.receive_srm(make_valid_srm(request_id=2).encode())
    assert len(rsu.log) == 2


def test_lane_id_preserved_through_grant():
    rsu = make_rsu()
    srm = make_valid_srm()
    srm.request.in_bound_lane_id = 1
    record, ssm = rsu.receive_srm(srm.encode(), bsm_for_correlation=make_responding_bsm())
    assert record.lane_id == 1
    assert ssm.granted_lane_id == 1


def test_other_vehicle_cannot_cancel_someone_elses_grant():
    rsu = make_rsu()
    rsu.receive_srm(make_valid_srm(request_id=11).encode(), bsm_for_correlation=make_responding_bsm())
    spoof = make_valid_srm(request_id=11)
    spoof.request.request_type = PriorityRequestType.PREEMPTION_CANCELLATION
    spoof.requestor.vehicle_id = 0x12345678
    record, _ = rsu.receive_srm(spoof.encode())
    assert record.status == PreemptionStatus.DENIED_NOT_OWNER
    assert rsu.is_granted(INTERSECTION_ID, 11)


def test_unregistered_intersection_is_denied():
    rsu = make_rsu()
    srm = make_valid_srm()
    srm.request.intersection_id = 9999
    record, _ = rsu.receive_srm(srm.encode(), bsm_for_correlation=make_responding_bsm())
    assert record.status == PreemptionStatus.DENIED_UNKNOWN_INTERSECTION


def test_bsm_from_a_different_vehicle_does_not_vouch_for_srm():
    rsu = make_rsu()
    bsm = make_responding_bsm()
    bsm.temp_id = 0x0BADF00D
    record, _ = rsu.receive_srm(make_valid_srm().encode(), bsm_for_correlation=bsm)
    assert record.status == PreemptionStatus.DENIED_NOT_ACTIVELY_RESPONDING
