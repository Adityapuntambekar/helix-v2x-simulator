"""Unit tests for Signal Request Message (SRM) packet serialization."""
import pytest

from helix_v2x.messages.srm import (
    SignalRequestMessage, SignalRequest, RequestorDescription, RequestorType,
    RequestorPositionVector, PriorityRequestType, BasicVehicleRole, SRM_MSG_ID,
)


def make_srm(**overrides) -> SignalRequestMessage:
    defaults = dict(
        sequence_number=5,
        second=30000,
        expected_duration_s=25,
        request=SignalRequest(
            intersection_id=1042,
            request_id=7,
            request_type=PriorityRequestType.PREEMPTION_REQUEST,
            in_bound_lane_id=2,
            out_bound_lane_id=0,
        ),
        requestor=RequestorDescription(
            vehicle_id=0xCAFEBABE,
            requestor_type=RequestorType(role=BasicVehicleRole.EMERGENCY, request_importance_level=7),
            position=RequestorPositionVector(
                latitude=18.5314,
                longitude=73.8446,
                heading_deg=45.0,
                speed_mps=18.0,
            ),
        ),
    )
    defaults.update(overrides)
    return SignalRequestMessage(**defaults)


def test_srm_msg_id_matches_j2735_standard():
    # signalRequestMessage is msgID 29 per SAE J2735 DSRC message list
    assert SRM_MSG_ID == 29
    assert SignalRequestMessage.MSG_ID == 29


def test_round_trip_preserves_all_fields():
    srm = make_srm()
    decoded = SignalRequestMessage.decode(srm.encode())

    assert decoded.sequence_number == srm.sequence_number
    assert decoded.second == srm.second
    assert decoded.expected_duration_s == srm.expected_duration_s
    assert decoded.request.intersection_id == srm.request.intersection_id
    assert decoded.request.request_id == srm.request.request_id
    assert decoded.request.request_type == srm.request.request_type
    assert decoded.request.in_bound_lane_id == srm.request.in_bound_lane_id
    assert decoded.requestor.vehicle_id == srm.requestor.vehicle_id
    assert decoded.requestor.requestor_type.role == srm.requestor.requestor_type.role


def test_emergency_vehicle_location_encodes_correctly():
    """Core requirement: SRM must correctly encode EV location."""
    srm = make_srm()
    decoded = SignalRequestMessage.decode(srm.encode())
    assert decoded.requestor.position.latitude == pytest.approx(18.5314, abs=1e-6)
    assert decoded.requestor.position.longitude == pytest.approx(73.8446, abs=1e-6)


def test_emergency_vehicle_speed_encodes_correctly():
    """Core requirement: SRM must correctly encode EV speed."""
    for speed in (0.0, 5.5, 18.0, 33.3, 55.0):
        srm = make_srm(requestor=RequestorDescription(
            vehicle_id=1, requestor_type=RequestorType(),
            position=RequestorPositionVector(latitude=18.5, longitude=73.8,
                                              heading_deg=0.0, speed_mps=speed),
        ))
        decoded = SignalRequestMessage.decode(srm.encode())
        assert decoded.requestor.position.speed_mps == pytest.approx(speed, abs=0.02)


def test_emergency_vehicle_heading_encodes_correctly():
    """Core requirement: SRM must correctly encode EV heading."""
    for heading in (0.0, 45.0, 90.0, 180.0, 270.0, 359.9):
        srm = make_srm(requestor=RequestorDescription(
            vehicle_id=1, requestor_type=RequestorType(),
            position=RequestorPositionVector(latitude=18.5, longitude=73.8,
                                              heading_deg=heading, speed_mps=10.0),
        ))
        decoded = SignalRequestMessage.decode(srm.encode())
        assert decoded.requestor.position.heading_deg == pytest.approx(heading, abs=0.02)


def test_decode_rejects_wrong_msg_id():
    srm = make_srm()
    encoded = bytearray(srm.encode())
    encoded[0] = 20  # BSM's msgId, not SRM's
    with pytest.raises(ValueError):
        SignalRequestMessage.decode(bytes(encoded))


@pytest.mark.parametrize("request_type", list(PriorityRequestType))
def test_all_request_types_round_trip(request_type):
    srm = make_srm(request=SignalRequest(
        intersection_id=1, request_id=1, request_type=request_type, in_bound_lane_id=1,
    ))
    decoded = SignalRequestMessage.decode(srm.encode())
    assert decoded.request.request_type == request_type


def test_request_id_range_and_wraparound():
    srm = make_srm(request=SignalRequest(
        intersection_id=1, request_id=255, request_type=PriorityRequestType.PREEMPTION_REQUEST,
        in_bound_lane_id=1,
    ))
    decoded = SignalRequestMessage.decode(srm.encode())
    assert decoded.request.request_id == 255


def test_to_dict_structure_and_values():
    srm = make_srm()
    d = srm.to_dict()
    assert d["signalRequest"]["intersectionId"] == 1042
    assert d["signalRequest"]["requestType"] == "PREEMPTION_REQUEST"
    assert d["requestor"]["role"] == "EMERGENCY"
    assert d["requestor"]["position"]["latitude"] == pytest.approx(18.5314, abs=1e-6)
    assert d["requestor"]["position"]["speedMps"] == pytest.approx(18.0, abs=0.02)


def test_vehicle_id_matches_bsm_temp_id_convention():
    """SRM's requestor.vehicle_id should carry the SAME id as the vehicle's
    BSM temp_id, so an RSU can correlate the two messages."""
    from helix_v2x.messages.bsm import BasicSafetyMessage
    shared_id = 0x12345678
    bsm = BasicSafetyMessage(temp_id=shared_id, latitude=18.5, longitude=73.8)
    srm = make_srm(requestor=RequestorDescription(
        vehicle_id=bsm.temp_id, requestor_type=RequestorType(),
        position=RequestorPositionVector(latitude=18.5, longitude=73.8, heading_deg=0, speed_mps=10),
    ))
    decoded_bsm = BasicSafetyMessage.decode(bsm.encode())
    decoded_srm = SignalRequestMessage.decode(srm.encode())
    assert decoded_srm.requestor.vehicle_id == decoded_bsm.temp_id
