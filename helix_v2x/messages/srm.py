"""
srm.py
========
Implements SAE J2735 MSG_SignalRequestMessage (SRM) - the message an
equipped vehicle sends to an RSU at a signalized intersection to request
either PRIORITY or PREEMPTION service. This is the message that actually
triggers the traffic signal to change for an approaching ambulance.

ASN.1 (condensed, SAE J2735):

    SignalRequestMessage ::= SEQUENCE {
        timeStamp       MinuteOfTheYear   OPTIONAL,
        second          DSecond,
        sequenceNumber  MsgCount          OPTIONAL,
        requests        SignalRequestList OPTIONAL,   -- list of DF_SignalRequestPackage
        requestor       RequestorDescription
    }

    SignalRequestPackage ::= SEQUENCE {
        request    SignalRequest,
        minute     MinuteOfTheYear  OPTIONAL,   -- expected time of arrival
        second     DSecond          OPTIONAL,
        duration   DSecond          OPTIONAL,
        ...
    }

    SignalRequest ::= SEQUENCE {
        id            IntersectionReferenceID,   -- intersectionId + optional region
        requestID     RequestID,                 -- 0..255, unique per requestor dialog
        requestType   PriorityRequestType,        -- priorityRequest | priorityRequestUpdate | priorityCancellation
        inBoundLane   IntersectionAccessPoint,
        outBoundLane  IntersectionAccessPoint  OPTIONAL
    }

    PriorityRequestType ::= ENUMERATED {
        priorityRequestTypeReserved (0),
        priorityRequest             (1),
        priorityRequestUpdate       (2),
        priorityCancellation        (3)
    }

    RequestorDescription ::= SEQUENCE {
        id            VehicleID,                 -- TemporaryID, ties back to BSM id
        type          RequestorType    OPTIONAL,
        position      RequestorPositionVector OPTIONAL,  -- lat/lon/heading/speed
        name          DescriptiveName  OPTIONAL
    }

    RequestorType ::= SEQUENCE {
        role     BasicVehicleRole,
        subrole  RequestSubRole OPTIONAL,
        request  RequestImportanceLevel OPTIONAL,
        iso3833  Iso3833VehicleType OPTIONAL
    }

    BasicVehicleRole ::= ENUMERATED {
        basicVehicle(0), publicTransport(1), specialTransport(2),
        dangerousGoods(3), roadWork(4), roadRescue(5), emergency(6),
        fire(7), militaryVehicle(8), roadOperator(9), taxi(10),
        bus(11), ...
    }

This is the message a NTCIP-based traffic controller / RSU actually consumes
for signal preemption. Everything here maps field-for-field to J2735 so an
ESP32 C++ port is a mechanical translation of this module.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
import struct

from ..utils.j2735_units import (
    encode_latitude, decode_latitude,
    encode_longitude, decode_longitude,
    encode_speed_mps, decode_speed_mps,
    encode_heading_deg, decode_heading_deg,
)

SRM_MSG_ID = 29  # DSRCmsgID for signalRequestMessage per J2735 message list


class PriorityRequestType(IntEnum):
    """DE_PriorityRequestType per SAE J2735."""
    RESERVED = 0
    PRIORITY_REQUEST = 1
    PRIORITY_REQUEST_UPDATE = 2
    PRIORITY_CANCELLATION = 3
    # HELIX extension: explicit preemption (agencies distinguish EVP preemption
    # from transit/freight priority; NTCIP 1218 treats preemption as the
    # highest-priority class of request)
    PREEMPTION_REQUEST = 4
    PREEMPTION_CANCELLATION = 5


class BasicVehicleRole(IntEnum):
    """DE_BasicVehicleRole per SAE J2735 (subset relevant to HELIX)."""
    BASIC_VEHICLE = 0
    PUBLIC_TRANSPORT = 1
    SPECIAL_TRANSPORT = 2
    DANGEROUS_GOODS = 3
    ROAD_WORK = 4
    ROAD_RESCUE = 5
    EMERGENCY = 6
    FIRE = 7
    MILITARY_VEHICLE = 8
    ROAD_OPERATOR = 9
    TAXI = 10
    BUS = 11


@dataclass
class RequestorType:
    """DF_RequestorType: identifies who/what is making the request."""
    role: BasicVehicleRole = BasicVehicleRole.EMERGENCY
    request_importance_level: int = 7  # 0-7, RequestImportanceLevel; 7=highest (EMS/fire)

    def encode(self) -> bytes:
        return struct.pack(">BB", int(self.role) & 0xFF, self.request_importance_level & 0x7)

    @classmethod
    def decode(cls, data: bytes) -> "RequestorType":
        role, importance = struct.unpack(">BB", data[:2])
        return cls(role=BasicVehicleRole(role), request_importance_level=importance & 0x7)


@dataclass
class SignalRequest:
    """DF_SignalRequest: which intersection, which request id/type, which lanes."""
    intersection_id: int = 0            # IntersectionReferenceID
    request_id: int = 0                 # RequestID, 0..255, unique per requestor dialog
    request_type: PriorityRequestType = PriorityRequestType.PREEMPTION_REQUEST
    in_bound_lane_id: int = 1           # IntersectionAccessPoint (approach lane)
    out_bound_lane_id: int = 0          # 0 = not specified

    def encode(self) -> bytes:
        return struct.pack(
            ">HBBBB",
            self.intersection_id & 0xFFFF,
            self.request_id & 0xFF,
            int(self.request_type) & 0xFF,
            self.in_bound_lane_id & 0xFF,
            self.out_bound_lane_id & 0xFF,
        )

    @classmethod
    def decode(cls, data: bytes) -> "SignalRequest":
        intersection_id, request_id, request_type, in_lane, out_lane = struct.unpack(">HBBBB", data[:6])
        return cls(
            intersection_id=intersection_id,
            request_id=request_id,
            request_type=PriorityRequestType(request_type),
            in_bound_lane_id=in_lane,
            out_bound_lane_id=out_lane,
        )


@dataclass
class RequestorPositionVector:
    """DF_RequestorPositionVector: the requesting vehicle's current
    location/heading/speed at time of request -- THIS is the field the
    prompt calls out: it must correctly encode EV location, speed, and
    heading for the RSU/controller to validate the request geometrically
    (e.g. confirm approach direction matches the requested lane)."""
    latitude: float = 0.0
    longitude: float = 0.0
    heading_deg: float = 0.0
    speed_mps: float = 0.0

    def encode(self) -> bytes:
        return struct.pack(
            ">iiHH",
            encode_latitude(self.latitude),
            encode_longitude(self.longitude),
            encode_heading_deg(self.heading_deg) & 0xFFFF,
            encode_speed_mps(self.speed_mps) & 0xFFFF,
        )

    @classmethod
    def decode(cls, data: bytes) -> "RequestorPositionVector":
        lat_raw, lon_raw, heading_raw, speed_raw = struct.unpack(">iiHH", data[:12])
        return cls(
            latitude=decode_latitude(lat_raw) or 0.0,
            longitude=decode_longitude(lon_raw) or 0.0,
            heading_deg=decode_heading_deg(heading_raw) or 0.0,
            speed_mps=decode_speed_mps(speed_raw) or 0.0,
        )


@dataclass
class RequestorDescription:
    """DF_RequestorDescription: ties the request back to the vehicle's BSM
    TemporaryID and carries its type/role and current position vector."""
    vehicle_id: int = 0                  # matches BSM temp_id
    requestor_type: RequestorType = field(default_factory=RequestorType)
    position: RequestorPositionVector = field(default_factory=RequestorPositionVector)

    def encode(self) -> bytes:
        return (struct.pack(">I", self.vehicle_id & 0xFFFFFFFF)
                + self.requestor_type.encode()
                + self.position.encode())

    @classmethod
    def decode(cls, data: bytes) -> "RequestorDescription":
        vehicle_id = struct.unpack(">I", data[:4])[0]
        req_type = RequestorType.decode(data[4:6])
        position = RequestorPositionVector.decode(data[6:18])
        return cls(vehicle_id=vehicle_id, requestor_type=req_type, position=position)


@dataclass
class SignalRequestMessage:
    """
    SAE J2735 Signal Request Message.

    Sent by the ambulance node to the RSU node once geofencing determines
    the vehicle is within the preemption trigger radius of an intersection
    AND SpecialVehicleExtensions confirm the vehicle is actively responding
    (siren + lightbar active). This is the actual preemption request.
    """
    sequence_number: int = 0
    second: int = 0                     # DSecond, msec within current minute
    request: SignalRequest = field(default_factory=SignalRequest)
    requestor: RequestorDescription = field(default_factory=RequestorDescription)
    expected_duration_s: int = 20       # how long preemption is needed (clearance time)

    MSG_ID = SRM_MSG_ID

    def encode(self) -> bytes:
        header = struct.pack(">BBHH", self.MSG_ID, self.sequence_number & 0xFF,
                              self.second & 0xFFFF, self.expected_duration_s & 0xFFFF)
        return header + self.request.encode() + self.requestor.encode()

    @classmethod
    def decode(cls, data: bytes) -> "SignalRequestMessage":
        msg_id, seq, second, duration = struct.unpack(">BBHH", data[:6])
        if msg_id != cls.MSG_ID:
            raise ValueError(f"Not an SRM: msgId={msg_id}, expected {cls.MSG_ID}")
        offset = 6
        req = SignalRequest.decode(data[offset:offset + 6])
        offset += 6
        requestor = RequestorDescription.decode(data[offset:offset + 18])
        return cls(
            sequence_number=seq,
            second=second,
            expected_duration_s=duration,
            request=req,
            requestor=requestor,
        )

    def to_dict(self) -> dict:
        return {
            "msgId": self.MSG_ID,
            "sequenceNumber": self.sequence_number,
            "second": self.second,
            "expectedDurationS": self.expected_duration_s,
            "signalRequest": {
                "intersectionId": self.request.intersection_id,
                "requestId": self.request.request_id,
                "requestType": self.request.request_type.name,
                "inBoundLaneId": self.request.in_bound_lane_id,
                "outBoundLaneId": self.request.out_bound_lane_id,
            },
            "requestor": {
                "vehicleId": f"0x{self.requestor.vehicle_id:08X}",
                "role": self.requestor.requestor_type.role.name,
                "requestImportanceLevel": self.requestor.requestor_type.request_importance_level,
                "position": {
                    "latitude": self.requestor.position.latitude,
                    "longitude": self.requestor.position.longitude,
                    "headingDeg": self.requestor.position.heading_deg,
                    "speedMps": self.requestor.position.speed_mps,
                },
            },
        }
