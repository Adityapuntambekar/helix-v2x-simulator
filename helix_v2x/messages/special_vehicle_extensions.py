"""
special_vehicle_extensions.py
================================
Implements the SAE J2735 SpecialVehicleExtensions data frame (DF_SpecialVehicleExtensions),
used inside BSM Part II (`partII`) via the `VehicleSafetyExtensions` regional extension
to carry emergency-vehicle-specific status: siren, lightbar, and multi-vehicle response type.

SAE J2735 DF_SpecialVehicleExtensions (ASN.1, condensed):

    SpecialVehicleExtensions ::= SEQUENCE {
        vehicleAlerts        EmergencyDetails    OPTIONAL,
        description          EventDescription    OPTIONAL,
        trailers             TrailerData         OPTIONAL,
        ...
    }

    EmergencyDetails ::= SEQUENCE {
        sirenUse           SirenInUse,
        lightsUse          LightbarInUse,
        multi              MultiVehicleResponse,
        events             EventDescription        OPTIONAL,
        responseType       ResponseType             OPTIONAL,
        responderType      ResponderGroupAffected   OPTIONAL
    }

    SirenInUse ::= ENUMERATED {
        unavailable  (0),
        notInUse     (1),
        inUse        (2),
        reserved     (3)
    }

    LightbarInUse ::= ENUMERATED {
        unavailable       (0),
        notInUse          (1),
        inUse             (2),
        yellowCautionLights (3),
        schoolbusLights   (4),
        arrowSignsActive  (5),
        slowMovingVehicle (6),
        freqStops         (7)
    }

This module encodes/decodes that structure into a compact bitfield for
wire transmission, matching how a real ESP32 implementation would pack it.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
import struct


class SirenUse(IntEnum):
    """DE_SirenInUse per SAE J2735."""
    UNAVAILABLE = 0
    NOT_IN_USE = 1
    IN_USE = 2
    RESERVED = 3


class LightbarInUse(IntEnum):
    """DE_LightbarInUse per SAE J2735."""
    UNAVAILABLE = 0
    NOT_IN_USE = 1
    IN_USE = 2
    YELLOW_CAUTION_LIGHTS = 3
    SCHOOLBUS_LIGHTS = 4
    ARROW_SIGNS_ACTIVE = 5
    SLOW_MOVING_VEHICLE = 6
    FREQ_STOPS = 7


class ResponseType(IntEnum):
    """DE_ResponseType per SAE J2735 - nature of the emergency response."""
    NOT_IN_USE = 0
    EMERGENCY = 1          # responding to an emergency (lights+siren active)
    NON_EMERGENCY = 2       # driving to/from a call, no active response
    PURSUIT = 3
    ESCORT = 4
    MOVE_OVER = 5
    MEDICAL = 6
    CONSTRUCTION = 7
    OTHER = 8


class ResponderGroupAffected(IntEnum):
    """DE_ResponderGroupAffected per SAE J2735 - which agency type."""
    NONE_ASSIGNED = 0
    EMS = 1
    FIRE = 2
    POLICE = 3
    OTHER_RESPONDER = 4


@dataclass
class SpecialVehicleExtensions:
    """
    SpecialVehicleExtensions carried in BSM Part II for emergency vehicles.
    Mirrors SAE J2735 DF_SpecialVehicleExtensions -> EmergencyDetails.

    This is the piece that lets an RSU / other vehicles distinguish an
    ambulance running hot (siren + lightbar active, responseType=EMERGENCY)
    from one that is merely equipped but not currently responding.
    """
    siren_use: SirenUse = SirenUse.NOT_IN_USE
    lightbar_use: LightbarInUse = LightbarInUse.NOT_IN_USE
    response_type: ResponseType = ResponseType.NON_EMERGENCY
    responder_type: ResponderGroupAffected = ResponderGroupAffected.EMS
    multi_vehicle_response: bool = False  # true if part of a multi-unit convoy/response

    # --- wire format ---
    # Packed into 2 bytes total (fits comfortably in BSM Part II regional extension):
    #   byte0: bits[7:5]=siren_use(3b) bits[4:1]=lightbar_use(4b) bit[0]=multi_vehicle_response
    #   byte1: bits[7:4]=response_type(4b) bits[3:1]=responder_type(3b) bit[0]=reserved
    STRUCT_FORMAT = ">BB"
    ENCODED_SIZE = struct.calcsize(STRUCT_FORMAT)  # 2 bytes

    def is_actively_responding(self) -> bool:
        """True if siren AND lightbar are both active (matches real EVP preemption
        eligibility logic: agencies typically require both per NTCIP 1218 guidance
        before an RSU honors a signal preemption request)."""
        return (self.siren_use == SirenUse.IN_USE
                and self.lightbar_use in (LightbarInUse.IN_USE,))

    def encode(self) -> bytes:
        byte0 = ((int(self.siren_use) & 0x7) << 5) \
            | ((int(self.lightbar_use) & 0xF) << 1) \
            | (1 if self.multi_vehicle_response else 0)
        byte1 = ((int(self.response_type) & 0xF) << 4) \
            | ((int(self.responder_type) & 0x7) << 1)
        return struct.pack(self.STRUCT_FORMAT, byte0, byte1)

    @classmethod
    def decode(cls, data: bytes) -> "SpecialVehicleExtensions":
        if len(data) < cls.ENCODED_SIZE:
            raise ValueError(
                f"SpecialVehicleExtensions requires {cls.ENCODED_SIZE} bytes, got {len(data)}")
        byte0, byte1 = struct.unpack(cls.STRUCT_FORMAT, data[:cls.ENCODED_SIZE])
        siren_use = SirenUse((byte0 >> 5) & 0x7)
        lightbar_use = LightbarInUse((byte0 >> 1) & 0xF)
        multi = bool(byte0 & 0x1)
        response_type = ResponseType((byte1 >> 4) & 0xF)
        responder_type = ResponderGroupAffected((byte1 >> 1) & 0x7)
        return cls(
            siren_use=siren_use,
            lightbar_use=lightbar_use,
            response_type=response_type,
            responder_type=responder_type,
            multi_vehicle_response=multi,
        )

    def to_dict(self) -> dict:
        return {
            "sirenUse": self.siren_use.name,
            "lightbarInUse": self.lightbar_use.name,
            "responseType": self.response_type.name,
            "responderType": self.responder_type.name,
            "multiVehicleResponse": self.multi_vehicle_response,
            "activelyResponding": self.is_actively_responding(),
        }
